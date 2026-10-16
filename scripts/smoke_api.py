"""Quick end-to-end check of a running API (stdlib only): health, model-info, sample profiles, bad input.

Usage: python scripts/smoke_api.py [--url http://127.0.0.1:7860]
Exit code 0 = all checks passed. The sample profiles are invented; only their ordering is asserted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

ALL_NO = {
    f: "no" for f in (
        "exercise_past_month", "heart_attack", "coronary_heart_disease", "stroke", "asthma", "copd",
        "depression", "kidney_disease", "arthritis", "difficulty_concentrating", "difficulty_walking",
        "difficulty_dressing", "difficulty_errands",
    )
}
BASE = {
    **ALL_NO, "exercise_past_month": "yes", "sex": "female", "age": 40, "weight_unit": "kg", "weight": 65,
    "height_unit": "cm", "height_cm": 168, "general_health": "very_good", "physical_unwell_days": 0,
    "mental_unwell_days": 0, "teeth_removed": "none", "marital_status": "married", "education": "college_graduate",
    "home_ownership": "own", "employment": "employed", "income": "75k_100k", "smoking_status": "never",
    "smokeless_tobacco": "not_at_all", "e_cigarettes": "never", "alcohol_frequency": "none",
}
PROFILES = {
    "young_healthy": {**BASE, "age": 25, "weight": 58, "height_cm": 165, "general_health": "excellent",
                      "alcohol_frequency": "per_month", "alcohol_days": 3, "drinks_per_occasion": 2,
                      "binge_occasions": 0},
    "middle_aged_overweight": {**BASE, "sex": "male", "age": 52, "weight": 102, "height_cm": 175,
                               "general_health": "fair", "physical_unwell_days": 5, "exercise_past_month": "no",
                               "arthritis": "yes", "smoking_status": "former", "income": "35k_50k"},
    "older_multimorbid": {**BASE, "sex": "male", "age": 72, "weight_unit": "lb", "weight": 230,
                          "height_unit": "ft_in", "height_cm": None, "height_ft": 5, "height_in": 8,
                          "general_health": "poor", "physical_unwell_days": 15, "exercise_past_month": "no",
                          "kidney_disease": "yes", "heart_attack": "yes", "coronary_heart_disease": "yes",
                          "difficulty_walking": "yes", "employment": "retired", "income": "15k_20k",
                          "smoking_status": "former", "teeth_removed": "6_or_more"},
}
PROFILES = {k: {f: v for f, v in p.items() if v is not None} for k, p in PROFILES.items()}


def call(url: str, path: str, body: dict | None = None) -> tuple[int, dict, float]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as err:
        status, raw = err.code, err.read()
    return status, json.loads(raw or b"{}"), (time.perf_counter() - t0) * 1000


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    url = parser.parse_args().url.rstrip("/")
    failures: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(("PASS  " if ok else "FAIL  ") + label)
        if not ok:
            failures.append(label)

    check(call(url, "/health/live")[0] == 200, "GET /health/live -> 200")
    status, ready, _ = call(url, "/health/ready")
    check(status == 200 and ready.get("status") == "ready", f"GET /health/ready -> 200 ready {ready.get('reason', '')}")
    check(not ready.get("warnings"), f"no library-version warnings {ready.get('warnings', '')}")
    if status != 200:
        return 1

    status, info, _ = call(url, "/model-info")
    check(status == 200, "GET /model-info -> 200")
    thresholds = info.get("thresholds", {})
    print(f"      model {info.get('model_name')} v{info.get('version')}, thresholds {thresholds}, "
          f"bands {[b['name'] for b in info.get('risk_bands', [])]}")
    check({"screening", "high_specificity"} <= set(thresholds), "both thresholds present")

    results = {}
    for name, body in PROFILES.items():
        status, out, ms = call(url, "/predict", body)
        check(status == 200, f"POST /predict {name} -> 200 ({ms:.0f} ms)")
        if status != 200:
            print("      ", out)
            continue
        results[name] = out
        p = out["probability"]
        check(0.0 < p < 1.0 and out["risk_band"]["min_prob"] <= p <= out["risk_band"]["max_prob"],
              f"{name}: probability {p:.4f}, band {out['risk_band']['name']}, flagged {out['flagged']}")
        check(out["flagged"] == {k: p >= t for k, t in thresholds.items()}, f"{name}: flags match thresholds")
    if len(results) == len(PROFILES):
        p = [results[n]["probability"] for n in PROFILES]
        check(p[0] < p[1] < p[2], "ordering: young healthy < middle-aged overweight < older multimorbid")

    unknown = {k: ("unknown" if isinstance(v, str) and v not in ("male", "female", "kg", "cm") else v)
               for k, v in PROFILES["young_healthy"].items()}
    unknown.update(weight_unit="unknown", height_unit="unknown", alcohol_frequency="unknown")
    for drop in ("weight", "height_cm", "alcohol_days", "drinks_per_occasion", "binge_occasions",
                 "physical_unwell_days", "mental_unwell_days"):
        unknown.pop(drop, None)
    unknown.update(physical_unwell_days="unknown", mental_unwell_days="unknown")
    status, out, _ = call(url, "/predict", unknown)
    check(status == 200 and out.get("unknown_answers"), "all-unknown answers still give an estimate and are reported")

    bad_bmi = {**PROFILES["young_healthy"], "weight": 23, "height_cm": 200}
    status, out, _ = call(url, "/predict", bad_bmi)
    check(status == 422 and "BMI" in json.dumps(out), "implausible BMI -> 422")
    status, out, _ = call(url, "/predict", {k: v for k, v in PROFILES["young_healthy"].items() if k != "income"})
    check(status == 422, "missing answer (income) -> 422")
    status, _, _ = call(url, "/predict", {**PROFILES["young_healthy"], "age": 17})
    check(status == 422, "age 17 -> 422")

    print(f"\n{len(failures)} failed" if failures else "\nall checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

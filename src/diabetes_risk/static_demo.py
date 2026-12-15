"""Browser-only demo: export the frozen bundle to JSON, build the static site and check JS against Python.

python -m diabetes_risk.static_demo build           # build/static/ (any static host can serve it)
python -m diabetes_risk.static_demo check           # writes reports/metrics/browser_parity.json
No refit and no new model version: engine.js evaluates the same trees on the same features.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pydantic import ValidationError

from diabetes_risk.api import mapper, schemas
from diabetes_risk.api.main import create_app
from diabetes_risk.api.mapper import NotRepresentableError, form_from_brfss_row, form_to_codes, missing_answers
from diabetes_risk.api.schemas import ScreeningForm
from diabetes_risk.api.service import ModelService
from diabetes_risk.config import REPO_ROOT, data_root, load_config
from diabetes_risk.modeling.bundle import model_dir

ENGINE_DIR = REPO_ROOT / "static_demo"
FRONTEND_DIR = REPO_ROOT / "frontend"
OUT_DIR = REPO_ROOT / "build" / "static"
REPORT = REPO_ROOT / "reports" / "metrics" / "browser_parity.json"
TOLERANCE = 1e-6  # float32 sums and exp() may differ in the last digit between runtimes


# --- export -------------------------------------------------------------------

def _options() -> dict[str, list[str]]:
    """Allowed answers of every choice field, from the API schema."""
    out = {}
    for field, prop in ScreeningForm.model_json_schema()["properties"].items():
        parts = prop.get("anyOf", [prop])
        values = [v for p in parts for v in p.get("enum", [])]
        if values:
            out[field] = values
    return out


def _form_spec(features: list[str]) -> dict:
    return {
        "fields": list(ScreeningForm.model_fields),
        "required": mapper.required_fields(features),
        "options": _options(),
        "categorical": {f: [col, opts] for f, (col, opts) in mapper.CATEGORICAL.items()},
        "day_counts": mapper.DAY_COUNTS,
        "drink_counts": mapper.DRINK_COUNTS,
        "dont_know": {c: mapper.dont_know_code(c) for c in features if mapper.SPEC[c].get("missing")},
        "lb_to_kg": schemas.LB_TO_KG,
        "limits": {
            "age": [18, 120], "days": [0, 30], "weight": schemas.WEIGHT_RANGE, "height_cm": schemas.HEIGHT_CM_RANGE,
            "height_ft": schemas.HEIGHT_FT_RANGE, "height_total_in": schemas.HEIGHT_TOTAL_IN_RANGE,
            "alcohol_days": schemas.ALCOHOL_DAYS_RANGE, "bmi": schemas.BMI_RANGE,
            "drinks": {"drinks_per_occasion": schemas.DRINKS_MAX, "binge_occasions": schemas.BINGE_MAX},
        },
    }


def _matrix(prep) -> list[list]:
    """Model matrix columns: [name] passed through, [name, level] one-hot (level None = unknown)."""
    (_, num, num_cols), (_, enc, cat_cols) = prep.transformers_
    if type(num).__name__ != "FunctionTransformer" or type(enc).__name__ != "OneHotEncoder":
        raise TypeError("unexpected preprocessing: the browser engine supports passthrough + one-hot only")
    rows: list[list] = [[c] for c in num_cols]
    for col, levels in zip(cat_cols, enc.categories_):
        rows += [[col, None if math.isnan(v) else int(v)] for v in levels]
    return rows


def _short(v: float) -> float:
    """Shortest decimal that reads back as the same float32."""
    return float(str(np.float32(v)))


def _trees(booster, n_features: int) -> dict:
    """Per tree: split feature (-1 = leaf), split value or leaf value, left child, default direction."""
    learner = json.loads(booster.save_raw("json"))["learner"]
    model = learner["gradient_booster"]["model"]
    if learner["objective"]["name"] != "binary:logistic" or int(learner["learner_model_param"]["num_feature"]) != n_features:
        raise ValueError("unexpected booster: objective or number of features")
    nodes = []
    for t in model["trees"]:
        left, right = t["left_children"], t["right_children"]
        if any(t["split_type"]) or any(a != -1 and b != a + 1 for a, b in zip(left, right)):
            raise ValueError("unexpected tree layout")
        nodes.append([[-1 if a == -1 else f for a, f in zip(left, t["split_indices"])],
                      [_short(v) for v in t["split_conditions"]], left, t["default_left"]])
    base = learner["learner_model_param"]["base_score"].strip("[]")
    return {"base_score": float(base), "nodes": nodes}


def export_model(mdir: Path | None = None) -> dict:
    """Everything the browser needs, read from the bundle and the Python code."""
    mdir = Path(mdir or model_dir())
    with TestClient(create_app(model_dir=mdir)) as client:
        service: ModelService = client.app.state.service
        if not service.ready:
            raise RuntimeError(f"bundle not ready: {service.reason}")
        info = client.get("/model-info").json()
        pipe, features = service.pipeline, service.features
        model_sha = service.metadata.get("model_sha256")
    builder, prep, est = (step for _, step in pipe.steps)
    if builder.engineered or builder.exclude:
        raise ValueError("the browser engine does not build engineered features")
    matrix = _matrix(prep)
    # runtime details of the exporting machine do not belong in a published file
    info = {k: v for k, v in info.items() if k not in ("runtime_versions", "warnings")}
    return {
        "model_sha256": model_sha,
        "info": info,
        "form": _form_spec(features),
        "pipeline": {
            "decoding": {c: builder.spec[c] for c in builder.input_columns_},
            "plausibility": builder.plausibility,
            "binary": builder.feature_types["binary"],
            "matrix": matrix,
        },
        "trees": _trees(est.get_booster(), len(matrix)),
    }


def write_model(path: Path, mdir: Path | None = None) -> Path:
    path.write_text(json.dumps(export_model(mdir), separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return path


def build_site(out: Path = OUT_DIR, mdir: Path | None = None) -> Path:
    """Frontend + engine + model.json in one folder, with relative paths only."""
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(FRONTEND_DIR, out)
    shutil.copy2(ENGINE_DIR / "engine.js", out / "engine.js")
    write_model(out / "model.json", mdir)
    html = (out / "index.html").read_text(encoding="utf-8")
    tag = '<script src="app.js"></script>'
    if html.count(tag) != 1:
        raise ValueError("index.html must load app.js exactly once")
    (out / "index.html").write_text(html.replace(tag, f'<script src="engine.js"></script>\n{tag}'), encoding="utf-8", newline="\n")
    (out / ".nojekyll").touch()  # GitHub Pages: serve the files as they are
    return out


# --- parity check ---------------------------------------------------------------

def random_forms(n: int, seed: int = 42) -> list[dict]:
    """Invented, mostly valid answers covering every option, unit and limit (BMI may still be implausible)."""
    rng = np.random.default_rng(seed)
    pick = lambda seq: seq[int(rng.integers(len(seq)))]  # noqa: E731
    whole = lambda lo, hi: int(rng.integers(lo, hi + 1))  # noqa: E731
    count = lambda lo, hi: "unknown" if rng.random() < 0.1 else whole(lo, hi)  # noqa: E731
    options, forms = _options(), []
    for _ in range(n):
        d = {f: pick(v) for f, v in options.items()}
        d["age"] = whole(18, 120)
        d |= {f: count(0, 30) for f in mapper.DAY_COUNTS}
        kg, cm = float(rng.uniform(35, 180)), float(rng.uniform(140, 200))
        if d["weight_unit"] != "unknown":
            d["weight"] = round(kg if d["weight_unit"] == "kg" else kg / schemas.LB_TO_KG, whole(0, 2))
        if d["height_unit"] == "cm":
            d["height_cm"] = round(cm, whole(0, 1))
        elif d["height_unit"] == "ft_in":
            d["height_ft"], d["height_in"] = int(cm / 2.54 // 12), min(round(cm / 2.54 % 12, whole(0, 1)), 11.9)
        if d["alcohol_frequency"] in schemas.ALCOHOL_DAYS_RANGE:
            d["alcohol_days"] = whole(*schemas.ALCOHOL_DAYS_RANGE[d["alcohol_frequency"]])
            d["drinks_per_occasion"], d["binge_occasions"] = count(1, schemas.DRINKS_MAX), count(0, schemas.BINGE_MAX)
        forms.append(d)
    return forms


def broken_forms(n: int, seed: int = 7) -> list[dict]:
    """Forms with one wrong, missing or unexpected answer."""
    rng = np.random.default_rng(seed)
    numbers = ["age", "weight", "height_cm", "height_ft", "height_in", "alcohol_days", *mapper.DAY_COUNTS, *mapper.DRINK_COUNTS]
    values = [-1, 0, 0.5, 1, 8, 12, 17, 18, 23, 24, 30, 31, 50, 51, 91, 120, 121, 244, 245, 352, 353, 776, 777]
    out = []
    for d in random_forms(n, seed):
        kind = rng.integers(4)
        if kind == 0:
            d.pop(list(d)[int(rng.integers(len(d)))])
        elif kind == 1:
            d[numbers[int(rng.integers(len(numbers)))]] = values[int(rng.integers(len(values)))]
        elif kind == 2:
            d[list(_options())[int(rng.integers(len(_options())))]] = "not_an_option"
        else:
            d["extra_field"] = 1
        out.append(d)
    return out


def python_errors(form: dict, features: list[str]) -> set[str]:
    """Fields the API would reject ('body' = the BMI rule); empty when the form is accepted."""
    try:
        parsed = ScreeningForm.model_validate(form)
    except ValidationError as exc:
        return {str(e["loc"][0]) if e["loc"] else "body" for e in exc.errors()}
    return set(missing_answers(parsed, features))


def run_engine(forms: list[dict], model_json: Path) -> list[dict]:
    """Predictions of engine.js under Node."""
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node.js is needed to check the browser engine")
    run = subprocess.run([node, str(ENGINE_DIR / "run.js"), str(model_json)], input=json.dumps(forms),
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(run.stdout)


def compare(forms: list[dict], model_json: Path, service: ModelService) -> dict:
    """Same verdict, probability, band and flags in JS and Python for every form."""
    js = run_engine(forms, model_json)
    errors = [python_errors(f, service.features) for f in forms]
    js_errors = [{str(e["loc"][-1]) for e in r.get("detail", [])} for r in js]
    ok = [i for i, e in enumerate(errors) if not e and not js_errors[i]]
    out = {"n_forms": len(forms), "n_accepted": len(ok),
           "n_verdict_mismatch": sum(bool(a) != bool(b) for a, b in zip(errors, js_errors)),
           "n_error_field_mismatch": sum(a != b for a, b in zip(errors, js_errors))}
    if ok:
        codes = [form_to_codes(ScreeningForm.model_validate(forms[i])) for i in ok]
        p = service.pipeline.predict_proba(pd.DataFrame(codes, columns=service.features, dtype="float64"))[:, 1]
        q = np.array([js[i]["result"]["probability"] for i in ok])
        edges = [b.min_prob for b in service.bands[1:]]
        cuts = list(service.thresholds.values())
        out |= {"max_abs_diff": float(np.abs(p - q).max()),
                "n_identical_float32": int((p.astype(np.float32) == q.astype(np.float32)).sum()),
                "n_band_mismatch": int((np.digitize(p, edges) != np.digitize(q, edges)).sum()),
                "n_flag_mismatch": int(sum(((p >= t) != (q >= t)).sum() for t in cuts))}
    return out


def train_forms(service: ModelService, n_rows: int) -> tuple[list[dict], int]:
    """TRAIN rows (no label read) written as form answers; rows the form cannot express are counted, not used."""
    cfg = load_config()
    raw = pd.read_parquet(data_root() / cfg["paths"]["train_parquet"], columns=service.features)
    raw = raw.sample(n=min(n_rows, len(raw)), random_state=cfg["seed"])
    forms, skipped = [], 0
    for rec in raw.to_dict("records"):
        try:
            form = ScreeningForm.model_validate(form_from_brfss_row(rec))
            forms.append(form.model_dump(exclude_none=True))
        except (NotRepresentableError, ValidationError):
            skipped += 1
    return forms, skipped


def is_match(result: dict) -> bool:
    return (result["n_error_field_mismatch"] == 0 and result.get("max_abs_diff", 0.0) <= TOLERANCE
            and result.get("n_band_mismatch", 0) == 0 and result.get("n_flag_mismatch", 0) == 0)


def parity_report(n_train: int = 20000, n_random: int = 20000, n_broken: int = 5000) -> dict:
    """Compare the browser engine with the Python pipeline on train rows, invented forms and broken forms."""
    service = ModelService(model_dir())
    if not service.load():
        raise RuntimeError(service.reason)
    with tempfile.TemporaryDirectory() as tmp:
        path = write_model(Path(tmp) / "model.json")
        forms, skipped = train_forms(service, n_train)
        parts = {"train_rows": compare(forms, path, service) | {"n_not_representable": skipped},
                 "random_forms": compare(random_forms(n_random), path, service),
                 "broken_forms": compare(broken_forms(n_broken), path, service)}
        size = path.stat().st_size
    return {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_sha256": service.metadata["model_sha256"], "model_json_bytes": size, "tolerance": TOLERANCE,
            "test_set_used": False, "passed": all(is_match(r) for r in parts.values()), **parts}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build").add_argument("--out", type=Path, default=OUT_DIR)
    check = sub.add_parser("check")
    check.add_argument("--rows", type=int, default=20000, help="train rows (and invented forms) to compare")
    args = parser.parse_args(argv)
    if args.command == "build":
        out = build_site(args.out)
        print(f"static site ready: {out} ({sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6:.2f} MB)")
        return 0
    report = parity_report(args.rows, args.rows)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

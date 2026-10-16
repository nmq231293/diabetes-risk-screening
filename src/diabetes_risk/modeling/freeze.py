"""Day 4a steps 4-6: calibrate the champion on OOF, choose thresholds and bands, freeze everything as JSON."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from diabetes_risk.config import data_root, load_config
from diabetes_risk.evaluation.thresholds import (band_of, check_bands, choose_thresholds, resolve_bands,
                                                 risk_band_table)
from diabetes_risk.modeling.calibration import evaluate_calibration, plot_reliability
from diabetes_risk.modeling.selection import _versions, _write, make_folds, metrics_path
from diabetes_risk.modeling.tuning import estimator_params, oof_path

FROZEN_FILE = "day4a_frozen_config.json"


def load_oof(variant: str, cfg: dict) -> tuple[np.ndarray, np.ndarray, list, str]:
    """OOF probabilities of one variant + target + the Day 3 folds (fingerprint checked)."""
    df = pd.read_parquet(oof_path(cfg), columns=["target", variant])
    y, p = df["target"].to_numpy().astype(int), df[variant].to_numpy()
    if np.isnan(p).any():
        raise ValueError(f"OOF for {variant} has missing rows")
    folds, fp = make_folds(pd.Series(y), cfg)
    if fp != cfg["tuning"]["expected_fold_fingerprint"]:
        raise ValueError(f"OOF rows do not match the Day 3 folds ({fp})")
    return p, y, folds, fp


def calibrate_champion(variant: str, cfg: dict | None = None) -> tuple[dict, object | None, dict, list]:
    """Step 4: raw vs isotonic/sigmoid (apparent, cross-fitted) on OOF; JSON + reliability figure.

    probs["final"] holds the OOF probabilities on the deployed scale (raw if method is none).
    """
    cfg = cfg or load_config()
    cc = cfg["calibration"]
    method, n_bins, compare = cc["method"], cc["reliability_bins"], tuple(cc.get("compare", ()))
    p, y, folds, fp = load_oof(variant, cfg)
    report, calibrator, probs = evaluate_calibration(p, y, folds, n_bins, method, compare)
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "split": "train",
               "experiment": "calibration_oof", "variant": variant, "fold_fingerprint": fp, "method": method,
               "fitted_on": "5-fold out-of-fold predictions of the champion (train only)",
               "n_rows": int(len(y)), "report": report,
               "calibrator": calibrator.to_dict() if calibrator is not None else {"method": "none"}}
    _write(metrics_path("calibration_champion.json", cfg), payload)
    fig = (data_root() / cfg["paths"]["figures_dir"] / "reliability_champion.png").resolve()
    shown = method if method != "none" else (compare[0] if compare else "none")
    plot_reliability(report, probs, fig, shown)
    probs["final"] = p if calibrator is None else calibrator.transform(p)
    return payload, calibrator, probs, folds


def thresholds_and_bands(y: np.ndarray, probs: dict, folds: list, cfg: dict | None = None) -> dict:
    """Step 5: thresholds on deployed-scale OOF; bands resolved against the thresholds; band table."""
    cfg = cfg or load_config()
    out = choose_thresholds(y, probs["final"], folds, cfg)
    bands = resolve_bands(cfg["risk_bands"], out["thresholds"])
    out["risk_bands"] = bands
    out["band_table"] = {"final": risk_band_table(y, probs["final"], bands)}
    method = cfg["calibration"]["method"]
    if method != "none":  # final calibrator saw these OOF rows; cross-fitted table is the honest one
        out["band_table"]["crossfit"] = risk_band_table(y, probs[f"{method}_crossfit"], bands)
    out["band_warnings"] = check_bands(out["band_table"].get("crossfit", out["band_table"]["final"]))
    out["threshold_band"] = {k: band_of(t, bands) for k, t in out["thresholds"].items()}
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "split": "train",
               "experiment": "thresholds_oof", "n_rows": int(len(y)), "calibration": method} | out
    _write(metrics_path("thresholds_champion.json", cfg), payload)
    return payload


def freeze_day4a(tuned: dict, ablation: dict, calib: dict, thr: dict, cfg: dict | None = None) -> dict:
    """Step 6: one JSON with everything Day 4b needs; nothing here has seen the test set."""
    cfg = cfg or load_config()
    name, params = tuned["champion"]["name"], tuned["champion"]["params"]
    body = {
        "champion": {
            "name": name, "tuned_params": params, "estimator_params": estimator_params(name, params, cfg),
            "pipeline": {"engineered": cfg["tuning"]["engineered"], "exclude": [], "imbalance": "none"},
            "selection": tuned["one_se"],
        },
        "calibration": calib["calibrator"],
        "thresholds": thr["thresholds"],
        "threshold_rules": thr["rules"],
        "risk_bands": thr["risk_bands"],
        "features": cfg["features"]["use"],
        "folds": {"cv": tuned["cv"], "fold_fingerprint": tuned["fold_fingerprint"]},
        "seed": cfg["seed"],
        "source_files": ["tuning_<model>.json", "tuned_cv5_full.json", "ablation_groupB_tuned.json",
                         "calibration_champion.json", "thresholds_champion.json"],
        "groupB_ablation": ablation.get("paired_vs_base", {}).get("pr_auc"),
        "cv_metrics": tuned["results"][tuned["one_se"]["champion"]]["cv"],
        "oof_operating_points": {k: thr["at_threshold"][k] for k in thr["thresholds"]},
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "status": "frozen", "test_set_used": False, "library_versions": _versions(),
               "content_sha256": digest} | body
    _write(metrics_path(FROZEN_FILE, cfg), payload)
    return payload


def load_frozen(cfg: dict | None = None) -> dict:
    """Read the frozen Day 4a config and verify its content hash."""
    cfg = cfg or load_config()
    d = json.loads(metrics_path(FROZEN_FILE, cfg).read_text(encoding="utf-8"))
    body = {k: v for k, v in d.items()
            if k not in ("created_at_utc", "status", "test_set_used", "library_versions", "content_sha256")}
    if hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest() != d["content_sha256"]:
        raise ValueError("frozen config was edited after freezing")
    return d


def refreeze_from_files(cfg: dict | None = None) -> dict:
    """Re-run steps 4-6 from the saved step-2/3 JSON and OOF parquet (no refitting)."""
    cfg = cfg or load_config()
    tuned = json.loads(metrics_path("tuned_cv5_full.json", cfg).read_text(encoding="utf-8"))
    abl = json.loads(metrics_path("ablation_groupB_tuned.json", cfg).read_text(encoding="utf-8"))
    calib, _, probs, folds = calibrate_champion(tuned["one_se"]["champion"], cfg)
    y = pd.read_parquet(oof_path(cfg), columns=["target"])["target"].to_numpy().astype(int)
    thr = thresholds_and_bands(y, probs, folds, cfg)
    return freeze_day4a(tuned, abl, calib, thr, cfg)


def main() -> None:
    """CLI: re-run Day 4a steps 4-6 from saved files (needs the OOF parquet and the step-2/3 JSON)."""
    d = refreeze_from_files()
    print(json.dumps({"champion": d["champion"]["name"], "calibration": d["calibration"]["method"],
                      "thresholds": d["thresholds"], "risk_bands": d["risk_bands"],
                      "oof_operating_points": d["oof_operating_points"], "content_sha256": d["content_sha256"]},
                     indent=2))


if __name__ == "__main__":
    main()

"""Day 4a steps 4-6: calibrate the champion on OOF, choose thresholds and bands, freeze everything as JSON."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from diabetes_risk.config import data_root, load_config
from diabetes_risk.evaluation.thresholds import band_of, check_bands, choose_thresholds, risk_band_table
from diabetes_risk.modeling.calibration import IsotonicCalibrator, evaluate_calibration, plot_reliability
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


def calibrate_champion(variant: str, cfg: dict | None = None) -> tuple[dict, IsotonicCalibrator, dict, list]:
    """Step 4: raw vs isotonic (apparent, cross-fitted) vs sigmoid on OOF; JSON + reliability figure."""
    cfg = cfg or load_config()
    method, n_bins = cfg["calibration"]["method"], cfg["calibration"]["reliability_bins"]
    p, y, folds, fp = load_oof(variant, cfg)
    report, calibrator, probs = evaluate_calibration(p, y, folds, n_bins, method)
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "split": "train",
               "experiment": "calibration_oof", "variant": variant, "fold_fingerprint": fp, "method": method,
               "fitted_on": "5-fold out-of-fold predictions of the champion (train only)",
               "n_rows": int(len(y)), "report": report, "calibrator": calibrator.to_dict()}
    _write(metrics_path("calibration_champion.json", cfg), payload)
    fig = (data_root() / cfg["paths"]["figures_dir"] / "reliability_champion.png").resolve()
    plot_reliability(report, probs, fig, method)
    probs["calibrated_final"] = calibrator.transform(p)
    return payload, calibrator, probs, folds


def thresholds_and_bands(y: np.ndarray, probs: dict, folds: list, cfg: dict | None = None) -> dict:
    """Step 5: thresholds on final-calibrated OOF; band table on final and on cross-fitted OOF."""
    cfg = cfg or load_config()
    method = cfg["calibration"]["method"]
    out = choose_thresholds(y, probs["calibrated_final"], folds, cfg)
    bands = cfg["risk_bands"]
    out["risk_bands"] = bands
    out["band_table"] = {"final_calibrator": risk_band_table(y, probs["calibrated_final"], bands),
                         "crossfit": risk_band_table(y, probs[f"{method}_crossfit"], bands)}
    out["band_warnings"] = check_bands(out["band_table"]["crossfit"])
    out["threshold_band"] = {k: band_of(t, bands) for k, t in out["thresholds"].items()}
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "split": "train",
               "experiment": "thresholds_oof", "n_rows": int(len(y))} | out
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
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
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
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != d["content_sha256"]:
        raise ValueError("frozen config was edited after freezing")
    return d

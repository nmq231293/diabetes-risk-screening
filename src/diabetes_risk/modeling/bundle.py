"""Day 4b: build the deployable bundle (champion.joblib + metadata.json) from the frozen Day 4a config."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from diabetes_risk.config import REPO_ROOT, data_root, load_config
from diabetes_risk.modeling.calibration import CalibratedPipeline, IsotonicCalibrator
from diabetes_risk.modeling.freeze import load_frozen
from diabetes_risk.modeling.selection import load_train
from diabetes_risk.modeling.zoo import make_experiment_pipeline

MODEL_FILE = "champion.joblib"
METADATA_FILE = "metadata.json"
BUNDLE_PACKAGES = ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "lightgbm", "xgboost", "imbalanced-learn")
PINS_FILE = REPO_ROOT / "requirements-api.txt"
ALIASES = {"xgboost": ("xgboost", "xgboost-cpu")}  # CPU-only wheel installs the same `xgboost` module


def model_dir() -> Path:
    return Path(os.environ.get("DR_MODEL_DIR", REPO_ROOT / "models"))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def installed_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in BUNDLE_PACKAGES:
        for dist in ALIASES.get(pkg, (pkg,)):
            try:
                out[pkg] = version(dist)
                break
            except PackageNotFoundError:
                continue
    return out


def pinned_versions(path: Path = PINS_FILE) -> dict[str, str]:
    """Active `name==version` lines of the API requirements (comments ignored)."""
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)==([^\s#;]+)", line)
        if m:
            name = m.group(1).lower()
            name = next((k for k, v in ALIASES.items() if name in v), name)
            pins[name] = m.group(2)
    return pins


def check_pinned(champion: str, pins: dict[str, str] | None = None) -> list[str]:
    """Differences between installed and pinned versions of the packages the pickle depends on."""
    pins = pins if pins is not None else pinned_versions()
    inst = installed_versions()
    needed = [p for p in BUNDLE_PACKAGES if p not in ("lightgbm", "xgboost")]
    needed += {"lgbm": ["lightgbm"], "xgb": ["xgboost"]}.get(champion, [])
    problems = []
    for pkg in needed:
        if pkg not in pins:
            problems.append(f"{pkg} is not pinned in {PINS_FILE.name}")
        elif inst.get(pkg) != pins[pkg]:
            problems.append(f"{pkg}: installed {inst.get(pkg)}, pinned {pins[pkg]}")
    return problems


def _split_manifest(cfg: dict) -> dict:
    path = data_root() / cfg["paths"]["split_manifest"]
    if not path.exists():
        return {"path": cfg["paths"]["split_manifest"], "sha256": None}
    meta = json.loads(path.read_text(encoding="utf-8"))
    return {"path": cfg["paths"]["split_manifest"], "sha256": file_sha256(path),
            "created_at_utc": meta.get("created_at_utc")}


def build_bundle(cfg: dict | None = None, out_dir: Path | None = None, version_tag: str = "1.0.0",
                 n_jobs: int | None = None, allow_unpinned: bool = False) -> dict:
    """Refit the frozen champion on all of train, attach the frozen calibrator, save and reload-check."""
    cfg = cfg or load_config()
    frozen = load_frozen(cfg)  # verifies the content hash
    ch = frozen["champion"]
    problems = check_pinned(ch["name"])
    if problems and not allow_unpinned:
        raise RuntimeError("bundle must be built with the pinned versions:\n  " + "\n  ".join(problems))
    if frozen["features"] != cfg["features"]["use"]:
        raise ValueError("frozen features differ from configs/base.yaml features.use")

    X, y = load_train(cfg)
    pipe = make_experiment_pipeline(ch["name"], cfg, engineered=ch["pipeline"]["engineered"],
                                    exclude=ch["pipeline"]["exclude"], params=ch["tuned_params"],
                                    n_jobs=n_jobs or os.cpu_count() or 1)
    t0 = time.perf_counter()
    pipe.fit(X, y)
    fit_s = round(time.perf_counter() - t0, 1)
    if "n_jobs" in pipe[-1].get_params():
        pipe[-1].set_params(n_jobs=1)  # one request at a time in the API
    cal = frozen["calibration"]
    model = pipe if cal["method"] == "none" else CalibratedPipeline(pipe, IsotonicCalibrator.from_dict(cal))

    p = model.predict_proba(X)[:, list(model.classes_).index(1)]
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("bundle returns invalid probabilities on train rows")

    out = Path(out_dir or model_dir())
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / MODEL_FILE
    joblib.dump(model, mpath, compress=3)
    reloaded = joblib.load(mpath)
    probe = X.iloc[:2000]
    if not np.array_equal(reloaded.predict_proba(probe), model.predict_proba(probe)):
        raise ValueError("reloaded bundle predicts differently")

    meta = {
        "model_name": f"{ch['name']}_tuned",
        "version": version_tag,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": frozen["features"],
        "thresholds": frozen["thresholds"],
        "risk_bands": frozen["risk_bands"],
        "calibration": ("raw: no post-hoc calibrator (calibration checked on OOF, Day 4a)"
                        if cal["method"] == "none" else cal["method"]),
        "training_data": {"split": "train", "n_rows": int(len(y)), "prevalence": round(float(y.mean()), 4),
                          "split_manifest": _split_manifest(cfg)},
        "metrics_file": "reports/metrics/test_evaluation.json",
        "frozen_config_sha256": frozen["content_sha256"],
        "model_sha256": file_sha256(mpath),
        "model_bytes": mpath.stat().st_size,
        "pipeline": ch["pipeline"],
        "tuned_params": ch["tuned_params"],
        "fit_time_s": fit_s,
        "apparent_train": {"pr_auc": round(float(average_precision_score(y, p)), 4),
                           "roc_auc": round(float(roc_auc_score(y, p)), 4),
                           "brier": round(float(brier_score_loss(y, p)), 5)},
        "library_versions": installed_versions(),
        "pinned_check": problems or "ok",
        "intended_use": "Technical demo for US adults (BRFSS 2024 population); not a clinical tool.",
    }
    (out / METADATA_FILE).write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    return meta


def reserialize_bundle(cfg: dict | None = None, mdir: Path | None = None, n_rows: int = 20000) -> dict:
    """Swap an XGBClassifier in an existing bundle for PortableXGBClassifier (same booster, no refit).

    Predictions on train rows must be bit-identical after save + reload; metadata records the old hash.
    """
    from diabetes_risk.modeling.portable import PortableXGBClassifier

    cfg = cfg or load_config()
    mdir = Path(mdir or model_dir())
    mpath, metapath = mdir / MODEL_FILE, mdir / METADATA_FILE
    meta = json.loads(metapath.read_text(encoding="utf-8"))
    old_sha = file_sha256(mpath)
    if meta.get("model_sha256") != old_sha:
        raise ValueError("champion.joblib does not match metadata.json")
    model = joblib.load(mpath)
    pipe = getattr(model, "pipeline", model)
    est = pipe.steps[-1][1]
    if isinstance(est, PortableXGBClassifier):
        return meta
    if type(est).__name__ != "XGBClassifier":
        raise TypeError(f"nothing to re-serialize for {type(est).__name__}")
    X, _ = load_train(cfg, sample_size=n_rows)  # labels unused
    before = model.predict_proba(X)
    new = PortableXGBClassifier(**est.get_params())
    new.__dict__.update(est.__dict__)
    pipe.steps[-1] = (pipe.steps[-1][0], new)
    tmp = mpath.with_suffix(".tmp")
    joblib.dump(model, tmp, compress=3)
    after = joblib.load(tmp).predict_proba(X)
    if not np.array_equal(before, after):
        tmp.unlink()
        raise ValueError(f"predictions changed (max diff {np.abs(before - after).max()})")
    tmp.replace(mpath)
    meta["model_sha256"], meta["model_bytes"] = file_sha256(mpath), mpath.stat().st_size
    meta["reserialized"] = {"from_sha256": old_sha, "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "reason": "portable XGBoost model format (UBJSON) instead of a memory snapshot",
                            "rows_compared": int(len(X)), "predictions_identical": True,
                            "library_versions": installed_versions()}
    metapath.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Build models/champion.joblib + metadata.json from the frozen config.")
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--allow-unpinned", action="store_true", help="only for smoke tests, never for the release")
    ap.add_argument("--reserialize", action="store_true", help="convert an existing XGBoost bundle (no refit)")
    args = ap.parse_args()
    if args.reserialize:
        meta = reserialize_bundle()
        print(json.dumps({k: meta.get(k) for k in ("model_sha256", "model_bytes", "reserialized")}, indent=2))
        return
    meta = build_bundle(version_tag=args.version, allow_unpinned=args.allow_unpinned)
    print(json.dumps({k: meta[k] for k in ("model_name", "version", "thresholds", "model_sha256",
                                           "model_bytes", "fit_time_s", "pinned_check")}, indent=2))


if __name__ == "__main__":
    main()

"""Batch scoring artifact + drift monitoring.

The serving shape, packaged the way the JD describes it: a versioned
bundle with a declared input/output contract, loaded by the
platform's FastAPI service for batch scoring. The bundle holds the
exact pipelines that were evaluated (fitted on train, calibrated on
validation) - not a refit - so the scores it serves are the scores
the frozen eval measured.

Monitoring compares a new scoring batch against the holdout
reference with the population stability index (PSI) per numeric
feature and on the score itself. PSI > 0.25 is reported as material
drift, 0.1-0.25 as a shift worth watching; the report names the
features either way.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import MODEL_NAMES
from .dataset import NUMERIC
from .features import ALL_FEATURES

ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLE_DIR = ROOT / "lifecycle_data" / "serving" / "v1"
MONITORING_DIR = ROOT / "lifecycle_data" / "monitoring"

MODEL_FILES = {"churned": "churn_model.joblib",
               "upgrade": "propensity_model.joblib"}


def save_bundle(fitted_by_target: dict, results_by_target: dict,
                dataset_sha256: str, bundle_dir: Path = BUNDLE_DIR) -> dict:
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    models = {}
    for target, fitted in fitted_by_target.items():
        fname = MODEL_FILES[target]
        joblib.dump(fitted["model"], bundle_dir / fname)
        res = results_by_target[target]
        models[target] = {
            "file": fname,
            "registered_name": MODEL_NAMES[target],
            "model_class": fitted["name"],
            "params": fitted["params"],
            "holdout_calibrated": res["holdout"]["calibrated_selected"],
        }
    manifest = {
        "bundle_version": "1",
        "dataset_sha256": dataset_sha256,
        "features": ALL_FEATURES,
        "models": models,
        "input_contract": "a list of customer feature objects with the "
                          "fields in `features` (extra fields ignored, "
                          "missing fields rejected)",
        "output_contract": "one object per input: {customer_id, model, "
                           "probability, bundle_version}",
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def load_manifest(bundle_dir: Path = BUNDLE_DIR) -> dict:
    return json.loads((Path(bundle_dir) / "manifest.json").read_text())


def score(bundle_dir: Path, target: str, rows: list[dict]) -> list[dict]:
    """Batch-score customer feature rows with a bundled model."""
    bundle_dir = Path(bundle_dir)
    manifest = load_manifest(bundle_dir)
    if target not in manifest["models"]:
        raise KeyError(f"unknown model: {target}")
    features = manifest["features"]
    missing = [f for f in features if any(f not in r for r in rows)]
    if missing:
        raise ValueError(f"input rows missing features: {missing}")
    model = joblib.load(bundle_dir / manifest["models"][target]["file"])
    frame = pd.DataFrame([{f: r[f] for f in features} for r in rows])
    for col in ("plan_type", "region"):
        frame[col] = frame[col].astype(str)
    proba = model.predict_proba(frame)[:, 1]
    return [{"customer_id": r.get("customer_id"),
             "model": target,
             "probability": round(float(p), 4),
             "bundle_version": manifest["bundle_version"]}
            for r, p in zip(rows, proba)]


def _psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.maximum(ref_counts / max(len(reference), 1), 1e-4)
    cur_pct = np.maximum(cur_counts / max(len(current), 1), 1e-4)
    return round(float(np.sum((cur_pct - ref_pct)
                              * np.log(cur_pct / ref_pct))), 4)


def monitoring_report(reference_rows: list[dict], current_rows: list[dict],
                      reference_scores: list[float],
                      current_scores: list[float]) -> dict:
    ref = pd.DataFrame(reference_rows)
    cur = pd.DataFrame(current_rows)
    features = {}
    for col in NUMERIC:
        psi = _psi(ref[col].to_numpy(dtype=float),
                   cur[col].to_numpy(dtype=float))
        features[col] = {"psi": psi,
                         "drift": "material" if psi > 0.25 else
                                  "watch" if psi > 0.1 else "stable"}
    score_psi = _psi(np.asarray(reference_scores), np.asarray(current_scores))
    flagged = [c for c, v in features.items() if v["drift"] == "material"]
    return {
        "reference": f"dataset v1 holdout split (n={len(ref)})",
        "current": f"new scoring batch (n={len(cur)})",
        "method": "population stability index, 10 quantile bins from "
                  "the reference; >0.25 material, 0.1-0.25 watch",
        "score_psi": score_psi,
        "score_mean_reference": round(float(np.mean(reference_scores)), 4),
        "score_mean_current": round(float(np.mean(current_scores)), 4),
        "features": features,
        "materially_drifted": flagged,
    }

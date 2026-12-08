"""Serving for the promoted SPO models.

The bundle is two joblib artifacts (forecast, risk) plus a manifest
carrying the registry metrics at promotion time. Serving functions
regenerate the deterministic synthetic series in-process and build
features exactly as training did - the same code path, so a served
prediction cannot drift from the evaluated one.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from . import data as spo_data
from . import models

ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLE_DIR = ROOT / "spo_data" / "serving" / "v1"
MANIFEST_PATH = BUNDLE_DIR / "manifest.json"


def save_bundle(forecast_model, risk_model, manifest: dict,
                bundle_dir: str | Path = BUNDLE_DIR) -> Path:
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(forecast_model, bundle_dir / "forecast_model.joblib")
    joblib.dump(risk_model, bundle_dir / "risk_model.joblib")
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True))
    return bundle_dir


def load_manifest(bundle_dir: str | Path = BUNDLE_DIR) -> dict:
    path = Path(bundle_dir) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"SPO serving bundle not built: {path}")
    return json.loads(path.read_text())


def _load(bundle_dir, name):
    return joblib.load(Path(bundle_dir) / name)


def forecast(bundle_dir: str | Path, feeder_id: str, date: str) -> dict:
    """Day-ahead hourly forecast for one feeder on one holdout date."""
    model = _load(bundle_dir, "forecast_model.joblib")
    feat = models.build_forecast_features(spo_data.load_series())
    sel = feat[(feat["feeder_id"] == feeder_id) & (feat["date"] == date)]
    if sel.empty:
        raise ValueError(f"no forecastable rows for {feeder_id} on {date}")
    sel = sel.sort_values("hour")
    pred = model.predict(sel[models.FORECAST_FEATURES])
    return {
        "feeder_id": feeder_id,
        "date": date,
        "hours": [int(h) for h in sel["hour"]],
        "predicted_kw": [round(float(p), 3) for p in pred],
        "actual_kw": [round(float(y), 3) for y in sel["y"]],
    }


def risk_scores(bundle_dir: str | Path) -> dict[str, float]:
    """Failure-risk probability at the latest snapshot per transformer."""
    model = _load(bundle_dir, "risk_model.joblib")
    import pandas as pd
    latest = spo_data.latest_inspections(spo_data.transformer_inspections())
    df = pd.DataFrame(latest)
    prob = model.predict_proba(df[models.RISK_FEATURES])[:, 1]
    return {row["transformer_id"]: float(p)
            for row, p in zip(latest, prob)}

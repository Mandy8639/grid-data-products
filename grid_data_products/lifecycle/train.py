"""End-to-end training run for the lifecycle layer.

Dataset -> per-target tuning/calibration/baselines -> the retention
trial analysis. The build script (``scripts/build_lifecycle.py``)
adds the MLflow registration, the serving bundle and the monitoring
report around this core and writes ``lifecycle_data/results.json``.
"""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import LAYER_VERSION
from .dataset import BINARY, CATEGORICAL, NUMERIC, TARGETS
from .experiment import analyze_trial
from .features import split_frames, to_frame
from .models import FEATURES, train_target


def _reference_defaults(df: pd.DataFrame, target: str) -> dict:
    """Plain default-config models, holdout AUC, uncalibrated.

    These are the reconciliation anchors for the PySpark ML run: the
    Spark script fits the same two algorithm families with default
    settings on the identical frozen splits, and the eval checks the
    two stacks agree within tolerance.
    """
    train, _val, holdout = split_frames(df)
    prep_lr = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC + BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    prep_gb = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough")
    out = {}
    for name, model in (
            ("logistic_regression_default",
             Pipeline([("prep", prep_lr),
                       ("clf", LogisticRegression(max_iter=1000))])),
            ("hist_gradient_boosting_default",
             Pipeline([("prep", prep_gb),
                       ("clf", HistGradientBoostingClassifier(
                           random_state=42))]))):
        model.fit(train[FEATURES], train[target])
        out[name] = round(float(roc_auc_score(
            holdout[target], model.predict_proba(holdout[FEATURES])[:, 1])), 4)
    return out


def run_training(rows: list[dict], dataset_sha256: str):
    """Returns (results, fitted_by_target)."""
    df = to_frame(rows)
    results: dict = {
        "layer_version": LAYER_VERSION,
        "dataset": {"rows": len(rows), "sha256": dataset_sha256,
                    "version": 1},
        "targets": {},
        "reference_defaults_holdout_roc_auc": {},
    }
    fitted = {}
    for target in TARGETS:
        res, fit = train_target(df, target)
        results["targets"][target] = res
        results["reference_defaults_holdout_roc_auc"][target] = \
            _reference_defaults(df, target)
        fitted[target] = fit
    results["experiment"] = analyze_trial(df)
    return results, fitted

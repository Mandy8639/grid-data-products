"""Churn and propensity models: tuning, calibration, explainability.

Discipline, stated once and enforced in code - the same rules as the
rest of this platform's modelling work:

- **Validation-only selection.** Every hyperparameter configuration
  is fitted on train and scored on validation. The holdout is touched
  exactly once per target, for the reported numbers.
- **Calibration is measured, not assumed.** The selected model is
  Platt-calibrated on the validation split (``cv="prefit"``), and
  Brier score + expected calibration error are reported before and
  after on the holdout - whichever way they move.
- **Honest baselines.** A majority-prior classifier and a hand rule
  of the kind a lifecycle team would actually write are always
  reported beside the model. The hand rule emits a ranking score
  only, so it gets no Brier score - a fictitious probability would
  be worse than none.
- **Explainability is checked against ground truth.** Permutation
  importance is computed on validation; the dataset's generative
  drivers are known, and the frozen eval verifies the model's top
  features are among them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .dataset import BINARY, CATEGORICAL, NUMERIC
from .features import ALL_FEATURES, split_frames

FEATURES = ALL_FEATURES

GRIDS: dict[str, list[dict]] = {
    "logistic_regression": [{"C": 0.05}, {"C": 0.2}, {"C": 1.0}],
    "hist_gradient_boosting": [
        {},
        {"learning_rate": 0.05, "max_iter": 300},
        {"learning_rate": 0.10, "max_leaf_nodes": 15},
        {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 15,
         "l2_regularization": 1.0},
    ],
}


def _build(name: str, params: dict) -> Pipeline:
    if name == "logistic_regression":
        prep = ColumnTransformer([
            ("num", StandardScaler(), NUMERIC + BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])
        clf = LogisticRegression(max_iter=1000, **params)
    else:
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ], remainder="passthrough")
        clf = HistGradientBoostingClassifier(random_state=42, **params)
    return Pipeline([("prep", prep), ("clf", clf)])


def _metrics(y_true, proba, hard=None) -> dict:
    pred = hard if hard is not None else (proba >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
    }


def _ece(y_true, proba, bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for b in range(bins):
        mask = (p >= edges[b]) & (p < edges[b + 1] if b < bins - 1
                                  else p <= edges[b + 1])
        if mask.sum():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return round(float(total), 4)


def _rule_score(df: pd.DataFrame, target: str) -> pd.Series:
    if target == "churned":
        contract_end = ((df["on_contract"] == 1)
                        & (df["contract_months_remaining"] <= 2)).astype(int)
        return df["arrears_count_12m"] + 0.7 * df["service_contacts_6m"] \
            + 2.0 * contract_end
    return (df["has_ev"] + (df["monthly_kwh"] > 1100).astype(int)
            + df["paperless"]).astype(float)


def _rule_metrics(df: pd.DataFrame, target: str) -> dict:
    y = df[target]
    score = _rule_score(df, target)
    hard = (score >= (3 if target == "churned" else 2)).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "accuracy": round(float(accuracy_score(y, hard)), 4),
        "f1": round(float(f1_score(y, hard, zero_division=0)), 4),
        "brier": None,  # ranking score only - no honest probability
    }


def _logreg_coefficients(model: Pipeline) -> dict | None:
    clf = model.named_steps["clf"]
    if not isinstance(clf, LogisticRegression):
        return None
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = clf.coef_[0]
    per_feature: dict[str, float] = {}
    for name, coef in zip(names, coefs):
        source = name.split("__", 1)[1]
        for cat in CATEGORICAL:
            if source.startswith(cat + "_"):
                source = cat
                break
        per_feature[source] = max(per_feature.get(source, 0.0), abs(float(coef)))
    return {k: round(v, 4) for k, v in
            sorted(per_feature.items(), key=lambda kv: -kv[1])}


def train_target(df: pd.DataFrame, target: str):
    """Tune on validation, calibrate, score the holdout exactly once.

    Returns ``(results, fitted)`` where ``fitted`` carries the
    calibrated selected pipeline for the serving bundle.
    """
    train, val, holdout = split_frames(df)
    X_tr, y_tr = train[FEATURES], train[target]
    X_va, y_va = val[FEATURES], val[target]
    X_ho, y_ho = holdout[FEATURES], holdout[target]

    grid_rows = []
    fitted_grid: dict[tuple[str, int], Pipeline] = {}
    for name, configs in GRIDS.items():
        for idx, params in enumerate(configs):
            model = _build(name, params)
            model.fit(X_tr, y_tr)
            auc = float(roc_auc_score(y_va, model.predict_proba(X_va)[:, 1]))
            grid_rows.append({"model": name, "config": idx, "params": params,
                              "validation_roc_auc": round(auc, 4)})
            fitted_grid[(name, idx)] = model
    best = max(grid_rows, key=lambda r: r["validation_roc_auc"])
    raw = fitted_grid[(best["model"], best["config"])]

    calibrated = CalibratedClassifierCV(
        FrozenEstimator(raw), method="sigmoid")
    calibrated.fit(X_va, y_va)

    raw_proba = raw.predict_proba(X_ho)[:, 1]
    cal_proba = calibrated.predict_proba(X_ho)[:, 1]
    holdout_raw = _metrics(y_ho, raw_proba)
    holdout_cal = _metrics(y_ho, cal_proba)
    calibration = {
        "method": "sigmoid (Platt) over the frozen train-fitted model, "
                  "fitted on validation",
        "brier_before": holdout_raw["brier"],
        "brier_after": holdout_cal["brier"],
        "ece_before": _ece(y_ho, raw_proba),
        "ece_after": _ece(y_ho, cal_proba),
    }

    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_tr, y_tr)
    baselines = {
        "majority_prior": _metrics(y_ho, dummy.predict_proba(X_ho)[:, 1]),
        "hand_rule": _rule_metrics(holdout, target),
    }
    best_baseline_auc = max(b["roc_auc"] for b in baselines.values())

    perm = permutation_importance(
        raw, X_va, y_va, n_repeats=10, random_state=42, scoring="roc_auc")
    importances = {f: round(float(v), 4) for f, v in
                   sorted(zip(FEATURES, perm.importances_mean),
                          key=lambda kv: -kv[1])}

    results = {
        "target": target,
        "features": FEATURES,
        "split": {"sizes": {"train": int(len(train)),
                            "validation": int(len(val)),
                            "holdout": int(len(holdout))},
                  "assignment": "frozen in the dataset product (stratified "
                                "60/20/20 on churn)"},
        "prevalence": round(float(df[target].mean()), 4),
        "selection": {
            "source": "validation",
            "metric": "roc_auc",
            "holdout_scored_once": True,
            "grid": grid_rows,
            "selected": {"model": best["model"], "config": best["config"],
                         "params": best["params"],
                         "validation_roc_auc": best["validation_roc_auc"]},
        },
        "holdout": {"raw_selected": holdout_raw,
                    "calibrated_selected": holdout_cal},
        "calibration": calibration,
        "baselines_holdout": baselines,
        "margins": {
            "roc_auc_over_best_baseline": round(
                holdout_cal["roc_auc"] - best_baseline_auc, 4),
            "roc_auc_over_majority": round(
                holdout_cal["roc_auc"]
                - baselines["majority_prior"]["roc_auc"], 4),
            "f1_over_rule": round(
                holdout_cal["f1"] - baselines["hand_rule"]["f1"], 4),
        },
        "explainability": {
            "method": "permutation importance on validation (roc_auc, "
                      "10 repeats, seed 42)",
            "permutation_importance": importances,
            "top_feature": next(iter(importances)),
            "logreg_abs_coefficients": _logreg_coefficients(raw),
        },
    }
    fitted = {"model": calibrated, "raw_model": raw,
              "name": best["model"], "params": best["params"]}
    return results, fitted

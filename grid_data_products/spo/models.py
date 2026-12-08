"""Model training and holdout evaluation for the SPO layer.

Two model families, both scikit-learn, both honestly baselined:

* **Feeder-load forecasting** - day-ahead hourly load per feeder.
  Candidates: HistGradientBoostingRegressor and a Ridge pipeline.
  Baselines that must be beaten: naive (yesterday, same hour) and
  seasonal-naive (same hour last week). Features are built strictly
  from information available at the forecast origin (lags, rolling
  means, the *forecast* temperature) - never realised values.
* **Transformer failure risk** - P(fail within 12 months) from
  inspection snapshots, time-split at 2021. Candidates:
  HistGradientBoostingClassifier and logistic regression. Baseline:
  age alone (the field's oldest rule of thumb), as an AUC.

Candidate selection never touches the holdout: each family fits its
candidates on an early slice of the training window, selects on a
later validation slice of the same window, and only then refits the
winner on the full window and scores the holdout - the same
validation-only discipline the lifecycle layer uses.

Degraded candidates (label/target-shuffled) go through the identical
procedure, on purpose: the registry gate exists to refuse them, and
the frozen eval checks that it does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_percentage_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data as spo_data

FORECAST_FEATURES = ["hour", "dow", "is_weekend", "feeder_idx", "lag_1d",
                     "lag_7d", "lag_14d", "roll7_same_hour", "roll28_same_hour",
                     "temp_forecast_c"]
RISK_FEATURES = ["age_years", "peak_load_pct", "dga_index", "moisture_ppm",
                 "pd_level", "overload_events_12m", "insulation_class_code"]

FORECAST_VALIDATION_FROM = 35  # target days [28,35) fit, [35,42) select


# -- forecasting -------------------------------------------------------------

def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["feeder_idx"] = pd.Categorical(df["feeder_id"]).codes
    return df


def build_forecast_features(rows: list[dict]) -> pd.DataFrame:
    """One row per (feeder, target day, hour) with origin-safe features.

    A row exists only when 28 days of history precede the target day,
    so targets span day 28..59; days 28..41 train, 42..59 holdout.
    """
    df = _frame(rows)
    out = []
    for feeder, g in df.groupby("feeder_id", sort=True):
        g = g.sort_values(["day_index", "hour"]).reset_index(drop=True)
        load = g["load_kw"].to_numpy()
        days = g["day_index"].to_numpy()
        for i in range(len(g)):
            d = int(days[i])
            if d < 28:
                continue
            h = int(g["hour"].iloc[i])
            same_hour = load.reshape(-1, 24)[:, h]
            out.append({
                "feeder_id": feeder,
                "feeder_idx": int(g["feeder_idx"].iloc[i]),
                "day_index": d,
                "date": g["date"].iloc[i],
                "hour": h,
                "dow": int(g["dow"].iloc[i]),
                "is_weekend": int(g["is_weekend"].iloc[i]),
                "lag_1d": same_hour[d - 1],
                "lag_7d": same_hour[d - 7],
                "lag_14d": same_hour[d - 14],
                "roll7_same_hour": float(same_hour[d - 7:d].mean()),
                "roll28_same_hour": float(same_hour[d - 28:d].mean()),
                "temp_forecast_c": float(g["temp_forecast_c"].iloc[i]),
                "y": float(load[i]),
                "split": "train" if d < spo_data.TRAIN_DAYS else "holdout",
            })
    return pd.DataFrame(out)


def _forecast_candidates(seed: int):
    return {
        "hist_gb": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, random_state=seed),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    }


def train_forecast(feat: pd.DataFrame, seed: int = spo_data.SEED,
                   degraded: bool = False) -> tuple[dict, dict, dict]:
    """Select on validation, refit, score holdout.

    Returns (fitted, metrics, selection) where fitted holds only the
    selected candidate, refit on the full training window.
    """
    train = feat[feat["split"] == "train"]
    hold = feat[feat["split"] == "holdout"]
    fit_part = train[train["day_index"] < FORECAST_VALIDATION_FROM]
    val_part = train[train["day_index"] >= FORECAST_VALIDATION_FROM]
    rng = np.random.default_rng(seed)
    y_fit = fit_part["y"].to_numpy()
    y_train = train["y"].to_numpy()
    if degraded:
        y_fit = rng.permutation(y_fit)
        y_train = rng.permutation(y_train)
    val_scores = {}
    for name, model in _forecast_candidates(seed).items():
        model.fit(fit_part[FORECAST_FEATURES], y_fit)
        pred = model.predict(val_part[FORECAST_FEATURES])
        val_scores[name] = float(
            mean_absolute_percentage_error(val_part["y"], pred))
    selected = min(val_scores, key=val_scores.get)
    model = _forecast_candidates(seed)[selected]
    model.fit(train[FORECAST_FEATURES], y_train)
    fitted = {selected: model}
    metrics = {}
    pred = model.predict(hold[FORECAST_FEATURES])
    metrics[selected] = {
        "mape": float(mean_absolute_percentage_error(hold["y"], pred)),
        "rmse": float(np.sqrt(np.mean((hold["y"] - pred) ** 2))),
        "n_holdout": int(len(hold)),
    }
    for name, col in (("naive", "lag_1d"), ("seasonal_naive", "lag_7d")):
        metrics[name] = {
            "mape": float(mean_absolute_percentage_error(hold["y"], hold[col])),
            "rmse": float(np.sqrt(np.mean((hold["y"] - hold[col]) ** 2))),
            "n_holdout": int(len(hold)),
        }
    selection = {"source": "validation", "selected": selected,
                 "validation_mape": val_scores}
    return fitted, metrics, selection


# -- transformer failure risk --------------------------------------------------

def _risk_candidates(seed: int):
    return {
        "hist_gb": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
            min_samples_leaf=10, random_state=seed),
        "logistic": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)),
    }


def train_risk(rows: list[dict], seed: int = spo_data.SEED,
               degraded: bool = False) -> tuple[dict, dict, dict]:
    """Select on validation, refit, score holdout. Same shape as forecast."""
    df = pd.DataFrame(rows)
    train = df[df["split"] == "train"]
    hold = df[df["split"] == "holdout"]
    fit_part = train[train["snapshot_year"] < spo_data.RISK_VALIDATION_YEAR]
    val_part = train[train["snapshot_year"] >= spo_data.RISK_VALIDATION_YEAR]
    rng = np.random.default_rng(seed)
    y_fit = fit_part["failed_within_12m"].to_numpy()
    y_train = train["failed_within_12m"].to_numpy()
    if degraded:
        y_fit = rng.permutation(y_fit)
        y_train = rng.permutation(y_train)
    val_scores = {}
    for name, model in _risk_candidates(seed).items():
        model.fit(fit_part[RISK_FEATURES], y_fit)
        prob = model.predict_proba(val_part[RISK_FEATURES])[:, 1]
        val_scores[name] = float(
            roc_auc_score(val_part["failed_within_12m"], prob))
    selected = max(val_scores, key=val_scores.get)
    model = _risk_candidates(seed)[selected]
    model.fit(train[RISK_FEATURES], y_train)
    fitted = {selected: model}
    prob = model.predict_proba(hold[RISK_FEATURES])[:, 1]
    metrics = {selected: {
        "roc_auc": float(roc_auc_score(hold["failed_within_12m"], prob)),
        "prevalence_holdout": float(hold["failed_within_12m"].mean()),
        "n_holdout": int(len(hold)),
    }}
    metrics["age_only_baseline"] = {
        "roc_auc": float(roc_auc_score(hold["failed_within_12m"],
                                       hold["age_years"])),
        "prevalence_holdout": float(hold["failed_within_12m"].mean()),
        "n_holdout": int(len(hold)),
    }
    selection = {"source": "validation", "selected": selected,
                 "validation_roc_auc": val_scores}
    return fitted, metrics, selection

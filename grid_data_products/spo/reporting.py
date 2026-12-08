"""Automated reporting pack + ranked feeder interventions.

The report is generated from the same source tables the models and
the stream used - feeder load history, the outage events, the
promoted risk model's scores on the latest inspections, and the
stream summary - so every figure in it can be reconciled against
source data, and the frozen eval does exactly that.

The intervention list is a **deterministic rule-based ranking** -
prescriptive-*shaped*, but it is a stated rule applied mechanically,
not an optimisation model, and it is labelled that way everywhere:

    score = 0.5 * growth_norm + 0.3 * risk_max + 0.2 * outage_norm

* ``growth`` - holdout vs train mean daily peak load, ratio minus 1,
  normalised by the largest growth across feeders.
* ``risk_max`` - highest failure-risk probability among the feeder's
  transformers at their latest inspection snapshot.
* ``outage_norm`` - customer-minutes interrupted on the feeder (from
  the outage events), normalised by the largest across feeders.

Sorted by score descending; ties break on feeder id ascending.
"""

from __future__ import annotations

from datetime import datetime

from .. import generate
from . import data as spo_data

WEIGHTS = {"growth": 0.5, "risk": 0.3, "outage": 0.2}


def _daily_peaks(rows: list[dict], split: str) -> dict[str, list[float]]:
    peaks: dict[str, dict[str, float]] = {}
    for r in rows:
        if r["split"] != split:
            continue
        per_day = peaks.setdefault(r["feeder_id"], {})
        per_day[r["date"]] = max(per_day.get(r["date"], 0.0), r["load_kw"])
    return {f: list(days.values()) for f, days in peaks.items()}


def feeder_components(load_rows: list[dict],
                      risk_by_transformer: dict[str, float]) -> list[dict]:
    """Per-feeder rule inputs, computed from source data only."""
    train_peaks = _daily_peaks(load_rows, "train")
    hold_peaks = _daily_peaks(load_rows, "holdout")
    tx_feeder = {t["transformer_id"]: t["feeder_id"]
                 for t in spo_data.transformers()}
    outage_cm: dict[str, float] = {}
    for e in generate.outage_events():
        minutes = (datetime.fromisoformat(e["restored_at"])
                   - datetime.fromisoformat(e["started_at"])).total_seconds() / 60.0
        outage_cm[e["feeder_id"]] = (outage_cm.get(e["feeder_id"], 0.0)
                                     + minutes * e["customers_interrupted"])
    feeders = spo_data.feeders()
    growth = {}
    for f in feeders:
        train_mean = sum(train_peaks[f]) / len(train_peaks[f])
        hold_mean = sum(hold_peaks[f]) / len(hold_peaks[f])
        growth[f] = hold_mean / train_mean - 1.0
    max_growth = max(growth.values()) or 1.0
    max_cm = max(outage_cm.values()) or 1.0
    out = []
    for f in feeders:
        risks = [risk_by_transformer[t] for t in tx_feeder
                 if tx_feeder[t] == f and t in risk_by_transformer]
        out.append({
            "feeder_id": f,
            "growth": round(growth[f], 6),
            "growth_norm": round(growth[f] / max_growth, 6),
            "risk_max": round(max(risks), 6) if risks else 0.0,
            "outage_customer_minutes": round(outage_cm.get(f, 0.0), 3),
            "outage_norm": round(outage_cm.get(f, 0.0) / max_cm, 6),
        })
    return out


def rank_interventions(components: list[dict]) -> list[dict]:
    """Apply the stated rule. Pure function of the components."""
    ranked = []
    for c in components:
        score = (WEIGHTS["growth"] * c["growth_norm"]
                 + WEIGHTS["risk"] * c["risk_max"]
                 + WEIGHTS["outage"] * c["outage_norm"])
        ranked.append({**c, "score": round(score, 6)})
    ranked.sort(key=lambda r: (-r["score"], r["feeder_id"]))
    for i, r in enumerate(ranked):
        r["rank"] = i + 1
    return ranked


def build_report(load_rows: list[dict], forecast_metrics: dict,
                 risk_metrics: dict, risk_by_transformer: dict[str, float],
                 stream_summary: dict) -> dict:
    """The full report pack as data (JSON) - markdown is a rendering."""
    components = feeder_components(load_rows, risk_by_transformer)
    ranked = rank_interventions(components)
    top_risk = sorted(
        ({"transformer_id": t, "feeder_id": next(
            x["feeder_id"] for x in spo_data.transformers()
            if x["transformer_id"] == t), "risk": round(p, 6)}
         for t, p in risk_by_transformer.items()),
        key=lambda r: (-r["risk"], r["transformer_id"]))[:5]
    return {
        "title": "SPO analytics report pack (synthetic data)",
        "weights": WEIGHTS,
        "rule": ("score = 0.5*growth_norm + 0.3*risk_max + 0.2*outage_norm; "
                 "deterministic rule-based ranking, not an optimisation model"),
        "load_summary": components,
        "forecast": forecast_metrics,
        "risk": {**risk_metrics, "top_transformers": top_risk},
        "stream": stream_summary,
        "interventions": ranked,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# SPO analytics report pack",
        "",
        "Synthetic data throughout. Generated by the SPO analytics layer "
        "of grid-data-products.",
        "",
        f"Forecast (promoted candidate): MAPE {report['forecast']['mape']:.4f} "
        f"vs seasonal-naive {report['forecast']['seasonal_naive_mape']:.4f}.",
        f"Transformer failure risk (promoted candidate): ROC AUC "
        f"{report['risk']['roc_auc']:.4f} vs age-only baseline "
        f"{report['risk']['age_baseline_roc_auc']:.4f}.",
        f"Stream: {report['stream']['received']} deliveries, "
        f"{report['stream']['accepted']} accepted, "
        f"{report['stream']['duplicates']} duplicates rejected, "
        f"{report['stream']['restatements']} aggregates restated.",
        "",
        "## Ranked feeder interventions (rule-based)",
        "",
        f"_{report['rule']}_",
        "",
        "| Rank | Feeder | Score | Growth | Max risk | Outage CM |",
        "|---|---|---|---|---|---|",
    ]
    for r in report["interventions"]:
        lines.append(
            f"| {r['rank']} | {r['feeder_id']} | {r['score']:.4f} | "
            f"{r['growth']:.4f} | {r['risk_max']:.4f} | "
            f"{r['outage_customer_minutes']:.0f} |")
    lines.append("")
    return "\n".join(lines)

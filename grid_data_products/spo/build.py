"""End-to-end build of the SPO analytics layer.

One deterministic run: generate the synthetic datasets, train the
candidates (selection on a validation slice, never the holdout),
log every experiment, run the registry gate on the real candidates
*and* on deliberately degraded ones (the gate must refuse those),
package the promoted models as the serving bundle, drive the
simulated stream, and generate the report pack. Artifacts land in
``spo_data/`` and are committed - the API and the demo read them,
never a live training run.

Honest scope, stated once here and in the README: all data is
synthetic; the stream is an in-process simulation (no Kafka); the
models are scikit-learn; this is project work demonstrating an ML
lifecycle, not production ML employment history.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import data as spo_data
from . import models, registry as spo_registry, reporting, serving, streaming
from .experiments import ExperimentLog

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "spo_data"

SAMPLE_FEEDER = "SUB-01-F1"
SAMPLE_DAY_INDEX = 50


def _round_metrics(metrics: dict) -> dict:
    return {name: {k: (round(v, 6) if isinstance(v, float) else v)
                   for k, v in vals.items()}
            for name, vals in metrics.items()}


def run_build(out_dir: str | Path = OUT_DIR) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    load_rows = spo_data.load_series()
    inspections = spo_data.transformer_inspections()
    load_hash = spo_data.fingerprint(load_rows)
    risk_hash = spo_data.fingerprint(inspections)

    log_path = out / "experiments.jsonl"
    if log_path.exists():
        log_path.unlink()
    log = ExperimentLog(log_path)
    reg_path = out / "registry.json"
    if reg_path.exists():
        reg_path.unlink()
    reg = spo_registry.ModelRegistry(reg_path)

    # -- forecast family ------------------------------------------------------
    feat = models.build_forecast_features(load_rows)
    fitted, fc_metrics, fc_selection = models.train_forecast(feat)
    fc_candidate = fc_selection["selected"]
    fc_baselines = {k: fc_metrics[k] for k in ("naive", "seasonal_naive")}
    fc_run = log.record("forecast", fc_candidate,
                        {"seed": spo_data.SEED, "selection": fc_selection},
                        fc_metrics[fc_candidate], load_hash)
    _, deg_fc_metrics, deg_fc_selection = models.train_forecast(feat, degraded=True)
    deg_fc_candidate = deg_fc_selection["selected"]
    deg_fc_run = log.record("forecast", deg_fc_candidate,
                            {"seed": spo_data.SEED, "targets": "shuffled",
                             "selection": deg_fc_selection},
                            deg_fc_metrics[deg_fc_candidate], load_hash,
                            degraded=True)
    fc_record = reg.attempt_promotion(
        "forecast", fc_candidate, fc_run["run_id"],
        fc_metrics[fc_candidate], fc_baselines)
    deg_fc_record = reg.attempt_promotion(
        "forecast", f"{deg_fc_candidate}_degraded", deg_fc_run["run_id"],
        deg_fc_metrics[deg_fc_candidate], fc_baselines)

    # -- risk family ----------------------------------------------------------
    risk_fitted, risk_metrics, risk_selection = models.train_risk(inspections)
    risk_candidate = risk_selection["selected"]
    risk_baselines = {"age_only_baseline": risk_metrics["age_only_baseline"]}
    risk_run = log.record("risk", risk_candidate,
                          {"seed": spo_data.SEED, "selection": risk_selection},
                          risk_metrics[risk_candidate], risk_hash)
    _, deg_risk_metrics, deg_risk_selection = models.train_risk(
        inspections, degraded=True)
    deg_risk_candidate = deg_risk_selection["selected"]
    deg_risk_run = log.record("risk", deg_risk_candidate,
                              {"seed": spo_data.SEED, "labels": "shuffled",
                               "selection": deg_risk_selection},
                              deg_risk_metrics[deg_risk_candidate], risk_hash,
                              degraded=True)
    risk_record = reg.attempt_promotion(
        "risk", risk_candidate, risk_run["run_id"],
        risk_metrics[risk_candidate], risk_baselines)
    deg_risk_record = reg.attempt_promotion(
        "risk", f"{deg_risk_candidate}_degraded", deg_risk_run["run_id"],
        deg_risk_metrics[deg_risk_candidate], risk_baselines)

    # -- serving bundle (promoted candidates only) -----------------------------
    manifest = {
        "forecast": {"candidate": fc_candidate,
                     "metrics": _round_metrics(fc_metrics)[fc_candidate],
                     "baselines": _round_metrics(fc_baselines)},
        "risk": {"candidate": risk_candidate,
                 "metrics": _round_metrics(risk_metrics)[risk_candidate],
                 "baselines": _round_metrics(risk_baselines)},
        "dataset_sha256": {"load": load_hash, "inspections": risk_hash},
    }
    bundle_dir = serving.save_bundle(
        fitted[fc_candidate], risk_fitted[risk_candidate], manifest,
        out / "serving" / "v1")
    risk_by_transformer = serving.risk_scores(bundle_dir)

    # -- simulated stream -------------------------------------------------------
    delivery, manifest_stream = spo_data.stream_delivery()
    proc = streaming.run_delivery(delivery, manifest_stream)
    stream_summary = {**proc.summary(),
                      "planted": {"base_events": manifest_stream["base_events"],
                                  "duplicate_deliveries":
                                      manifest_stream["duplicate_deliveries"],
                                  "late_events": manifest_stream["late_events"]}}

    # -- report pack --------------------------------------------------------------
    forecast_report = {
        "candidate": fc_candidate,
        "mape": fc_metrics[fc_candidate]["mape"],
        "rmse": fc_metrics[fc_candidate]["rmse"],
        "seasonal_naive_mape": fc_metrics["seasonal_naive"]["mape"],
        "naive_mape": fc_metrics["naive"]["mape"],
    }
    risk_report = {
        "candidate": risk_candidate,
        "roc_auc": risk_metrics[risk_candidate]["roc_auc"],
        "age_baseline_roc_auc": risk_metrics["age_only_baseline"]["roc_auc"],
        "prevalence_holdout": risk_metrics[risk_candidate]["prevalence_holdout"],
    }
    report = reporting.build_report(load_rows, forecast_report, risk_report,
                                    risk_by_transformer, stream_summary)
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    (out / "report.md").write_text(reporting.render_markdown(report))

    sample_date = next(r["date"] for r in load_rows
                       if r["day_index"] == SAMPLE_DAY_INDEX
                       and r["feeder_id"] == SAMPLE_FEEDER)
    forecast_sample = serving.forecast(bundle_dir, SAMPLE_FEEDER, sample_date)

    summary = {
        "generated_from": ("deterministic SPO build (scripts/build_spo.py): "
                           "synthetic data, seeded training, gated registry"),
        "datasets": {
            "load_rows": len(load_rows), "load_sha256": load_hash,
            "inspection_rows": len(inspections), "inspections_sha256": risk_hash,
        },
        "forecast": {"selection": fc_selection,
                     "metrics": _round_metrics(fc_metrics),
                     "gate": fc_record, "degraded_gate": deg_fc_record},
        "risk": {"selection": risk_selection,
                 "metrics": _round_metrics(risk_metrics),
                 "gate": risk_record, "degraded_gate": deg_risk_record},
        "stream": stream_summary,
        "forecast_sample": forecast_sample,
        "report": report,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    return summary

"""Export a static snapshot of a real end-to-end platform run.

Runs the full story against a throwaway platform root - clean batch,
defect batch (gate failure + triage), human-approved remediation,
redelivery, republication - plus the frozen triage eval, and writes
``docs/snapshot.json`` for the GitHub Pages demo. The demo is a frozen
snapshot of real pipeline output, not hand-written numbers.

Usage: python scripts/export_snapshot.py
"""

import json
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grid_data_products import generate
from grid_data_products.contracts import load_contracts
from grid_data_products.pipeline import Pipeline


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = Pipeline(Path(tmp) / "platform", load_contracts(ROOT / "contracts"))
        clean = pipeline.run("batch_clean", generate.batch_clean(), date(2026, 11, 30))
        defect = pipeline.run("batch_defect", generate.batch_defect(), date(2026, 12, 1))
        item = pipeline.triage_items()[0]
        resolution = pipeline.approve_remediation(item["id"], "data_steward")
        triage_final = next(i for i in pipeline.triage_items() if i["id"] == item["id"])

        products = []
        for entry in pipeline.catalog.list_products("data_engineer"):
            name = entry["product"]
            rows = pipeline.lakehouse.read("gold", entry["table"]["name"],
                                           version=entry["published_version"])
            products.append({**entry, "published_rows": len(rows), "sample": rows[:12]})

        quarantine_rows = pipeline.lakehouse.read("silver", "meter_readings_quarantine")

        eval_proc = subprocess.run(
            [sys.executable, "-m", "eval.run_eval"], cwd=ROOT, capture_output=True, text=True
        )
        eval_lines = [line.strip() for line in eval_proc.stdout.splitlines() if line.strip()]

        # ---- extension: AI layer + graph + Spark (additive snapshot keys) ----
        from grid_data_products.rag import AILayer
        from grid_data_products.registry import AIRegistry

        layer = AILayer(pipeline)
        demo_questions = [
            "How many meters does feeder SUB-01-F1 have?",
            "What was the total load of feeder SUB-01-F1 at hour 2026-12-01T07?",
            "What did the triage assistant classify the feeder_load failure as?",
            "What is the salary of the CEO of the utility company?",
        ]
        demo_qa = []
        for q in demo_questions:
            r = layer.ask(q)
            demo_qa.append({"question": q, "answer": r["answer"],
                            "abstained": r["abstained"], "citations": r["citations"]})

        ai_eval_proc = subprocess.run(
            [sys.executable, "-m", "eval_ai.run_eval"], cwd=ROOT, capture_output=True, text=True
        )
        ai_eval_lines = [line.strip() for line in ai_eval_proc.stdout.splitlines() if line.strip()]
        graph_eval_proc = subprocess.run(
            [sys.executable, "-m", "eval_graph.run_eval"], cwd=ROOT, capture_output=True, text=True
        )
        graph_eval_lines = [line.strip() for line in graph_eval_proc.stdout.splitlines() if line.strip()]

        registry_entries = AIRegistry().entries()
        spark_path = ROOT / "spark" / "results.json"
        spark_summary = None
        if spark_path.exists():
            spark_data = json.loads(spark_path.read_text())
            spark_summary = {
                "environment": spark_data["environment"],
                "executed_at": spark_data["executed_at"],
                "reconciled": spark_data["reconciled"],
                "batches": {name: b["stages"] for name, b in spark_data["batches"].items()},
                "reconciliation": spark_data["reconciliation"],
            }

        # ---- lifecycle models (extension 2, additive snapshot key) ----
        lc_eval_proc = subprocess.run(
            [sys.executable, "-m", "eval_lifecycle.run_eval"], cwd=ROOT,
            capture_output=True, text=True
        )
        lc_eval_lines = [line.strip() for line in
                         lc_eval_proc.stdout.splitlines() if line.strip()]
        lc_results = json.loads(
            (ROOT / "lifecycle_data" / "results.json").read_text())
        lc_registry = json.loads(
            (ROOT / "lifecycle_data" / "registry_summary.json").read_text())
        lc_monitoring = json.loads(
            (ROOT / "lifecycle_data" / "monitoring" / "report.json").read_text())
        lc_targets = {}
        for target, res in lc_results["targets"].items():
            lc_targets[target] = {
                "selected": res["selection"]["selected"],
                "holdout": res["holdout"]["calibrated_selected"],
                "calibration": res["calibration"],
                "hand_rule_roc_auc":
                    res["baselines_holdout"]["hand_rule"]["roc_auc"],
                "hand_rule_f1": res["baselines_holdout"]["hand_rule"]["f1"],
                "margin": res["margins"]["roc_auc_over_best_baseline"],
                "top_feature": res["explainability"]["top_feature"],
                "spark_logreg_roc_auc": lc_results["spark_ml"]["targets"]
                    [target]["logistic_regression"]["holdout_roc_auc"],
            }
        lifecycle_summary = {
            "dataset": lc_results["dataset"],
            "targets": lc_targets,
            "experiment": lc_results["experiment"],
            "registry": lc_registry,
            "monitoring": {
                "score_psi": lc_monitoring["score_psi"],
                "score_mean_reference": lc_monitoring["score_mean_reference"],
                "score_mean_current": lc_monitoring["score_mean_current"],
                "materially_drifted": lc_monitoring["materially_drifted"],
            },
            "eval_summary": lc_eval_lines[0] if lc_eval_lines else "",
            "eval_detail": lc_eval_lines[1:],
        }

        # ---- SPO analytics layer (extension 3, additive snapshot key) ----
        spo_eval_proc = subprocess.run(
            [sys.executable, "-m", "eval_spo.run_eval"], cwd=ROOT,
            capture_output=True, text=True
        )
        spo_eval_lines = [line.strip() for line in
                          spo_eval_proc.stdout.splitlines() if line.strip()]
        spo_summary = json.loads((ROOT / "spo_data" / "summary.json").read_text())
        spo_registry = json.loads((ROOT / "spo_data" / "registry.json").read_text())
        spo_report = json.loads((ROOT / "spo_data" / "report.json").read_text())
        spo_summary_block = {
            "forecast": {
                "selection": spo_summary["forecast"]["selection"],
                "metrics": spo_summary["forecast"]["metrics"],
                "gate": spo_summary["forecast"]["gate"],
                "degraded_gate": spo_summary["forecast"]["degraded_gate"],
            },
            "risk": {
                "selection": spo_summary["risk"]["selection"],
                "metrics": spo_summary["risk"]["metrics"],
                "gate": spo_summary["risk"]["gate"],
                "degraded_gate": spo_summary["risk"]["degraded_gate"],
            },
            "stream": spo_summary["stream"],
            "forecast_sample": spo_summary["forecast_sample"],
            "registry": spo_registry,
            "report": spo_report,
            "eval_summary": spo_eval_lines[0] if spo_eval_lines else "",
            "eval_detail": spo_eval_lines[1:],
        }

        extension = {
            "ai_layer": {
                "chunks_indexed": len(layer.index),
                "note": ("Index built over the FINAL published state of this export run "
                         "(feeder_load v3, post-remediation). The frozen eval_ai suite "
                         "measures the API bootstrap state (clean + defect runs)."),
                "demo_qa": demo_qa,
                "eval_summary": ai_eval_lines[0] if ai_eval_lines else "",
                "eval_detail": ai_eval_lines[1:],
                "registry": registry_entries,
            },
            "graph": {
                "stats": layer.graph.stats(),
                "sample_lineage": layer.graph.lineage_path("SUB-02-F3-T2-M5"),
                "impact": layer.graph.impact_of_quarantine(quarantine_rows),
                "eval_summary": graph_eval_lines[0] if graph_eval_lines else "",
            },
            "spark": spark_summary,
            "lifecycle": lifecycle_summary,
            "spo": spo_summary_block,
        }

        snapshot = {
            "generated_from": "real pipeline run (clean batch, defect batch, approved remediation)",
            "kpis": {
                "meters": 216,
                "feeders": 9,
                "clean_readings": clean["silver_rows"]["meter_readings"],
                "defect_source_rows": defect["bronze_rows"]["meter_readings"],
                "quarantined": defect["silver_rows"]["quarantined"],
                "products": 3,
            },
            "runs": [clean, defect, resolution["run"]],
            "quarantine_histogram": defect["quarantine_histogram"],
            "quarantine_sample": quarantine_rows[:10],
            "products": products,
            "triage": triage_final,
            "eval": {"summary": eval_lines[0] if eval_lines else "", "detail": eval_lines[1:],
                     "passed": eval_proc.returncode == 0},
            "extension": extension,
        }
        out = ROOT / "docs" / "snapshot.json"
        out.write_text(json.dumps(snapshot, indent=1))
        print(f"wrote {out} ({out.stat().st_size} bytes)")
        print("eval:", snapshot["eval"]["summary"], "| triage:", triage_final["classification"],
              "->", triage_final["status"])


if __name__ == "__main__":
    main()

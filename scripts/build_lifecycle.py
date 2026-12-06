"""Build every committed artifact of the Customer Lifecycle Models layer.

Order of operations:

1. Regenerate the frozen customer dataset from its seed and write
   the gold product (versioned file + transaction log + sha256 lock).
   Regeneration is byte-identical by construction (stdlib only).
2. Train both targets with the layer's discipline (validation-only
   tuning, Platt calibration, honest baselines) and analyse the
   embedded retention-offer trial.
3. Log the runs to a fresh local MLflow file store and register the
   chosen models; write the registry read-back summary.
4. Package the serving bundle (the exact evaluated pipelines).
5. Score the holdout reference and a drifted batch with the churn
   model; write the monitoring report.
6. Merge the PySpark ML results (``spark/lifecycle_results.json``,
   produced by ``spark/run_spark_lifecycle.py``) and write
   ``lifecycle_data/results.json``.

Usage: python scripts/build_lifecycle.py
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grid_data_products.lifecycle import dataset as ds  # noqa: E402
from grid_data_products.lifecycle import serving, tracking  # noqa: E402
from grid_data_products.lifecycle.train import run_training  # noqa: E402


def main() -> None:
    # 1. dataset product
    rows = ds.generate_rows()
    digest = ds.sha256_of(rows)
    info = ds.write_dataset(rows)
    print(f"dataset: {info['rows']} rows, sha256 {digest[:16]}...")

    # 2. training + trial analysis
    results, fitted = run_training(rows, digest)
    for target, res in results["targets"].items():
        sel = res["selection"]["selected"]
        hold = res["holdout"]["calibrated_selected"]
        base = res["baselines_holdout"]["hand_rule"]
        print(f"{target}: selected {sel['model']} (val AUC "
              f"{sel['validation_roc_auc']}) -> holdout AUC "
              f"{hold['roc_auc']}, F1 {hold['f1']} | hand rule AUC "
              f"{base['roc_auc']} | margin "
              f"{res['margins']['roc_auc_over_best_baseline']:+}")
    exp = results["experiment"]
    print(f"trial: retention {exp['control']['rate']} control vs "
          f"{exp['treatment']['rate']} treatment, diff {exp['effect']['diff']:+}, "
          f"p={exp['test']['p_value']}, significant={exp['test']['significant']}")

    # 3. MLflow registry (fresh store: versions start at 1)
    store = ROOT / "lifecycle_data" / "mlruns"
    if store.exists():
        shutil.rmtree(store)
    summary = []
    for target in ("churned", "upgrade"):
        entry = tracking.log_and_register(
            results["targets"][target], fitted[target]["model"], store, digest)
        summary.append(entry)
        print(f"mlflow: registered {entry['name']} v{entry['version']} "
              f"(run {entry['run_id'][:8]}...)")
    tracking.SUMMARY_PATH.write_text(json.dumps(summary, indent=1))

    # 4. serving bundle
    manifest = serving.save_bundle(
        fitted, results["targets"], digest)
    print(f"bundle: v{manifest['bundle_version']} -> "
          f"{', '.join(manifest['models'])}")

    # 5. monitoring report (churn model: holdout reference vs shifted batch)
    holdout_rows = [r for r in rows if r["split"] == "holdout"]
    shifted = ds.generate_shifted_rows()
    serving.MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    (serving.MONITORING_DIR / "shifted_batch.jsonl").write_bytes(
        ds.to_jsonl(shifted))
    ref_scores = [s["probability"] for s in
                  serving.score(serving.BUNDLE_DIR, "churned", holdout_rows)]
    cur_scores = [s["probability"] for s in
                  serving.score(serving.BUNDLE_DIR, "churned", shifted)]
    report = serving.monitoring_report(holdout_rows, shifted,
                                       ref_scores, cur_scores)
    (serving.MONITORING_DIR / "report.json").write_text(
        json.dumps(report, indent=1))
    print(f"monitoring: score PSI {report['score_psi']}, drifted: "
          f"{report['materially_drifted']}")

    # 6. merge Spark ML results + write the training report
    spark_path = ROOT / "spark" / "lifecycle_results.json"
    if spark_path.exists():
        spark_data = json.loads(spark_path.read_text())
        results["spark_ml"] = {
            "environment": spark_data["environment"],
            "executed_at": spark_data["executed_at"],
            "dataset": spark_data["dataset"],
            "targets": spark_data["targets"],
        }
    out = ROOT / "lifecycle_data" / "results.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""Execute the lifecycle models' PySpark ML form on a real Spark session.

The scikit-learn stack in ``grid_data_products/lifecycle/`` is the
primary implementation. This script fits the same two algorithm
families - logistic regression and gradient-boosted trees - with
Apache Spark ML on the **identical frozen splits** written into the
dataset product (the ``split`` column), and records holdout ROC-AUC
per target. The frozen lifecycle eval reconciles the two stacks:
same rows, same protocol, metrics must agree within tolerance.

It is NOT a managed cloud workspace run and is never described as
one: a local SparkSession, local files, no cluster, no cloud
storage, no vendor platform.

Usage (needs a JVM - JAVA_HOME must point at a JRE/JDK 17):
    JAVA_HOME=<jre17> .venv-spark/bin/python spark/run_spark_lifecycle.py
Writes spark/lifecycle_results.json.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASET = ROOT / "lifecycle_data" / "dataset" / "v0001" / "data.jsonl"

NUMERIC = ["tenure_months", "monthly_kwh", "monthly_bill_usd",
           "arrears_count_12m", "late_payments_12m",
           "service_contacts_6m", "outage_hours_12m", "price_per_kwh",
           "contract_months_remaining", "usage_trend_pct",
           "satisfaction_score"]
BINARY = ["has_solar", "has_ev", "autopay", "paperless", "on_contract"]
CATEGORICAL = ["plan_type", "region"]
TARGETS = ["churned", "upgrade"]


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, round(time.perf_counter() - start, 3)


def main() -> int:
    from pyspark.ml import Pipeline as SparkPipeline
    from pyspark.ml.classification import GBTClassifier, LogisticRegression
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.ml.feature import (OneHotEncoder, StringIndexer,
                                    VectorAssembler)
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = (SparkSession.builder.master("local[2]")
             .appName("grid-lifecycle-models-local")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    import os
    import subprocess
    java_bin = (str(Path(os.environ["JAVA_HOME"]) / "bin" / "java")
                if os.environ.get("JAVA_HOME") else "java")
    try:
        java_desc = subprocess.run([java_bin, "-version"], capture_output=True,
                                   text=True).stderr.splitlines()[0]
    except Exception:
        java_desc = "unknown"

    results: dict = {
        "executed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "pyspark_version": spark.version,
            "python": platform.python_version(),
            "java": java_desc,
            "master": "local[2]",
            "note": ("Real Apache Spark session running locally. This is "
                     "NOT a managed cloud workspace run: no cluster, no "
                     "cloud storage, no vendor model registry. Spark ML "
                     "fits the same algorithm families as the scikit-learn "
                     "stack on the dataset product's identical frozen "
                     "splits."),
        },
        "dataset": {},
        "targets": {},
    }

    df = spark.read.json(str(DATASET))
    splits = {}
    split_counts = {}
    for name in ("train", "validation", "holdout"):
        part = df.filter(F.col("split") == name)
        splits[name] = part
        split_counts[name] = {
            "rows": part.count(),
            "churn_prevalence": round(
                part.agg(F.avg("churned")).first()[0], 4),
        }
    results["dataset"] = {"rows": df.count(), "splits": split_counts}

    evaluator = BinaryClassificationEvaluator(metricName="areaUnderROC")

    def fit_eval(classifier, target: str) -> dict:
        label = f"{target}_label"
        train = splits["train"].withColumn(label, F.col(target).cast("double"))
        hold = splits["holdout"].withColumn(label, F.col(target).cast("double"))
        stages = []
        for col in CATEGORICAL:
            stages.append(StringIndexer(inputCol=col,
                                        outputCol=f"{col}_idx",
                                        handleInvalid="keep"))
            stages.append(OneHotEncoder(inputCol=f"{col}_idx",
                                        outputCol=f"{col}_oh"))
        assembler = VectorAssembler(
            inputCols=NUMERIC + BINARY + [f"{c}_oh" for c in CATEGORICAL],
            outputCol="features")
        stages.append(assembler)
        stages.append(classifier)
        pipe = SparkPipeline(stages=stages)
        model, secs = timed(lambda: pipe.fit(train))
        pred = model.transform(hold)
        auc = evaluator.evaluate(
            pred.withColumnRenamed(label, "label"))
        return {"holdout_roc_auc": round(float(auc), 4), "fit_seconds": secs}

    ok = True
    for target in TARGETS:
        lr, lr_secs = timed(lambda: fit_eval(
            LogisticRegression(maxIter=100, regParam=0.0,
                               elasticNetParam=0.0, labelCol=f"{target}_label",
                               featuresCol="features"), target))
        gbt, gbt_secs = timed(lambda: fit_eval(
            GBTClassifier(maxIter=20, seed=42, labelCol=f"{target}_label",
                          featuresCol="features"), target))
        results["targets"][target] = {
            "logistic_regression": lr,
            "gbt_classifier": gbt,
        }
        print(f"{target}: spark logreg AUC={lr['holdout_roc_auc']} "
              f"gbt AUC={gbt['holdout_roc_auc']}")

    out_path = ROOT / "spark" / "lifecycle_results.json"
    out_path.write_text(json.dumps(results, indent=1))
    print(f"wrote {out_path}")
    spark.stop()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Execute the Databricks-notebook pipeline logic on a real Spark session.

``databricks/grid_data_products_job.py`` is the notebook form of this
repo's medallion pipeline - genuine PySpark (spark.read, Delta-shaped
writes, Window functions) that, until this run, had never been
executed anywhere. This script runs the same logic - same cleaning
order, same gold builders - on a **local** SparkSession over the same
synthetic batches the local engine processes, measures every stage
(input/output rows + wall-clock), and reconciles the results against
the local Python engine.

It is NOT a Databricks run and is never described as one: no workspace,
no Unity Catalog, no Delta tables (gold output is collected in memory
for comparison). What it proves is narrower and true: the PySpark code
executes, and it produces the same clean data and the same gold
products as the local engine.

One semantic difference is expected and explained in the results: the
notebook filters bronze to the batch day *before* cleaning, so the 5
late-arrival rows are excluded upstream and never enter its quarantine
count; the local engine quarantines them with reason ``late_arrival``.
Clean row counts and all gold products must match exactly.

Usage (needs a JVM - JAVA_HOME must point at a JRE/JDK 17):
    JAVA_HOME=<jre17> .venv-spark/bin/python spark/run_spark_pipeline.py
Writes spark/results.json.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grid_data_products import generate
from grid_data_products.contracts import load_contracts
from grid_data_products.pipeline import Pipeline

BATCHES = [
    ("batch_clean", generate.batch_clean, date(2026, 11, 30)),
    ("batch_defect", generate.batch_defect, date(2026, 12, 1)),
]


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, round(time.perf_counter() - start, 3)


def run_batch_spark(spark, batch: dict, batch_day: date, landing: Path) -> dict:
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    day = batch_day.isoformat()
    readings_path = landing / f"meter_readings_{day}.jsonl"
    with open(readings_path, "w") as fh:
        for row in batch["meter_readings"]:
            fh.write(json.dumps(row) + "\n")
    hierarchy_path = landing / f"grid_hierarchy_{day}.csv"
    with open(hierarchy_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(batch["grid_hierarchy"][0].keys()))
        writer.writeheader()
        writer.writerows(batch["grid_hierarchy"])
    events_path = landing / f"outage_events_{day}.jsonl"
    with open(events_path, "w") as fh:
        for row in batch["outage_events"]:
            fh.write(json.dumps(row) + "\n")

    stages: dict[str, dict] = {}

    def stage(name, fn):
        out, secs = timed(fn)
        stages[name] = {**out, "seconds": secs}
        return out

    bronze = spark.read.json(str(readings_path))
    hierarchy = spark.read.csv(str(hierarchy_path), header=True)
    bronze_count = stage("bronze_ingest", lambda: {"output_rows": bronze.count()})["output_rows"]

    def silver():
        valid_meters = hierarchy.select("meter_id").distinct()
        day_rows = bronze.filter(F.to_date("interval_start") == F.lit(day))
        late_excluded = bronze_count - day_rows.count()
        orphans = day_rows.join(valid_meters, on="meter_id", how="left_anti")
        joined = day_rows.join(valid_meters, on="meter_id", how="left_semi")
        window = Window.partitionBy("meter_id", "interval_start").orderBy(F.lit(1))
        ranked = joined.withColumn("rn", F.row_number().over(window))
        duplicates = ranked.filter("rn > 1")
        survivors = ranked.filter("rn = 1").drop("rn")
        nulls = survivors.filter("kwh IS NULL")
        survivors = survivors.filter("kwh IS NOT NULL")
        bad_range = survivors.filter("kwh < 0")
        clean = survivors.filter("kwh >= 0")
        counts = {
            "input_rows": bronze_count,
            "excluded_by_batch_day_filter": late_excluded,
            "orphan_record": orphans.count(),
            "duplicate": duplicates.count(),
            "null_value": nulls.count(),
            "range_violation": bad_range.count(),
            "output_rows": clean.count(),
        }
        counts["quarantine_rows"] = (counts["orphan_record"] + counts["duplicate"]
                                     + counts["null_value"] + counts["range_violation"])
        return counts, clean

    silver_counts = stage("silver_clean", lambda: silver()[0])
    # Rebuild the transformation chain for the gold stage (the counting
    # pass above ran the same plan; Spark is lazy, this is identical logic).
    valid_meters = hierarchy.select("meter_id").distinct()
    day_rows = bronze.filter(F.to_date("interval_start") == F.lit(day))
    joined = day_rows.join(valid_meters, on="meter_id", how="left_semi")
    window = Window.partitionBy("meter_id", "interval_start").orderBy(F.lit(1))
    ranked = joined.withColumn("rn", F.row_number().over(window))
    clean = (ranked.filter("rn = 1").drop("rn")
             .filter("kwh IS NOT NULL").filter("kwh >= 0"))

    def gold():
        feeder_of = hierarchy.select("meter_id", "feeder_id")
        feeder_load = (
            clean.join(feeder_of, on="meter_id")
            .groupBy("feeder_id", F.date_format("interval_start", "yyyy-MM-dd'T'HH").alias("hour"))
            .agg(F.round(F.sum("kwh"), 4).alias("total_kwh"))
        )
        grid_hierarchy = (
            hierarchy.groupBy("feeder_id", "substation_id")
            .agg(
                F.countDistinct("transformer_id").alias("transformers"),
                F.count("*").alias("meters"),
                F.sum(F.when(F.col("service_type") == "residential", 1).otherwise(0)).alias("residential_meters"),
                F.sum(F.when(F.col("service_type") == "commercial", 1).otherwise(0)).alias("commercial_meters"),
            )
        )
        events = spark.read.json(str(events_path))
        ts_format = "yyyy-MM-dd'T'HH:mm:ssXXX"  # the generator's ISO-8601 offsets
        durations = events.withColumn(
            "duration_min",
            (F.unix_timestamp("restored_at", ts_format)
             - F.unix_timestamp("started_at", ts_format)) / 60.0)
        per_feeder = durations.groupBy("feeder_id").agg(
            F.count("*").alias("outage_events"),
            F.round(F.sum("duration_min"), 2).alias("total_duration_minutes"),
            F.round(F.sum(F.col("duration_min") * F.col("customers_interrupted")), 2)
            .alias("customer_minutes_interrupted"),
        )
        feeders = hierarchy.select("feeder_id").distinct()
        outage = (feeders.join(per_feeder, on="feeder_id", how="left")
                  .fillna({"outage_events": 0, "total_duration_minutes": 0.0,
                           "customer_minutes_interrupted": 0.0}))
        return {
            "feeder_load_rows": [r.asDict() for r in feeder_load.collect()],
            "grid_hierarchy_rows": [r.asDict() for r in grid_hierarchy.collect()],
            "outage_reliability_rows": [r.asDict() for r in outage.collect()],
        }

    gold_rows, gold_secs = timed(gold)
    stages["gold_build"] = {
        "feeder_load_rows": len(gold_rows["feeder_load_rows"]),
        "grid_hierarchy_rows": len(gold_rows["grid_hierarchy_rows"]),
        "outage_reliability_rows": len(gold_rows["outage_reliability_rows"]),
        "seconds": gold_secs,
    }
    return {"stages": stages, "gold": gold_rows, "silver": silver_counts}


def local_batch(pipeline: Pipeline, batch_name: str, batch: dict, batch_day: date) -> dict:
    pipeline.run(batch_name, batch, batch_day)
    lh = pipeline.lakehouse
    return {
        "silver_clean_rows": len(lh.read("silver", "meter_readings")),
        "quarantine_rows": len(lh.read("silver", "meter_readings_quarantine")),
        "feeder_load_rows": lh.read("gold", "feeder_load"),
        "grid_hierarchy_rows": lh.read("gold", "grid_hierarchy"),
        "outage_reliability_rows": lh.read("gold", "outage_reliability"),
    }


def rows_match(spark_rows: list[dict], local_rows: list[dict], key: str, tol: float) -> dict:
    s = {r[key]: r for r in spark_rows}
    l = {r[key]: r for r in local_rows}
    mismatches = []
    for k in sorted(set(s) | set(l)):
        if k not in s or k not in l:
            mismatches.append(f"{k}: missing on one side")
            continue
        for field in l[k]:
            if field == key:
                continue
            sv, lv = s[k][field], l[k][field]
            if isinstance(lv, (int, float)) and isinstance(sv, (int, float)):
                if abs(float(sv) - float(lv)) > tol:
                    mismatches.append(f"{k}.{field}: spark={sv} local={lv}")
            elif sv != lv:
                mismatches.append(f"{k}.{field}: spark={sv} local={lv}")
    return {"spark_rows": len(spark_rows), "local_rows": len(local_rows),
            "mismatches": mismatches}


def feeder_load_match(spark_rows, local_rows) -> dict:
    key = lambda r: (r["feeder_id"], r["hour"])
    s = {key(r): r["total_kwh"] for r in spark_rows}
    l = {key(r): r["total_kwh"] for r in local_rows}
    mismatches = [f"{k}: spark={s.get(k)} local={l.get(k)}"
                  for k in sorted(set(s) | set(l))
                  if k not in s or k not in l or abs(float(s[k]) - float(l[k])) > 0.0001]
    return {"spark_rows": len(spark_rows), "local_rows": len(local_rows),
            "mismatches": mismatches}


def main() -> int:
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder.master("local[2]")
             .appName("grid-data-products-local")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    results: dict = {
        "executed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "pyspark_version": spark.version,
            "python": platform.python_version(),
            "java": None,
            "master": "local[2]",
            "note": ("Real Apache Spark session running locally. This is NOT a Databricks "
                     "workspace run: no Unity Catalog, no Delta Lake tables, no cluster."),
        },
        "batches": {},
        "reconciliation": {},
    }
    import os
    import subprocess
    java_bin = str(Path(os.environ["JAVA_HOME"]) / "bin" / "java") if os.environ.get("JAVA_HOME") else "java"
    try:
        results["environment"]["java"] = subprocess.run(
            [java_bin, "-version"], capture_output=True, text=True).stderr.splitlines()[0]
    except Exception:
        results["environment"]["java"] = "unknown"

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        landing = Path(tmp) / "landing"
        landing.mkdir()
        pipeline = Pipeline(Path(tmp) / "platform", load_contracts(ROOT / "contracts"))
        for batch_name, factory, batch_day in BATCHES:
            batch = factory()
            spark_out = run_batch_spark(spark, batch, batch_day, landing)
            local = local_batch(pipeline, batch_name, batch, batch_day)

            rec = {
                "clean_rows_match": spark_out["silver"]["output_rows"] == local["silver_clean_rows"],
                "spark_clean_rows": spark_out["silver"]["output_rows"],
                "local_clean_rows": local["silver_clean_rows"],
                "quarantine": {
                    "spark_rows": spark_out["silver"]["quarantine_rows"],
                    "local_rows": local["quarantine_rows"],
                    "excluded_by_batch_day_filter": spark_out["silver"]["excluded_by_batch_day_filter"],
                    "explanation": (
                        "The notebook filters bronze to the batch day before cleaning, so "
                        "late-arrival rows are excluded upstream and never quarantined; the "
                        "local engine quarantines them with reason 'late_arrival'. "
                        "spark quarantine + excluded-by-filter == local quarantine."
                    ),
                    "reconciles": (spark_out["silver"]["quarantine_rows"]
                                   + spark_out["silver"]["excluded_by_batch_day_filter"]
                                   == local["quarantine_rows"]),
                },
                "feeder_load": feeder_load_match(spark_out["gold"]["feeder_load_rows"],
                                                 local["feeder_load_rows"]),
                "grid_hierarchy": rows_match(spark_out["gold"]["grid_hierarchy_rows"],
                                             local["grid_hierarchy_rows"], "feeder_id", 0),
                "outage_reliability": rows_match(spark_out["gold"]["outage_reliability_rows"],
                                                 local["outage_reliability_rows"], "feeder_id", 0.01),
            }
            results["batches"][batch_name] = {"stages": spark_out["stages"]}
            results["reconciliation"][batch_name] = rec
            batch_ok = (rec["clean_rows_match"] and rec["quarantine"]["reconciles"]
                        and not rec["feeder_load"]["mismatches"]
                        and not rec["grid_hierarchy"]["mismatches"]
                        and not rec["outage_reliability"]["mismatches"])
            ok = ok and batch_ok
            print(f"{batch_name}: clean match={rec['clean_rows_match']} "
                  f"feeder_load mismatches={len(rec['feeder_load']['mismatches'])} "
                  f"hierarchy mismatches={len(rec['grid_hierarchy']['mismatches'])} "
                  f"outage mismatches={len(rec['outage_reliability']['mismatches'])} "
                  f"quarantine reconciles={rec['quarantine']['reconciles']}")

    results["reconciled"] = ok
    out_path = ROOT / "spark" / "results.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))
    print(f"wrote {out_path} (reconciled={ok})")
    spark.stop()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

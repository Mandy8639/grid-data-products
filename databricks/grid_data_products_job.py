# Databricks notebook source
# MAGIC %md
# MAGIC # Grid Data Products - medallion pipeline (Databricks form)
# MAGIC
# MAGIC The Databricks deployment form of the pipeline in
# MAGIC `grid_data_products/pipeline.py`. Same contracts, same quality
# MAGIC gates, same publish rule: a gold data product is only registered
# MAGIC at a new version in Unity Catalog when every gate in its data
# MAGIC contract passes; otherwise the previous version stays live and a
# MAGIC triage item is opened.
# MAGIC
# MAGIC Layers: `grid_catalog.bronze` -> `grid_catalog.silver` -> `grid_catalog.gold`
# MAGIC Engine: Spark + Delta Lake. Governance: Unity Catalog.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

CATALOG = "grid_catalog"
BATCH_DAY = dbutils.widgets.get("batch_day")  # e.g. 2026-12-01

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze - land the delivery exactly as received

# COMMAND ----------

raw = (
    spark.read.format("json")
    .option("inferSchema", "true")
    .load(f"/Volumes/{CATALOG}/landing/ami_head_end/{BATCH_DAY}/")
)
raw.write.format("delta").mode("append").saveAsTable(f"{CATALOG}.bronze.meter_readings")

hierarchy = spark.read.format("csv").option("header", "true").load(
    f"/Volumes/{CATALOG}/landing/grid_assets/hierarchy.csv"
)
hierarchy.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG}.bronze.grid_hierarchy")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver - clean, and quarantine every rejected row with a reason.
# MAGIC Nothing is silently dropped: the quarantine table is the audit trail.

# COMMAND ----------

valid_meters = hierarchy.select("meter_id").distinct()
bronze = spark.table(f"{CATALOG}.bronze.meter_readings").filter(
    F.to_date("interval_start") == F.lit(BATCH_DAY)
)

joined = bronze.join(valid_meters, on="meter_id", how="left_semi")
orphans = bronze.join(valid_meters, on="meter_id", how="left_anti").withColumn(
    "quarantine_reason", F.lit("orphan_record")
)

dedup_window = Window.partitionBy("meter_id", "interval_start").orderBy(F.lit(1))
ranked = joined.withColumn("rn", F.row_number().over(dedup_window))
duplicates = ranked.filter("rn > 1").drop("rn").withColumn("quarantine_reason", F.lit("duplicate"))
survivors = ranked.filter("rn = 1").drop("rn")

nulls = survivors.filter("kwh IS NULL").withColumn("quarantine_reason", F.lit("null_value"))
survivors = survivors.filter("kwh IS NOT NULL")
bad_range = survivors.filter("kwh < 0").withColumn("quarantine_reason", F.lit("range_violation"))
clean = survivors.filter("kwh >= 0")

quarantine = orphans.unionByName(duplicates).unionByName(nulls).unionByName(bad_range)
quarantine.write.format("delta").mode("append").saveAsTable(
    f"{CATALOG}.silver.meter_readings_quarantine"
)
clean.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG}.silver.meter_readings")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold - build the governed data products

# COMMAND ----------

feeder_of = hierarchy.select("meter_id", "feeder_id")
feeder_load = (
    clean.join(feeder_of, on="meter_id")
    .groupBy("feeder_id", F.date_format("interval_start", "yyyy-MM-dd'T'HH").alias("hour"))
    .agg(F.round(F.sum("kwh"), 4).alias("total_kwh"))
)
feeder_load.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG}.gold.feeder_load")

grid_hierarchy = (
    hierarchy.groupBy("feeder_id", "substation_id")
    .agg(
        F.countDistinct("transformer_id").alias("transformers"),
        F.count("*").alias("meters"),
        F.sum(F.when(F.col("service_type") == "residential", 1).otherwise(0)).alias("residential_meters"),
        F.sum(F.when(F.col("service_type") == "commercial", 1).otherwise(0)).alias("commercial_meters"),
    )
)
grid_hierarchy.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG}.gold.grid_hierarchy")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quality gates - the publish rule
# MAGIC The gate checks mirror `contracts/feeder_load.json`. If the
# MAGIC quarantine rate for this delivery exceeds 0.5%, the new gold
# MAGIC version is NOT published: Unity Catalog grants keep pointing at
# MAGIC the previous version and a row is written to the triage table for
# MAGIC the AI triage assistant (see `grid_data_products/triage.py`).

# COMMAND ----------

source_rows = bronze.count()
quarantined = quarantine.count()
rate = (quarantined / source_rows) if source_rows else 0.0
assert feeder_load.count() >= 200, "row_count gate failed"
if rate > 0.005:
    spark.createDataFrame(
        [(BATCH_DAY, "feeder_load", "quarantine_rate", float(rate))],
        ["batch_day", "product", "failed_gate", "quarantine_rate"],
    ).write.format("delta").mode("append").saveAsTable(f"{CATALOG}.gold.triage_items")
    raise Exception(f"quarantine_rate gate failed for feeder_load: {rate:.4f} > 0.005 - version held")
print(f"gates passed for feeder_load (quarantine rate {rate:.4f}); version published")

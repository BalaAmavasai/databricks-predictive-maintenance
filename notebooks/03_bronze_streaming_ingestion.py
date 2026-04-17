# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Bronze Layer: Streaming Ingestion
# MAGIC
# MAGIC **Predictive Maintenance on Databricks**
# MAGIC > Developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook implements the **Bronze layer** of the Medallion Architecture.
# MAGIC
# MAGIC ```
# MAGIC IoT Sensors
# MAGIC     │  (JSON events)
# MAGIC     ▼
# MAGIC [Landing Zone]  ──Structured Streaming──▶  [Bronze Delta Table]
# MAGIC  (cloud storage)                            (raw, append-only)
# MAGIC ```
# MAGIC
# MAGIC ### What happens here
# MAGIC - Reads raw JSON files from the landing zone using **Auto Loader** (`cloudFiles`)
# MAGIC - Applies a schema so bad records are captured rather than causing failures
# MAGIC - Writes to a **Delta Lake** table with schema evolution enabled
# MAGIC - Checkpoint ensures exactly-once delivery

# COMMAND ----------

# MAGIC %run ./01_setup_and_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Define the incoming schema

# COMMAND ----------

from pyspark.sql.types import (
    StructType, StructField,
    StringType, DoubleType, IntegerType, TimestampType
)
from pyspark.sql import functions as F

RAW_SCHEMA = StructType([
    StructField("event_id",       StringType(),  True),
    StructField("machine_id",     StringType(),  True),
    StructField("machine_type",   StringType(),  True),
    StructField("event_time",     StringType(),  True),   # string → cast to timestamp below
    StructField("temperature_c",  DoubleType(),  True),
    StructField("vibration_mm_s", DoubleType(),  True),
    StructField("pressure_bar",   DoubleType(),  True),
    StructField("rotation_rpm",   DoubleType(),  True),
    StructField("power_kw",       DoubleType(),  True),
    StructField("ttf_hours",      DoubleType(),  True),
    StructField("failure_mode",   StringType(),  True),
    StructField("will_fail_6h",   IntegerType(), True),
])

print("Schema defined.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Read with Auto Loader
# MAGIC
# MAGIC Auto Loader discovers new files incrementally — no need to track which files have been read.
# MAGIC It natively scales to millions of files per day.

# COMMAND ----------

RAW_PATH        = f"{DATA_ROOT}/raw_events"
BRONZE_CKPT     = f"{CHECKPOINT_ROOT}/bronze"

raw_stream = (
    spark.readStream
         .format("cloudFiles")                    # Auto Loader
         .option("cloudFiles.format", "json")
         .option("cloudFiles.schemaLocation", f"{BRONZE_CKPT}/schema")
         .option("cloudFiles.inferColumnTypes", "false")
         .schema(RAW_SCHEMA)
         .load(RAW_PATH)
)

print("Auto Loader stream created.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Add ingestion metadata columns

# COMMAND ----------

bronze_stream = (
    raw_stream
    # Parse event_time string into a proper timestamp
    .withColumn("event_time",    F.to_timestamp("event_time"))
    # Ingestion metadata
    .withColumn("ingested_at",   F.current_timestamp())
    .withColumn("source_file",   F.input_file_name())
    # Partition column for efficient Delta queries
    .withColumn("ingest_date",   F.to_date("event_time"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Write to Bronze Delta table
# MAGIC
# MAGIC `trigger(availableNow=True)` processes all pending files and then stops — ideal for
# MAGIC notebook-driven batch-style runs. Replace with `trigger(processingTime="30 seconds")`
# MAGIC for continuous streaming in a long-running job.

# COMMAND ----------

dbutils.widgets.text("trigger_mode", "availableNow", "Trigger mode: availableNow | continuous")
TRIGGER_MODE = dbutils.widgets.get("trigger_mode")

write_config = (
    bronze_stream.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", BRONZE_CKPT)
    .option("mergeSchema", "true")
    .partitionBy("ingest_date")
    .toTable(BRONZE_TABLE)
)

if TRIGGER_MODE == "availableNow":
    bronze_query = write_config.trigger(availableNow=True).start()
    bronze_query.awaitTermination()
    print(f"Bronze ingestion complete. Table: {BRONZE_TABLE}")
else:
    bronze_query = write_config.trigger(processingTime="30 seconds").start()
    print(f"Continuous streaming started. Table: {BRONZE_TABLE}")
    print("Call bronze_query.stop() to terminate.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Verify Bronze table

# COMMAND ----------

bronze_df = spark.table(BRONZE_TABLE)
total_rows = bronze_df.count()
print(f"Total rows in Bronze table: {total_rows:,}")

# COMMAND ----------

bronze_df.groupBy("machine_id", "failure_mode").count().orderBy("machine_id", "failure_mode").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Review data quality

# COMMAND ----------

from pyspark.sql.functions import col, isnan, when, count

null_summary = bronze_df.select([
    count(when(col(c).isNull() | isnan(c), c)).alias(c)
    for c in ["temperature_c", "vibration_mm_s", "pressure_bar", "rotation_rpm", "power_kw"]
])
null_summary.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Done
# MAGIC
# MAGIC Bronze layer is ready. Proceed to **`04_silver_feature_engineering`**.

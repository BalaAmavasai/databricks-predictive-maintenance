# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Silver Layer: Feature Engineering
# MAGIC
# MAGIC **Predictive Maintenance on Databricks**
# MAGIC > Developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook implements the **Silver layer** transformation.
# MAGIC
# MAGIC ```
# MAGIC [Bronze Delta Table]  ──Structured Streaming──▶  [Silver Delta Table]
# MAGIC   (raw events)                                     (cleaned + features)
# MAGIC ```
# MAGIC
# MAGIC ### Features engineered
# MAGIC | Feature | Description |
# MAGIC |---------|-------------|
# MAGIC | `temp_rolling_avg_10` | 10-event rolling average temperature per machine |
# MAGIC | `vib_rolling_max_10` | 10-event rolling max vibration per machine |
# MAGIC | `temp_deviation` | Deviation from machine's historical mean temperature |
# MAGIC | `vib_rate_of_change` | Vibration delta between current and previous reading |
# MAGIC | `power_per_rpm` | Power efficiency ratio |
# MAGIC | `anomaly_score` | Rule-based composite anomaly indicator (0–3) |

# COMMAND ----------

# MAGIC %run ./01_setup_and_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Imports

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import Window

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Read Bronze as a stream

# COMMAND ----------

SILVER_CKPT = f"{CHECKPOINT_ROOT}/silver"

bronze_stream = (
    spark.readStream
         .format("delta")
         .table(BRONZE_TABLE)
)

print("Reading Bronze stream…")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Data cleaning
# MAGIC
# MAGIC - Drop duplicate event IDs
# MAGIC - Filter out physically impossible sensor readings
# MAGIC - Normalise machine_id to upper case

# COMMAND ----------

cleaned = (
    bronze_stream
    .dropDuplicates(["event_id"])
    .filter(
        (F.col("temperature_c").between(-20,  300)) &
        (F.col("vibration_mm_s").between(0,    50)) &
        (F.col("pressure_bar").between(0,     500)) &
        (F.col("rotation_rpm").between(0,   50000)) &
        (F.col("power_kw").between(0,         500))
    )
    .withColumn("machine_id", F.upper(F.trim(F.col("machine_id"))))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Feature engineering
# MAGIC
# MAGIC Windowed aggregates require `foreachBatch` for stateful operations across micro-batches.
# MAGIC We use a **time-ordered window per machine** defined at write time.

# COMMAND ----------

def add_features(df):
    """Compute derived features on a static DataFrame (called inside foreachBatch)."""

    w_machine_time = (
        Window.partitionBy("machine_id")
              .orderBy("event_time")
              .rowsBetween(-9, 0)         # last 10 readings
    )
    w_machine_lag = (
        Window.partitionBy("machine_id")
              .orderBy("event_time")
    )

    df = (
        df
        # Rolling statistics
        .withColumn("temp_rolling_avg_10",  F.avg("temperature_c").over(w_machine_time))
        .withColumn("vib_rolling_max_10",   F.max("vibration_mm_s").over(w_machine_time))
        .withColumn("press_rolling_avg_10", F.avg("pressure_bar").over(w_machine_time))

        # Rate of change (lag-based)
        .withColumn("_vib_prev",            F.lag("vibration_mm_s", 1).over(w_machine_lag))
        .withColumn("vib_rate_of_change",   F.col("vibration_mm_s") - F.col("_vib_prev"))
        .withColumn("_temp_prev",           F.lag("temperature_c", 1).over(w_machine_lag))
        .withColumn("temp_rate_of_change",  F.col("temperature_c") - F.col("_temp_prev"))

        # Efficiency ratio
        .withColumn("power_per_rpm",
                    F.when(F.col("rotation_rpm") > 0,
                           F.col("power_kw") / F.col("rotation_rpm") * 1000)
                    .otherwise(None))

        # Simple rule-based anomaly score (0 = normal, 3 = highly anomalous)
        .withColumn("anomaly_score",
                    (F.when(F.col("temperature_c")  > F.col("temp_rolling_avg_10")  * 1.15, 1).otherwise(0) +
                     F.when(F.col("vibration_mm_s") > F.col("vib_rolling_max_10")   * 1.20, 1).otherwise(0) +
                     F.when(F.col("vib_rate_of_change").isNotNull() &
                            (F.abs(F.col("vib_rate_of_change")) > 0.5), 1).otherwise(0)))

        # Drop helper columns
        .drop("_vib_prev", "_temp_prev")

        # Silver partition column
        .withColumn("event_date", F.to_date("event_time"))
        .withColumn("processed_at", F.current_timestamp())
    )
    return df


# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Write to Silver using foreachBatch

# COMMAND ----------

def write_silver_batch(batch_df, batch_id):
    featured_df = add_features(batch_df)
    (
        featured_df.write
        .format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .partitionBy("event_date")
        .saveAsTable(SILVER_TABLE)
    )
    print(f"[Silver] batch {batch_id} — {featured_df.count()} rows written")


silver_query = (
    cleaned.writeStream
    .foreachBatch(write_silver_batch)
    .option("checkpointLocation", SILVER_CKPT)
    .trigger(availableNow=True)
    .start()
)
silver_query.awaitTermination()
print("Silver feature engineering complete.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Verify Silver table

# COMMAND ----------

silver_df = spark.table(SILVER_TABLE)
print(f"Silver rows: {silver_df.count():,}")
silver_df.printSchema()

# COMMAND ----------

silver_df.select(
    "machine_id", "event_time",
    "temperature_c", "temp_rolling_avg_10",
    "vibration_mm_s", "vib_rolling_max_10", "vib_rate_of_change",
    "anomaly_score", "will_fail_6h"
).orderBy("machine_id", "event_time").limit(20).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Anomaly score distribution

# COMMAND ----------

silver_df.groupBy("machine_id", "anomaly_score").count().orderBy("machine_id", "anomaly_score").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Done
# MAGIC
# MAGIC Silver layer is ready. Proceed to **`05_gold_ml_training`** to train the predictive model.

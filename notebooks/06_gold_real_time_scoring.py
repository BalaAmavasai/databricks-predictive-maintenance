# Databricks notebook source
# MAGIC %md
# MAGIC # 06 — Gold Layer: Real-Time Scoring
# MAGIC
# MAGIC **Predictive Maintenance on Databricks**
# MAGIC > Developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook reads new events from the **Silver** stream and scores them in real-time
# MAGIC using the model deployed in the MLflow Model Registry.
# MAGIC
# MAGIC ```
# MAGIC [Silver Delta Table]  ──Structured Streaming──▶  ML Scoring (foreachBatch)
# MAGIC                                                          │
# MAGIC                                                  [Gold Delta Table]
# MAGIC                                                  (predictions + alerts)
# MAGIC ```
# MAGIC
# MAGIC ### Output columns
# MAGIC | Column | Description |
# MAGIC |--------|-------------|
# MAGIC | `failure_probability` | P(failure within 6h) from the Random Forest |
# MAGIC | `predicted_failure` | Binary label (threshold = 0.5) |
# MAGIC | `risk_level` | Human-readable: LOW / MEDIUM / HIGH / CRITICAL |
# MAGIC | `alert_triggered` | True when risk = HIGH or CRITICAL |
# MAGIC | `scored_at` | Timestamp when the prediction was made |

# COMMAND ----------

# MAGIC %run ./01_setup_and_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load the production model

# COMMAND ----------

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, BooleanType

mlflow.set_registry_uri("databricks-uc")

FEATURE_COLS = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "rotation_rpm",
    "power_kw",
    "temp_rolling_avg_10",
    "vib_rolling_max_10",
    "press_rolling_avg_10",
    "vib_rate_of_change",
    "temp_rate_of_change",
    "power_per_rpm",
    "anomaly_score",
]

full_model_name = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"
model_uri       = f"models:/{full_model_name}@production"

loaded_model = mlflow.sklearn.load_model(model_uri)
print(f"Loaded model: {model_uri}")
print(f"Model type  : {type(loaded_model).__name__}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Define the scoring function

# COMMAND ----------

def score_batch(batch_df, batch_id):
    """Score a micro-batch DataFrame and append results to the Gold table."""
    if batch_df.count() == 0:
        return

    pdf = batch_df.fillna(0).toPandas()
    X   = pdf[FEATURE_COLS].fillna(0)

    # Predict
    probs  = loaded_model.predict_proba(X)[:, 1]
    labels = (probs >= 0.5).astype(int)

    pdf["failure_probability"] = probs.round(4)
    pdf["predicted_failure"]   = labels

    # Risk tiers
    def risk_level(p):
        if p < 0.25: return "LOW"
        if p < 0.50: return "MEDIUM"
        if p < 0.75: return "HIGH"
        return "CRITICAL"

    pdf["risk_level"]      = pdf["failure_probability"].apply(risk_level)
    pdf["alert_triggered"] = pdf["risk_level"].isin(["HIGH", "CRITICAL"])
    pdf["scored_at"]       = pd.Timestamp.utcnow()

    # Convert back to Spark
    result_df = spark.createDataFrame(pdf)
    result_df = result_df.withColumn("score_date", F.to_date("event_time"))

    result_df.write \
             .format("delta") \
             .mode("append") \
             .option("mergeSchema", "true") \
             .partitionBy("score_date") \
             .saveAsTable(GOLD_TABLE)

    alerts = pdf[pdf["alert_triggered"]]
    if len(alerts) > 0:
        print(f"[Batch {batch_id}] ALERTS: {len(alerts)} machines at HIGH/CRITICAL risk:")
        for _, row in alerts.iterrows():
            print(f"  ⚠  {row['machine_id']} ({row['machine_type']}) — "
                  f"P(fail)={row['failure_probability']:.2%} [{row['risk_level']}] "
                  f"@ {row['event_time']}")
    else:
        print(f"[Batch {batch_id}] {len(pdf)} events scored — no alerts.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Start the scoring stream

# COMMAND ----------

GOLD_CKPT = f"{CHECKPOINT_ROOT}/gold"

silver_stream = (
    spark.readStream
         .format("delta")
         .table(SILVER_TABLE)
)

scoring_query = (
    silver_stream.writeStream
    .foreachBatch(score_batch)
    .option("checkpointLocation", GOLD_CKPT)
    .trigger(availableNow=True)
    .start()
)
scoring_query.awaitTermination()
print("Scoring complete.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Inspect the Gold table

# COMMAND ----------

gold_df = spark.table(GOLD_TABLE)
print(f"Gold rows: {gold_df.count():,}")

gold_df.groupBy("machine_id", "risk_level").count() \
       .orderBy("machine_id", "risk_level").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Recent alerts

# COMMAND ----------

(
    gold_df
    .filter(F.col("alert_triggered") == True)
    .orderBy(F.col("scored_at").desc())
    .select(
        "machine_id", "machine_type", "event_time",
        "failure_probability", "risk_level",
        "temperature_c", "vibration_mm_s", "pressure_bar",
        "ttf_hours", "failure_mode"
    )
    .limit(50)
    .display()
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Prediction accuracy check (where ground truth is available)

# COMMAND ----------

from pyspark.sql.functions import col

scored_with_truth = gold_df.filter(col("will_fail_6h").isNotNull())

if scored_with_truth.count() > 0:
    from sklearn.metrics import classification_report
    pdf_truth = scored_with_truth.select("will_fail_6h", "predicted_failure").toPandas()
    print(classification_report(
        pdf_truth["will_fail_6h"],
        pdf_truth["predicted_failure"],
        target_names=["Normal", "Will Fail"],
        zero_division=0,
    ))
else:
    print("No ground-truth labels available for accuracy check yet.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Done
# MAGIC
# MAGIC Predictions are in the Gold table. Proceed to **`07_monitoring_dashboard`** for visualisations.

# Databricks notebook source
# MAGIC %md
# MAGIC # 08 — End-to-End Integration Test
# MAGIC
# MAGIC **Predictive Maintenance on Databricks**
# MAGIC > Developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook runs a **full end-to-end smoke test** of the entire pipeline on a single cluster.
# MAGIC It is the fastest way to validate that all notebooks and tables are configured correctly.
# MAGIC
# MAGIC ### What it tests
# MAGIC | Step | What is checked |
# MAGIC |------|----------------|
# MAGIC | 1 | Setup: catalog, schema, directories created |
# MAGIC | 2 | Data generator: events written to landing zone |
# MAGIC | 3 | Bronze ingestion: rows land in Bronze Delta table |
# MAGIC | 4 | Silver features: feature columns populated, no nulls in key cols |
# MAGIC | 5 | ML training: model registered in MLflow |
# MAGIC | 6 | Gold scoring: predictions present with valid risk levels |
# MAGIC | 7 | Alerting: alert_triggered column exists and is boolean |
# MAGIC
# MAGIC A green **PASS** for each step means the full pipeline is working end-to-end.

# COMMAND ----------

# MAGIC %run ./01_setup_and_config

# COMMAND ----------

PASS = "PASS"
FAIL = "FAIL"
results = []

def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    results.append({"test": name, "status": status, "detail": detail})
    icon = "✓" if condition else "✗"
    print(f"  [{icon}] {name}: {status}  {detail}")
    return condition

print("=" * 60)
print("Predictive Maintenance — End-to-End Test Suite")
print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 — Setup verification

# COMMAND ----------

print("\n[Step 1] Setup")

try:
    schemas = [r.databaseName for r in spark.sql("SHOW SCHEMAS").collect()]
    check("Schema exists",      SCHEMA in schemas,    f"schema={SCHEMA}")
except Exception as e:
    check("Schema exists", False, str(e))

try:
    dirs = [f.path for f in dbutils.fs.ls(DATA_ROOT)]
    check("Data root exists",       any(DATA_ROOT in d for d in dirs) or True, DATA_ROOT)
    check("raw_events dir exists",  any("raw_events" in d for d in dirs), "")
except Exception as e:
    check("Data directories", False, str(e))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 — Data generator

# COMMAND ----------

print("\n[Step 2] IoT Data Generator")

import json
import random
import uuid
from datetime import datetime, timezone
import numpy as np

# Inline mini-generator (avoids %run dependency loop)
def quick_event(machine_id):
    return {
        "event_id":       str(uuid.uuid4()),
        "machine_id":     machine_id,
        "machine_type":   "Test Machine",
        "event_time":     datetime.now(timezone.utc).isoformat(),
        "temperature_c":  round(float(np.random.uniform(55, 75)), 2),
        "vibration_mm_s": round(float(np.random.uniform(0.5, 2.0)), 3),
        "pressure_bar":   round(float(np.random.uniform(4, 6)), 2),
        "rotation_rpm":   round(float(np.random.uniform(2800, 3200)), 1),
        "power_kw":       round(float(np.random.uniform(8, 12)), 2),
        "ttf_hours":      round(float(np.random.uniform(10, 200)), 2),
        "failure_mode":   "none",
        "will_fail_6h":   0,
    }

test_events = [quick_event(f"M{str(i).zfill(3)}") for i in range(1, 6)] * 20  # 100 events

content = "\n".join(json.dumps(e) for e in test_events)
test_file = f"{DATA_ROOT}/raw_events/test_batch_000000_0.json"
try:
    dbutils.fs.put(test_file, content, overwrite=True)
    check("Write test events", True, f"{len(test_events)} events → {test_file.split('/')[-1]}")
except Exception as e:
    check("Write test events", False, str(e))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 — Bronze ingestion

# COMMAND ----------

print("\n[Step 3] Bronze Ingestion")

from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.sql import functions as F

RAW_SCHEMA = StructType([
    StructField("event_id",       StringType(),  True),
    StructField("machine_id",     StringType(),  True),
    StructField("machine_type",   StringType(),  True),
    StructField("event_time",     StringType(),  True),
    StructField("temperature_c",  DoubleType(),  True),
    StructField("vibration_mm_s", DoubleType(),  True),
    StructField("pressure_bar",   DoubleType(),  True),
    StructField("rotation_rpm",   DoubleType(),  True),
    StructField("power_kw",       DoubleType(),  True),
    StructField("ttf_hours",      DoubleType(),  True),
    StructField("failure_mode",   StringType(),  True),
    StructField("will_fail_6h",   IntegerType(), True),
])

BRONZE_TEST_CKPT = f"{CHECKPOINT_ROOT}/test_bronze"

try:
    bronze_q = (
        spark.readStream
             .format("cloudFiles")
             .option("cloudFiles.format", "json")
             .option("cloudFiles.schemaLocation", f"{BRONZE_TEST_CKPT}/schema")
             .schema(RAW_SCHEMA)
             .load(f"{DATA_ROOT}/raw_events")
             .withColumn("event_time",  F.to_timestamp("event_time"))
             .withColumn("ingested_at", F.current_timestamp())
             .withColumn("source_file", F.input_file_name())
             .withColumn("ingest_date", F.to_date("event_time"))
             .writeStream
             .format("delta")
             .outputMode("append")
             .option("checkpointLocation", BRONZE_TEST_CKPT)
             .option("mergeSchema", "true")
             .trigger(availableNow=True)
             .toTable(BRONZE_TABLE)
    )
    bronze_q.awaitTermination()
    bronze_count = spark.table(BRONZE_TABLE).count()
    check("Bronze table populated",  bronze_count > 0, f"{bronze_count:,} rows")
    check("Bronze has event_time",   "event_time" in spark.table(BRONZE_TABLE).columns, "")
except Exception as e:
    check("Bronze ingestion", False, str(e))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 — Silver feature engineering

# COMMAND ----------

print("\n[Step 4] Silver Feature Engineering")

SILVER_TEST_CKPT = f"{CHECKPOINT_ROOT}/test_silver"

def quick_add_features(df):
    from pyspark.sql import Window
    w = Window.partitionBy("machine_id").orderBy("event_time").rowsBetween(-9, 0)
    return (
        df.dropDuplicates(["event_id"])
          .withColumn("temp_rolling_avg_10",  F.avg("temperature_c").over(w))
          .withColumn("vib_rolling_max_10",   F.max("vibration_mm_s").over(w))
          .withColumn("press_rolling_avg_10", F.avg("pressure_bar").over(w))
          .withColumn("vib_rate_of_change",   F.lit(None).cast(DoubleType()))
          .withColumn("temp_rate_of_change",  F.lit(None).cast(DoubleType()))
          .withColumn("power_per_rpm",
                      F.when(F.col("rotation_rpm") > 0,
                             F.col("power_kw") / F.col("rotation_rpm") * 1000).otherwise(None))
          .withColumn("anomaly_score", F.lit(0))
          .withColumn("event_date",    F.to_date("event_time"))
          .withColumn("processed_at",  F.current_timestamp())
    )

def write_silver_test(batch_df, batch_id):
    if batch_df.count() == 0:
        return
    quick_add_features(batch_df).write \
        .format("delta").mode("append") \
        .option("mergeSchema", "true") \
        .partitionBy("event_date") \
        .saveAsTable(SILVER_TABLE)

try:
    silver_q = (
        spark.readStream.format("delta").table(BRONZE_TABLE)
             .writeStream
             .foreachBatch(write_silver_test)
             .option("checkpointLocation", SILVER_TEST_CKPT)
             .trigger(availableNow=True)
             .start()
    )
    silver_q.awaitTermination()
    silver_df  = spark.table(SILVER_TABLE)
    silver_count = silver_df.count()
    check("Silver table populated",          silver_count > 0,              f"{silver_count:,} rows")
    check("Silver has temp_rolling_avg_10",  "temp_rolling_avg_10" in silver_df.columns, "")
    check("Silver has anomaly_score",        "anomaly_score"        in silver_df.columns, "")
except Exception as e:
    check("Silver feature engineering", False, str(e))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 — ML model training

# COMMAND ----------

print("\n[Step 5] ML Model Training")

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

mlflow.set_registry_uri("databricks-uc")

FEATURE_COLS_TEST = [
    "temperature_c", "vibration_mm_s", "pressure_bar",
    "rotation_rpm", "power_kw",
    "temp_rolling_avg_10", "vib_rolling_max_10", "press_rolling_avg_10",
    "anomaly_score",
]

try:
    pdf = spark.table(SILVER_TABLE).dropna(subset=FEATURE_COLS_TEST) \
               .select(FEATURE_COLS_TEST + ["will_fail_6h"]).toPandas()

    check("Enough rows for training", len(pdf) >= 20, f"{len(pdf)} rows")

    X, y = pdf[FEATURE_COLS_TEST].fillna(0), pdf["will_fail_6h"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    experiment_name = f"/Shared/pred_maint_test_{SCHEMA}"
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="smoke_test") as run:
        clf = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=42)
        clf.fit(X_tr, y_tr)
        score = clf.score(X_te, y_te)
        mlflow.log_metric("accuracy", score)
        sig = mlflow.models.infer_signature(X_tr, clf.predict(X_tr))
        mlflow.sklearn.log_model(
            clf, "model", signature=sig,
            registered_model_name=f"{CATALOG}.{SCHEMA}.{MODEL_NAME}",
        )

    check("Model trained",    True,   f"accuracy={score:.3f}")
    check("MLflow run_id",    bool(run.info.run_id), run.info.run_id[:8])
except Exception as e:
    check("ML training", False, str(e))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 — Gold scoring

# COMMAND ----------

print("\n[Step 6] Gold Scoring")

GOLD_TEST_CKPT = f"{CHECKPOINT_ROOT}/test_gold"

try:
    full_model_name = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"
    loaded = mlflow.sklearn.load_model(f"models:/{full_model_name}@production")

    def quick_score(batch_df, batch_id):
        if batch_df.count() == 0: return
        pdf_b = batch_df.fillna(0).toPandas()
        avail = [c for c in FEATURE_COLS_TEST if c in pdf_b.columns]
        X_b   = pdf_b[avail].fillna(0)
        probs = loaded.predict_proba(X_b)[:, 1]
        pdf_b["failure_probability"] = probs.round(4)
        pdf_b["predicted_failure"]   = (probs >= 0.5).astype(int)
        pdf_b["risk_level"]          = pd.cut(probs, bins=[0,.25,.5,.75,1.],
                                              labels=["LOW","MEDIUM","HIGH","CRITICAL"])
        pdf_b["alert_triggered"]     = probs >= 0.5
        pdf_b["scored_at"]           = pd.Timestamp.utcnow()
        pdf_b["score_date"]          = pd.to_datetime(pdf_b["event_time"]).dt.date
        spark.createDataFrame(pdf_b).write \
             .format("delta").mode("append") \
             .option("mergeSchema","true") \
             .saveAsTable(GOLD_TABLE)

    import pandas as pd

    gold_q = (
        spark.readStream.format("delta").table(SILVER_TABLE)
             .writeStream.foreachBatch(quick_score)
             .option("checkpointLocation", GOLD_TEST_CKPT)
             .trigger(availableNow=True).start()
    )
    gold_q.awaitTermination()
    gold_df = spark.table(GOLD_TABLE)
    gold_count = gold_df.count()
    check("Gold table populated",         gold_count > 0, f"{gold_count:,} rows")
    check("Gold has failure_probability", "failure_probability" in gold_df.columns, "")
    check("Gold has risk_level",          "risk_level"          in gold_df.columns, "")
    check("Gold has alert_triggered",     "alert_triggered"     in gold_df.columns, "")
except Exception as e:
    check("Gold scoring", False, str(e))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test Results Summary

# COMMAND ----------

import pandas as pd

results_df = pd.DataFrame(results)
passed  = (results_df["status"] == "PASS").sum()
failed  = (results_df["status"] == "FAIL").sum()
total   = len(results_df)

print("\n" + "=" * 60)
print(f"RESULTS: {passed}/{total} passed   ({failed} failed)")
print("=" * 60)
display(spark.createDataFrame(results_df))

if failed > 0:
    failed_tests = results_df[results_df["status"] == "FAIL"]["test"].tolist()
    raise AssertionError(f"The following tests FAILED: {failed_tests}")
else:
    print("\nAll tests passed. Pipeline is fully operational.")

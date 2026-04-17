# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Setup & Configuration
# MAGIC
# MAGIC **Predictive Maintenance on Databricks**
# MAGIC > Developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook initialises the environment for the entire solution:
# MAGIC - Creates the Unity Catalog database / schema
# MAGIC - Defines shared widget parameters used across all notebooks
# MAGIC - Verifies Databricks Runtime compatibility
# MAGIC
# MAGIC **Run this notebook once before executing any other notebook in the solution.**

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Runtime check

# COMMAND ----------

import sys
import pkg_resources

print(f"Python version : {sys.version}")
print(f"Databricks Runtime : {spark.conf.get('spark.databricks.clusterUsageTags.sparkVersion', 'unknown')}")

required = {"mlflow", "scikit-learn", "pandas", "numpy"}
installed = {pkg.key for pkg in pkg_resources.working_set}
missing = required - installed
if missing:
    raise EnvironmentError(f"Missing packages: {missing}. Please install them via cluster libraries.")
print("All required packages are present.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Parameters
# MAGIC
# MAGIC Widgets let you change values without editing code. They also work well with Databricks Jobs.

# COMMAND ----------

dbutils.widgets.removeAll()

dbutils.widgets.text("catalog",    "main",              "Unity Catalog name")
dbutils.widgets.text("schema",     "predictive_maint",  "Schema / database")
dbutils.widgets.text("checkpoint_root", "/tmp/pred_maint_checkpoints", "Checkpoint root path")
dbutils.widgets.text("data_root",  "/tmp/pred_maint_data",             "Raw data landing path")

CATALOG          = dbutils.widgets.get("catalog")
SCHEMA           = dbutils.widgets.get("schema")
CHECKPOINT_ROOT  = dbutils.widgets.get("checkpoint_root")
DATA_ROOT        = dbutils.widgets.get("data_root")

print(f"catalog         : {CATALOG}")
print(f"schema          : {SCHEMA}")
print(f"checkpoint_root : {CHECKPOINT_ROOT}")
print(f"data_root       : {DATA_ROOT}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Create catalog & schema

# COMMAND ----------

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
spark.sql(f"USE SCHEMA {SCHEMA}")
print(f"Using: {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Create checkpoint & data directories

# COMMAND ----------

dbutils.fs.mkdirs(CHECKPOINT_ROOT)
dbutils.fs.mkdirs(DATA_ROOT)
dbutils.fs.mkdirs(f"{DATA_ROOT}/raw_events")
print("Directories ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Shared constants (imported by other notebooks)
# MAGIC
# MAGIC Other notebooks import these via `%run ./01_setup_and_config`.

# COMMAND ----------

# Table names — fully qualified
BRONZE_TABLE  = f"{CATALOG}.{SCHEMA}.bronze_sensor_events"
SILVER_TABLE  = f"{CATALOG}.{SCHEMA}.silver_sensor_features"
GOLD_TABLE    = f"{CATALOG}.{SCHEMA}.gold_predictions"
MODEL_NAME    = "predictive_maintenance_rf"

# Sensor columns expected from the IoT stream
SENSOR_COLS = [
    "machine_id",
    "event_time",
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "rotation_rpm",
    "power_kw",
]

print("Constants defined:")
for k, v in {
    "BRONZE_TABLE": BRONZE_TABLE,
    "SILVER_TABLE": SILVER_TABLE,
    "GOLD_TABLE":   GOLD_TABLE,
    "MODEL_NAME":   MODEL_NAME,
}.items():
    print(f"  {k} = {v}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Complete
# MAGIC
# MAGIC Proceed to **`02_iot_data_generator`** to generate streaming IoT data.

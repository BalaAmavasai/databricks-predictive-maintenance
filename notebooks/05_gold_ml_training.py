# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — Gold Layer: ML Model Training
# MAGIC
# MAGIC **Predictive Maintenance on Databricks**
# MAGIC > Developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook trains a **Random Forest classifier** to predict whether a machine will
# MAGIC fail within the next 6 hours, using the engineered features from the Silver table.
# MAGIC
# MAGIC The trained model is registered in **MLflow Model Registry** so the scoring notebook
# MAGIC can load it by name without hard-coding paths.
# MAGIC
# MAGIC ### ML pipeline
# MAGIC ```
# MAGIC Silver Table  →  Feature selection  →  Train/Test split
# MAGIC                                               │
# MAGIC                                    ┌──────────┴─────────┐
# MAGIC                                  Train               Test
# MAGIC                                    │                   │
# MAGIC                              Random Forest       Evaluate
# MAGIC                                    │           (Precision/Recall/F1/AUC)
# MAGIC                              MLflow log
# MAGIC                                    │
# MAGIC                           Model Registry  →  "Production" alias
# MAGIC ```

# COMMAND ----------

# MAGIC %run ./01_setup_and_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load feature data from Silver

# COMMAND ----------

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

mlflow.set_registry_uri("databricks-uc")   # Use Unity Catalog for model registry

# COMMAND ----------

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
TARGET_COL = "will_fail_6h"

silver_df = spark.table(SILVER_TABLE)

# Keep only rows with all features present (NaN from lag functions on first row per machine)
silver_df = silver_df.dropna(subset=FEATURE_COLS)

pdf = silver_df.select(FEATURE_COLS + [TARGET_COL, "machine_id"]).toPandas()
print(f"Training dataset: {len(pdf):,} rows, {pdf[TARGET_COL].sum()} positive (will_fail=1)")
print(f"Class balance: {pdf[TARGET_COL].value_counts(normalize=True).to_dict()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Train / test split

# COMMAND ----------

X = pdf[FEATURE_COLS].fillna(0)
y = pdf[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train Random Forest with MLflow tracking

# COMMAND ----------

dbutils.widgets.text("n_estimators",  "200",  "RF: number of trees")
dbutils.widgets.text("max_depth",     "10",   "RF: max tree depth")
dbutils.widgets.text("class_weight",  "balanced", "RF: class_weight")

N_ESTIMATORS = int(dbutils.widgets.get("n_estimators"))
MAX_DEPTH    = int(dbutils.widgets.get("max_depth"))
CLASS_WEIGHT = dbutils.widgets.get("class_weight")

experiment_name = f"/Shared/pred_maint_{SCHEMA}"
mlflow.set_experiment(experiment_name)

with mlflow.start_run(run_name="random_forest_v1") as run:
    # --- Hyperparameters ---
    mlflow.log_params({
        "n_estimators":  N_ESTIMATORS,
        "max_depth":     MAX_DEPTH,
        "class_weight":  CLASS_WEIGHT,
        "features":      ",".join(FEATURE_COLS),
    })

    # --- Train ---
    clf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        class_weight=CLASS_WEIGHT,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # --- Evaluate ---
    y_pred      = clf.predict(X_test)
    y_pred_prob = clf.predict_proba(X_test)[:, 1]

    auc       = roc_auc_score(y_test, y_pred_prob)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)

    mlflow.log_metrics({
        "roc_auc":   round(auc,       4),
        "f1":        round(f1,        4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
    })

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Will Fail"]))
    print(f"ROC-AUC : {auc:.4f}")

    # --- Log model ---
    signature = mlflow.models.infer_signature(X_train, clf.predict(X_train))
    mlflow.sklearn.log_model(
        sk_model=clf,
        artifact_path="model",
        signature=signature,
        registered_model_name=f"{CATALOG}.{SCHEMA}.{MODEL_NAME}",
    )
    RUN_ID = run.info.run_id
    print(f"\nRun ID: {RUN_ID}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Feature importance

# COMMAND ----------

import matplotlib.pyplot as plt

importances = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
importances.plot(kind="barh", ax=ax, color="steelblue")
ax.set_title("Feature Importances — Random Forest")
ax.set_xlabel("Mean Decrease in Impurity")
plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Promote model to Production alias

# COMMAND ----------

from mlflow.tracking import MlflowClient

client = MlflowClient()
full_model_name = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"

# Get the latest version
latest_version = client.get_registered_model(full_model_name).latest_versions[-1].version
print(f"Latest model version: {latest_version}")

client.set_registered_model_alias(
    name=full_model_name,
    alias="production",
    version=latest_version,
)
print(f"Model '{full_model_name}' version {latest_version} promoted to alias 'production'.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Done
# MAGIC
# MAGIC Model trained and registered. Proceed to **`06_gold_real_time_scoring`**.

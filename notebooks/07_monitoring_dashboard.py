# Databricks notebook source
# MAGIC %md
# MAGIC # 07 — Monitoring Dashboard
# MAGIC
# MAGIC **Predictive Maintenance on Databricks**
# MAGIC > Developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook provides a **self-contained operations dashboard** built on top of the Gold table.
# MAGIC It is designed to be pinned as a Databricks Dashboard (Results View) or scheduled as a job.
# MAGIC
# MAGIC ### Sections
# MAGIC 1. Fleet health summary
# MAGIC 2. Risk distribution by machine
# MAGIC 3. Sensor trend charts (temperature, vibration)
# MAGIC 4. Alert timeline
# MAGIC 5. Model performance over time

# COMMAND ----------

# MAGIC %run ./01_setup_and_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Fleet health summary

# COMMAND ----------

from pyspark.sql import functions as F
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np

gold_df   = spark.table(GOLD_TABLE)
silver_df = spark.table(SILVER_TABLE)

# Latest prediction per machine
latest_pred = (
    gold_df
    .groupBy("machine_id")
    .agg(
        F.max("scored_at").alias("last_scored"),
        F.last("risk_level",    ignorenulls=True).alias("current_risk"),
        F.last("failure_probability", ignorenulls=True).alias("current_prob"),
        F.last("machine_type",  ignorenulls=True).alias("machine_type"),
    )
    .orderBy("machine_id")
)

print("=== Current Fleet Health ===")
latest_pred.display()

# COMMAND ----------

# Summary counts
risk_counts = (
    gold_df.groupBy("risk_level")
           .count()
           .orderBy("risk_level")
           .toPandas()
)

RISK_COLORS = {"LOW": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e67e22", "CRITICAL": "#e74c3c"}

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Pie chart
labels = risk_counts["risk_level"].tolist()
sizes  = risk_counts["count"].tolist()
colors = [RISK_COLORS.get(l, "grey") for l in labels]
axes[0].pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
axes[0].set_title("Prediction Distribution by Risk Level")

# Bar chart
axes[1].bar(risk_counts["risk_level"], risk_counts["count"], color=colors)
axes[1].set_title("Event Count by Risk Level")
axes[1].set_xlabel("Risk Level")
axes[1].set_ylabel("Count")

plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Risk distribution per machine

# COMMAND ----------

risk_by_machine = (
    gold_df.groupBy("machine_id", "risk_level")
           .count()
           .orderBy("machine_id", "risk_level")
           .toPandas()
)

machines     = sorted(risk_by_machine["machine_id"].unique())
risk_levels  = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
pivot        = risk_by_machine.pivot(index="machine_id", columns="risk_level", values="count").fillna(0)
for r in risk_levels:
    if r not in pivot.columns:
        pivot[r] = 0
pivot = pivot[risk_levels]

fig, ax = plt.subplots(figsize=(10, 5))
bottom  = np.zeros(len(pivot))
for r in risk_levels:
    ax.bar(pivot.index, pivot[r], bottom=bottom, color=RISK_COLORS[r], label=r)
    bottom += pivot[r].values
ax.set_title("Risk Level Distribution per Machine")
ax.set_xlabel("Machine ID")
ax.set_ylabel("Event Count")
ax.legend(title="Risk Level")
plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Sensor trends — last 200 readings per machine

# COMMAND ----------

sensor_pdf = (
    silver_df.orderBy(F.col("event_time").desc())
             .limit(1000)
             .select("machine_id", "event_time", "temperature_c", "vibration_mm_s",
                     "pressure_bar", "rotation_rpm", "power_kw")
             .toPandas()
             .sort_values("event_time")
)

machines = sensor_pdf["machine_id"].unique()
fig, axes = plt.subplots(len(machines), 2, figsize=(14, 3 * len(machines)), sharex=False)

for i, mid in enumerate(sorted(machines)):
    mdf = sensor_pdf[sensor_pdf["machine_id"] == mid]
    ax_temp = axes[i][0]
    ax_vib  = axes[i][1]

    ax_temp.plot(mdf["event_time"], mdf["temperature_c"], color="#e74c3c", linewidth=1)
    ax_temp.set_title(f"{mid} — Temperature (°C)")
    ax_temp.set_ylabel("°C")
    ax_temp.tick_params(axis="x", rotation=30)

    ax_vib.plot(mdf["event_time"], mdf["vibration_mm_s"], color="#3498db", linewidth=1)
    ax_vib.set_title(f"{mid} — Vibration (mm/s)")
    ax_vib.set_ylabel("mm/s")
    ax_vib.tick_params(axis="x", rotation=30)

plt.suptitle("Sensor Trends — Recent Readings", fontsize=14, y=1.01)
plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Alert timeline

# COMMAND ----------

alerts_pdf = (
    gold_df.filter(F.col("alert_triggered") == True)
           .select("machine_id", "machine_type", "scored_at",
                   "failure_probability", "risk_level", "ttf_hours")
           .orderBy("scored_at")
           .toPandas()
)

print(f"Total alerts raised: {len(alerts_pdf):,}")

if len(alerts_pdf) > 0:
    fig, ax = plt.subplots(figsize=(12, 4))
    for mid in alerts_pdf["machine_id"].unique():
        mdf = alerts_pdf[alerts_pdf["machine_id"] == mid]
        ax.scatter(mdf["scored_at"], mdf["failure_probability"],
                   label=mid, s=40, alpha=0.7)
    ax.axhline(y=0.75, color="red",    linestyle="--", linewidth=1, label="CRITICAL threshold (0.75)")
    ax.axhline(y=0.50, color="orange", linestyle="--", linewidth=1, label="HIGH threshold (0.50)")
    ax.set_title("Alert Timeline — Failure Probability Over Time")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("P(failure within 6h)")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    display(fig)
else:
    print("No alerts have been raised yet.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Model performance summary

# COMMAND ----------

scored_with_truth = (
    gold_df.filter(F.col("will_fail_6h").isNotNull())
           .select("will_fail_6h", "predicted_failure", "failure_probability")
           .toPandas()
)

if len(scored_with_truth) > 0:
    from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

    y_true  = scored_with_truth["will_fail_6h"]
    y_pred  = scored_with_truth["predicted_failure"]
    y_prob  = scored_with_truth["failure_probability"]

    metrics = {
        "ROC-AUC":   roc_auc_score(y_true, y_prob),
        "F1 Score":  f1_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
    }

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(list(metrics.keys()), list(metrics.values()),
                  color=["#2ecc71", "#3498db", "#9b59b6", "#e67e22"])
    ax.set_ylim(0, 1.1)
    ax.set_title("Live Model Performance Metrics")
    ax.set_ylabel("Score")
    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    display(fig)
else:
    print("No ground-truth labels available yet for live performance metrics.")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Dashboard Complete
# MAGIC
# MAGIC This dashboard can be **published** via Databricks Dashboards (click the chart icon in the
# MAGIC results view) or scheduled as a recurring Job to refresh automatically.
# MAGIC
# MAGIC ---
# MAGIC *Solution developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code)*

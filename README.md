# Predictive Maintenance on Databricks
### A Streaming IoT Solution for Manufacturing

> **Developed by Bala Amavasai** using [Claude Code](https://claude.ai/code)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Databricks](https://img.shields.io/badge/Databricks-Runtime%2014%2B-red)](https://docs.databricks.com/en/release-notes/runtime/index.html)
[![Delta Lake](https://img.shields.io/badge/Delta%20Lake-3.x-blue)](https://delta.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.9%2B-green)](https://mlflow.org)

---

## Overview

This project demonstrates how **Databricks** can power a real-time **predictive maintenance**
solution for a manufacturing floor. It simulates five industrial machines equipped with IoT
sensors and builds an end-to-end streaming ML pipeline that predicts equipment failures up to
**6 hours before they occur**.

```
IoT Sensors (simulated)
        │
        ▼  JSON events
 ┌──────────────────┐
 │  Landing Zone    │  (ADLS / S3 / GCS)
 └────────┬─────────┘
          │  Auto Loader (Structured Streaming)
          ▼
 ┌──────────────────┐
 │  Bronze Table    │  Raw events — append-only, schema evolution
 └────────┬─────────┘
          │  Streaming + foreachBatch
          ▼
 ┌──────────────────┐
 │  Silver Table    │  Cleaned + engineered features
 └────────┬─────────┘
          │  ML scoring (Random Forest via MLflow)
          ▼
 ┌──────────────────┐
 │  Gold Table      │  Predictions, risk levels, alerts
 └────────┬─────────┘
          │
          ▼
 ┌──────────────────┐
 │  Dashboard       │  Fleet health, trends, alert timeline
 └──────────────────┘
```

---

## Machines Simulated

| Machine ID | Type              | Failure Modes |
|------------|-------------------|---------------|
| M001       | CNC Mill          | Overheating, bearing wear |
| M002       | Hydraulic Press   | Pressure surge, overheating |
| M003       | Industrial Robot  | Speed drift, bearing wear |
| M004       | Conveyor Belt     | Bearing wear, speed drift |
| M005       | Pump Station      | Overheating, pressure surge |

Each machine streams readings every few seconds:

| Sensor | Unit | Description |
|--------|------|-------------|
| `temperature_c`  | °C    | Motor/bearing temperature |
| `vibration_mm_s` | mm/s  | Vibration amplitude |
| `pressure_bar`   | bar   | Hydraulic / fluid pressure |
| `rotation_rpm`   | RPM   | Shaft rotation speed |
| `power_kw`       | kW    | Active power consumption |

---

## Repository Structure

```
.
├── notebooks/
│   ├── 01_setup_and_config.py          # Catalog, schema, shared constants
│   ├── 02_iot_data_generator.py        # Synthetic IoT sensor data generator
│   ├── 03_bronze_streaming_ingestion.py # Auto Loader → Bronze Delta table
│   ├── 04_silver_feature_engineering.py # Feature engineering → Silver Delta table
│   ├── 05_gold_ml_training.py          # Random Forest training + MLflow registry
│   ├── 06_gold_real_time_scoring.py    # Real-time prediction → Gold Delta table
│   ├── 07_monitoring_dashboard.py      # Fleet health + alert visualisations
│   └── 08_end_to_end_test.py           # Integration test suite
├── databricks.yml                      # Databricks Asset Bundle (DAB) config
├── requirements.txt                    # Python dependencies
├── LICENSE                             # MIT License
└── README.md                           # This file
```

---

## Prerequisites

| Requirement | Version |
|-------------|---------|
| Databricks Runtime | 14.3 LTS or higher |
| Unity Catalog | Enabled on your workspace |
| MLflow | Included with DBR (no install needed) |
| Delta Lake | Included with DBR (no install needed) |
| Node type | Standard_DS3_v2 (Azure) or equivalent (2+ workers) |

---

## Quick Start

### Option A — Import notebooks manually

1. Clone this repository:
   ```bash
   git clone https://github.com/BalaAmavasai/databricks-predictive-maintenance.git
   ```

2. In your Databricks workspace, go to **Workspace → Import** and upload each `.py` file
   from the `notebooks/` folder. Databricks will recognise the `# Databricks notebook source`
   header and import them as notebooks.

3. Open **`01_setup_and_config`** and run it first (fill in the widgets for your catalog name).

4. Run the remaining notebooks in order: `02` → `03` → `04` → `05` → `06` → `07`.

5. Run **`08_end_to_end_test`** to confirm the full pipeline is working.

### Option B — Databricks Asset Bundles (recommended for CI/CD)

```bash
# Install the Databricks CLI
pip install databricks-cli

# Authenticate
databricks configure --token

# Deploy to dev
databricks bundle deploy --target dev

# Run the full pipeline job
databricks bundle run pred_maint_pipeline --target dev
```

---

## Architecture Deep Dive

### Medallion Architecture

| Layer | Table | Description |
|-------|-------|-------------|
| Bronze | `main.predictive_maint.bronze_sensor_events` | Raw events, never modified |
| Silver | `main.predictive_maint.silver_sensor_features` | Cleaned + enriched with rolling features |
| Gold | `main.predictive_maint.gold_predictions` | ML predictions + risk classifications |

### Streaming Design

- **Auto Loader** (`cloudFiles`) discovers new JSON files incrementally without listing all files.
- **`trigger(availableNow=True)`** processes all pending data and stops — ideal for scheduled jobs.
- **`foreachBatch`** is used in the Silver and Gold layers to apply arbitrary pandas/sklearn
  transformations that don't fit pure Spark streaming operators.
- **Checkpointing** guarantees exactly-once delivery end-to-end.

### Machine Learning

The **Random Forest classifier** is chosen for its:
- Interpretability (feature importances)
- Robustness to noisy sensor data
- Out-of-the-box handling of class imbalance via `class_weight="balanced"`

Features fed to the model:

| Feature | Rationale |
|---------|-----------|
| Raw sensor readings | Instantaneous signal |
| 10-reading rolling avg / max | Captures trend direction |
| Rate of change (lag-1 delta) | Detects rapid deterioration |
| Power / RPM ratio | Efficiency anomaly indicator |
| Rule-based anomaly score | Domain-knowledge signal |

### Risk Levels

| Risk Level | P(failure within 6h) | Action |
|------------|----------------------|--------|
| LOW        | < 25 %               | Normal operation |
| MEDIUM     | 25 – 50 %            | Schedule inspection |
| HIGH       | 50 – 75 %            | Proactive maintenance |
| CRITICAL   | > 75 %               | Immediate intervention |

---

## Extending This Solution

- **Replace the generator** with a real Kafka / Event Hubs / Kinesis source by changing
  `readStream.format("cloudFiles")` to `readStream.format("kafka")` in notebook 03.
- **Add more features** (FFT of vibration signal, CUSUM change detection) in notebook 04.
- **Swap the model** for XGBoost, LightGBM, or a Databricks AutoML run in notebook 05.
- **Connect to alerting** (PagerDuty, Slack, ServiceNow) from the Gold table via Databricks
  Workflows or a Databricks SQL alert.

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

*Developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code) — Anthropic's AI-powered coding assistant.*

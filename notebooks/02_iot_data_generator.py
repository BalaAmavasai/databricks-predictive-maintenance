# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — IoT Data Generator
# MAGIC
# MAGIC **Predictive Maintenance on Databricks**
# MAGIC > Developed by **Bala Amavasai** using [Claude Code](https://claude.ai/code)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook simulates a **factory floor** with multiple machines, each equipped with IoT sensors.
# MAGIC It continuously writes JSON event files to a cloud storage path, mimicking a real IoT ingest pipeline
# MAGIC (e.g. Azure Event Hubs → ADLS, AWS Kinesis → S3, or GCP Pub/Sub → GCS).
# MAGIC
# MAGIC ### Machines simulated
# MAGIC | Machine ID | Type              | Normal operating range |
# MAGIC |------------|-------------------|------------------------|
# MAGIC | M001       | CNC Mill          | Temp 55–75 °C, Vib 0.5–2 mm/s |
# MAGIC | M002       | Hydraulic Press   | Temp 40–60 °C, Vib 0.3–1.5 mm/s |
# MAGIC | M003       | Industrial Robot  | Temp 45–65 °C, Vib 0.2–1.2 mm/s |
# MAGIC | M004       | Conveyor Belt     | Temp 30–50 °C, Vib 0.1–0.8 mm/s |
# MAGIC | M005       | Pump Station      | Temp 50–70 °C, Vib 0.4–1.8 mm/s |
# MAGIC
# MAGIC ### Failure modes injected
# MAGIC - **Overheating** — temperature ramps above threshold
# MAGIC - **Bearing wear** — vibration increases gradually over time
# MAGIC - **Pressure surge** — sudden spike in hydraulic pressure
# MAGIC - **Speed drift** — rotation RPM deviates outside nominal band

# COMMAND ----------

# MAGIC %run ./01_setup_and_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Imports & parameters

# COMMAND ----------

import json
import math
import random
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

dbutils.widgets.text("num_batches",    "0",   "Batches to generate (0 = infinite)")
dbutils.widgets.text("events_per_batch", "50", "Events per batch")
dbutils.widgets.text("batch_interval_s", "5",  "Seconds between batches")

NUM_BATCHES       = int(dbutils.widgets.get("num_batches"))
EVENTS_PER_BATCH  = int(dbutils.widgets.get("events_per_batch"))
BATCH_INTERVAL_S  = float(dbutils.widgets.get("batch_interval_s"))

RAW_PATH = f"{DATA_ROOT}/raw_events"
print(f"Writing events to: {RAW_PATH}")
print(f"Batches: {'infinite' if NUM_BATCHES == 0 else NUM_BATCHES}, "
      f"{EVENTS_PER_BATCH} events/batch, {BATCH_INTERVAL_S}s interval")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Machine profile definitions

# COMMAND ----------

MACHINES = {
    "M001": {
        "type": "CNC Mill",
        "temp_nominal":  (55.0, 75.0),
        "vib_nominal":   (0.5,  2.0),
        "press_nominal": (4.0,  6.0),
        "rpm_nominal":   (2800, 3200),
        "power_nominal": (8.0,  12.0),
    },
    "M002": {
        "type": "Hydraulic Press",
        "temp_nominal":  (40.0, 60.0),
        "vib_nominal":   (0.3,  1.5),
        "press_nominal": (80.0, 120.0),
        "rpm_nominal":   (1400, 1600),
        "power_nominal": (15.0, 22.0),
    },
    "M003": {
        "type": "Industrial Robot",
        "temp_nominal":  (45.0, 65.0),
        "vib_nominal":   (0.2,  1.2),
        "press_nominal": (3.0,  5.0),
        "rpm_nominal":   (500,  1500),
        "power_nominal": (4.0,  7.0),
    },
    "M004": {
        "type": "Conveyor Belt",
        "temp_nominal":  (30.0, 50.0),
        "vib_nominal":   (0.1,  0.8),
        "press_nominal": (1.0,  2.0),
        "rpm_nominal":   (200,  400),
        "power_nominal": (2.0,  5.0),
    },
    "M005": {
        "type": "Pump Station",
        "temp_nominal":  (50.0, 70.0),
        "vib_nominal":   (0.4,  1.8),
        "press_nominal": (8.0,  12.0),
        "rpm_nominal":   (1750, 1850),
        "power_nominal": (5.0,  9.0),
    },
}

# Degradation state per machine (persists across batches within this run)
degradation_state = {mid: {"factor": 0.0, "failure_mode": None, "ttf_hours": random.uniform(48, 200)}
                     for mid in MACHINES}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Event generation logic

# COMMAND ----------

def _normal_reading(low, high, noise_pct=0.03):
    """Return a reading in [low, high] with small Gaussian noise."""
    mid   = (low + high) / 2.0
    sigma = (high - low) * noise_pct
    return float(np.clip(np.random.normal(mid, sigma), low * 0.95, high * 1.05))


def _apply_degradation(value, factor, direction="up", scale=0.3):
    """Shift a sensor value based on degradation factor (0..1)."""
    delta = value * scale * factor
    return value + delta if direction == "up" else value - delta


def generate_event(machine_id: str, ts: datetime) -> dict:
    """
    Generate a single sensor reading for `machine_id` at time `ts`.
    Injects realistic degradation patterns as TTF approaches zero.
    """
    profile = MACHINES[machine_id]
    state   = degradation_state[machine_id]

    # Advance TTF
    state["ttf_hours"] -= BATCH_INTERVAL_S / 3600.0
    if state["ttf_hours"] < 0:
        state["ttf_hours"] = random.uniform(48, 200)
        state["factor"]    = 0.0
        state["failure_mode"] = None

    # Degradation ramps up in the last 24 hours before failure
    hours_left = state["ttf_hours"]
    if hours_left < 24:
        state["factor"] = 1.0 - (hours_left / 24.0)
        if state["failure_mode"] is None:
            state["failure_mode"] = random.choice(
                ["overheating", "bearing_wear", "pressure_surge", "speed_drift"]
            )
    else:
        state["factor"] = 0.0

    factor = state["factor"]
    mode   = state["failure_mode"]

    # --- Nominal readings ---
    temp   = _normal_reading(*profile["temp_nominal"])
    vib    = _normal_reading(*profile["vib_nominal"])
    press  = _normal_reading(*profile["press_nominal"])
    rpm    = _normal_reading(*profile["rpm_nominal"])
    power  = _normal_reading(*profile["power_nominal"])

    # --- Apply failure mode ---
    if factor > 0.0:
        if mode == "overheating":
            temp  = _apply_degradation(temp,  factor, "up",   scale=0.5)
            power = _apply_degradation(power, factor, "up",   scale=0.2)
        elif mode == "bearing_wear":
            vib   = _apply_degradation(vib,   factor, "up",   scale=1.5)
            temp  = _apply_degradation(temp,  factor, "up",   scale=0.2)
        elif mode == "pressure_surge":
            press = _apply_degradation(press, factor, "up",   scale=0.8)
            power = _apply_degradation(power, factor, "up",   scale=0.3)
        elif mode == "speed_drift":
            rpm   = _apply_degradation(rpm,   factor, "down", scale=0.3)
            power = _apply_degradation(power, factor, "up",   scale=0.15)

    # Failure label: 1 if failure expected within next 6 hours
    will_fail = 1 if hours_left < 6 else 0

    return {
        "event_id":       str(uuid.uuid4()),
        "machine_id":     machine_id,
        "machine_type":   profile["type"],
        "event_time":     ts.isoformat(),
        "temperature_c":  round(temp,  2),
        "vibration_mm_s": round(vib,   3),
        "pressure_bar":   round(press, 2),
        "rotation_rpm":   round(rpm,   1),
        "power_kw":       round(power, 2),
        "ttf_hours":      round(max(hours_left, 0), 2),
        "failure_mode":   mode or "none",
        "will_fail_6h":   will_fail,
    }

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Batch writer

# COMMAND ----------

def write_batch(batch_index: int):
    """Generate `EVENTS_PER_BATCH` events and write them as a JSON-lines file."""
    ts_now = datetime.now(timezone.utc)
    events = []
    for _ in range(EVENTS_PER_BATCH):
        mid = random.choice(list(MACHINES.keys()))
        # Spread timestamps across the batch window
        jitter_s = random.uniform(0, BATCH_INTERVAL_S)
        ts_event = ts_now.replace(microsecond=0)
        events.append(generate_event(mid, ts_event))

    # Write as newline-delimited JSON
    filename = f"{RAW_PATH}/batch_{batch_index:06d}_{int(ts_now.timestamp())}.json"
    content  = "\n".join(json.dumps(e) for e in events)
    dbutils.fs.put(filename, content, overwrite=True)

    failures = sum(e["will_fail_6h"] for e in events)
    print(f"[Batch {batch_index:04d}] {len(events)} events written → {filename.split('/')[-1]} "
          f"| failures-within-6h: {failures}")
    return len(events)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Generate initial historical data (1,000 events)
# MAGIC
# MAGIC This gives the ML model enough history for training.

# COMMAND ----------

print("=== Generating historical seed data ===")
total = 0
for i in range(20):   # 20 batches × 50 events = 1,000 events
    total += write_batch(i)
    time.sleep(0.1)   # small pause so file mod times differ
print(f"\nSeed data done — {total} events written to {RAW_PATH}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Optional: continuous streaming simulation
# MAGIC
# MAGIC Set `num_batches` widget to **0** to run forever, or a positive integer for a fixed number.
# MAGIC
# MAGIC > **Note:** In a Databricks Job, pair this with the streaming notebooks so the data generator
# MAGIC > and the streaming reader run simultaneously as separate tasks.

# COMMAND ----------

if NUM_BATCHES != 0:
    print(f"=== Generating {NUM_BATCHES} additional streaming batches ===")
    batch_start = 20
    for i in range(NUM_BATCHES):
        write_batch(batch_start + i)
        if i < NUM_BATCHES - 1:
            time.sleep(BATCH_INTERVAL_S)
    print("Done.")
else:
    print("num_batches = 0  →  streaming mode skipped (run as a background job task if needed).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Done
# MAGIC
# MAGIC Proceed to **`03_bronze_streaming_ingestion`** to ingest these files into the Bronze Delta table.

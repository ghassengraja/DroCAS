#!/usr/bin/env python3
"""
Consume and log change-detection alerts from the DroCAS edge inference worker.
"""

import os
import sys
import json
import time

from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common.config import PROJECT_ROOT, KAFKA_BROKER
from scripts.common.kafka_compat import load_kafka_clients

# --- Directory & Kafka Configuration ---
BASE_DIR = str(PROJECT_ROOT)
TOPIC_ANOMALY = os.environ.get("TOPIC_ANOMALY", "anomaly")
LOG_FILE = os.path.join(BASE_DIR, "results", "cloud_anomalies.log")

def main():
    global KAFKA_BROKER, LOG_FILE
    import argparse
    parser = argparse.ArgumentParser(description="Cloud anomaly alert monitor")
    parser.add_argument("--broker", default=KAFKA_BROKER)
    parser.add_argument("--log-file", default=LOG_FILE)
    args = parser.parse_args()
    KAFKA_BROKER, LOG_FILE = args.broker, args.log_file
    os.makedirs(os.path.dirname(os.path.abspath(LOG_FILE)), exist_ok=True)
    KafkaConsumer, _ = load_kafka_clients()
    print("=" * 70)
    print("DroCAS change-detection alert monitor")
    print("=" * 70)
    print(f"📡 Target Kafka Broker: {KAFKA_BROKER}")
    print(f"🚨 Listening to Kafka Topic: '{TOPIC_ANOMALY}'")
    print(f"📝 Anomaly Alert Log: {LOG_FILE}")
    print("=" * 70)

    consumer = KafkaConsumer(
        TOPIC_ANOMALY,
        bootstrap_servers=[KAFKA_BROKER],
        value_deserializer=lambda m: json.loads(m.decode('utf-8')),
        auto_offset_reset='latest',
        group_id='cloud-geospatial-anomaly-monitor'
    )

    print("🟢 Connected to Kafka broker! Waiting for airborne anomaly alerts...\n")

    alert_count = 0
    try:
        for msg in consumer:
            data = msg.value
            frame_id = data.get("id", "N/A")
            delta_change = data.get("delta_change", 0.0)
            change_pct = data.get("change_pct", delta_change * 100.0)
            ts = data.get("timestamp", int(time.time() * 1000))
            # The edge sends epoch milliseconds. Accept older alerts in seconds.
            timestamp_seconds = ts / 1000 if ts >= 1e11 else ts
            readable_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp_seconds))

            alert_count += 1
            banner = (
                f"\n🚨 [ALERT #{alert_count:03d}] "
                f"Frame #{frame_id:03d} | "
                f"Change Ratio: {delta_change:.4f} ({change_pct:.2f}%) | "
                f"Time: {readable_time}"
            )
            print("!" * 70)
            print(banner)
            print("!" * 70)

            # Persist to log file
            log_entry = {
                "alert_id": alert_count,
                "frame_id": frame_id,
                "delta_change": delta_change,
                "change_pct": change_pct,
                "timestamp": ts,
                "time_str": readable_time
            }
            with open(LOG_FILE, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

    except KeyboardInterrupt:
        print("\n🛑 Cloud Anomaly Surveillance Monitor terminated by user.")
    finally:
        consumer.close()

if __name__ == "__main__":
    main()

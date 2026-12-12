#!/usr/bin/env python3
"""
UAV Telemetry Simulator & Synchronized Kafka Producer
Streams real DJI drone flight telemetry to Kafka topic 'uav' with microsecond precision timestamps.
NO IMAGE DATA is transmitted — only lightweight telemetry (<200 bytes) paired with a sequential integer 'id'.
"""

import os
import sys
import glob
import json
import time

from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common.config import PROJECT_ROOT, KAFKA_BROKER
from scripts.common.kafka_compat import load_kafka_clients
from scripts.common.telemetry import parse_dji_exif

# --- Kafka Configuration ---
BASE_DIR = str(PROJECT_ROOT)
TOPIC_UAV = os.environ.get("TOPIC_UAV", "uav")
TOPIC_ACK = os.environ.get("TOPIC_ACK", "pipeline_ack")
CLOSED_LOOP = os.environ.get("CLOSED_LOOP", "true").lower() in ("true", "1", "yes")
ACK_TIMEOUT = float(os.environ.get("ACK_TIMEOUT", "45.0"))  # Seconds to wait for pipeline ACK before fallback
STREAM_INTERVAL = float(os.environ.get("STREAM_INTERVAL", "0.0" if CLOSED_LOOP else "0.5"))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "30"))  # Benchmark first 30 flight frames

# --- Dataset Paths ---
MIX_DIR = os.environ.get("MIX_DIR", os.path.join(BASE_DIR, "data", "MIX"))


def delivery_report(err, msg, msg_id, send_duration_ms):
    if err is not None:
        print(f"❌ Delivery failed for ID #{msg_id}: {err}")
    else:
        print(f"✅ [ID #{msg_id:03d}] Telemetry Dispatched -> topic '{msg.topic}' (Uplink ACK: {send_duration_ms:.2f}ms)")

def main():
    global KAFKA_BROKER, MIX_DIR, MAX_FRAMES
    import argparse
    parser = argparse.ArgumentParser(description="DroCAS telemetry-only UAV producer")
    parser.add_argument("--broker", default=KAFKA_BROKER)
    parser.add_argument("--mix-dir", default=MIX_DIR)
    parser.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative (0 means all frames)")
    KAFKA_BROKER, MIX_DIR, MAX_FRAMES = args.broker, args.mix_dir, args.max_frames
    KafkaConsumer, KafkaProducer = load_kafka_clients()
    print("=" * 75)
    print("🚁 DROCAS UAV TELEMETRY STREAMER (Live Benchmark Mode)")
    print("=" * 75)
    print(f"📡 Target Kafka Broker: {KAFKA_BROKER}")
    print(f"📬 Telemetry Topic: '{TOPIC_UAV}'")
    if CLOSED_LOOP:
        print(f"🔄 Closed-Loop Mode: ACTIVE (Synchronizing via topic '{TOPIC_ACK}', Timeout: {ACK_TIMEOUT}s)")
    else:
        print(f"⏱️ Open-Loop Mode: Interval {STREAM_INTERVAL * 1000:.0f} ms ({1.0 / STREAM_INTERVAL if STREAM_INTERVAL > 0 else 0:.1f} Hz)")
    print(f"📂 Scanning Drone Frames in: {MIX_DIR}")

    images = sorted(glob.glob(os.path.join(MIX_DIR, "*.JPG")) + glob.glob(os.path.join(MIX_DIR, "*.jpg")))
    if not images:
        print(f"⚠️ No images found in {MIX_DIR}. Using mock trajectory.")
        images = [f"mock_frame_{i:04d}.jpg" for i in range(1, 87)]

    if MAX_FRAMES > 0 and len(images) > MAX_FRAMES:
        images = images[:MAX_FRAMES]

    print(f"Streaming {len(images)} flight frames. Connecting to Kafka...")

    producer = KafkaProducer(
        bootstrap_servers=[KAFKA_BROKER],
        value_serializer=lambda v: json.dumps(v).encode('utf-8'),
        acks='all',
        retries=5
    )

    ack_consumer = None
    ack_dispatcher = None
    if CLOSED_LOOP:
        ack_consumer = KafkaConsumer(
            TOPIC_ACK,
            bootstrap_servers=[KAFKA_BROKER],
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            auto_offset_reset='latest',
            enable_auto_commit=True,
            group_id=f"drocas-producer-ack-{int(time.time())}"
        )
        from scripts.common.kafka_response import ResponseDispatcher
        ack_dispatcher = ResponseDispatcher(ack_consumer)
        ack_dispatcher.start()  # Resolve latest position before publishing frame 1.

    print("🚀 Connected to Kafka! Streaming real-time drone flight telemetry...")

    total_frames = len(images)
    try:
        for seq_id, img_path in enumerate(images, start=1):
            telemetry = parse_dji_exif(img_path, seq_id=seq_id, total_frames=total_frames, fallback="operational")

            t_send = time.time()
            t_send_ns = time.perf_counter_ns()
            # Payload: ONLY integer id + coordinates + high-res timestamp (<200 bytes).
            message = {
                "id": seq_id,
                "lat": round(telemetry["lat"], 7),
                "lon": round(telemetry["lon"], 7),
                "height": round(telemetry["height"], 2),
                "omega": round(telemetry["omega"], 2),
                "kappa": round(telemetry["kappa"], 2),
                "phi1": round(telemetry["phi1"], 2),
                "timestamp": int(t_send * 1000),
                "t_uav_send": t_send
            }

            t0_flush = time.perf_counter()
            pending = ack_dispatcher.register(seq_id) if ack_dispatcher is not None else None
            future = producer.send(TOPIC_UAV, value=message)
            delivered = future.get(timeout=10)
            send_ms = (time.perf_counter() - t0_flush) * 1000.0

            delivery_report(None, delivered, seq_id, send_ms)

            if CLOSED_LOOP and ack_consumer is not None:
                print(f"⏳ [ID #{seq_id:03d}] Awaiting pipeline ACK from Jetson edge worker...")
                remaining = max(0, ACK_TIMEOUT - (time.perf_counter_ns() - t_send_ns) / 1e9)
                try:
                    if not pending.event.wait(remaining) or pending.payload is None:
                        raise TimeoutError(f"Pipeline ACK timed out for frame {seq_id}")
                    if pending.payload.get("status") != "COMPLETED":
                        raise RuntimeError("Edge worker did not complete the frame")
                    total_cycle_ms = (pending.received_ns - t_send_ns) / 1e6
                    reported_ms = pending.payload.get("total_loop_ms")
                    print(f"✅ [ID #{seq_id:03d}] ACK RTT (client monotonic): {total_cycle_ms:.2f}ms; edge ACK-enqueue diagnostic: {reported_ms}\n")
                finally:
                    ack_dispatcher.remove(seq_id)

                if STREAM_INTERVAL > 0:
                    time.sleep(STREAM_INTERVAL)
            else:
                if STREAM_INTERVAL > 0:
                    time.sleep(STREAM_INTERVAL)

    except KeyboardInterrupt:
        print("\nStopping UAV flight stream...")
    finally:
        print("\n🏁 Flight stream finished. Closing connections...")
        producer.close()
        if ack_dispatcher is not None:
            ack_dispatcher.close()

if __name__ == "__main__":
    main()

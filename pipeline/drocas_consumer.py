#!/usr/bin/env python3
"""DroCAS edge inference; required alerts/ACKs precede bounded diagnostics."""
import argparse
import base64
import csv
import glob
import io
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common.background import BackgroundWorker
from scripts.common.config import PROJECT_ROOT, KAFKA_BROKER, CHECKPOINT_PATH, RESULTS_DIR
from scripts.common.kafka_compat import load_kafka_clients
from scripts.common.model_runtime import load_model, tensor_from_pil

TOPIC_CROP = os.environ.get("TOPIC_CROP", "croped_sat")
TOPIC_ANOMALY = os.environ.get("TOPIC_ANOMALY", "anomaly")
TOPIC_ACK = os.environ.get("TOPIC_ACK", "pipeline_ack")
ANOMALY_THRESHOLD = float(os.environ.get("ANOMALY_THRESHOLD", "0.5"))
UAV_DIR = os.environ.get("UAV_DIR", str(PROJECT_ROOT / "data/MIX"))
CSV_HEADER = [
    "measurement_kind", "pipeline_scope", "frame_id", "uplink_ms_unavailable",
    "proj_ms", "hbase_ms", "crop_ms", "downlink_ms_unavailable", "decode_ms", "pair_ms",
    "infer_ms", "alert_ms", "total_loop_ms", "actual_tiles", "ref_level", "downsample_factor",
    "network_total_ms", "local_processing_ms", "ack_publish_ms", "local_ack_complete_ms",
    "loop_boundary", "network_clock_basis",
]


class RunningStats:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def add(self, value):
        if value is None or not math.isfinite(value):
            return
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)

    def result(self):
        return {"count": self.n, "mean": self.mean if self.n else None,
                "std": math.sqrt(max(0, self.m2 / self.n)) if self.n else None}


def create_composite_display(sat, optical, mask, frame_id, latency_ms, change_pct):
    import cv2
    sat_bgr = cv2.cvtColor(np.array(sat), cv2.COLOR_RGB2BGR)
    uav_bgr = cv2.cvtColor(np.array(optical), cv2.COLOR_RGB2BGR)
    overlay = uav_bgr.copy()
    overlay[mask > 128] = (0, 0, 255)
    composite = np.hstack([sat_bgr, uav_bgr, overlay])
    cv2.putText(composite, f"Frame {frame_id} | {latency_ms:.1f} ms | change {change_pct:.2f}%",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1, cv2.LINE_AA)
    return composite


class EdgeDiagnostics:
    """Owned exclusively by the background thread; persistent CSV and O(1) stats."""
    def __init__(self, directory, save_images=False):
        self.directory = Path(directory)
        self.save_images = save_images
        self.file = self.writer = None
        self.stats = {key: RunningStats() for key in CSV_HEADER if key.endswith("_ms")}
        self.count = 0

    def write(self, item):
        row = item["row"]
        if self.file is None:
            self.file = (self.directory / "latency_decomposition.csv").open("w", newline="")
            self.writer = csv.DictWriter(self.file, fieldnames=CSV_HEADER)
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()
        self.count += 1
        for name, stats in self.stats.items():
            stats.add(row.get(name))
        if self.save_images:
            import cv2
            mask = item["mask"].cpu().numpy().astype(np.uint8) * 255
            composite = create_composite_display(item["satellite"], item["optical"], mask,
                                                 row["frame_id"], row["total_loop_ms"] or 0,
                                                 item["change_pct"])
            for suffix, pixels in (("mask", mask), ("composite", composite)):
                if not cv2.imwrite(str(self.directory / f"frame_{row['frame_id']:04d}_{suffix}.png"), pixels):
                    raise OSError("Failed to save diagnostic image")
        if self.count % 20 == 0:
            self.save_summary()

    def save_summary(self):
        result = {"total_frames": self.count, "measurement_kind": "empirical",
                  "pipeline_scope": "full_pipeline", "network_clock_basis": "cross_host_wall_clock",
                  "loop_boundary": "ack_enqueue; producer-measured ACK RTT is authoritative",
                  "diagnostics_in_completion_path": False, "save_images": self.save_images,
                  "timings": {key: stats.result() for key, stats in self.stats.items()}}
        path = self.directory / "latency_benchmark_summary.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def close(self):
        try:
            self.save_summary()
        finally:
            if self.file is not None:
                self.file.close()


def process_edge_frame(data, local_images, model, device, producer, diagnostics, *,
                       save_images=False, publish_timeout=60):
    import torch
    received_ns, received_wall = time.perf_counter_ns(), time.time()
    frame_id = int(data.get("spark_id", data.get("id", 0)))
    if not 1 <= frame_id <= len(local_images):
        raise ValueError("No matching local UAV image; refusing placeholder inference")
    if data.get("has_coverage") is not True:
        raise ValueError("Reference crop has no valid coverage")
    t0 = time.perf_counter_ns()
    with Image.open(io.BytesIO(base64.b64decode(data["sat_image"], validate=True))) as image:
        if image.size != (256, 256):
            raise ValueError("Reference crop must be 256x256")
        satellite = image.convert("RGB")
    decode_ms = (time.perf_counter_ns() - t0) / 1e6
    t0 = time.perf_counter_ns()
    with Image.open(local_images[frame_id - 1]) as image:
        optical = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    satellite_tensor = tensor_from_pil(satellite, device)
    optical_tensor = tensor_from_pil(optical, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    pair_ms = (time.perf_counter_ns() - t0) / 1e6
    t0 = time.perf_counter_ns()
    with torch.inference_mode():
        mask = (torch.sigmoid(model(satellite_tensor, optical_tensor)) > .5).squeeze()
        delta_change = float(mask.sum().item() / mask.numel())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter_ns() - t0) / 1e6
    change_pct = delta_change * 100
    t0 = time.perf_counter_ns()
    # Preserve the existing operational alert condition.
    ratio = ANOMALY_THRESHOLD if ANOMALY_THRESHOLD <= 1 else ANOMALY_THRESHOLD / 100
    if delta_change > ratio or change_pct > ANOMALY_THRESHOLD:
        producer.send(TOPIC_ANOMALY, {"id": frame_id, "delta_change": round(delta_change, 4),
                                     "change_pct": round(change_pct, 2), "alert": True,
                                     "timestamp": int(time.time() * 1000)}).get(timeout=publish_timeout)
    alert_ms = (time.perf_counter_ns() - t0) / 1e6
    ack_started_ns = time.perf_counter_ns()
    sent = float(data.get("t_uav_send", 0) or 0)
    if sent > 1e11:
        sent /= 1000
    network_total = ((received_wall - sent) * 1000 - data["t_cloud_total_ms"]) if sent > 0 else None
    local_processing_ms = (ack_started_ns - received_ns) / 1e6
    total_loop_ms = (received_wall - sent) * 1000 + local_processing_ms if sent > 0 else None
    ack = {"id": frame_id, "spark_id": frame_id, "status": "COMPLETED",
           "total_loop_ms": total_loop_ms, "local_processing_ms": local_processing_ms,
           "loop_boundary": "ack_enqueue", "infer_ms": infer_ms, "timestamp": int(time.time() * 1000)}
    # All required output is acknowledged before optional diagnostics are queued.
    producer.send(TOPIC_ACK, ack).get(timeout=publish_timeout)
    ack_complete_ns = time.perf_counter_ns()
    row = dict.fromkeys(CSV_HEADER)
    row.update(measurement_kind="empirical", pipeline_scope="full_pipeline", frame_id=frame_id,
               proj_ms=data.get("t_proj_ms"), hbase_ms=data.get("t_hbase_ms"), crop_ms=data.get("t_crop_ms"),
               decode_ms=decode_ms, pair_ms=pair_ms, infer_ms=infer_ms, alert_ms=alert_ms,
               total_loop_ms=total_loop_ms, actual_tiles=data.get("actual_tiles", data.get("tile_count")),
               ref_level=data.get("ref_level"), downsample_factor=data.get("downsample_factor"),
               network_total_ms=network_total, local_processing_ms=local_processing_ms,
               ack_publish_ms=(ack_complete_ns - ack_started_ns) / 1e6,
               local_ack_complete_ms=(ack_complete_ns - received_ns) / 1e6,
               loop_boundary="ack_enqueue", network_clock_basis="cross_host_wall_clock")
    diagnostics.submit({"row": row, "mask": mask.detach() if save_images else None,
                        "satellite": satellite if save_images else None,
                        "optical": optical if save_images else None, "change_pct": change_pct})
    return row


def ready_records(consumer):
    """Announce actual assignment/positions and retain the first polled input."""
    ready = False
    while True:
        batch = consumer.poll(timeout_ms=1000, max_records=1)
        if not ready and consumer.assignment():
            for partition in consumer.assignment():
                consumer.position(partition)
            ready = True
            print("Edge consumer assigned and positioned; ready for requests", flush=True)
        for records in batch.values():
            yield from records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default=KAFKA_BROKER)
    parser.add_argument("--mix-dir", default=UAV_DIR)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    parser.add_argument("--save-images", action="store_true", help="Optional background mask/composite saving")
    parser.add_argument("--diagnostics-queue-size", type=int, default=16,
                        help="Bounded diagnostics capacity; overflow fails explicitly after ACK")
    parser.add_argument("--max-frames", type=int, default=0, help="0 runs until interrupted")
    args = parser.parse_args(argv)
    if args.diagnostics_queue_size < 1 or args.max_frames < 0:
        parser.error("Queue size must be positive and max-frames non-negative")
    images = sorted(glob.glob(str(Path(args.mix_dir) / "*.JPG")) + glob.glob(str(Path(args.mix_dir) / "*.jpg")))
    if not images:
        raise FileNotFoundError("No local UAV frames for real inference")
    model, device = load_model(args.checkpoint)
    KafkaConsumer, KafkaProducer = load_kafka_clients()
    directory = Path(args.output_dir) / "drocas_edge" / str(time.time_ns())
    directory.mkdir(parents=True, exist_ok=False)
    writer = EdgeDiagnostics(directory, args.save_images)
    diagnostics = BackgroundWorker(writer.write, capacity=args.diagnostics_queue_size, on_close=writer.close)
    producer = KafkaProducer(bootstrap_servers=args.broker,
                             value_serializer=lambda value: json.dumps(value, allow_nan=False).encode("utf8"))
    consumer = KafkaConsumer(TOPIC_CROP, bootstrap_servers=args.broker,
                             group_id="jetson-edge-inference", enable_auto_commit=False,
                             auto_offset_reset="latest", max_poll_records=1,
                             max_partition_fetch_bytes=10485760,
                             value_deserializer=lambda value: json.loads(value.decode("utf8")))
    processed = 0
    try:
        for message in ready_records(consumer):
            process_edge_frame(message.value, images, model, device, producer, diagnostics,
                               save_images=args.save_images)
            consumer.commit()
            processed += 1
            if args.max_frames and processed >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            diagnostics.close()
        finally:
            consumer.close()
            producer.close(timeout=10)
    print(f"Edge diagnostics saved to {directory}")


if __name__ == "__main__":
    main()

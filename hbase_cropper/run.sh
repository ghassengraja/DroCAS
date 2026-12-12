#!/bin/bash
# ==============================================================================
# DroCAS Standalone HBase Cropper Service Launcher (Zero Spark Jobs)
# ==============================================================================
set -e

echo "================================================================="
echo "🚀 Launching Standalone GeoTrellis HBase Collection Cropper..."
echo "================================================================="
echo "Kafka:        ${KAFKA_BROKERS:-kafka-0.kafka.drocas.svc.cluster.local:9092}"
echo "Input Topic:  ${INPUT_TOPIC:-uav}"
echo "Output Topic: ${OUTPUT_TOPIC:-croped_sat}"
echo "ZooKeeper:    ${ZK_QUORUM:-zookeeper.drocas.svc.cluster.local}:2181"
echo "Attr Table:   ${HBASE_ATTR_TABLE:-attri}"
echo "Pyramid:      ${PYRAMID_LAYER_NAME:-satellite_pyramid}"
echo "Mode:         ${RESOLUTION_MODE:-auto}"
echo "Workers:      ${CROPPER_WORKERS:-2} (bounded; no tile cache)"
echo "================================================================="

# Check if pre-compiled fat JAR exists
JAR_PATH="${CROPPER_JAR:-/datapc/jars/drocas-standalone-cropper-assembly-0.1.0.jar}"

if [ -f "$JAR_PATH" ]; then
  echo "📦 Found compiled fat JAR at $JAR_PATH. Launching with Java..."
  exec java -Xms512M -Xmx4G \
    -XX:+UseG1GC -XX:MaxGCPauseMillis=20 \
    -cp "$JAR_PATH" \
    drocas.cropper.StandaloneCloudCropper
else
  echo "Missing standalone JAR: $JAR_PATH. Build hbase_cropper with sbt assembly." >&2
  exit 1
fi

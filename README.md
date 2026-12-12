# DroCAS

Run from the project root with `kubectl` pointed at your cluster.

## Deploy the base

Prepare `/data/DroCAS/data` and `/data/DroCAS/data/namenode` on the storage host. Keep hostPath consumers on that host or provide shared mounts. StatefulSets need a default storage provisioner or matching PVs.

```sh
kubectl apply -k k8s
```

For cloud deployment from a single file, generate the Git-ignored bundle and pass it to the deploy job.

```sh
kubectl kustomize k8s > k8s/drocas.rendered.yaml && mv k8s/drocas.rendered.yaml k8s/drocas.yaml
```

External Kafka clients need `kafka-external-config` in `drocas` with a reachable `advertised-host` and TCP 9093 routed to the broker.

## Ingest the reference

Put the source GeoTIFF at `data/SAT/ref_transparent_mosaic_group1.tif`.

```sh
uv init --bare --name drocas
uv add numpy rasterio
uv run python scripts/prepare_pyramid.py
```

Copy zooms 1–4 (factors 16, 8, 4, 2) from `data/SAT/pyramid/` to `/data/DroCAS/data/SAT/pyramid/` on the storage host.

```sh
pod=$(kubectl -n drocas get pods -l app=spark-master --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
kubectl -n drocas cp scripts/ingest_pyramid.scala "$pod:/tmp/ingest_pyramid.scala" &&
  kubectl -n drocas exec -it "$pod" -- /spark/bin/spark-shell --master 'local[*]' --driver-memory 8G -i /tmp/ingest_pyramid.scala
```

In Scala, confirm all results are true with `(1 to 4).map(z => store.layerExists(geotrellis.store.LayerId("satellite_pyramid", z)))`, then type `:quit`.

## Deploy the cropper

Set your sensor width, sensor height, and optical focal length in millimetres in [the cropper manifest](k8s/cropper-standalone.yaml). Use JDK 8 and sbt in the same terminal as ingestion.

```sh
jar=drocas-standalone-cropper-assembly-0.1.0.jar
(cd hbase_retrieval && sbt assembly) &&
  kubectl -n drocas exec "$pod" -- mkdir -p /datapc/jars &&
  kubectl -n drocas cp "hbase_retrieval/target/scala-2.12/$jar" "$pod:/datapc/jars/$jar" &&
  kubectl apply -f k8s/cropper-standalone.yaml
```

## Run the edge pipeline

Set `KAFKA_BROKER` in each terminal. Supply GPS-tagged JPEGs in `data/MIX/`, weights at `checkpoints/encoder_decoder.pth`, and ExifTool.

On the edge machine, run `uv add kafka-python six numpy pillow`. Add PyTorch with `uv add torch` on supported platforms. On Jetson, add the wheel that matches your Python and JetPack versions with `uv add`. [NVIDIA's Jetson PyTorch guide](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)

```sh
# Start the worker first.
uv run python pipeline/drocas_consumer.py

# In a second terminal, wait for Kafka assignment before sending a frame.
uv run python pipeline/telemetry_producer.py --max-frames 1
```

Verify a crop with `has_coverage: true` on `croped_sat` and a matching `COMPLETED` ACK on `pipeline_ack`. To log alerts on the cloud host, run `uv add kafka-python six` once, then `uv run python pipeline/anomaly_consumer.py`.

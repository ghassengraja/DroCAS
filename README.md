# DroCAS

Run the commands below from the project root. `k8s/` contains the cluster manifests, `scripts/` prepares and ingests reference imagery, and `hbase_cropper/` builds the online Java cropper. Spark is used only for offline ingestion.

## 1. Deploy the base

The static volumes use `/data/DroCAS/data` and its `namenode/` subdirectory on the storage host. Keep pods on the prepared node or mount the same storage on every eligible node. 

With `kubectl` configured for your cluster, run `kubectl apply -k k8s` and verify PVC bindings and service health. For cloud deployments that consume a single file, generate the deployment job as `drocas.yaml`:

```sh
kubectl kustomize k8s > k8s/drocas.rendered.yaml && mv k8s/drocas.rendered.yaml k8s/drocas.yaml
```

The equivalent cloud apply command is `kubectl apply -f k8s/drocas.yaml` from this checkout. For external Kafka clients, first create the `drocas` namespace, provision ConfigMap `kafka-external-config` with key `advertised-host`, and route TCP 9093 to the broker node.

## 2. Prepare the four reference levels

Supply your source mosaic at `data/SAT/ref_transparent_mosaic_group1.tif` under the project root. On the machine holding the mosaic, run the preparation script with `uv`.

```sh
uv run --no-project --with numpy --with rasterio python scripts/prepare_pyramid.py
```

The script exports the full pyramid under `data/SAT/pyramid/`. Spark needs four of those files for the default ingestion.

| Zoom | File |
| --- | --- |
| 1 | `level_1_factor_16.tif` |
| 2 | `level_2_factor_8.tif` |
| 3 | `level_3_factor_4.tif` |
| 4 | `level_4_factor_2.tif` |

Place them in `/data/DroCAS/data/SAT/pyramid/` on the storage host. If the checkout is already at `/data/DroCAS` on that host, the script writes there directly. Skip preparation if all four input files are already in place.

## 3. Ingest into HBase

From a shell with cluster access, select the running Spark master and run the included Scala script. It ingests zooms 1–4 by default.

```sh
pod=$(kubectl -n drocas get pods -l app=spark-master --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
kubectl -n drocas cp scripts/ingest_pyramid.scala "$pod:/tmp/ingest_pyramid.scala" &&
  kubectl -n drocas exec -it "$pod" -- /spark/bin/spark-shell \
    --master 'local[*]' --driver-memory 8G -i /tmp/ingest_pyramid.scala
```

At the Scala prompt, check that all four layers exist. Confirm every result is `true`, then type `:quit`. Ingestion skips existing layers by default.

```scala
(1 to 4).map(z => z -> store.layerExists(geotrellis.store.LayerId("satellite_pyramid", z)))
```

For a custom set, put `env PYRAMID_ZOOMS=0,5` before `/spark/bin/spark-shell`, substituting the zooms you need.

## 4. Build and deploy the cropper

Set your camera's intrinsics in [k8s/cropper-standalone.yaml](k8s/cropper-standalone.yaml) before deploying. Replace the reference-camera values with the measurements for your capture mode, all in millimetres.

| Setting | Use |
| --- | --- |
| `CAMERA_SENSOR_WIDTH_MM` | Active sensor width |
| `CAMERA_SENSOR_HEIGHT_MM` | Active sensor height |
| `CAMERA_FOCAL_LENGTH_MM` | Actual optical focal length |

The cropper uses these values to size the ground footprint. It logs them at startup and requires finite, positive numbers.

With JDK 8 and sbt available locally, build the assembly and copy it through the Spark pod to the shared `/datapc/jars/` directory:

```sh
jar=drocas-standalone-cropper-assembly-0.1.0.jar
(cd hbase_cropper && sbt assembly) &&
  kubectl -n drocas exec "$pod" -- mkdir -p /datapc/jars &&
  kubectl -n drocas cp "hbase_cropper/target/scala-2.12/$jar" "$pod:/datapc/jars/$jar"
```

After the copy succeeds, run `kubectl apply -f k8s/cropper-standalone.yaml`. The online cropper serves fixed zoom 1. Verify the rollout with `kubectl -n drocas rollout status deployment/drocas-standalone-cropper`. To test end to end, send a valid request on `uav` and check for its response on `croped_sat` (intentional spelling).



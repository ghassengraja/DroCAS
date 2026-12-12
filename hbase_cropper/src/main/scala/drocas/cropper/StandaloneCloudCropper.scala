package drocas.cropper

import geotrellis.raster._
import geotrellis.layer._
import geotrellis.store._
import geotrellis.store.hbase._
import geotrellis.vector.Extent
import geotrellis.proj4.{LatLng, CRS, Transform}
import org.apache.hadoop.hbase.HBaseConfiguration
import org.apache.kafka.clients.consumer.{KafkaConsumer, ConsumerConfig, ConsumerRecord, ConsumerRebalanceListener, OffsetAndMetadata}
import org.apache.kafka.clients.producer.{KafkaProducer, ProducerConfig, ProducerRecord}
import org.apache.kafka.common.{TopicPartition}
import org.apache.kafka.common.errors.WakeupException
import org.apache.kafka.common.serialization.{StringDeserializer, StringSerializer}
import spray.json._
import DefaultJsonProtocol._
import java.io.ByteArrayOutputStream
import java.awt.image.BufferedImage
import javax.imageio.ImageIO
import java.util.{Properties, Collection}
import java.util.concurrent.{Callable, Executors, ExecutorCompletionService, Future, TimeUnit}
import java.util.concurrent.atomic.AtomicBoolean
import java.time.Duration
import scala.collection.JavaConverters._
import scala.util.control.NonFatal

// Telemetry JSON model
case class DroneTelemetry(
  id: Long,
  lat: Double,
  lon: Double,
  height: Double,
  omega: Double,
  kappa: Double,
  phi1: Double,
  timestamp: Option[Long],
  t_uav_send: Option[Double]
)

object DroneTelemetryJsonProtocol extends DefaultJsonProtocol {
  implicit object DroneTelemetryJsonFormat extends RootJsonFormat[DroneTelemetry] {
    def write(p: DroneTelemetry) = JsObject(
      "id" -> JsNumber(p.id),
      "lat" -> JsNumber(p.lat),
      "lon" -> JsNumber(p.lon),
      "height" -> JsNumber(p.height),
      "omega" -> JsNumber(p.omega),
      "kappa" -> JsNumber(p.kappa),
      "phi1" -> JsNumber(p.phi1),
      "timestamp" -> JsNumber(p.timestamp.getOrElse(System.currentTimeMillis())),
      "t_uav_send" -> JsNumber(p.t_uav_send.getOrElse(System.currentTimeMillis() / 1000.0))
    )

    def read(value: JsValue): DroneTelemetry = {
      val obj = value.asJsObject
      val fields = obj.fields
      val id = fields.get("spark_id").orElse(fields.get("id")).orElse(fields.get("num")).map {
        case JsNumber(n) => n.toLong
        case JsString(s) => s.toLong
        case _ => deserializationError("Telemetry ID must be an integer")
      }.getOrElse(deserializationError("Telemetry ID is required"))

      val lat = fields.get("lat").map(_.convertTo[Double]).getOrElse(0.0)
      val lon = fields.get("lon").map(_.convertTo[Double]).getOrElse(0.0)
      val height = fields.get("height").orElse(fields.get("alt")).map(_.convertTo[Double]).getOrElse(100.0)
      val omega = fields.get("omega").orElse(fields.get("pitch")).map(_.convertTo[Double]).getOrElse(-90.0)
      val kappa = fields.get("kappa").orElse(fields.get("roll")).map(_.convertTo[Double]).getOrElse(0.0)
      val phi1 = fields.get("phi1").orElse(fields.get("yaw")).map(_.convertTo[Double]).getOrElse(0.0)
      val ts = fields.get("timestamp").filter(_ != JsNull).map(_.convertTo[Long])
      val tSend = fields.get("t_uav_send").filter(_ != JsNull).map(_.convertTo[Double])

      DroneTelemetry(id, lat, lon, height, omega, kappa, phi1, ts, tSend)
    }
  }
}

import DroneTelemetryJsonProtocol._

object StandaloneCloudCropper {

  // Defaults for the reference camera
  val SENSOR_WIDTH_MM = 6.4
  val SENSOR_HEIGHT_MM = 4.8
  val FOCAL_LENGTH_MM = 4.4
  val OUT_WIDTH = 256
  val OUT_HEIGHT = 256

  private def cameraParameter(name: String, default: Double): Double = {
    val raw = scala.sys.env.getOrElse(name, default.toString)
    scala.util.Try(raw.trim.toDouble).toOption
      .filter(value => java.lang.Double.isFinite(value) && value > 0)
      .getOrElse(throw new IllegalArgumentException(s"$name must be a finite positive number in millimetres"))
  }

  // Shared with the JVM/Python parity probe; pixel centres and alpha semantics
  // are explicit, and interpolation allocates no per-pixel arrays.
  def samplePatch(bands: Array[Array[Int]], cols: Int, rows: Int,
      extent: Extent, coverage: Extent, centerX: Double, centerY: Double,
      groundW: Double, groundH: Double, yaw: Double,
      outWidth: Int = OUT_WIDTH, outHeight: Int = OUT_HEIGHT): (BufferedImage, Int) = {
    val img = new BufferedImage(outWidth, outHeight, BufferedImage.TYPE_INT_RGB)
    val resX = extent.width / cols
    val resY = extent.height / rows
    val cosYaw = math.cos(math.toRadians(yaw))
    val sinYaw = math.sin(math.toRadians(yaw))
    var validPixels = 0
    var r = 0
    while (r < outHeight) {
      var c = 0
      while (c < outWidth) {
        val xc = ((c + 0.5) / outWidth - 0.5) * groundW
        val yc = (0.5 - (r + 0.5) / outHeight) * groundH
        val mapX = centerX + xc * cosYaw + yc * sinYaw
        val mapY = centerY - xc * sinYaw + yc * cosYaw
        val px = (mapX - extent.xmin) / resX - 0.5
        val py = (extent.ymax - mapY) / resY - 0.5
        if (px >= 0 && px <= cols - 1 && py >= 0 && py <= rows - 1 && coverage.contains(mapX, mapY)) {
          val x0 = px.toInt
          val y0 = py.toInt
          val x1 = math.min(x0 + 1, cols - 1)
          val y1 = math.min(y0 + 1, rows - 1)
          val fx = px - x0
          val fy = py - y0
          val i00 = y0 * cols + x0
          val i10 = y0 * cols + x1
          val i01 = y1 * cols + x0
          val i11 = y1 * cols + x1
          def alpha(i: Int): Double = if (bands.length >= 4) bands(3)(i) / 255.0 else 1.0
          val w00 = (1 - fx) * (1 - fy) * alpha(i00)
          val w10 = fx * (1 - fy) * alpha(i10)
          val w01 = (1 - fx) * fy * alpha(i01)
          val w11 = fx * fy * alpha(i11)
          val a = w00 + w10 + w01 + w11
          if (a > 128.0 / 255.0) {
            def channel(b: Int): Int = {
              val band = bands(math.min(b, bands.length - 1))
              val value = (w00 * band(i00) + w10 * band(i10) + w01 * band(i01) + w11 * band(i11)) / a
              math.min(255, math.max(0, value.round.toInt))
            }
            img.setRGB(c, r, (channel(0) << 16) | (channel(1) << 8) | channel(2))
            validPixels += 1
          }
        }
        c += 1
      }
      r += 1
    }
    (img, validPixels)
  }

  case class StitchedReference(bands: Array[Array[Int]], cols: Int, rows: Int, extent: Extent)

  /** Bulk copy the exact Int values produced by Tile.get, including NoData. */
  def stitchTiles(tiles: Seq[(SpatialKey, MultibandTile)],
      metadata: TileLayerMetadata[SpatialKey]): StitchedReference = {
    require(tiles.nonEmpty, "Cannot stitch an empty tile collection")
    require(tiles.forall { case (_, tile) => tile.cols == 256 && tile.rows == 256 },
      "Invalid HBase grid: re-ingest the reference pyramid before cropping")
    val numBands = tiles.head._2.bandCount
    require(tiles.forall(_._2.bandCount == numBands), "Inconsistent tile band count")
    val colMin = tiles.map(_._1.col).min
    val colMax = tiles.map(_._1.col).max
    val rowMin = tiles.map(_._1.row).min
    val rowMax = tiles.map(_._1.row).max
    val cols = (colMax - colMin + 1) * 256
    val rows = (rowMax - rowMin + 1) * 256
    val mapTransform = metadata.layout.mapTransform
    val lowerLeft = mapTransform.keyToExtent(SpatialKey(colMin, rowMax))
    val upperRight = mapTransform.keyToExtent(SpatialKey(colMax, rowMin))
    val bands = Array.fill(numBands)(new Array[Int](cols * rows))
    tiles.foreach { case (key, tile) =>
      val colOff = (key.col - colMin) * 256
      val rowOff = (key.row - rowMin) * 256
      var b = 0
      while (b < numBands) {
        val source = tile.band(b).toArray()
        var r = 0
        while (r < 256) {
          System.arraycopy(source, r * 256, bands(b), (rowOff + r) * cols + colOff, 256)
          r += 1
        }
        b += 1
      }
    }
    StitchedReference(bands, cols, rows, Extent(lowerLeft.xmin, lowerLeft.ymin, upperRight.xmax, upperRight.ymax))
  }

  def main(args: Array[String]): Unit = {
    println("=================================================================")
    println("🚀 STARTING STANDALONE GEOTRELLIS HBASE CLOUD CROPPER (NO SPARK)")
    println("=================================================================")

    // Environment Configuration
    val kafkaBootstrap = scala.sys.env.getOrElse("KAFKA_BROKERS", "kafka-0.kafka.drocas.svc.cluster.local:9092")
    val inputTopic = scala.sys.env.getOrElse("INPUT_TOPIC", "uav")
    val outputTopic = scala.sys.env.getOrElse("OUTPUT_TOPIC", "croped_sat")
    val groupId = scala.sys.env.getOrElse("KAFKA_GROUP_ID", "drocas-standalone-cropper-group")

    val zkQuorum = scala.sys.env.getOrElse("ZK_QUORUM", "zookeeper.drocas.svc.cluster.local")
    val zkPort = scala.sys.env.getOrElse("ZK_PORT", "2181")
    val hbaseAttrTable = scala.sys.env.getOrElse("HBASE_ATTR_TABLE", "attri")
    val pyramidLayerName = scala.sys.env.getOrElse("PYRAMID_LAYER_NAME", "satellite_pyramid")
    val legacyLayerName = scala.sys.env.getOrElse("LEGACY_LAYER_NAME", "satellite")
    val resolutionMode = scala.sys.env.getOrElse("RESOLUTION_MODE", "auto").toLowerCase
    val fixedZoomEnv = scala.sys.env.get("FIXED_ZOOM").map(_.toInt)
    val sensorWidthMm = cameraParameter("CAMERA_SENSOR_WIDTH_MM", SENSOR_WIDTH_MM)
    val sensorHeightMm = cameraParameter("CAMERA_SENSOR_HEIGHT_MM", SENSOR_HEIGHT_MM)
    val focalLengthMm = cameraParameter("CAMERA_FOCAL_LENGTH_MM", FOCAL_LENGTH_MM)

    println(s"📡 Kafka Bootstrap: $kafkaBootstrap")
    println(s"📥 Input Topic: '$inputTopic' | 📤 Output Topic: '$outputTopic'")
    println(s"🗄️ HBase ZooKeeper: $zkQuorum:$zkPort | Attr Table: '$hbaseAttrTable'")
    println(s"🎯 Layer: '$pyramidLayerName' | Mode: $resolutionMode")
    println(s"Camera sensor: $sensorWidthMm x $sensorHeightMm mm, focal length: $focalLengthMm mm")

    // 1. Initialize HBase Collection Reader
    val hbaseConf = HBaseConfiguration.create()
    hbaseConf.set("hbase.zookeeper.quorum", zkQuorum)
    hbaseConf.set("hbase.zookeeper.property.clientPort", zkPort)
    hbaseConf.set("zookeeper.session.timeout", "60000")
    hbaseConf.set("hbase.rpc.timeout", "60000")
    hbaseConf.set("hbase.client.retries.number", "5")

    val instance = new SharedHBaseInstance(geotrellis.store.hadoop.SerializableConfiguration(hbaseConf))
    try {
    val store = HBaseAttributeStore(instance, hbaseAttrTable)

    // 2. Discover and Cache Pyramid Layer Metadata
    println("[*] Discovering and caching available pyramid zoom levels...")
    val referenceEpsg = scala.sys.env.getOrElse("REFERENCE_EPSG", "32632").toInt
    require((32601 to 32660).contains(referenceEpsg) || (32701 to 32760).contains(referenceEpsg),
      "Reference must use a WGS84 UTM grid in metres")
    val utmCrs = CRS.fromEpsgCode(referenceEpsg)
    // Per-thread readers avoid sharing GeoTrellis attribute-store mutable state.
    // Only the HBase Connection is shared; every query still reads its tiles.
    val readers = new ThreadLocal[HBaseCollectionLayerReader] {
      override def initialValue(): HBaseCollectionLayerReader =
        HBaseCollectionLayerReader(HBaseAttributeStore(instance, hbaseAttrTable))
    }
    val projections = new ThreadLocal[(Double, Double) => (Double, Double)] {
      override def initialValue(): (Double, Double) => (Double, Double) = Transform(LatLng, utmCrs)
    }
    val workerCount = scala.sys.env.getOrElse("CROPPER_WORKERS", "2").toInt
    require(workerCount >= 1 && workerCount <= 32, "CROPPER_WORKERS must be in 1..32")

    // Fingerprint the actually executing assembly once, outside request timings.
    val artifactFile = new java.io.File(getClass.getProtectionDomain.getCodeSource.getLocation.toURI)
    val artifactSha256: Option[String] = if (artifactFile.isFile) {
      val digest = java.security.MessageDigest.getInstance("SHA-256")
      val stream = new java.io.FileInputStream(artifactFile)
      try {
        val buffer = new Array[Byte](1024 * 1024)
        var count = stream.read(buffer)
        while (count >= 0) {
          if (count > 0) digest.update(buffer, 0, count)
          count = stream.read(buffer)
        }
      } finally stream.close()
      Some(digest.digest().map(b => f"${b & 0xff}%02x").mkString)
    } else None

    // Check available zooms in pyramid layer
    val pyramidZooms = (0 to 5).flatMap { z =>
      val lid = LayerId(pyramidLayerName, z)
      try {
        if (store.layerExists(lid)) {
          val md = store.readMetadata[TileLayerMetadata[SpatialKey]](lid)
          val avgSpacing = math.max(md.layout.cellSize.width, md.layout.cellSize.height)
          require(md.layout.tileLayout.tileCols == 256 && md.layout.tileLayout.tileRows == 256,
            "Pyramid must have 256x256 tiles")
          println(f"    Zoom $z: Spacing ${avgSpacing}%.5f m/px, Grid: ${md.layout.tileLayout.layoutCols}x${md.layout.tileLayout.layoutRows} tiles")
          Some((z, (lid, md, avgSpacing)))
        } else None
      } catch {
        case _: Exception => None
      }
    }.toMap

    // Fallback: Check legacy layer LayerId("satellite", 0)
    val legacyLayerId = LayerId(legacyLayerName, 0)
    val legacyFallback: Option[(LayerId, TileLayerMetadata[SpatialKey], Double)] = try {
      if (store.layerExists(legacyLayerId)) {
        val md = store.readMetadata[TileLayerMetadata[SpatialKey]](legacyLayerId)
        val avgSpacing = math.max(md.layout.cellSize.width, md.layout.cellSize.height)
        println(f"    Legacy fallback layer '$legacyLayerName'/0 found: Spacing ${avgSpacing}%.5f m/px")
        Some((legacyLayerId, md, avgSpacing))
      } else None
    } catch {
      case _: Exception => None
    }

    if (pyramidZooms.isEmpty && legacyFallback.isEmpty) {
      throw new RuntimeException(s"Neither pyramid layer '$pyramidLayerName' nor legacy layer '$legacyLayerName' found in HBase table '$hbaseAttrTable'!")
    }

    require(Set("auto", "native", "fixed").contains(resolutionMode), "Invalid RESOLUTION_MODE")
    if (resolutionMode == "fixed") {
      require(fixedZoomEnv.exists(pyramidZooms.contains), "FIXED_ZOOM is missing or unavailable")
    }
    val usePyramid = pyramidZooms.nonEmpty
    val activeMetadata = if (usePyramid) pyramidZooms.values.toSeq else legacyFallback.toSeq
    require(activeMetadata.forall(_._2.crs == utmCrs), "Layer CRS does not match REFERENCE_EPSG")
    require(!usePyramid || pyramidZooms.size == 6 || resolutionMode == "fixed",
      "Auto/native mode requires all six zooms; a subset requires RESOLUTION_MODE=fixed and FIXED_ZOOM")
    println(s"[+] Metadata loaded. Using ${if (usePyramid) "pyramid layers" else "legacy layer fallback"}.")

    // 3. Kafka Consumer & Producer Setup
    val consumerProps = new Properties()
    consumerProps.put(ConsumerConfig.BOOTSTRAP_SERVERS_CONFIG, kafkaBootstrap)
    consumerProps.put(ConsumerConfig.GROUP_ID_CONFIG, groupId)
    consumerProps.put(ConsumerConfig.KEY_DESERIALIZER_CLASS_CONFIG, classOf[StringDeserializer].getName)
    consumerProps.put(ConsumerConfig.VALUE_DESERIALIZER_CLASS_CONFIG, classOf[StringDeserializer].getName)
    consumerProps.put(ConsumerConfig.AUTO_OFFSET_RESET_CONFIG, "latest")
    consumerProps.put(ConsumerConfig.ENABLE_AUTO_COMMIT_CONFIG, "false") // Synchronous explicit commit
    consumerProps.put(ConsumerConfig.MAX_POLL_RECORDS_CONFIG, "1") // Consumer-owned dispatch; at most workerCount tasks in flight

    val producerProps = new Properties()
    producerProps.put(ProducerConfig.BOOTSTRAP_SERVERS_CONFIG, kafkaBootstrap)
    producerProps.put(ProducerConfig.KEY_SERIALIZER_CLASS_CONFIG, classOf[StringSerializer].getName)
    producerProps.put(ProducerConfig.VALUE_SERIALIZER_CLASS_CONFIG, classOf[StringSerializer].getName)
    producerProps.put(ProducerConfig.ACKS_CONFIG, "1")
    producerProps.put(ProducerConfig.MAX_REQUEST_SIZE_CONFIG, "10485760")

    val consumer = new KafkaConsumer[String, String](consumerProps)
    val producer = new KafkaProducer[String, String](producerProps)

    val stop = new AtomicBoolean(false)
    val pool = Executors.newFixedThreadPool(workerCount)
    val completions = new ExecutorCompletionService[(TopicPartition, Long)](pool)
    val offsets = new ContiguousOffsets
    var inFlight = 0
    var rebalanceError: Option[RuntimeException] = None
    consumer.subscribe(java.util.Collections.singletonList(inputTopic), new ConsumerRebalanceListener {
      override def onPartitionsRevoked(partitions: Collection[TopicPartition]): Unit = {
        if (!stop.get() && inFlight != 0)
          rebalanceError = Some(new IllegalStateException("Partition revocation with work outstanding; restart without skipping offsets"))
        else offsets.revoke(partitions.asScala)
      }
      override def onPartitionsAssigned(partitions: Collection[TopicPartition]): Unit =
        println(s"Cropper partitions assigned; workers=$workerCount, no tile cache")
    })
    scala.sys.addShutdownHook {
      stop.set(true)
      consumer.wakeup()
    }

    def process(record: ConsumerRecord[String, String], receivedNs: Long, receivedWallMs: Long): (TopicPartition, Long) = {
      val t0_cloud = System.nanoTime()
      val workerQueueMs = (t0_cloud - receivedNs) / 1e6
      val tCloudStartMs = System.currentTimeMillis()
      val rawJson = record.value()
      val collectionReader = readers.get()
      val wgsToUtm = projections.get()
          val telemetry = rawJson.parseJson.convertTo[DroneTelemetry]
          val tUavSend = telemetry.t_uav_send.getOrElse(telemetry.timestamp.map(_ / 1000.0).getOrElse(tCloudStartMs / 1000.0))
          val tQueueMs = math.max(0.0, tCloudStartMs - record.timestamp().toDouble)

          // --- Step 1: Projection & Oriented Footprint ---
          val t0_proj = System.nanoTime()
          require(telemetry.height > 0 && !telemetry.height.isInfinity && !telemetry.height.isNaN, "Height must be finite and positive")
          val groundW = (telemetry.height * sensorWidthMm) / focalLengthMm
          val groundH = (telemetry.height * sensorHeightMm) / focalLengthMm
          val targetSpacing = math.min(groundW / OUT_WIDTH, groundH / OUT_HEIGHT)

          val (centerUtmX, centerUtmY) = wgsToUtm(telemetry.lon, telemetry.lat)
          val halfW = groundW / 2.0
          val halfH = groundH / 2.0
          val yawRad = math.toRadians(telemetry.phi1)
          val cosYaw = math.cos(yawRad)
          val sinYaw = math.sin(yawRad)

          // 4 corners of optical footprint
          val corners = Seq(
            (-halfW,  halfH),
            ( halfW,  halfH),
            ( halfW, -halfH),
            (-halfW, -halfH)
          ).map { case (xc, yc) =>
            val dx = xc * cosYaw + yc * sinYaw
            val dy = -xc * sinYaw + yc * cosYaw
            (centerUtmX + dx, centerUtmY + dy)
          }

          val minX = corners.map(_._1).min
          val maxX = corners.map(_._1).max
          val minY = corners.map(_._2).min
          val maxY = corners.map(_._2).max
          val footprintExtent = Extent(minX, minY, maxX, maxY)
          val t_proj_ms = (System.nanoTime() - t0_proj) / 1e6

          // --- Step 2: Resolution Selection ---
          val (selectedLayerId, selectedMetadata, selectedSpacing, selectedZoom, downsampleFactor) = if (usePyramid) {
            val sortedBySpacing = pyramidZooms.toSeq.sortBy(_._2._3) // finest to coarsest
            val chosenZoom = resolutionMode match {
              case "native" =>
                sortedBySpacing.head._1
              case "fixed" if fixedZoomEnv.isDefined && pyramidZooms.contains(fixedZoomEnv.get) =>
                fixedZoomEnv.get
              case _ => // "auto"
                val qualifying = sortedBySpacing.filter(_._2._3 <= targetSpacing)
                if (qualifying.nonEmpty) qualifying.last._1 else sortedBySpacing.head._1
            }
            val (lid, md, sp) = pyramidZooms(chosenZoom)
            val factor = 1 << (5 - chosenZoom) // nominal preparation factor; spacing is the actual grid spacing
            (lid, md, sp, chosenZoom, factor)
          } else {
            val (lid, md, sp) = legacyFallback.get
            (lid, md, sp, 0, 1)
          }

          // Include a two-cell halo for bilinear neighbours on tile boundaries.
          val readExtent = Extent(footprintExtent.xmin - 2 * selectedMetadata.layout.cellSize.width,
            footprintExtent.ymin - 2 * selectedMetadata.layout.cellSize.height,
            footprintExtent.xmax + 2 * selectedMetadata.layout.cellSize.width,
            footprintExtent.ymax + 2 * selectedMetadata.layout.cellSize.height)
          // Estimate intersecting tiles from layout
          val mapTransform = selectedMetadata.layout.mapTransform
          val queryBounds = mapTransform(readExtent)
          val estCols = math.max(0, queryBounds.colMax - queryBounds.colMin + 1)
          val estRows = math.max(0, queryBounds.rowMax - queryBounds.rowMin + 1)
          val estTiles = estCols * estRows

          // --- Step 3: Materialize HBase Tile Collection (Direct, No Spark) ---
          val t0_hbase = System.nanoTime()
          val tiles: Seq[(SpatialKey, MultibandTile)] = collectionReader
            .query[SpatialKey, MultibandTile, TileLayerMetadata[SpatialKey]](selectedLayerId)
            .where(Intersects(readExtent))
            .result
          val t_hbase_ms = (System.nanoTime() - t0_hbase) / 1e6
          val actualTiles = tiles.size.toLong

          // --- Step 4: Local Stitching and Affine Bilinear Resampling ---
          val t0_crop = System.nanoTime()
          val (base64Sat, validCount, t_stitch_ms, t_sample_ms, t_encode_ms) = if (tiles.nonEmpty) {
            val t0_stitch = System.nanoTime()
            val stitched = stitchTiles(tiles, selectedMetadata)
            val stitchedBands = stitched.bands
            val stitchedCols = stitched.cols
            val stitchedRows = stitched.rows
            val stitchedExtent = stitched.extent
            val stitchMs = (System.nanoTime() - t0_stitch) / 1e6

            // Affine bilinear sampling
            val t0_sample = System.nanoTime()
            val (img, validPixels) = samplePatch(stitchedBands, stitchedCols, stitchedRows,
              stitchedExtent, selectedMetadata.extent, centerUtmX, centerUtmY, groundW, groundH, telemetry.phi1)
            val sampleMs = (System.nanoTime() - t0_sample) / 1e6

            // Encode JPEG to Base64
            val t0_enc = System.nanoTime()
            val baos = new ByteArrayOutputStream()
            ImageIO.write(img, "JPEG", baos)
            val b64 = java.util.Base64.getEncoder.encodeToString(baos.toByteArray)
            baos.close()
            val encMs = (System.nanoTime() - t0_enc) / 1e6

            (b64, validPixels, stitchMs, sampleMs, encMs)
          } else {
            // No tiles returned for footprint
            val dummyImg = new BufferedImage(OUT_WIDTH, OUT_HEIGHT, BufferedImage.TYPE_INT_RGB)
            val baos = new ByteArrayOutputStream()
            ImageIO.write(dummyImg, "JPEG", baos)
            val b64 = java.util.Base64.getEncoder.encodeToString(baos.toByteArray)
            baos.close()
            (b64, 0, 0.0, 0.0, 0.0)
          }
          val t_crop_ms = (System.nanoTime() - t0_crop) / 1e6
          val t_cloud_total_ms = (System.nanoTime() - t0_cloud) / 1e6
          val tCloudSendNs = System.nanoTime()
          val tCloudSend = System.currentTimeMillis()

          // --- Step 5: Format Kafka Output Payload ---
          val outPayload = JsObject(
            "id" -> JsNumber(telemetry.id),
            "spark_id" -> JsNumber(telemetry.id),
            "sat_image" -> JsString(base64Sat),
            "t_uav_send" -> JsNumber(tUavSend),
            "t_proj_ms" -> JsNumber(BigDecimal(t_proj_ms).setScale(2, BigDecimal.RoundingMode.HALF_UP)),
            "t_hbase_ms" -> JsNumber(BigDecimal(t_hbase_ms).setScale(2, BigDecimal.RoundingMode.HALF_UP)),
            "t_crop_ms" -> JsNumber(BigDecimal(t_crop_ms).setScale(2, BigDecimal.RoundingMode.HALF_UP)),
            "t_cloud_total_ms" -> JsNumber(BigDecimal(t_cloud_total_ms).setScale(2, BigDecimal.RoundingMode.HALF_UP)),
            "t_cloud_send" -> JsNumber(tCloudSend),
            "server_received_epoch_ms" -> JsNumber(receivedWallMs),
            "server_elapsed_ms" -> JsNumber(BigDecimal((tCloudSendNs - receivedNs) / 1e6)),
            "server_publish_epoch_ms" -> JsNumber(tCloudSend),
            "worker_queue_ms" -> JsNumber(workerQueueMs),
            "queue_clock_basis" -> JsString("cross_host_createtime"),
            "t_queue_ms" -> JsNumber(BigDecimal(tQueueMs).setScale(2, BigDecimal.RoundingMode.HALF_UP)),
            "tile_count" -> JsNumber(actualTiles),
            // Diagnostic fields
            "ref_level" -> JsNumber(selectedZoom),
            "downsample_factor" -> JsNumber(downsampleFactor),
            "pixel_spacing" -> JsNumber(BigDecimal(selectedSpacing).setScale(5, BigDecimal.RoundingMode.HALF_UP)),
            "est_tiles" -> JsNumber(estTiles),
            "actual_tiles" -> JsNumber(actualTiles),
            "has_coverage" -> JsBoolean(validCount > 0),
            "valid_pixels" -> JsNumber(validCount),
            "reference_layer" -> JsString(selectedLayerId.name),
            "reference_epsg" -> JsNumber(referenceEpsg),
            "cropper_workers" -> JsNumber(workerCount),
            "cropper_artifact_sha256" -> artifactSha256.map[JsValue](JsString(_)).getOrElse(JsNull),
            "t_stitch_ms" -> JsNumber(BigDecimal(t_stitch_ms).setScale(2, BigDecimal.RoundingMode.HALF_UP)),
            "t_sample_ms" -> JsNumber(BigDecimal(t_sample_ms).setScale(2, BigDecimal.RoundingMode.HALF_UP)),
            "t_encode_ms" -> JsNumber(BigDecimal(t_encode_ms).setScale(2, BigDecimal.RoundingMode.HALF_UP))
          ).compactPrint

          // Publish response and block for ACK before committing consumer offset
          val pubRecord = new ProducerRecord[String, String](outputTopic, telemetry.id.toString, outPayload)
          producer.send(pubRecord).get(60, TimeUnit.SECONDS) // Wait for ACK
      (new TopicPartition(record.topic(), record.partition()), record.offset())
    }

    def complete(done: Future[(TopicPartition, Long)]): Unit = {
      val (partition, offset) = done.get() // Failure aborts before committing later work.
      offsets.complete(partition, offset)
      inFlight -= 1
    }

    try {
      while (!stop.get()) {
        rebalanceError.foreach(error => throw error)
        var done = completions.poll()
        while (done != null) {
          complete(done)
          done = completions.poll()
        }
        val commits = offsets.ready()
        if (commits.nonEmpty) {
          consumer.commitSync(commits.map { case (tp, offset) => tp -> new OffsetAndMetadata(offset) }.asJava)
        }
        if (inFlight < workerCount) {
          consumer.resume(consumer.assignment())
          val records = consumer.poll(Duration.ofMillis(25))
          rebalanceError.foreach(error => throw error)
          for (record <- records.asScala) {
            val partition = new TopicPartition(record.topic(), record.partition())
            offsets.register(partition, record.offset())
            val receivedNs = System.nanoTime()
            val receivedWallMs = System.currentTimeMillis()
            completions.submit(new Callable[(TopicPartition, Long)] {
              override def call(): (TopicPartition, Long) = process(record, receivedNs, receivedWallMs)
            })
            inFlight += 1
          }
        } else {
          consumer.pause(consumer.assignment())
          val unexpected = consumer.poll(Duration.ZERO)
          rebalanceError.foreach(error => throw error)
          require(unexpected.isEmpty, "Paused consumer returned unexpected records")
          val done = completions.poll(25, TimeUnit.MILLISECONDS)
          if (done != null) complete(done)
        }
      }
    } catch {
      case _: WakeupException if stop.get() => ()
    } finally {
      stop.set(true)
      pool.shutdownNow()
      try pool.awaitTermination(60, TimeUnit.SECONDS)
      finally {
        try producer.close(Duration.ofSeconds(10))
        finally consumer.close(Duration.ofSeconds(10))
      }
    }
    } finally instance.close
  }
}

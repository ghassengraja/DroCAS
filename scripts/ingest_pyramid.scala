import geotrellis.raster._
import geotrellis.spark._
import geotrellis.store.hbase._
import geotrellis.spark.store.hbase._
import geotrellis.layer._
import geotrellis.store.LayerId
import geotrellis.raster.io.geotiff._
import geotrellis.spark.tiling._
import geotrellis.vector.Extent
import geotrellis.store.index.ZCurveKeyIndexMethod
import org.apache.hadoop.hbase.HBaseConfiguration
import org.apache.spark.SparkContext
import spray.json._
import DefaultJsonProtocol._
import java.io.{File, PrintWriter}

println("=================================================================")
println("🚀 STARTING GEOTRELLIS REFERENCE IMAGE PYRAMID INGESTION TO HBASE")
println("=================================================================")

// Configuration from environment
val pyramidLayerName = sys.env.getOrElse("PYRAMID_LAYER_NAME", "satellite_pyramid")
val attrTable = sys.env.getOrElse("HBASE_ATTR_TABLE", "attri")
val layerTable = sys.env.getOrElse("HBASE_DATA_TABLE", "layer_data")
val zkQuorum = sys.env.getOrElse("ZK_QUORUM", "zookeeper.drocas.svc.cluster.local")
val zkPort = sys.env.getOrElse("ZK_PORT", "2181")
val allowOverwrite = sys.env.getOrElse("ALLOW_OVERWRITE", "false").toBoolean
val pyramidDir = sys.env.getOrElse("PYRAMID_DIR", "/datapc/SAT/pyramid")
val nativePath = sys.env.getOrElse("NATIVE_PATH", "/datapc/SAT/ref_transparent_mosaic_group1.tif")
require(pyramidLayerName != "satellite", "Pyramid ingestion must preserve satellite/0")

println(s"📍 Pyramid Layer Name: '$pyramidLayerName'")
println(s"📍 HBase Storage: Attribute Table='$attrTable', Data Table='$layerTable'")
println(s"📍 ZooKeeper: $zkQuorum:$zkPort")
println(s"📍 Pyramid Directory: $pyramidDir")

// Connect to HBase
val hbaseConfig = HBaseConfiguration.create()
hbaseConfig.set("hbase.zookeeper.quorum", zkQuorum)
hbaseConfig.set("hbase.zookeeper.property.clientPort", zkPort)
val instance = HBaseInstance(hbaseConfig)
val store = HBaseAttributeStore(instance, attrTable)
val writer = HBaseLayerWriter(store, layerTable)

// Define level hierarchy: (zoom, downsample_factor, label)
// Higher zoom = finer resolution (standard GeoTrellis convention)
val allLevels = Seq(
  (0, 32, "Factor 32 (~0.526 m/px)"),
  (1, 16, "Factor 16 (~0.263 m/px)"),
  (2, 8,  "Factor 8  (~0.132 m/px)"),
  (3, 4,  "Factor 4  (~0.066 m/px)"),
  (4, 2,  "Factor 2  (~0.033 m/px)"),
  (5, 1,  "Factor 1  (~0.016 m/px Native)")
)

// Default to four overview levels while preserving the pyramid's zoom numbering.
val requestedZooms = sys.env.getOrElse("PYRAMID_ZOOMS", "1,2,3,4").split(",").map(_.trim.toInt).toSet
require(requestedZooms.nonEmpty && requestedZooms.subsetOf(allLevels.map(_._1).toSet),
  "PYRAMID_ZOOMS must contain zooms from 0 to 5")
val levels = allLevels.filter { case (zoom, _, _) => requestedZooms.contains(zoom) }

val tileCols = 256
val tileRows = 256
val tGlobalStart = System.nanoTime()

levels.foreach { case (zoom, factor, label) =>
  val layerId = LayerId(pyramidLayerName, zoom)
  println("-----------------------------------------------------------------")
  println(s"📦 Processing Zoom Level $zoom: $label -> LayerId('$pyramidLayerName', $zoom)")

  val layerExists = store.layerExists(layerId)

  if (layerExists && !allowOverwrite) {
    println(s"⚠️ Layer '$pyramidLayerName' at zoom $zoom already exists in HBase. Skipping (set ALLOW_OVERWRITE=true to overwrite).")
  } else {
    // Find input file for this level
    val levelFile = new File(s"$pyramidDir/level_${zoom}_factor_${factor}.tif")
    val filePath = if (levelFile.exists()) {
      levelFile.getAbsolutePath
    } else if (factor == 1 && new File(nativePath).exists()) {
      nativePath
    } else {
      throw new RuntimeException(s"Reference image file for zoom $zoom (factor $factor) not found at: ${levelFile.getAbsolutePath} or $nativePath")
    }

    println(s"   Reading level GeoTIFF: $filePath")
    val tLvlStart = System.nanoTime()
    val geoTiffInfo = GeoTiffReader.readMultiband(filePath, streaming = true)

    val rasterCols = geoTiffInfo.tile.cols
    val rasterRows = geoTiffInfo.tile.rows
    val layoutCols = math.ceil(rasterCols.toDouble / tileCols).toInt
    val layoutRows = math.ceil(rasterRows.toDouble / tileRows).toInt
    val totalTiles = layoutCols * layoutRows

    // Pad the grid outward instead of squeezing ceil-rounded tiles into the
    // original extent. Keep source cell spacing and the upper-left origin.
    val sourceExtent = geoTiffInfo.extent
    val cellWidth = sourceExtent.width / rasterCols
    val cellHeight = sourceExtent.height / rasterRows
    val layoutExtent = Extent(sourceExtent.xmin,
      sourceExtent.ymax - layoutRows * tileRows * cellHeight,
      sourceExtent.xmin + layoutCols * tileCols * cellWidth, sourceExtent.ymax)
    val layout = LayoutDefinition(
      extent = layoutExtent,
      tileLayout = TileLayout(layoutCols, layoutRows, tileCols, tileRows)
    )

    val metadata = TileLayerMetadata(
      cellType = geoTiffInfo.tile.cellType,
      layout = layout,
      extent = geoTiffInfo.extent,
      crs = geoTiffInfo.crs,
      bounds = KeyBounds(SpatialKey(0,0), SpatialKey(layoutCols - 1, layoutRows - 1))
    )

    println(s"   Raster Dimensions: $rasterCols x $rasterRows pixels")
    println(s"   Tile Grid: $layoutCols cols x $layoutRows rows = $totalTiles tiles (256x256)")

    // Generate keys
    val keys = for {
      col <- 0 until layoutCols
      row <- 0 until layoutRows
    } yield SpatialKey(col, row)

    val numPartitions = math.min(16, math.max(4, sc.defaultParallelism))
    val keysRDD = sc.parallelize(keys, numPartitions)
    val mapTransform = layout.mapTransform

    val tileRDD = keysRDD.mapPartitions { iter =>
      val reader = GeoTiffReader.readMultiband(filePath, streaming = true)
      iter.map { key =>
        val col0 = key.col * tileCols
        val row0 = key.row * tileRows
        val width = math.min(tileCols, rasterCols - col0)
        val height = math.min(tileRows, rasterRows - row0)
        val cropped = reader.tile.crop(col0, row0, col0 + width - 1, row0 + height - 1)
        val bands = (0 until cropped.bandCount).map { b =>
          val padded = ArrayTile.empty(cropped.band(b).cellType, tileCols, tileRows)
          var r = 0
          while (r < height) {
            var c = 0
            while (c < width) {
              padded.set(c, r, cropped.band(b).get(c, r))
              c += 1
            }
            r += 1
          }
          padded: Tile
        }
        val tile: MultibandTile = ArrayMultibandTile(bands)
        (key, tile)
      }
    }

    val contextRDD: MultibandTileLayerRDD[SpatialKey] = ContextRDD(tileRDD, metadata)

    println(s"   Writing Zoom $zoom to HBase...")
    val tWriteStart = System.nanoTime()
    writer.write[SpatialKey, MultibandTile, TileLayerMetadata[SpatialKey]](
      layerId, contextRDD, ZCurveKeyIndexMethod
    )
    val tWriteEnd = System.nanoTime()
    val writeSec = (tWriteEnd - tWriteStart) / 1e9
    val lvlSec = (tWriteEnd - tLvlStart) / 1e9

    println(f"   ✅ Zoom $zoom indexed: $totalTiles tiles in $writeSec%.2f s (Total level time: $lvlSec%.2f s)")
  }
}

val totalTimeSec = (System.nanoTime() - tGlobalStart) / 1e9
println("=================================================================")
println(f"🎉 PYRAMID INGESTION COMPLETE! Total Duration: $totalTimeSec%.2f s")
println(s"Existing 'satellite/0' layer remains completely intact.")
println(s"New pyramid layer: '$pyramidLayerName' with requested zooms ${levels.map(_._1).mkString(",")}.")
println("=================================================================")

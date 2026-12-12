name := "drocas-standalone-cropper"
version := "0.1.0"
scalaVersion := "2.12.15"

val GeoTrellisVersion = "3.5.1"
val HBaseVersion = "2.2.6"
val KafkaVersion = "2.4.1"

resolvers ++= Seq(
  "LocationTech Releases" at "https://repo.locationtech.org/content/groups/releases/",
  Resolver.mavenCentral
)

libraryDependencies ++= Seq(
  "org.locationtech.geotrellis" %% "geotrellis-raster" % GeoTrellisVersion,
  "org.locationtech.geotrellis" %% "geotrellis-layer" % GeoTrellisVersion,
  "org.locationtech.geotrellis" %% "geotrellis-store" % GeoTrellisVersion,
  "org.locationtech.geotrellis" %% "geotrellis-hbase" % GeoTrellisVersion,
  "org.locationtech.geotrellis" %% "geotrellis-proj4" % GeoTrellisVersion,
  "org.apache.hbase" % "hbase-client" % HBaseVersion,
  "org.apache.hbase" % "hbase-common" % HBaseVersion,
  "org.apache.kafka" % "kafka-clients" % KafkaVersion,
  "io.spray" %% "spray-json" % "1.3.5"
)

Compile / mainClass := Some("drocas.cropper.StandaloneCloudCropper")

assembly / assemblyMergeStrategy := {
  case PathList("META-INF", "services", xs @ _*) => MergeStrategy.filterDistinctLines
  case PathList("META-INF", xs @ _*) => MergeStrategy.discard
  case "reference.conf" => MergeStrategy.concat
  case "application.conf" => MergeStrategy.concat
  case _ => MergeStrategy.first
}

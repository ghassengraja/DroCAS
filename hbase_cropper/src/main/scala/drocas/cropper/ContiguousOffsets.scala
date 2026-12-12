package drocas.cropper

import org.apache.kafka.common.TopicPartition
import scala.collection.mutable

/** Consumer-thread only; delivery order also handles gaps in Kafka offsets. */
class ContiguousOffsets {
  private val partitions = mutable.Map.empty[TopicPartition, mutable.LinkedHashMap[Long, Boolean]]
  def register(partition: TopicPartition, offset: Long): Unit = {
    val entries = partitions.getOrElseUpdate(partition, mutable.LinkedHashMap.empty[Long, Boolean])
    require(entries.isEmpty || entries.last._1 < offset, "Offsets must follow partition delivery order")
    entries(offset) = false
  }
  def complete(partition: TopicPartition, offset: Long): Unit = {
    require(partitions.get(partition).exists(_.contains(offset)), "Unknown in-flight offset")
    partitions(partition)(offset) = true
  }
  def ready(): Map[TopicPartition, Long] = {
    val commits = mutable.Map.empty[TopicPartition, Long]
    partitions.foreach { case (partition, entries) =>
      while (entries.headOption.exists(_._2)) {
        val offset = entries.head._1
        entries.remove(offset)
        commits(partition) = offset + 1
      }
    }
    commits.toMap
  }
  def revoke(revoked: Iterable[TopicPartition]): Unit = revoked.foreach(partitions.remove)
}

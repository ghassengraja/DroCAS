package drocas.cropper

import geotrellis.store.hadoop.SerializableConfiguration
import geotrellis.store.hbase.HBaseInstance
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.hbase.TableName
import org.apache.hadoop.hbase.client.{Admin, Connection, ConnectionFactory, Table}

/** One service-owned connection. Tables/admin handles belong to each operation.
  * This changes connection lifetime only: every tile query still reads HBase.
  */
class SharedHBaseInstance(conf: SerializableConfiguration,
    createConnection: Configuration => Connection = c => ConnectionFactory.createConnection(c))
    extends HBaseInstance(conf) {
  @transient private val serviceConnection = createConnection(hadoopConfiguration)
  @transient private var serviceAdmin: Admin = null
  override def getConnection: Connection = serviceConnection
  override def getAdmin: Admin = synchronized {
    if (serviceAdmin == null) serviceAdmin = serviceConnection.getAdmin
    serviceAdmin
  }
  override def withConnectionDo[T](block: Connection => T): T = block(serviceConnection)
  override def withTableConnectionDo[T](name: TableName)(block: Table => T): T = {
    val table = serviceConnection.getTable(name)
    try block(table) finally table.close()
  }
  override def withAdmin[T](block: Admin => T): T = withAdminDo(block)
  override def withAdminDo[T](block: Admin => T): T = {
    val admin = serviceConnection.getAdmin
    try block(admin) finally admin.close()
  }
  override def close: Unit = synchronized {
    try { if (serviceAdmin != null) serviceAdmin.close() }
    finally serviceConnection.close()
  }
}

"""Import the locked kafka-python 2.0.2 clients on Python 3.12 and later."""
import sys


def load_kafka_clients():
    import six
    # The old vendor copy imports six.moves through a loader removed in 3.12.
    sys.modules.setdefault("kafka.vendor.six", six)
    sys.modules.setdefault("kafka.vendor.six.moves", six.moves)
    from kafka import KafkaConsumer, KafkaProducer
    return KafkaConsumer, KafkaProducer

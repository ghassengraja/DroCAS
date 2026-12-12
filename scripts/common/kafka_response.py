"""Persistent response dispatcher with consumer startup and arrival timestamps."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class PendingResponse:
    event: threading.Event = field(default_factory=threading.Event)
    payload: dict | None = None
    received_ns: int | None = None
    received_wall: float | None = None
    value_bytes: int | None = None
    deserialize_ms: float | None = None


class ResponseDispatcher:
    """One consumer-owning thread timestamps arrivals before waking workers."""
    def __init__(self, consumer):
        self.consumer = consumer
        self.pending = {}
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.error = None
        self.duplicate_responses = 0
        self.unmatched_responses = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self, timeout=30):
        self.thread.start()
        if not self.ready.wait(timeout):
            self.close()
            raise TimeoutError("Response consumer did not establish its initial position")
        if self.error:
            self.close()
            raise RuntimeError("Response consumer startup failed") from self.error

    def register(self, request_id):
        pending = PendingResponse()
        with self.lock:
            if self.error:
                raise RuntimeError("Response dispatcher failed") from self.error
            if request_id in self.pending:
                raise ValueError("A request with this correlation ID is already pending")
            self.pending[request_id] = pending
        return pending

    def remove(self, request_id):
        with self.lock:
            self.pending.pop(request_id, None)

    def _run(self):
        try:
            while not self.stop.is_set():
                records = self.consumer.poll(timeout_ms=100)
                if not self.ready.is_set() and self.consumer.assignment():
                    # Resolve latest offsets before any request is sent.
                    for partition in self.consumer.assignment():
                        self.consumer.position(partition)
                    self.ready.set()
                for messages in records.values():
                    for message in messages:
                        received_ns, received_wall = time.perf_counter_ns(), time.time()
                        value = message.value
                        request_id = int(value.get("spark_id", value.get("id")))
                        with self.lock:
                            pending = self.pending.get(request_id)
                            if pending is None:
                                self.unmatched_responses += 1
                            elif pending.event.is_set():
                                self.duplicate_responses += 1
                            if pending and not pending.event.is_set():
                                pending.payload = value
                                pending.received_ns = received_ns
                                pending.received_wall = received_wall
                                size = getattr(message, "serialized_value_size", None)
                                pending.value_bytes = size if size is not None and size >= 0 else None
                                pending.deserialize_ms = getattr(value, "decode_ms", None)
                                pending.event.set()
        except Exception as error:
            self.error = error
            with self.lock:
                for pending in self.pending.values():
                    pending.event.set()
            self.ready.set()
        finally:
            self.consumer.close()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=35)
        if self.thread.is_alive():
            raise RuntimeError("Response consumer did not stop")

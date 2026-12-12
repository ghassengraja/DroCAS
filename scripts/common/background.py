"""Bounded optional work with explicit backpressure and error propagation."""
import queue
import threading


class BackgroundWorker:
    def __init__(self, callback, *, capacity=16, on_close=None):
        if capacity < 1:
            raise ValueError("Background queue capacity must be positive")
        self.callback, self.on_close = callback, on_close
        self.queue = queue.Queue(capacity)
        self.error = None
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="edge-diagnostics", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while True:
                item = self.queue.get()
                try:
                    if item is None:
                        break
                    if self.error is None:
                        self.callback(item)
                except Exception as error:
                    self.error = error
                finally:
                    self.queue.task_done()
        finally:
            if self.on_close is not None:
                try:
                    self.on_close()
                except Exception as error:
                    if self.error is None:
                        self.error = error

    def submit(self, item):
        if self.closed or self.error is not None:
            raise RuntimeError("Diagnostics worker stopped or failed") from self.error
        try:
            self.queue.put_nowait(item)
        except queue.Full as error:
            # Fail explicitly after ACK rather than silently lose measurements
            # or block the completion path waiting for optional disk writes.
            raise RuntimeError("Diagnostics queue full; increase capacity or disable image saving") from error

    def close(self):
        if not self.closed:
            self.closed = True
            self.queue.put(None)
            self.thread.join()
        if self.error is not None:
            raise RuntimeError("Background diagnostics failed") from self.error

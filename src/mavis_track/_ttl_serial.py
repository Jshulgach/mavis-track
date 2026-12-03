"""Record hardware-timestamped TTL edges from a USB serial bridge."""

import json
import threading
import time


class SerialTtlRecording:
    filename = "ttl_events.jsonl"

    def __init__(self, directory, port, stop):
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("Install pyserial to enable USB serial TTL recording") from exc
        self.port = port
        self._stop = stop
        self._lock = threading.Lock()
        self._status = {"edges": 0, "malformed": 0, "missing_sequences": 0,
                        "sequence_discontinuities": 0, "error": None}
        self._serial = serial.Serial(port, baudrate=115200, timeout=0.05)
        try:
            self._serial.reset_input_buffer()
            self._stream = (directory / self.filename).open("x", encoding="utf-8")
        except BaseException:
            self._serial.close()
            raise
        self._thread = threading.Thread(target=self._run, name="ttl-serial-recorder", daemon=True)

    def start(self):
        self._thread.start()

    def join(self):
        self._thread.join()

    def close(self):
        try:
            self._stream.close()
        finally:
            self._serial.close()

    def status(self):
        with self._lock:
            return {"port": self.port, "file": self.filename, **self._status}

    def _run(self):
        line = bytearray()
        previous = None
        remaining = None
        try:
            while True:
                if remaining is None and self._stop.is_set():
                    # Drain bytes already queued at stop, even if the bridge keeps streaming.
                    remaining = self._serial.in_waiting
                if remaining == 0:
                    break
                size = (self._serial.in_waiting or 1) if remaining is None else remaining
                chunk = self._serial.read(min(size, 4096))
                if remaining is not None:
                    remaining = remaining - len(chunk) if chunk else 0
                received = time.perf_counter()
                for byte in chunk:
                    if byte != 10:
                        if len(line) <= 128:
                            line.append(byte)
                        continue
                    try:
                        if len(line) > 128:
                            raise ValueError("TTL line too long")
                        tag, channel, edge, sequence, tick = line.strip().split(b",")
                        channel, sequence, tick = int(channel), int(sequence), int(tick)
                        if tag != b"TTL" or edge not in (b"R", b"F") or min(channel, sequence, tick) < 0:
                            raise ValueError("Invalid TTL event")
                    except ValueError:
                        with self._lock:
                            self._status["malformed"] += 1
                    else:
                        event = {
                            "channel": channel,
                            "edge": "rising" if edge == b"R" else "falling",
                            "sequence": sequence,
                            "device_timestamp_us": tick,
                            "host_received_monotonic": received,
                        }
                        self._stream.write(json.dumps(event) + "\n")
                        self._stream.flush()
                        with self._lock:
                            self._status["edges"] += 1
                            if previous is not None:
                                self._status["missing_sequences"] += max(0, sequence - previous - 1)
                                self._status["sequence_discontinuities"] += int(sequence <= previous)
                        previous = sequence
                    finally:
                        line.clear()
            if line:
                with self._lock:
                    self._status["malformed"] += 1
        except OSError as exc:
            with self._lock:
                self._status["error"] = str(exc)
        finally:
            try:
                self.close()
            except OSError as exc:
                with self._lock:
                    self._status["error"] = str(exc)

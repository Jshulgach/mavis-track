"""Send a recording event to configured UDP destinations."""
import json
import select
import socket
import time
from contextlib import ExitStack
from ipaddress import IPv4Address

DEFAULT_RECORDING_PORT = 5016
LOCALHOST = "127.0.0.1"
RECORDING_PROTOCOL = "recording-control-v1"
PREVIOUS_RECORDING_PROTOCOL = "mavis-recording"
PREVIOUS_PROTOCOL_REJECTION = "Expected a MAVIS recording trigger."
LEGACY_IMU_PROTOCOL = "mavis-imu-recording"
LEGACY_IMU_REJECTION = "Expected a MAVIS IMU recording request."
IMU_START_TIMEOUT = 20.


def parse_destinations(text):
    destinations = []
    for raw in text.split(","):
        value = raw.strip()
        if not value:
            continue
        host, separator, port = value.rpartition(":")
        try:
            address = str(IPv4Address(host.strip())) if separator else LOCALHOST
            number = int(port)
            if not 1 <= number <= 65535:
                raise ValueError
        except ValueError as error:
            raise ValueError(f"Invalid UDP destination {value!r}. Use a port or IPv4:port.") from error
        destination = address, number
        if destination not in destinations:
            destinations.append(destination)
    if not destinations:
        raise ValueError("Enter at least one UDP destination.")
    return tuple(destinations)


def send_recording_event(destinations, action, trial_id, trial_name, *, cancel=None):
    """Send to all destinations before waiting for acknowledgements."""
    def encode(protocol):
        return json.dumps({"protocol": protocol, "action": action,
                           "trial_id": trial_id, "trial_name": trial_name}).encode()

    payload = encode(RECORDING_PROTOCOL)
    fallbacks = {
        PREVIOUS_PROTOCOL_REJECTION: encode(PREVIOUS_RECORDING_PROTOCOL),
        LEGACY_IMU_REJECTION: encode(LEGACY_IMU_PROTOCOL),
    }
    negotiated = {}
    results = {}
    with ExitStack() as stack:
        pending = {}
        for destination in destinations:
            connection = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            try:
                connection.connect(destination)
                connection.setblocking(False)
            except OSError as error:
                results[destination] = {"ok": False, "error": str(error)}
                continue
            pending[connection] = destination
        expires = {}
        waiting = set()
        initial_deadline = time.monotonic() + 1.05
        while pending and not (cancel is not None and cancel.is_set()):
            now = time.monotonic()
            for connection, destination in tuple(pending.items()):
                if now >= expires.get(connection, initial_deadline):
                    results[destination] = {"ok": False, "error": (
                        "IMU did not confirm samples" if connection in waiting else "No acknowledgement")}
                    del pending[connection]
            for connection, destination in tuple(pending.items()):
                try:
                    connection.send(negotiated.get(connection, payload))
                except (ConnectionResetError, ConnectionRefusedError):
                    continue
                except OSError as error:
                    results[destination] = {"ok": False, "error": str(error)}
                    del pending[connection]
            deadline = time.monotonic() + 0.35
            while (pending and not (cancel is not None and cancel.is_set())
                   and (remaining := deadline - time.monotonic()) > 0):
                ready, _, _ = select.select(list(pending), [], [], remaining)
                for connection in ready:
                    try:
                        reply = json.loads(connection.recv(4096))
                    except (OSError, ValueError, RecursionError):
                        continue
                    if not isinstance(reply, dict) or reply.get("trial_id") != trial_id or reply.get("action") != action:
                        continue
                    if action == "start" and reply.get("pending") is True and not reply.get("ok"):
                        if connection not in waiting:
                            waiting.add(connection)
                            expires[connection] = time.monotonic() + IMU_START_TIMEOUT + 1.
                        continue
                    reply_error = reply.get("error")
                    fallback = (fallbacks.get(reply_error)
                                if isinstance(reply_error, str) and not reply.get("ok") else None)
                    if fallback is not None:
                        if connection not in negotiated:
                            negotiated[connection] = fallback
                            try:
                                connection.send(fallback)
                            except OSError:
                                pass  # Retry through the normal send loop.
                        continue
                    results[pending.pop(connection)] = reply
        for destination in pending.values():
            results[destination] = {"ok": False, "error": "No acknowledgement"}
    return results

import json
import socket
from contextlib import closing
from threading import Thread
from types import SimpleNamespace

from mavis_track._udp_record_trigger import send_recording_event


def test_udp_sender_retries_until_sample_confirmation():
    with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as server:
        server.bind(("127.0.0.1", 0))
        server.settimeout(2)
        attempts = []

        def receiver():
            for pending in (True, False):
                raw, peer = server.recvfrom(4096)
                request = json.loads(raw)
                attempts.append(request)
                server.sendto(json.dumps({"ok": not pending, "pending": pending,
                                          "trial_id": request["trial_id"],
                                          "action": request["action"]}).encode(), peer)

        worker = Thread(target=receiver)
        worker.start()
        destination = server.getsockname()
        result = send_recording_event((destination,), "start", "trial-id", "trial-directory")
        worker.join(timeout=2)
    assert result[destination]["ok"]
    assert len(attempts) == 2
    assert attempts[0] == attempts[1]


def test_gui_trigger_uses_shared_trial_directory_name(app, tmp_path, monkeypatch):
    from handtrack.applications._udp_record_trigger_qt import UdpRecordingTrigger

    trigger = UdpRecordingTrigger()
    trigger.enabled.setChecked(True)
    events = []
    monkeypatch.setattr(trigger, "submit", lambda action, target: events.append((action, target[2])))
    try:
        for relative in ("first/video", "second/video", "standalone_trial"):
            trigger.start(SimpleNamespace(directory=tmp_path / relative))
            trigger.stop()
        assert events == [("start", "first"), ("stop", "first"), ("start", "second"),
                          ("stop", "second"), ("start", "standalone_trial"), ("stop", "standalone_trial")]
    finally:
        trigger.shutdown()

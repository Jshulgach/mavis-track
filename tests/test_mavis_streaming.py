import json
import runpy
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from handtrack.io import broadcast


def test_myoarm_bridge_keeps_forwarding_after_idle_and_closes_on_ctrl_c(monkeypatch, capsys):
    receiver, sender = MagicMock(), MagicMock()
    packet = {"schema": "mavis.rig_pose.v1", "coordinate_space": "calibrated_world_meters",
              "body_landmarks_m": [[0., 0., 0.]] * 33}
    receiver.__enter__.return_value = receiver
    sender.__enter__.return_value = sender
    receiver.recv.side_effect = [TimeoutError(), json.dumps(packet).encode(), KeyboardInterrupt()]
    monkeypatch.setattr(socket, "socket", MagicMock(side_effect=[receiver, sender]))
    monkeypatch.setattr(sys, "argv", ["mavis_to_myohand.py", "--myoarm"])
    path = Path(__file__).resolve().parents[1] / "examples/03_streaming/mavis_to_myohand.py"
    runpy.run_path(str(path), run_name="__main__")
    receiver.settimeout.assert_called_once_with(0.2)
    sender.sendto.assert_called_once()
    receiver.__exit__.assert_called_once()
    sender.__exit__.assert_called_once()
    assert "MyoArm bridge stopped." in capsys.readouterr().out


def test_rig_body_and_right_hand_reach_myoarm_bridge():
    output = []
    sender = broadcast.UDPBroadcaster.__new__(broadcast.UDPBroadcaster)
    sender.socket = SimpleNamespace(sendto=lambda datagram, address: output.append((datagram, address)))
    body = np.arange(99, dtype=float).reshape(33, 3)
    body[14] = np.nan
    hand = np.zeros((21, 3))
    sender.send_rig_pose(21, 12.5, body, {"left": hand + 1, "right": hand}, subject_id="session:2")

    datagram, address = output[0]
    assert address == ("127.0.0.1", 5011)
    packet = json.loads(datagram)
    assert packet["frame"] == 21 and packet["timestamp"] == 12.5
    assert packet["timestamp_clock"] == "perf_counter"
    assert b"NaN" not in datagram
    path = Path(__file__).resolve().parents[1] / "examples/03_streaming/mavis_to_myohand.py"
    convert = runpy.run_path(str(path))["myoarm_pose"]
    pose = convert(packet, 3)
    assert pose["subject_id"] == "session:2"
    assert pose["seq"] == 3 and pose["body_landmark_order"] == "mediapipe_pose_33"
    assert pose["body_landmarks_m"][14] is None
    assert pose["body_landmarks_m"][13] is None and pose["body_landmarks_m"][15] is None
    assert pose["body_landmarks_m"][16] == body[16].tolist()
    assert pose["body_landmarks_m"][11] == body[11].tolist()  # Torso reference.
    assert pose["landmarks_m"] == hand.tolist()
    assert convert({**packet, "coordinate_space": "image_normalized"}, 4) is None
    assert "landmarks_m" not in convert({**packet, "hand_landmarks_m": {"left": hand.tolist()}}, 4)


def test_udp_sends_hand_loss_and_valid_json_with_missing_coordinates(monkeypatch):
    packets = []
    class Socket:
        def setsockopt(self, *_):
            pass
        def sendto(self, message, address):
            packets.append((message, address))
        def close(self):
            pass
    monkeypatch.setattr(broadcast.socket, 'socket', lambda *_: Socket())
    sender = broadcast.UDPBroadcaster(coordinate_space='image_normalized', timestamp_clock='source')
    sender.send_landmarks(1, 0.1, [])
    sender.send_landmarks(2, 0.2, [{'hand_index': 0, 'landmarks': np.full((21, 3), np.nan)}])
    assert json.loads(packets[0][0])['num_hands'] == 0
    packet = json.loads(packets[1][0])
    assert packet['hands'][0]['landmarks'][0] == [None, None, None]
    assert packet['coordinate_space'] == 'image_normalized'
    assert b'NaN' not in packets[1][0]
    sender.close()


def test_lsl_hand_loss_is_all_missing_and_close_releases_outlet_references():
    samples = []
    class Outlet:
        def push_sample(self, sample, stamp):
            samples.append((sample, stamp))
    sender = broadcast.LSLBroadcaster.__new__(broadcast.LSLBroadcaster)
    sender.outlet_landmarks = Outlet()
    sender.outlet_angles = None
    sender.send_landmarks(1, 12.0, [])
    assert len(samples[0][0]) == 126 and np.isnan(samples[0][0]).all()
    sender.close()
    assert sender.outlet_landmarks is None


def test_lsl_landmarks_declare_coordinate_space_and_clock(monkeypatch):
    from xml.etree.ElementTree import Element, SubElement

    class Desc:
        def __init__(self, node):
            self.node = node

        def append_child(self, name):
            return Desc(SubElement(self.node, name))

        def append_child_value(self, name, value):
            SubElement(self.node, name).text = value

    class StreamInfo:
        def __init__(self, *args):
            self.info = Element("desc")

        def desc(self):
            return Desc(self.info)

    monkeypatch.setattr(broadcast, "LSL_AVAILABLE", True)
    monkeypatch.setattr(broadcast, "StreamInfo", StreamInfo, raising=False)
    monkeypatch.setattr(broadcast, "StreamOutlet", lambda info: info, raising=False)

    for space, unit in (("calibrated_world_meters", "meters"), ("image_normalized", "normalized")):
        sender = broadcast.LSLBroadcaster(coordinate_space=space)
        desc = sender.outlet_landmarks.info
        assert desc.findtext("coordinate_space") == space
        assert desc.findtext("timestamp_clock") == "lsl_local_clock"
        channels = desc.findall("channels/channel")
        assert len(channels) == 126
        assert {channel.findtext("unit") for channel in channels} == {unit}



def test_myoarm_bridge_labels_estimated_shoulder_without_changing_rig_measurement():
    datagrams = []
    sender = broadcast.UDPBroadcaster.__new__(broadcast.UDPBroadcaster)
    sender.socket = SimpleNamespace(sendto=lambda data, _: datagrams.append(data))
    points = np.full((33, 3), np.nan)
    points[[12, 14, 16, 23, 24]] = [[.2, 0., 1.4], [.2, -.2, 1.4], [.2, -.2, 1.2],
                                    [-.15, 0., .9], [.15, 0., .9]]
    estimate = (-.2, 0., 1.4)
    sender.send_rig_pose(21, 12.5, points, {}, subject_id="subject-1", body_backend="rtmo",
                         left_shoulder_estimate_m=estimate)
    packet = json.loads(datagrams[0])
    path = Path(__file__).resolve().parents[1] / "examples/03_streaming/mavis_to_myohand.py"
    convert = runpy.run_path(str(path))["myoarm_pose"]
    pose = convert(packet, 0)
    assert packet["body_landmarks_m"][11] == [None, None, None]
    assert pose["body_landmarks_m"][11] == list(estimate)
    assert pose["estimated_body_slots"] == [11]
    packet["body_landmarks_m"][11] = [-.21, 0., 1.41]
    pose = convert(packet, 1)
    assert pose["body_landmarks_m"][11] == [-.21, 0., 1.41]
    assert "estimated_body_slots" not in pose
    packet["body_landmarks_m"][11] = [None, None, None]
    packet["body_landmarks_m"][24] = [None, None, None]
    assert "estimated_body_slots" not in convert(packet, 2)

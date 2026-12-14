"""
Broadcasting utilities for sending tracking data via UDP or LSL.
"""

import json
import socket

import numpy as np

RIG_POSE_PORT = 5011

# Try importing pysl, but make it optional
try:
    from pylsl import StreamInfo, StreamOutlet, local_clock

    LSL_AVAILABLE = True
except (ImportError, OSError, RuntimeError):
    LSL_AVAILABLE = False


def _json_values(value):
    if isinstance(value, np.ndarray):
        return _json_values(value.tolist())
    if isinstance(value, np.generic):
        return _json_values(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_values(item) for item in value]
    return value


class DataBroadcaster:
    """Base class for data broadcasting."""

    def __init__(self):
        pass

    def send_landmarks(self, frame_count, timestamp, hands_data):
        raise NotImplementedError

    def send_angles(self, frame_count, timestamp, hands_data):
        raise NotImplementedError

    def close(self):
        pass


class UDPBroadcaster(DataBroadcaster):
    """Broadcasts data via UDP packets (JSON)."""

    def __init__(self, ip="127.0.0.1", port_landmarks=5005, port_angles=5010,
                 coordinate_space="calibrated_world_meters", timestamp_clock="lsl_local_clock"):
        if coordinate_space not in ("image_normalized", "calibrated_world_meters"):
            raise ValueError("Unknown coordinate space")
        self.coordinate_space = coordinate_space
        self.timestamp_clock = timestamp_clock
        super().__init__()
        self.ip = ip
        self.port_landmarks = port_landmarks
        self.port_angles = port_angles
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        print(
            f"UDP Broadcaster initialized on {self.ip} (Landmarks: {self.port_landmarks}, Angles: {self.port_angles})"
        )

    def send_landmarks(self, frame_count, timestamp, hands_data):
        """
        Broadcast hand landmarks.
        hands_data: list of dicts with 'hand_index' and 'landmarks' (list of [x,y,z])
        """
        payload = {
            "frame": frame_count,
            "timestamp": timestamp,
            "num_hands": len(hands_data),
            "hands": hands_data,
        }

        try:
            msg = json.dumps(_json_values(dict(payload, schema_version=1, coordinate_space=self.coordinate_space,
                timestamp_clock=self.timestamp_clock)), allow_nan=False).encode("utf-8")
            self.socket.sendto(msg, (self.ip, self.port_landmarks))
        except Exception as e:
            print(f"UDP Landmark Error: {e}")

    def send_angles(self, frame_count, timestamp, hands_data):
        """
        Broadcast joint angles.
        hands_data: list of dicts with 'hand_index' and 'angles' (dict of name->angle)
        """
        payload = {"frame": frame_count, "timestamp": timestamp, "hands": hands_data}

        try:
            msg = json.dumps(_json_values(dict(payload, schema_version=1, angle_unit="degrees",
                timestamp_clock=self.timestamp_clock)), allow_nan=False).encode("utf-8")
            self.socket.sendto(msg, (self.ip, self.port_angles))
        except Exception as e:
            print(f"UDP Angle Error: {e}")

    def send_rig_pose(self, frame_count, timestamp, body, hands, *, subject_id=None, body_backend=None,
                      left_shoulder_estimate_m=None):
        """Publish a matched, calibrated body/hand batch over local UDP."""
        payload = {
            "schema": "mavis.rig_pose.v1",
            "coordinate_space": "calibrated_world_meters",
            "timestamp_clock": "perf_counter",
            "frame": frame_count,
            "timestamp": timestamp,
            "body_landmarks_m": body,
            "hand_landmarks_m": hands,
        }
        if subject_id is not None:
            payload["subject_id"] = subject_id
        if body_backend is not None:
            payload["body_backend"] = body_backend
        if left_shoulder_estimate_m is not None:
            payload["left_shoulder_estimate_m"] = left_shoulder_estimate_m
        try:
            message = json.dumps(_json_values(payload), allow_nan=False, separators=(",", ":"))
            self.socket.sendto(message.encode("utf-8"), ("127.0.0.1", RIG_POSE_PORT))
        except OSError as exc:
            print(f"UDP Rig Pose Error: {exc}")

    def close(self):
        if self.socket:
            self.socket.close()
            self.socket = None


class LSLBroadcaster(DataBroadcaster):
    """Broadcasts data via Lab Streaming Layer (LSL)."""

    def __init__(
        self,
        stream_name="HandTracker",
        source_id="hand_tracker_01",
        include_splay=True,
        coordinate_space="calibrated_world_meters",
    ):
        super().__init__()
        if coordinate_space not in ("image_normalized", "calibrated_world_meters"):
            raise ValueError("Unknown coordinate space")
        self.coordinate_space = coordinate_space
        if not LSL_AVAILABLE:
            print("Warning: pylsl not installed. LSL broadcasting will be disabled.")
            self.outlet_landmarks = None
            self.outlet_angles = None
            return

        # 1. Landmarks Stream
        # 63 channels (21 landmarks * 3 coords) per hand.
        # For simplicity, we'll assume max 2 hands for now -> 126 channels.
        # Format: Hand1_L0_X, Hand1_L0_Y, Hand1_L0_Z, ... Hand2_L0_X...
        # We will use variable sampling rate (irregular).
        n_channels_lm = 2 * 21 * 3
        info_lm = StreamInfo(
            f"{stream_name}_Landmarks",
            "MOCAP",
            n_channels_lm,
            0,
            "float32",
            f"{source_id}_lm",
        )

        description = info_lm.desc()
        description.append_child_value("coordinate_space", self.coordinate_space)
        description.append_child_value("timestamp_clock", "lsl_local_clock")
        channels = description.append_child("channels")
        for hand_idx in range(2):
            for i in range(21):
                for axis in ["x", "y", "z"]:
                    chan = channels.append_child("channel")
                    chan.append_child_value("label", f"Hand{hand_idx}_L{i}_{axis}")
                    chan.append_child_value("unit", "meters" if coordinate_space == "calibrated_world_meters" else "normalized")
                    chan.append_child_value("type", "position")

        self.outlet_landmarks = StreamOutlet(info_lm)

        # 2. Angles Stream
        # Fixed channel count based on canonical angle order below.
        self.include_splay = bool(include_splay)
        self.angle_keys = [
            "thumb_cmc_mcp",
            "thumb_ip",
            "index_mcp",
            "index_pip",
            "index_dip",
            "middle_mcp",
            "middle_pip",
            "middle_dip",
            "ring_mcp",
            "ring_pip",
            "ring_dip",
            "pinky_mcp",
            "pinky_pip",
            "pinky_dip",
        ]
        if self.include_splay:
            self.angle_keys.extend(
                ["index_splay", "middle_splay", "ring_splay", "pinky_splay"]
            )
        n_channels_ang = 2 * len(self.angle_keys)
        info_ang = StreamInfo(
            f"{stream_name}_Angles",
            "MOCAP",
            n_channels_ang,
            0,
            "float32",
            f"{source_id}_ang",
        )
        channels = info_ang.desc().append_child("channels")
        for hand in range(2):
            for key in self.angle_keys:
                channel = channels.append_child("channel")
                channel.append_child_value("label", f"Hand{hand}_{key}")
                channel.append_child_value("unit", "degrees")
        self.outlet_angles = StreamOutlet(info_ang)

        print(
            f"LSL Broadcaster initialized streams: {stream_name}_Landmarks, {stream_name}_Angles"
        )

    def send_landmarks(self, frame_count, timestamp, hands_data):
        if not self.outlet_landmarks:
            return

        # Flatten data for LSL: [Hand0_..., Hand1_...]
        # Initialize with NaNs
        sample = [np.nan] * (2 * 21 * 3)

        for hand in hands_data:
            idx = hand.get("hand_index", 0)
            if idx < 0 or idx >= 2:
                continue  # Limit to 2 hands for fixed stream

            landmarks = hand.get("landmarks", [])
            points = np.asarray(landmarks, dtype=float)
            if points.shape != (21, 3):
                raise ValueError("LSL landmarks must have shape (21, 3)")
            flat_lm = points.flatten()

            start_pos = idx * (21 * 3)
            end_pos = start_pos + len(flat_lm)

            if end_pos <= len(sample):
                sample[start_pos:end_pos] = flat_lm.tolist()

        self.outlet_landmarks.push_sample(sample, timestamp)

    def send_angles(self, frame_count, timestamp, hands_data):
        if not self.outlet_angles:
            return

        # Initialize with NaNs (2 hands * len(angle_keys))
        sample = [np.nan] * (2 * len(self.angle_keys))

        for hand in hands_data:
            idx = hand.get("hand_index", 0)
            if idx < 0 or idx >= 2:
                continue

            angles = hand.get("angles", {})

            for i, key in enumerate(self.angle_keys):
                if key in angles:
                    sample[idx * len(self.angle_keys) + i] = angles[key]

        self.outlet_angles.push_sample(sample, timestamp)

    def close(self):
        # pylsl outlets release their native handles when their references end.
        self.outlet_landmarks = None
        self.outlet_angles = None

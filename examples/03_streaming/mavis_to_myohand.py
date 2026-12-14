"""Forward MAVIS landmarks to the emg2pose MyoHand or MyoArm viewer."""

import argparse
import json
import math
import socket
from itertools import count

RIGHT_ARM_POINTS = frozenset((11, 12, 14, 16, 23, 24))


def landmark_points(points, size):
    if not isinstance(points, list) or len(points) != size:
        return None
    return [
        point if isinstance(point, list) and len(point) == 3 and
        all(type(axis) in (int, float) and math.isfinite(axis) for axis in point) else None
        for point in points
    ]


def myohand_pose(packet, sequence):
    """Convert one MAVIS landmark datagram, preserving missing landmarks."""
    if (not isinstance(packet, dict) or packet.get("schema_version") != 1 or
            packet.get("coordinate_space") != "calibrated_world_meters"):
        return None
    hands = packet.get("hands")
    if not isinstance(hands, list) or len(hands) != 1 or not isinstance(hands[0], dict):
        return None
    landmarks = landmark_points(hands[0].get("landmarks"), 21)
    # MyoHand's palm frame requires the wrist and the index, middle and little MCPs.
    if landmarks is None or any(landmarks[index] is None for index in (0, 5, 9, 17)):
        return None
    return {
        "schema": "myohand.pose.v1",
        "hand": "right",
        "seq": sequence,
        "landmark_order": "wrist_thumb_index_middle_ring_little_21",
        "landmarks_m": landmarks,
    }


def myoarm_pose(packet, sequence):
    if (not isinstance(packet, dict) or packet.get("schema") != "mavis.rig_pose.v1" or
            packet.get("coordinate_space") != "calibrated_world_meters"):
        return None
    hands = packet.get("hand_landmarks_m")
    hand = landmark_points(hands.get("right"), 21) if isinstance(hands, dict) else None
    body = landmark_points(packet.get("body_landmarks_m"), 33)
    pose = {"schema": "myohand.pose.v1", "hand": "right", "seq": sequence}
    subject_id = packet.get("subject_id")
    if isinstance(subject_id, str) and 0 < len(subject_id) <= 64:
        pose["subject_id"] = subject_id
    if hand and any(point is not None for point in hand):
        pose.update(landmark_order="wrist_thumb_index_middle_ring_little_21", landmarks_m=hand)
    if body:
        right_arm = [point if i in RIGHT_ARM_POINTS else None for i, point in enumerate(body)]
        estimate, = landmark_points([packet.get("left_shoulder_estimate_m")], 1)
        if (estimate is not None and right_arm[11] is None and "subject_id" in pose
                and all(right_arm[i] is not None for i in RIGHT_ARM_POINTS - {11})):
            right_arm[11] = estimate
            pose["estimated_body_slots"] = [11]
        if any(point is not None for point in right_arm):
            pose.update(body_landmark_order="mediapipe_pose_33", body_landmarks_m=right_arm)
            if packet.get("body_backend") in ("rtmpose", "rtmo"):
                pose["body_backend"] = packet["body_backend"]
    return pose if "landmarks_m" in pose or "body_landmarks_m" in pose else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--myoarm", action="store_true", help="Receive calibrated body and hand batches")
    parser.add_argument("--mavis-port", type=int, help="MAVIS UDP port (5005 for hands, 5011 for body and hands)")
    parser.add_argument("--myohand-port", type=int, default=50123, help="MyoHand viewer UDP port")
    args = parser.parse_args()
    if args.mavis_port is None:
        args.mavis_port = 5011 if args.myoarm else 5005
    if not all(1 <= port <= 65535 for port in (args.mavis_port, args.myohand_port)):
        parser.error("UDP ports must be between 1 and 65535")
    if args.mavis_port == args.myohand_port:
        parser.error("MAVIS and MyoHand ports must differ")

    host = "127.0.0.1"
    model = "MyoArm" if args.myoarm else "MyoHand"
    convert = myoarm_pose if args.myoarm else myohand_pose
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver, socket.socket(
            socket.AF_INET, socket.SOCK_DGRAM
        ) as sender:
            receiver.bind((host, args.mavis_port))
            # Return to Python periodically so Windows can deliver Ctrl+C while UDP is idle.
            receiver.settimeout(0.2)
            target = host, args.myohand_port
            print(f"Listening for MAVIS on {host}:{args.mavis_port} "
                  f"and forwarding to {model} on {host}:{args.myohand_port}", flush=True)
            sequences = count()
            first_pose_forwarded = False
            while True:
                try:
                    data = receiver.recv(65535)
                except TimeoutError:
                    continue
                try:
                    pose = convert(json.loads(data), next(sequences))
                except (ValueError, OverflowError):
                    continue
                if pose is not None:
                    sender.sendto(json.dumps(pose, allow_nan=False).encode("utf-8"), target)
                    if not first_pose_forwarded:
                        print(f"Forwarding calibrated landmarks to {model}.", flush=True)
                        first_pose_forwarded = True
    except KeyboardInterrupt:
        print(f"{model} bridge stopped.", flush=True)
    except OSError as exc:
        parser.exit(1, f"{model} bridge: {exc}\n")


if __name__ == "__main__":
    main()

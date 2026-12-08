"""Keep MAVIS's landmark contracts stable across MediaPipe backends."""

from functools import partial
from time import monotonic_ns
from types import SimpleNamespace
from typing import Any

import mediapipe
import numpy as np

from ._mediapipe_models import model_path

__version__ = mediapipe.__version__


def _landmarks(points):
    """Adapt Tasks landmarks to the active drawing backend without filling gaps."""
    if not points:
        return None
    if hasattr(mediapipe, 'solutions'):
        from mediapipe.framework.formats import landmark_pb2

        # Legacy drawing uses protobuf HasField(), which Tasks landmarks lack.
        fields = ('x', 'y', 'z', 'visibility', 'presence')
        return landmark_pb2.NormalizedLandmarkList(landmark=[
            landmark_pb2.NormalizedLandmark(**{
                field: value for field in fields if (value := getattr(point, field, None)) is not None
            }) for point in points
        ])
    return SimpleNamespace(landmark=points)


class _TaskDetector:
    def __init__(self, mode, *, static_image_mode=False, max_num_hands=2, max_num_faces=1,
                 refine_landmarks=False, refine_face_landmarks=False, model_complexity=1,
                 smooth_landmarks=True, min_detection_confidence=.5, min_tracking_confidence=.5):
        self.mode = mode
        self.refined_face = refine_face_landmarks if mode == 'holistic' else refine_landmarks
        # Preserve independent pose/hand observations for HandBodyTracker.
        self.image_mode = static_image_mode or (mode == 'holistic' and not smooth_landmarks)
        self.last_timestamp_ms = -1
        vision = mediapipe.tasks.vision
        common = {
            'base_options': mediapipe.tasks.BaseOptions(model_asset_path=str(model_path(mode))),
            'running_mode': vision.RunningMode.IMAGE if self.image_mode else vision.RunningMode.VIDEO,
        }
        if mode == 'hands':
            options = vision.HandLandmarkerOptions(
                num_hands=max_num_hands, min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence, **common)
            self.task = vision.HandLandmarker.create_from_options(options)
        elif mode == 'face':
            options = vision.FaceLandmarkerOptions(
                num_faces=max_num_faces, min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence, **common)
            self.task = vision.FaceLandmarker.create_from_options(options)
        elif mode == 'pose':
            options = vision.PoseLandmarkerOptions(
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence, **common)
            self.task = vision.PoseLandmarker.create_from_options(options)
        else:
            options = vision.HolisticLandmarkerOptions(
                min_face_detection_confidence=min_detection_confidence,
                min_pose_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_tracking_confidence,
                min_pose_presence_confidence=min_tracking_confidence,
                min_hand_landmarks_confidence=min_tracking_confidence, **common)
            self.task = vision.HolisticLandmarker.create_from_options(options)

    def process(self, rgb_frame):
        image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB,
                                data=np.ascontiguousarray(rgb_frame))
        if self.image_mode:
            result = self.task.detect(image)
        else:
            stamp = max(monotonic_ns() // 1_000_000, self.last_timestamp_ms + 1)
            result = self.task.detect_for_video(image, stamp)
            self.last_timestamp_ms = stamp
        if self.mode == 'hands':
            return SimpleNamespace(
                multi_hand_landmarks=[_landmarks(points) for points in result.hand_landmarks],
                multi_hand_world_landmarks=[_landmarks(points) for points in result.hand_world_landmarks],
                multi_handedness=[
                    SimpleNamespace(classification=[
                        SimpleNamespace(label=category.category_name, score=category.score,
                                        index=category.index)
                        for category in categories])
                    for categories in result.handedness
                ],
            )
        if self.mode == 'face':
            return SimpleNamespace(multi_face_landmarks=[
                _landmarks(points if self.refined_face else points[:468]) for points in result.face_landmarks
            ])
        if self.mode == 'pose':
            return SimpleNamespace(
                pose_landmarks=_landmarks(result.pose_landmarks[0]) if result.pose_landmarks else None,
                pose_world_landmarks=(_landmarks(result.pose_world_landmarks[0])
                                      if result.pose_world_landmarks else None),
            )
        face = result.face_landmarks
        return SimpleNamespace(
            left_hand_landmarks=_landmarks(result.left_hand_landmarks),
            right_hand_landmarks=_landmarks(result.right_hand_landmarks),
            pose_landmarks=_landmarks(result.pose_landmarks),
            pose_world_landmarks=_landmarks(result.pose_world_landmarks),
            face_landmarks=_landmarks(face if self.refined_face else face[:468]),
        )

    def close(self):
        self.task.close()


def _edges(connections):
    return frozenset((connection.start, connection.end) for connection in connections)


def _task_draw(image, landmarks, connections=None, *args, **kwargs):
    vision = mediapipe.tasks.vision
    points = landmarks.landmark
    connection = vision.HandLandmarksConnections.Connection
    edges = [connection(a, b) for a, b in connections or () if max(a, b) < len(points)]
    vision.drawing_utils.draw_landmarks(image, points, edges, *args, **kwargs)


solutions: Any
if hasattr(mediapipe, 'solutions'):
    # Intel macOS has no upstream Tasks wheel. Retain the matching legacy API.
    solutions = mediapipe.solutions
else:
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark

    _vision = mediapipe.tasks.vision
    _face_edges = _vision.FaceLandmarksConnections
    solutions = SimpleNamespace(
        hands=SimpleNamespace(
            Hands=partial(_TaskDetector, 'hands'),
            HAND_CONNECTIONS=_edges(_vision.HandLandmarksConnections.HAND_CONNECTIONS),
            HandLandmark=HandLandmark,
        ),
        face_mesh=SimpleNamespace(
            FaceMesh=partial(_TaskDetector, 'face'),
            FACEMESH_CONTOURS=_edges(_face_edges.FACE_LANDMARKS_CONTOURS),
            FACEMESH_IRISES=_edges(_face_edges.FACE_LANDMARKS_LEFT_IRIS + _face_edges.FACE_LANDMARKS_RIGHT_IRIS),
            FACEMESH_TESSELATION=_edges(_face_edges.FACE_LANDMARKS_TESSELATION),
        ),
        pose=SimpleNamespace(
            Pose=partial(_TaskDetector, 'pose'),
            POSE_CONNECTIONS=_edges(_vision.PoseLandmarksConnections.POSE_LANDMARKS),
        ),
        holistic=SimpleNamespace(Holistic=partial(_TaskDetector, 'holistic')),
        drawing_utils=SimpleNamespace(DrawingSpec=_vision.drawing_utils.DrawingSpec, draw_landmarks=_task_draw),
        drawing_styles=_vision.drawing_styles,
    )


POSE_CONNECTIONS = solutions.pose.POSE_CONNECTIONS

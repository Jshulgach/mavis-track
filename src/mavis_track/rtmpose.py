"""Optional RTMPose body and face inference for caller-supplied camera frames."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

Layout = Literal["halpe_26", "lapa_106"]
_COUNTS = {"halpe_26": 26, "lapa_106": 106}
# Shared COCO landmarks in Halpe order, indexed into MediaPipe Pose's layout.
_BODY_TARGET = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
_MEAN = np.float32([123.675, 116.28, 103.53])
_STD = np.float32([58.395, 57.12, 57.375])


def preload_studio_runtime() -> None:
    """Load the optional Windows runtime before Qt loads its native libraries."""
    if sys.platform == "win32":
        try:
            importlib.import_module("onnxruntime")
        except (ImportError, OSError):
            pass  # The optional tracker reports its own import error when chosen.


@dataclass(frozen=True, slots=True)
class RTMPoseResult:
    """Image pixels, raw SimCC scores, and validity for a single subject."""

    layout: Layout
    points_px: np.ndarray
    scores: np.ndarray
    valid: np.ndarray

    def mediapipe_body_pixels(self) -> np.ndarray:
        """Return the 17 shared points in a 33-slot array with NaN for missing points."""
        if self.layout != "halpe_26":
            raise ValueError("Body mapping requires halpe_26")
        output: np.ndarray = np.full((33, 2), np.nan, dtype=np.float32)
        output[list(_BODY_TARGET)] = np.where(self.valid[:17, None], self.points_px[:17], np.nan)
        return output


def _local_model(path: str | Path) -> str:
    model = Path(path).expanduser()
    if not model.is_file():
        raise FileNotFoundError(model)
    return str(model.resolve())


def _frame_size(frame: np.ndarray) -> tuple[int, int]:
    if (frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8
            or not min(frame.shape[:2])):
        raise ValueError("Expected a nonempty uint8 BGR frame of shape (height, width, 3)")
    return frame.shape[1], frame.shape[0]


class RTMPoseTracker:
    """Run a local RTMPose ONNX export on a BGR frame, without owning a camera.

    Supply a local YOLOX export for Halpe or a MediaPipe Face Detector model
    for LaPa to enable automatic single-subject crops. A caller-supplied
    xyxy crop can also select a subject in a multi-person view.
    """

    def __init__(self, model_path: str | Path, *, layout: Layout,
                 detector_path: str | Path | None = None, score_threshold: float = .3,
                 detection_threshold: float = .5, cpu_threads: int = 2) -> None:
        if layout not in _COUNTS:
            raise ValueError("Expected halpe_26 or lapa_106 layout")
        if (not np.isfinite(score_threshold) or score_threshold < 0
                or not 0 <= detection_threshold <= 1 or cpu_threads < 1):
            raise ValueError("Invalid score threshold, detection threshold, or CPU thread count")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            if isinstance(exc, ModuleNotFoundError) and exc.name == "onnxruntime":
                raise RuntimeError("Install mavis-track[rtmpose] to use RTMPose") from exc
            raise RuntimeError(f"Could not load ONNX Runtime: {exc}") from exc

        options = ort.SessionOptions()
        options.intra_op_num_threads = cpu_threads
        options.inter_op_num_threads = 1
        self.layout = layout
        self.score_threshold = score_threshold
        self.detection_threshold = detection_threshold
        self._pose = ort.InferenceSession(
            _local_model(model_path), options, providers=["CPUExecutionProvider"])
        self._pose_input, self._pose_size = self._input(self._pose)
        if {item.name for item in self._pose.get_outputs()} != {"simcc_x", "simcc_y"}:
            raise ValueError("Expected an OpenMMLab RTMPose SimCC export")
        self._detector = None
        self._closed = False
        if detector_path is not None:
            detector = _local_model(detector_path)
            if layout == "halpe_26":
                self._detector = ort.InferenceSession(detector, options, providers=["CPUExecutionProvider"])
                self._detector_input, self._detector_size = self._input(self._detector)
                if {item.name for item in self._detector.get_outputs()} != {"dets", "labels"}:
                    raise ValueError("Expected a YOLOX export with detections and class labels")
            else:
                from mediapipe.tasks.python import BaseOptions, vision

                self._detector = vision.FaceDetector.create_from_options(
                    vision.FaceDetectorOptions(base_options=BaseOptions(model_asset_path=detector),
                                               min_detection_confidence=detection_threshold))

    @staticmethod
    def _input(session) -> tuple[str, tuple[int, int]]:
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise ValueError("Expected one ONNX image input")
        source = inputs[0]
        shape = source.shape
        if (source.type != "tensor(float)" or len(shape) != 4 or shape[1] != 3
                or not all(isinstance(n, int) and n > 0 for n in shape[2:])):
            raise ValueError("Expected a float NCHW model with a fixed image size")
        return source.name, (shape[3], shape[2])

    def detect_boxes(self, frame: np.ndarray) -> np.ndarray:
        """Return qualifying detections as xyxy pixel boxes in the input image."""
        if self._closed:
            raise RuntimeError("Tracker is closed")
        width, height = _frame_size(frame)
        if self._detector is None:
            raise ValueError("Configure a detector or supply an explicit crop")
        if self.layout == "lapa_106":
            import mediapipe as mp

            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            bounds = [item.bounding_box for item in self._detector.detect(image).detections]
            boxes = np.array([(box.origin_x, box.origin_y, box.origin_x + box.width,
                               box.origin_y + box.height) for box in bounds], dtype=np.float32)
        else:
            input_width, input_height = self._detector_size
            scale = min(input_width / width, input_height / height)
            size = (max(1, int(width * scale)), max(1, int(height * scale)))
            padded: np.ndarray = np.full((input_height, input_width, 3), 114, dtype=np.float32)
            padded[:size[1], :size[0]] = cv2.resize(frame, size)
            data = np.ascontiguousarray(padded.transpose(2, 0, 1)[None])
            dets, labels = self._detector.run(["dets", "labels"], {self._detector_input: data})
            rows = dets[0]
            good = (labels[0] == 0) & (rows[:, 4] >= self.detection_threshold)
            boxes = rows[good, :4] / scale

        boxes = boxes.reshape(-1, 4)
        boxes = boxes[np.isfinite(boxes).all(axis=1)]
        boxes = np.clip(boxes, 0, (width, height, width, height))
        return boxes[(boxes[:, 2:] > boxes[:, :2]).all(axis=1)]

    def process(self, frame: np.ndarray, bbox: np.ndarray | tuple[float, ...] | None = None
                ) -> RTMPoseResult | None:
        """Estimate landmarks, returning None for zero or ambiguous automatic crops."""
        if self._closed:
            raise RuntimeError("Tracker is closed")
        width, height = _frame_size(frame)
        if bbox is None:
            boxes = self.detect_boxes(frame)
            if len(boxes) != 1:
                return None
            bbox = boxes[0]

        box = np.asarray(bbox, dtype=np.float32)
        if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2])
                or box[0] >= width or box[1] >= height or box[2] <= 0 or box[3] <= 0):
            raise ValueError("Expected a finite xyxy crop intersecting the image")

        pose_width, pose_height = self._pose_size
        center = (box[:2] + box[2:]) * .5
        scale = min(pose_width / (box[2] - box[0]), pose_height / (box[3] - box[1])) / 1.25
        offset = np.array(self._pose_size, dtype=np.float32) * .5 - center * scale
        affine = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]], dtype=np.float32)
        crop = cv2.warpAffine(frame, affine, self._pose_size, flags=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        data = np.ascontiguousarray(((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None])
        simcc_x, simcc_y = self._pose.run(["simcc_x", "simcc_y"], {self._pose_input: data})
        count = _COUNTS[self.layout]
        if simcc_x.shape != (1, count, pose_width * 2) or simcc_y.shape != (1, count, pose_height * 2):
            raise ValueError(f"Model output does not match the {self.layout} SimCC layout")

        scores = np.minimum(simcc_x[0].max(axis=1), simcc_y[0].max(axis=1))
        peak_px = np.column_stack((simcc_x[0].argmax(axis=1), simcc_y[0].argmax(axis=1))) * .5
        points = ((peak_px - offset) / scale).astype(np.float32)
        valid = (np.isfinite(scores) & (scores > self.score_threshold)
                 & (points >= 0).all(axis=1) & (points < (width, height)).all(axis=1))
        points[~valid] = np.nan
        for array in (points, scores, valid):
            array.setflags(write=False)
        return RTMPoseResult(self.layout, points, scores, valid)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.layout == "lapa_106" and self._detector is not None:
                self._detector.close()
        finally:
            self._detector = None
            self._pose = None

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Tracker is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

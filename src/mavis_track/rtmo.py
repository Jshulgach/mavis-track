"""Single-stage RTMO-s body tracking with a local ONNX export."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from .rtmpose import _BODY_TARGET, _frame_size


_CUDA = "CUDAExecutionProvider"
_IMAGE_SIZE = 640
_OUTPUTS = ["dets", "keypoints"]


def _model_source(model_path: str | Path) -> str | bytes:
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".onnx":
        return str(path)
    if path.suffix.lower() == ".zip":
        try:
            with ZipFile(path) as archive:
                return archive.read("end2end.onnx")
        except (BadZipFile, KeyError) as exc:
            raise ValueError("RTMO needs an OpenMMLab SDK ZIP containing end2end.onnx") from exc
    raise ValueError("RTMO needs a local .onnx model or an OpenMMLab SDK .zip")


class RTMOTracker:
    """Run RTMO-s on BGR frames and return boxes and MediaPipe-indexed body pixels.

    The OpenMMLab 640x640 Body7 SDK export is supported. Use a local model
    from a trusted source. Missing or low-confidence landmarks are NaN.
    """

    def __init__(
        self, model_path: str | Path, *, detection_threshold: float = .5,
        landmark_threshold: float = .3, max_people: int = 6,
    ) -> None:
        if (not 0 <= detection_threshold <= 1 or not 0 <= landmark_threshold <= 1
                or max_people < 1):
            raise ValueError("RTMO needs confidence thresholds in [0, 1] and a positive person limit")
        self.detection_threshold = detection_threshold
        self.landmark_threshold = landmark_threshold
        self.max_people = max_people
        try:
            import onnxruntime as ort
        except (ImportError, OSError) as exc:
            raise RuntimeError("Install mavis-track[rtmo] to use RTMO with NVIDIA CUDA") from exc
        if _CUDA not in ort.get_available_providers():
            raise RuntimeError("RTMO requires the CUDA provider from onnxruntime-gpu; install mavis-track[rtmo]")
        if sys.platform == "win32":
            ort.preload_dlls(msvc=False, directory=os.environ.get("MAVIS_CUDA_DLL_DIR"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            _model_source(model_path), options, providers=[_CUDA, "CPUExecutionProvider"],
        )
        if session.get_providers()[0] != _CUDA:
            raise RuntimeError("RTMO could not start on CUDA; check the NVIDIA driver, CUDA and cuDNN libraries")
        session.disable_fallback()
        inputs = session.get_inputs()
        if (len(inputs) != 1 or inputs[0].type != "tensor(float)"
                or inputs[0].shape[1:] != [3, _IMAGE_SIZE, _IMAGE_SIZE]
                or (isinstance(inputs[0].shape[0], int) and inputs[0].shape[0] != 1)
                or not set(_OUTPUTS) <= {output.name for output in session.get_outputs()}):
            raise ValueError("RTMO needs the 640x640 body ONNX export with dets and keypoints outputs")
        self._input = inputs[0].name
        self._session = session

    def close(self) -> None:
        self._session = None

    def process(self, frame: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return (xyxy box, 33x2 body) candidates in original image pixels."""
        width, height = _frame_size(frame)
        if self._session is None:
            raise RuntimeError("The RTMO tracker is closed")
        scale = min(_IMAGE_SIZE / width, _IMAGE_SIZE / height)
        offset = (_IMAGE_SIZE - scale * np.array([width, height], dtype=float)) / 2
        affine = np.float32([[scale, 0., offset[0]], [0., scale, offset[1]]])
        image = cv2.warpAffine(
            frame, affine, (_IMAGE_SIZE, _IMAGE_SIZE), borderValue=(114, 114, 114),
        )
        data = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        dets, keypoints = self._session.run(_OUTPUTS, {self._input: data})
        if (dets.ndim != 3 or dets.shape[0] != 1 or dets.shape[2] != 5
                or keypoints.shape != (*dets.shape[:2], 17, 3)):
            raise ValueError("Unexpected RTMO output: expected aligned 17-keypoint person detections")
        keep = np.isfinite(dets[0]).all(axis=1) & (dets[0, :, 4] >= self.detection_threshold)
        boxes = (dets[0, keep, :4] - np.tile(offset, 2)) / scale
        scores = dets[0, keep, 4]
        joints = keypoints[0, keep].copy()
        joints[..., :2] = (joints[..., :2] - offset) / scale
        positive = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        boxes, scores, joints = boxes[positive], scores[positive], joints[positive]
        if not len(boxes):
            return []
        xywh = np.column_stack((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]))
        kept = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), .01, .45))
        candidates = []
        for index in kept.ravel()[:self.max_people]:
            points = joints[index]
            xy = points[:, :2]
            valid = np.isfinite(points).all(axis=1) & (points[:, 2] >= self.landmark_threshold)
            valid &= (xy >= 0).all(axis=1) & (xy < [width, height]).all(axis=1)
            body = np.full((33, 2), np.nan)
            body[list(_BODY_TARGET)] = np.where(valid[:, None], xy, np.nan)
            candidates.append((boxes[index], body))
        return candidates

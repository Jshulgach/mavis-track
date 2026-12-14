"""Calibration accepts both OpenCV 4 and 5 detector layouts without aliasing."""
import importlib

import cv2
import numpy as np
import pytest


@pytest.fixture(params=["webcam", "optitrack_cam_py"])
def backend(request):
    return importlib.import_module(f"unity_hand_tracking.{request.param}.calibration")


@pytest.mark.parametrize("flat", [False, True])
def test_detector_normalizes_and_snapshots_corners_before_drawing(backend, flat):
    corners = np.arange(16, dtype=np.float32).reshape(8, 1, 2) + 20
    ids = np.arange(8, dtype=np.int32).reshape(-1, 1)
    if flat:
        corners, ids = corners[:, 0], ids[:, 0]
    class Detector:
        def detectBoard(self, _):
            return corners, ids, None, None
    frame = np.zeros((100, 100, 3), np.uint8)
    found, (points, labels) = backend.detect_charuco((frame, Detector()))
    assert found and points.shape == (8, 1, 2) and labels.shape == (8, 1)
    assert points.dtype == np.float32 and labels.dtype == np.int32
    assert points.flags.c_contiguous and labels.flags.c_contiguous
    expected = points.copy()
    corners[:] = 0
    ids[:] = 0
    np.testing.assert_array_equal(points, expected)
    np.testing.assert_array_equal(labels[:, 0], np.arange(8))
    assert not np.shares_memory(points, corners) and not np.shares_memory(labels, ids)
    assert backend.annotate_frame(frame, 1, True, (points, labels)).any()
    assert not frame.any()


@pytest.mark.parametrize("problem", ["missing_ids", "mismatched_counts", "too_few", "nonfinite"])
def test_detector_rejects_incomplete_observations(backend, problem):
    corners = np.zeros((8, 2), np.float32)
    ids = np.arange(8, dtype=np.int32)
    if problem == "missing_ids":
        ids = None
    elif problem == "mismatched_counts":
        ids = ids[:-1]
    elif problem == "too_few":
        corners, ids = corners[:5], ids[:5]
    else:
        corners[0, 0] = np.nan
    class Detector:
        def detectBoard(self, _):
            return corners, ids, None, None
    assert backend.detect_charuco((np.zeros((80, 80, 3), np.uint8), Detector())) == (False, (None, None))


def test_generated_board_can_be_detected_and_annotated(backend):
    board, detector = backend.build_charuco_detector("DICT_5X5_50")
    frame = cv2.cvtColor(board.generateImage((900, 1200), marginSize=30), cv2.COLOR_GRAY2BGR)
    found, data = backend.detect_charuco((frame, detector))
    assert found
    display = backend.annotate_frame(frame, 1, found, data)
    assert display.shape == frame.shape and not np.array_equal(display, frame)

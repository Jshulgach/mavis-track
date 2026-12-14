"""Normalize ChArUco detections for OpenCV drawing and calibration APIs."""
import numpy as np


def charuco_detection(corners, ids):
    """Return a detached observation with explicit OpenCV point channels."""
    if corners is None or ids is None:
        return False, (None, None)
    corners, ids = np.asarray(corners), np.asarray(ids)
    if (corners.ndim not in (2, 3) or corners.shape[1:] not in ((2,), (1, 2))
            or ids.ndim not in (1, 2) or ids.shape[1:] not in ((), (1,))
            or len(corners) < 6 or len(corners) != ids.size
            or corners.dtype.kind not in "fiu" or ids.dtype.kind not in "iu"
            or not np.isfinite(corners).all()):
        return False, (None, None)
    # OpenCV 5 can return (N, 2)/(N,), while drawDetectedCornersCharuco
    # expects explicit point channels. Copies also outlive detector reuse.
    return True, (np.array(corners, dtype=np.float32, order="C", copy=True).reshape(-1, 1, 2),
                  np.array(ids, dtype=np.int32, order="C", copy=True).reshape(-1, 1))

"""Frame-driven exposure adjustment and startup values for OptiTrack capture."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .calibration import default_calibration_dir


def optitrack_exposure_profile():
    return Path(os.environ.get("MAVIS_OPTITRACK_EXPOSURE_PROFILE",
                               str(default_calibration_dir("optitrack") / "exposure-settings.json")))


def load_optitrack_exposures(path):
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(values, dict):
        return {}
    return {int(index): value for index, value in values.items()
            if index.isascii() and index.isdecimal() and type(value) is int and 1 <= value <= 480}


def save_optitrack_exposures(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(values, stream)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)

class AutoExposure:
    def __init__(self):
        self.next_update = 0.

    def suggest(self, frame, current, timestamp, *, minimum=1, maximum=480):
        if timestamp < self.next_update:
            return current
        self.next_update = timestamp + .15
        sample = frame[::12, ::12]
        if sample.ndim == 3:
            sample = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        brightness = np.percentile(sample, 90)
        if 115 <= brightness <= 165:
            return current
        factor = float(np.clip(140 / max(brightness, 1.), .4, 2.5))
        step = max(1, round(abs(current * (factor - 1))))
        return min(maximum, max(minimum, current + step if factor > 1 else current - step))

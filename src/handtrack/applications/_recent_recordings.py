"""Local Studio recording references. Media and thumbnail data never go into settings."""

import json
import os
import zlib
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

RECORDING_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    OSError,
    EOFError,
    BadZipFile,
    zlib.error,
    OverflowError,
    RuntimeError,
    cv2.error,
    np.linalg.LinAlgError,
)


def settings():
    from PyQt5.QtCore import QSettings

    path = os.environ.get("MAVIS_STUDIO_SETTINGS")
    if path:
        return QSettings(path, QSettings.IniFormat)
    return QSettings("MaViS", "Studio")


def recent():
    try:
        items = json.loads(settings().value("recordings/recent", "[]"))
    except (TypeError, ValueError):
        return []
    if not isinstance(items, list):
        return []
    return [
        item
        for item in items
        if isinstance(item, dict)
        and all(isinstance(item.get(k), str) for k in ("path", "title", "detail", "vicon"))
    ][:8]


def remember(path, title, detail, vicon=""):
    entry = {
        "path": str(Path(path).absolute()),
        "title": str(title),
        "detail": str(detail),
        "vicon": str(vicon),
    }
    entries = [entry] + [r for r in recent() if (r["path"], r["vicon"]) != (entry["path"], entry["vicon"])]
    settings().setValue("recordings/recent", json.dumps(entries[:8]))
    return entry


def completed_capture(directory):
    """Writers can exit with an incomplete trial. Only offer finalized video."""
    try:
        path = Path(directory) / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if (
            not isinstance(data, dict)
            or data.get("schema") != "mavis-camera-video-v1"
            or data.get("complete") is not True
            or data.get("error")
            or not data.get("frames_written")
        ):
            return None
        detail = f"{len(data['camera_ids'])} cameras · {data['frames_written']} frames"
        return remember(path, data.get("trial_name") or path.parent.name, detail)
    except RECORDING_ERRORS:
        return None

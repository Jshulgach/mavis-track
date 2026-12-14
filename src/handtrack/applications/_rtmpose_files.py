"""Choose local body model assets for the desktop tracking surfaces."""
import os

from PyQt5.QtWidgets import QFileDialog


def configured_rtmpose_paths():
    return tuple(os.environ.get(name, "") for name in ("MAVIS_RTMPOSE_MODEL", "MAVIS_RTMPOSE_DETECTOR"))


def choose_rtmpose_paths(owner, current):
    paths = []
    for label, start in zip(("Choose RTMPose Halpe26 ONNX", "Choose YOLOX person detector ONNX"), current):
        path, _ = QFileDialog.getOpenFileName(owner, label, start, "ONNX models (*.onnx)")
        if not path:
            return None
        paths.append(path)
    return tuple(paths)



def choose_rtmo_path(owner, current):
    path, _ = QFileDialog.getOpenFileName(
        owner, "Choose RTMO-s model", current, "RTMO-s models (*.onnx *.zip)",
    )
    return path

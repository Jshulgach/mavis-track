import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from mavis_track.rtmo import RTMOTracker


class FakeSession:
    def get_providers(self):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def disable_fallback(self):
        pass

    def get_inputs(self):
        return [SimpleNamespace(name="input", type="tensor(float)", shape=["batch", 3, 640, 640])]

    def get_outputs(self):
        return [SimpleNamespace(name=name) for name in ("dets", "keypoints")]

    def run(self, names, inputs):
        assert names == ["dets", "keypoints"]
        image = inputs["input"]
        assert image.shape == (1, 3, 640, 640) and image.dtype == np.float32
        np.testing.assert_array_equal(image[0, :, 0, 0], [114, 114, 114])
        np.testing.assert_array_equal(image[0, :, 320, 320], [17, 31, 89])
        boxes = np.float32([[[80, 200, 560, 440, .9], [80, 200, 560, 440, .8], [0, 0, 40, 40, .2]]])
        joints = np.tile(np.float32([320, 320, .9]), (1, 3, 17, 1))
        joints[0, 0, 8, 2] = .1
        joints[0, 0, 10, 1] = 110
        return boxes, joints


def install_fake_ort(monkeypatch, session):
    def load(source, options, providers):
        assert providers[0] == "CUDAExecutionProvider"
        assert source == b"local test model"
        return session

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        preload_dlls=lambda **_: None,
        InferenceSession=load,
        SessionOptions=SimpleNamespace,
    ))


def make_model(tmp_path):
    model = tmp_path / "rtmo.zip"
    with ZipFile(model, "w") as archive:
        archive.writestr("end2end.onnx", b"local test model")
    return model


def test_rtmo_reverses_letterbox_and_preserves_missing_landmarks(tmp_path, monkeypatch):
    model = make_model(tmp_path)
    install_fake_ort(monkeypatch, FakeSession())
    tracker = RTMOTracker(model)
    frame = np.full((240, 480, 3), [17, 31, 89], dtype=np.uint8)
    try:
        [(box, body)] = tracker.process(frame)
        np.testing.assert_allclose(box, [60, 30, 420, 210])
        np.testing.assert_allclose(body[11], [240, 120])
        assert np.isnan(body[[14, 16, 31]]).all()
        assert np.isfinite(body).all(axis=1).sum() == 15
    finally:
        tracker.close()


def test_rtmo_rejects_onnxruntime_cpu_fallback(tmp_path, monkeypatch):
    model = make_model(tmp_path)
    session = FakeSession()
    session.get_providers = lambda: ["CPUExecutionProvider"]
    install_fake_ort(monkeypatch, session)
    with pytest.raises(RuntimeError, match="could not start on CUDA"):
        RTMOTracker(model)

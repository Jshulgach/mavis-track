import numpy as np
import pytest

from mavis_track.rtmpose import RTMPoseTracker


class FakeShape:
    type = "tensor(float)"

    def __init__(self, name, shape=None):
        self.name = name
        self.shape = shape


class FakePose:
    calls = 0
    count = 26

    def get_inputs(self):
        return [FakeShape("image", [1, 3, 256, 192])]

    def get_outputs(self):
        return [FakeShape("simcc_x"), FakeShape("simcc_y")]

    def run(self, names, payload):
        assert names == ["simcc_x", "simcc_y"]
        assert payload["image"].shape == (1, 3, 256, 192)
        assert payload["image"].dtype == np.float32
        self.calls += 1
        x = np.zeros((1, self.count, 384), dtype=np.float32)
        y = np.zeros((1, self.count, 512), dtype=np.float32)
        x[0, :, 192] = y[0, :, 256] = .75
        x[0, 8, 192] = .1
        return x, y


class FakeDetector:
    def get_inputs(self):
        return [FakeShape("image", [1, 3, 416, 416])]

    def get_outputs(self):
        return [FakeShape("dets"), FakeShape("labels")]

    def run(self, names, payload):
        assert names == ["dets", "labels"]
        assert payload["image"].shape == (1, 3, 416, 416)
        boxes = np.array([[
            [104, 52, 312, 260, .8],
            [20, 10, 156, 210, .9],
            [10, 10, 100, 100, .2],
        ]], dtype=np.float32)
        return boxes, np.array([[0, 5, 0]])


def make_tracker(tmp_path, monkeypatch, *, pose=None, with_detector=False, layout="halpe_26"):
    import sys
    from types import SimpleNamespace

    pose = pose if pose is not None else FakePose()
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=SimpleNamespace,
        InferenceSession=lambda path, *_args, **_kwargs: FakeDetector() if path.endswith("detect.onnx") else pose,
    ))
    model = tmp_path / "pose.onnx"
    model.touch()
    detector = tmp_path / "detect.onnx" if with_detector else None
    if detector is not None:
        detector.touch()
    return RTMPoseTracker(model, layout=layout, detector_path=detector)


def test_automatic_crop_filters_other_objects_and_maps_body(tmp_path, monkeypatch):
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    with make_tracker(tmp_path, monkeypatch, with_detector=True) as tracker:
        np.testing.assert_allclose(tracker.detect_boxes(frame), [[100, 50, 300, 250]], atol=.0001)
        result = tracker.process(frame)
        np.testing.assert_allclose(result.points_px[6], [200, 150], atol=.0001)
        assert not result.valid[8]
        assert not result.points_px.flags.writeable
        mapped = result.mediapipe_body_pixels()
        assert np.isfinite(mapped).all(axis=1).sum() == 16
        assert np.isnan(mapped[[1, 14, 31]]).all()
    with pytest.raises(RuntimeError, match="closed"):
        tracker.process(frame)


def test_ambiguous_crops_skip_inference_and_explicit_crop_works(tmp_path, monkeypatch):
    pose = FakePose()
    with make_tracker(tmp_path, monkeypatch, pose=pose) as tracker:
        frame = np.zeros((200, 150, 3), dtype=np.uint8)
        monkeypatch.setattr(tracker, "detect_boxes", lambda _: np.ones((2, 4)))
        assert tracker.process(frame) is None
        assert pose.calls == 0
        result = tracker.process(frame, (10, 20, 90, 100))
        np.testing.assert_allclose(result.points_px[0], (50, 60), atol=.0001)
        assert pose.calls == 1


def test_rejects_mismatching_model_layout(tmp_path, monkeypatch):
    with make_tracker(tmp_path, monkeypatch, layout="lapa_106") as tracker:
        frame = np.zeros((200, 150, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="lapa_106"):
            tracker.process(frame, (10, 20, 90, 100))


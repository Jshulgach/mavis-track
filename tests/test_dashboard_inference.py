"""Dashboard inference must be optional, bounded and independent of capture."""
import importlib
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from handtrack.applications import _region_inference as inference
from handtrack.applications._dashboard_modes import DashboardModes
from handtrack.applications._landmark_sources import (
    LandmarkObservation,
    mediapipe_views,
)
from handtrack.applications._person_selection import TORSO, PersonView, rig_people
from handtrack.applications._region_geometry import (
    BodyPoseSmoother,
    reconstruct_regions,
)


def wait_for(predicate, app=None, timeout=6):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if app is not None:
            app.processEvents()
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("Inference did not reach the expected state")


def close_dashboard(window):
    """Finish this case on the GUI thread before the next case pumps Qt events."""
    from PyQt5 import sip
    from PyQt5.QtCore import QCoreApplication, QEvent

    worker = window._dashboard_modes.worker
    if worker is not None:
        # Otherwise closeEvent can defer a retry until after mocks are restored.
        worker.request_stop()
        worker.join(timeout=6)
        assert not worker.is_alive(), "Dashboard inference did not stop"
    assert window.close(), "Dashboard unexpectedly deferred shutdown"
    assert not window.landmark_panel.timer.isActive()
    # close() alone hides the window. Do not leave its native children to
    # cyclic GC, which can run on the next inference worker.
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.DeferredDelete)
    assert sip.isdeleted(window)


class Camera:
    def __init__(self, source):
        self.cam_index = source
        self.frame = np.full((48, 64, 3), source, np.uint8)

    def get_snapshot(self):
        return self.frame, time.perf_counter()


class Manager:
    camera_indices = (2, 7)

    def __init__(self):
        self.workers = [Camera(source) for source in self.camera_indices]
        self.stopped = False

    def stop_all(self):
        self.stopped = True


def camera_rig(sources, matrices, offsets, distortion=None):
    if distortion is None:
        distortion = [np.zeros(5) for _ in sources]
    rotations = [np.eye(3) for _ in sources]
    translations = [np.array([x, 0., 0.]) for x in offsets]
    projections = [k @ np.column_stack((r, t)) for k, r, t in zip(matrices, rotations, translations)]
    return SimpleNamespace(calibration_available=True, camera_ids=sources, _enabled_cameras=None,
                           camera_matrices=matrices, dist_coeffs=distortion, R_matrices=rotations,
                           projection_matrices=projections, max_reprojection_error=2.)


@pytest.mark.parametrize("backend, module_name", [
    ("webcam", "mocap_handracker_gui"), ("optitrack_cam_py", "mocap_handtrack_gui"),
])
@pytest.mark.parametrize("detector_label, hand_filter", [("Left", "Right"), ("Right", "Single hand as Right")])
def test_hands_only_dashboard_publishes_calibrated_pose_for_the_rig_bridge(
    backend, module_name, detector_label, hand_filter, app, monkeypatch,
):
    cls = importlib.import_module(f"unity_hand_tracking.{backend}.{module_name}").StereoHandTrackerGUI
    monkeypatch.setattr(cls, "start_udp_broadcast", lambda self: None)
    monkeypatch.setattr(cls, "stop_udp_broadcast", lambda self: None)
    window = cls()
    window.inference_checkbox.setChecked(True)
    window.hand_pref_combo.setCurrentText(hand_filter)
    window.apply_kalman = False
    window.udp_enabled = True
    window._debug_stream_logged = True
    window.tracker = SimpleNamespace(calibration_available=True, camera_ids=(0, 1), get_fps_stats=dict)
    if backend == "optitrack_cam_py":
        monkeypatch.setattr(window, "_update_capture_controls", lambda: None)
        window.calc_splay = False

    points = np.arange(63, dtype=float).reshape(21, 3) / 300 + [0., 0., 1.]
    camera_count = np.full(21, 2)
    camera_count[9] = 1
    labels = [SimpleNamespace(classification=[SimpleNamespace(label=detector_label)])]
    result = SimpleNamespace(multi_handedness=labels, multi_hand_landmarks=[])
    frame = ([], [(points, {0, 1}, np.ones(21, dtype=bool), np.zeros(21), camera_count)], [result], {})
    window._proc_thread = SimpleNamespace(
        error=None, is_alive=lambda: True, get_latest=lambda: frame, get_processing_fps=lambda: 30.,
        result_received_at=(), result_timestamp=5.25)
    rig_packets, legacy_packets = [], []
    window.broadcaster = SimpleNamespace(
        send_rig_pose=lambda *args: rig_packets.append(args),
        send_landmarks=lambda *args: legacy_packets.append(args), send_angles=lambda *_: None)

    window.is_running = True
    try:
        controller = window._dashboard_modes
        assert controller.regions == ("hands",) and not controller.person_selection
        assert not controller.uses_regions
        window.update_frame()
        assert window.is_running and len(rig_packets) == len(legacy_packets) == 1
        _, stamp, body, hands = rig_packets[0]
        assert stamp == 5.25 and body is None and set(hands) == {"right"}
        np.testing.assert_array_equal(hands["right"][camera_count >= 2], points[camera_count >= 2])
        assert np.isnan(hands["right"][9]).all()

        if hand_filter == "Single hand as Right":
            two_hands = [LandmarkObservation(("mediapipe", "rig", side), side, "hand", "rig", "m", stamp,
                                             points, camera_count >= 2, side)
                         for side in ("Left", "Right")]
            controller.publish_calibrated_pose(two_hands, stamp)
            assert len(rig_packets) == 1

        window.tracker.calibration_available = False
        window.update_frame()
        assert len(rig_packets) == 1
    finally:
        window.is_running = False
        window._proc_thread = None
        window.tracker = None
        close_dashboard(window)


def rig_publisher(*, selected=True, udp=True):
    sent = SimpleNamespace(rig=[], landmarks=[], angles=[])
    controller = DashboardModes.__new__(DashboardModes)
    controller.webcam = False
    controller.person_combo = SimpleNamespace(currentData=lambda: "auto" if selected else "off")
    controller.owner = SimpleNamespace(
        model_combo=SimpleNamespace(currentData=lambda: "mediapipe"),
        tracker=SimpleNamespace(calibration_available=True), frame_count=1, hand_preference="Right",
        _hand_matches_preference=lambda side: side == "Right", lsl_broadcaster=object(),
        broadcaster=SimpleNamespace(send_rig_pose=lambda *args, **kwargs: sent.rig.append((args, kwargs))) if udp else None,
        broadcast_landmarks=lambda *args: sent.landmarks.append(args),
        broadcast_joint_angles=lambda *args: sent.angles.append(args),
    )
    return controller, sent


def rig_observation(region, count, timestamp):
    key = ("mediapipe", "rig", "Right" if region == "hand" else "body")
    points = np.arange(count * 3, dtype=float).reshape(count, 3) / 100
    return LandmarkObservation(key, region, region, "rig", "m", timestamp, points, np.ones(count, bool), key)


@pytest.mark.parametrize("selected", [False, True])
def test_rig_packet_preserves_capture_time_despite_inference_delay(selected):
    controller, sent = rig_publisher(selected=selected)
    packet = SimpleNamespace(model="mediapipe", person=1, subject_id="session:1", finished_at=10.4,
                             reconstructed=(rig_observation("body", 33, 9.98), rig_observation("hand", 21, 10.)))
    controller._broadcast_rig_pose(packet)
    assert sent.rig[0][0][1] == 10.
    assert sent.rig[0][1]["subject_id"] == "session:1"


@pytest.mark.parametrize("udp", [False, True])
@pytest.mark.parametrize("loss", ["body_only", "no_reconstruction", "filtered_hand"])
def test_selected_person_publishes_hand_loss_but_keeps_identity_pause(udp, loss):
    controller, sent = rig_publisher(udp=udp)
    hand = rig_observation("hand", 21, 10.)
    body = rig_observation("body", 33, 10.)
    packet = SimpleNamespace(model="mediapipe", person=1, subject_id="session:1", finished_at=10.4,
                             reconstructed=(body, hand))
    controller._broadcast_rig_pose(packet)
    assert len(sent.landmarks) == len(sent.angles) == 1
    if loss == "filtered_hand":
        hand = LandmarkObservation(("mediapipe", "rig", "Left"), "Left", "hand", "rig", "m", 10.,
                                   hand.points, hand.valid, ("mediapipe", "rig", "Left"))
    packet.reconstructed = (body,) if loss == "body_only" else (hand,) if loss == "filtered_hand" else ()
    controller._broadcast_rig_pose(packet)
    assert sent.landmarks[-1] == ([], 0)
    assert sent.angles[-1] == ([],)
    assert len(sent.landmarks) == len(sent.angles) == 2
    if udp and loss == "body_only":
        assert len(sent.rig) == 2 and sent.rig[-1][0][3] == {}
        np.testing.assert_array_equal(sent.rig[-1][0][2], body.points)
    packet.person = None
    controller._broadcast_rig_pose(packet)
    assert len(sent.landmarks) == len(sent.angles) == 2


def test_selected_crop_maps_hand_back_to_camera_pixels():
    frame = np.zeros((480, 640, 3), np.uint8)
    owner = np.zeros(frame.shape[:2], dtype=bool)
    owner[100:300, 250:390] = True
    wrist = SimpleNamespace(x=.5, y=.25, z=.1)
    hand = SimpleNamespace(landmark=[wrist])

    def process(rgb):
        assert rgb.shape[:2] == (232, 172)
        return SimpleNamespace(hands=[hand], faces=[])

    model = SimpleNamespace(process=process, draw=lambda *_: None)
    inference.RegionInferenceWorker._mediapipe_view({"hands": model}, frame, ownership=owner)
    assert (wrist.x, wrist.y, wrist.z) == pytest.approx((.5, 142 / 480, .1 * 172 / 640))


@pytest.mark.parametrize("backend, module_name", [
    ("webcam", "mocap_handracker_gui"), ("optitrack_cam_py", "mocap_handtrack_gui"),
])
@pytest.mark.parametrize("interruption", ["crossing", "departure", "uncalibrated", "uncalibrated_crowd", "view_skew"])
def test_dashboard_person_lock_pauses_calibrated_udp(backend, module_name, interruption, app, monkeypatch):
    from handtrack.tracker._mediapipe_modes import MediaPipeModeTracker

    cls = importlib.import_module(f"unity_hand_tracking.{backend}.{module_name}").StereoHandTrackerGUI
    monkeypatch.setattr(cls, "start_udp_broadcast", lambda self: None)
    monkeypatch.setattr(cls, "stop_udp_broadcast", lambda self: None)
    monkeypatch.setattr(MediaPipeModeTracker, "draw", staticmethod(lambda *_: None))
    window = cls()
    controller = window._dashboard_modes
    manager = Manager()
    matrix = np.array([[40., 0., 32.], [0., 40., 24.], [0., 0., 1.]])
    offsets = (0., -.3)
    window.tracker = camera_rig(manager.camera_indices, [matrix, matrix], offsets)
    window.tracker.cam_mgr = manager
    window.tracker.cleanup = manager.stop_all
    sent, landmark_packets, angle_packets = [], [], []
    window.broadcaster = SimpleNamespace(send_rig_pose=lambda *args, **kwargs: sent.append((args, kwargs)))
    monkeypatch.setattr(window, "broadcast_landmarks", lambda hands, _: landmark_packets.append(hands) if hands else None)
    monkeypatch.setattr(window, "broadcast_joint_angles", lambda angles: angle_packets.append(angles) if angles else None)
    monkeypatch.setattr(inference, "create_person_detector", lambda: SimpleNamespace(close=lambda: None))

    torso = np.zeros((33, 3))
    torso[list(TORSO)] = [[-.10, -.10, 0.], [.10, -.10, 0.], [-.08, .14, 0.], [.08, .14, 0.]]
    initial = [(-.55, -.12, 1.5), (.55, .12, 1.5)]
    preview = interruption in ("uncalibrated", "uncalibrated_crowd", "view_skew")
    if preview:
        if interruption != "uncalibrated_crowd":
            initial = initial[:1]
        window.tracker.calibration_available = interruption == "view_skew"
    sample = {None: initial}
    received = [None]
    detected = {}
    skew = .12 if interruption == "view_skew" else 0.

    def project(points, origin, slot):
        xy, _ = cv2.projectPoints(
            points + origin, np.zeros(3), np.array([offsets[slot], 0., 0.]), matrix, np.zeros(5))
        return xy[:, 0]

    def fake_detect(_, frame, slot):
        detected[slot] = received[0]
        views = []
        for origin in sample[received[0]]:
            xy = project(torso, origin, slot)
            landmarks = [SimpleNamespace(x=x / 64, y=y / 48, visibility=1.) for x, y in xy]
            mask = np.zeros(frame.shape[:2], dtype=np.float32)
            cx, cy = np.rint(xy[0]).astype(int)
            cv2.circle(mask, (cx, cy), 6, 1., -1)
            views.append(PersonView(slot, xy[list(TORSO)], mask, SimpleNamespace(landmark=landmarks), width=64))
        return views if slot == 0 else views[::-1]

    def fake_region(mode, *_):
        def process(rgb):
            assert 0 < np.count_nonzero(rgb) < rgb.size
            slot = manager.camera_indices.index(int(rgb.max()))
            assert detected[slot] == received[0]  # The selected mask comes from this capture batch.
            points = np.zeros((21 if mode == "hands" else 8, 3))
            xy = project(points, initial[0], slot) / [64, 48]
            result = SimpleNamespace(landmark=[SimpleNamespace(x=u, y=v) for u, v in xy])
            if mode == "hands":
                handedness = SimpleNamespace(classification=[SimpleNamespace(label="Left")])
                raw = SimpleNamespace(multi_hand_landmarks=[result], multi_handedness=[handedness])
                return SimpleNamespace(raw=raw, hands=[result], faces=[], poses=[])
            return SimpleNamespace(raw=SimpleNamespace(multi_face_landmarks=[result]), hands=[], faces=[result], poses=[])
        return SimpleNamespace(process=process, close=lambda: None, draw=lambda *_: None)

    monkeypatch.setattr(inference, "detect_people", fake_detect)
    monkeypatch.setattr(inference, "create_mediapipe", fake_region)
    stamp = time.perf_counter()
    received[0] = stamp
    sample[stamp] = initial
    for slot, worker in enumerate(manager.workers):
        worker.get_snapshot = lambda worker=worker, slot=slot: (worker.frame, received[0] - slot * skew)

    def packet_for_stamp():
        packet = controller.worker.snapshot()[0] if controller.worker else None
        return packet if packet and packet.received_at == (received[0], received[0] - skew) else None

    window.is_running = True
    try:
        controller.region_checks["face"].setChecked(True)
        controller.region_checks["pose"].setChecked(True)
        controller.person_combo.setCurrentIndex(1)
        window.inference_checkbox.setChecked(True)
        wait_for(packet_for_stamp, app)
        controller.tick()
        if preview:
            assert {obs.region for obs in packet_for_stamp().observations} == {"hand", "body", "face"}
            assert not packet_for_stamp().reconstructed
            assert not sent and not landmark_packets and not angle_packets
            assert "2D inference" in window.status_label.text()
            return
        assert controller.person_combo.count() == 4
        assert [controller.person_combo.itemText(i) for i in (2, 3)] == ["Person 1", "Person 2"]
        assert {obs.region for obs in packet_for_stamp().observations} == {"hand", "body", "face"}
        assert "Previewing Person 1" in window.status_label.text()
        assert not packet_for_stamp().reconstructed
        assert not sent and not landmark_packets and not angle_packets
        controller.person_combo.setCurrentIndex(controller.person_combo.findData(1))
        wait_for(lambda: packet_for_stamp() and packet_for_stamp().person == 1, app)
        controller.tick()
        assert len(sent) == 1 and sent[0][1]["subject_id"].endswith(":1")
        assert {obs.region for obs in packet_for_stamp().reconstructed} == {"hand", "body", "face"}
        assert set(sent[0][0][3]) == {"right"}
        assert len(landmark_packets) == len(angle_packets) == 1
        np.testing.assert_array_equal(landmark_packets[0][0], sent[0][0][3]["right"])
        np.testing.assert_allclose(sent[0][0][2][list(TORSO)], (torso + initial[0])[list(TORSO)], atol=1e-6)

        controller.region_checks["pose"].setChecked(False)
        wait_for(lambda: packet_for_stamp() and "pose" not in packet_for_stamp().regions, app)
        controller.tick()
        assert sent[-1][0][2] is None and set(sent[-1][0][3]) == {"right"}
        assert sent[-1][1]["subject_id"] == sent[0][1]["subject_id"]
        assert len(sent) == len(landmark_packets) == len(angle_packets) == 2

        frames = [[(-.12, -.12, 1.5), (.12, .12, 1.5)], [initial[1]]] if interruption == "crossing" else [[initial[1]]]
        for index, positions in enumerate(frames, start=1):
            sample[stamp + index * .24] = positions
            received[0] = stamp + index * .24
            wait_for(packet_for_stamp, app)
            controller.tick()
            assert not packet_for_stamp().reconstructed
            assert len(sent) == 2
            assert len(landmark_packets) == len(angle_packets) == 2
        assert controller.person_combo.itemText(2) == "Person 1"
        assert controller.person_combo.itemData(2) != 1  # Visible number is recycled, identity is not.
        assert any({"hands", "face"} <= view.keys() for view in packet_for_stamp().results)
        assert "Previewing Person 1 · stream paused" in window.status_label.text()
    finally:
        close_dashboard(window)
        assert manager.stopped


def test_region_reconstruction_rejects_weak_matches_and_uses_physical_source_ids():
    sources = (2, 7, 4)
    matrices = [np.array([[f, 0., w / 2], [0., f, h / 2], [0., 0., 1.]])
                for f, w, h in [(600., 640, 480), (900., 1280, 720), (450., 800, 600)]]
    offsets = (0., -.2, -.35)
    distortion = [np.array([.08, -.05, .001, .002, 0.])] * 3
    rig = camera_rig(sources, matrices, offsets, distortion)
    expected = np.array([[.07, -.11, 1.3], [.05, .04, 1.6], [-.1, .02, -1.], [.03, .03, 30.]])
    observations = []
    for source, k, offset in zip(sources, matrices, offsets):
        xy, _ = cv2.projectPoints(expected, np.zeros(3), np.array([offset, 0., 0.]), k, distortion[0])
        xy = xy.reshape(-1, 2)
        if source == 4:
            xy[0] += [90., 90.]
        mask = np.array([True, source == 2, True, True])
        key = ("mediapipe", source, "body")
        observations.append(LandmarkObservation(key, "Body", "body", "Image", "px", 1., xy, mask, key))

    reconstructed = reconstruct_regions(observations[::-1], sources, (1., 1.01, 1.02), rig)
    assert len(reconstructed) == 1
    body = reconstructed[0]
    np.testing.assert_array_equal(body.valid, [True, False, False, False])
    np.testing.assert_array_equal(body.camera_counts, [2, 0, 0, 0])
    np.testing.assert_allclose(body.points[0], expected[0], atol=1e-6)
    assert np.isnan(body.points[1:]).all()
    rig._enabled_cameras = {1}
    assert reconstruct_regions(observations, sources, (1., 1.01, 1.02), rig) == ()
    rig._enabled_cameras = None
    assert reconstruct_regions(observations, sources, (1., 1.06, 1.12), rig) == ()


def test_body_wrist_resolves_disagreeing_hand_labels_before_calibrated_fusion():
    sources = (1, 2)
    matrix = np.array([[700., 0., 320.], [0., 700., 240.], [0., 0., 1.]])
    offsets = (0., -.25)
    rig = camera_rig(sources, [matrix, matrix], offsets)
    expected = np.array([.1, -.04, 1.2]) + np.arange(21)[:, None] * [[.001, -.003, .0005]]
    frames = [np.zeros((480, 640, 3), dtype=np.uint8)] * 2
    hands, poses = [], []
    for offset, label in zip(offsets, ("Left", "Right")):
        projected, _ = cv2.projectPoints(expected, np.zeros(3), np.array([offset, 0., 0.]), matrix, np.zeros(5))
        uv = projected.reshape(-1, 2) / [640., 480.]
        points = SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y) for x, y in uv])
        classifier = SimpleNamespace(classification=[SimpleNamespace(label=label)])
        hands.append(SimpleNamespace(multi_hand_landmarks=[points], multi_handedness=[classifier]))
        body = [SimpleNamespace(x=0., y=0., visibility=0.) for _ in range(33)]
        body[15] = SimpleNamespace(x=.2, y=.8, visibility=1.)
        body[16] = SimpleNamespace(x=uv[0, 0], y=uv[0, 1], visibility=1.)
        poses.append(SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=body)))

    stamps = (1., 1.02)
    without_pose = mediapipe_views(frames, hands, sources, stamps, flip=True)
    assert reconstruct_regions(without_pose, sources, stamps, rig) == ()
    observations = mediapipe_views(frames, hands, sources, stamps, flip=True, poses=poses)
    reconstructed = reconstruct_regions(observations, sources, stamps, rig)
    assert len(reconstructed) == 1
    hand = reconstructed[0]
    assert hand.key == ("mediapipe", "rig", "Right") and hand.units == "m"
    np.testing.assert_allclose(hand.points, expected, atol=1e-7)
    assert reconstruct_regions(observations[:1], sources, stamps, rig) == ()


def test_body_smoothing_preserves_missing_points_and_resets_after_gaps():
    key = ("mediapipe", "rig", "body")

    def sample(timestamp, points):
        points = np.array(points, dtype=float)
        return LandmarkObservation(key, "Body", "body", "Rig", "m", timestamp, points,
                                   np.isfinite(points).all(axis=1), key)

    smoother = BodyPoseSmoother()
    first = sample(1., [[0, 0, 0], [2, 0, 0]])
    assert smoother.apply((first,))[0] is first
    next_body = sample(1.03, [[.1, 0, 0], [np.nan] * 3])
    filtered = smoother.apply((next_body,))[0]
    assert 0 < filtered.points[0, 0] < .04
    stronger = BodyPoseSmoother()
    stronger.apply((first,), time_constant=.18)
    assert 0 < stronger.apply((next_body,), time_constant=.18)[0].points[0, 0] < filtered.points[0, 0]
    assert np.isnan(filtered.points[1]).all() and not filtered.valid[1]
    reacquired = sample(1.06, [[.1, 0, 0], [4, 0, 0]])
    assert smoother.apply((reacquired,))[0].points[1, 0] == 4.
    after_gap = sample(1.5, [[.3, 0, 0], [5, 0, 0]])
    assert smoother.apply((after_gap,))[0] is after_gap
    smoother.apply(())
    after_loss = sample(1.53, [[.5, 0, 0], [6, 0, 0]])
    assert smoother.apply((after_loss,))[0] is after_loss


def test_kalman_uses_capture_time_and_only_observed_body_landmarks():
    from handtrack.processing._kalman_filter import Kalman3D

    smoother = BodyPoseSmoother()
    key = ("rtmo", "rig", "body")
    hand = SimpleNamespace(region="hand")
    reference = Kalman3D()
    last = None
    for stamp, x, other in [(1., 0., .3), (1.02, .01, np.nan), (1.10, .05, .8), (1.12, .08, .9)]:
        points = np.array([[x, .3, 1.], [other, 0., 1.]])
        valid = np.isfinite(points).all(axis=1)
        obs = LandmarkObservation(key, "Body", "body", "Rig", "m", stamp, points, valid, key)
        result, untouched = smoother.apply((obs, hand), time_constant=0., method="kalman")
        expected = reference.update(points[0], dt=None if last is None else stamp - last)
        np.testing.assert_allclose(result.points[0], expected)
        np.testing.assert_array_equal(result.valid, valid)
        assert untouched is hand and points[0, 0] == x
        if stamp == 1.02:
            assert np.isnan(result.points[1, 0])
        if stamp == 1.10:
            assert result.points[1, 0] == other
        if stamp == 1.12:
            assert .8 < result.points[1, 0] < .9
        last = stamp


@pytest.mark.parametrize("event", ["gap", "repeat", "rewind", "missing", "invalid_time",
                                   "new_subject", "reset", "switch"])
def test_kalman_restarts_on_discontinuities(event):
    smoother = BodyPoseSmoother()
    key = ("rtmo", "rig", "body")

    def sample(stamp, x, identity=key):
        return LandmarkObservation(key, "Body", "body", "Rig", "m", stamp,
                                   np.array([[x, 0., 1.]]), np.array([True]), identity)

    smoother.apply((sample(1., 0.),), method="kalman")
    if event == "missing":
        assert smoother.apply((), method="kalman") == ()
    elif event == "invalid_time":
        smoother.apply((sample(np.nan, .1),), method="kalman")
    elif event == "reset":
        smoother.reset()
    elif event == "switch":
        lowpass = smoother.apply((sample(1.01, .1),), method="lowpass")
        assert lowpass[0].points[0, 0] == .1
    stamp = {"gap": 1.26, "repeat": 1., "rewind": .99}.get(event, 1.02)
    fresh = sample(stamp, .3, ("different",) if event == "new_subject" else key)
    np.testing.assert_array_equal(smoother.apply((fresh,), method="kalman")[0].points, fresh.points)


def test_worker_rejects_unknown_body_filter():
    worker = inference.RegionInferenceWorker(Manager())
    with pytest.raises(ValueError, match="body filter"):
        worker.configure(enabled=True, regions=("pose",), body_filter_method="unknown")


@pytest.fixture
def models(monkeypatch):
    state = SimpleNamespace(created=[], entered=threading.Event(), gate=None, fail=False,
                            project_points=None)

    class Model:
        def __init__(self, mode, *args):
            state.entered.set()
            if state.gate is not None:
                assert state.gate.wait(5)
            if state.fail:
                raise ImportError("Missing optional dependency: test-model")
            self.mode = mode
            self.closed = False
            state.created.append(self)

        def process(self, rgb):
            if state.project_points is not None:
                points = state.project_points(self.mode, int(rgb[0, 0, 0]))
                pose = points if self.mode == "pose" else None
                hands = [points] if self.mode == "hands" else []
                faces = [points] if self.mode == "face" else []
                handedness = [SimpleNamespace(classification=[SimpleNamespace(label="Right")])]
                return SimpleNamespace(hands=hands, poses=[pose] if pose else [], faces=faces,
                                       raw=SimpleNamespace(pose_landmarks=pose, multi_hand_landmarks=hands,
                                                           multi_handedness=handedness, multi_face_landmarks=faces))
            pose = (SimpleNamespace(landmark=[SimpleNamespace(x=.25, y=.5, visibility=1.)])
                    if self.mode in ("pose", "holistic") else None)
            faces = ([SimpleNamespace(landmark=[SimpleNamespace(x=.3, y=.4)])]
                     if self.mode == "face" else [])
            return SimpleNamespace(hands=[], poses=[self.mode] if pose is not None else [],
                                   faces=faces, raw=SimpleNamespace(
                                       pose_landmarks=pose, multi_face_landmarks=faces))

        def draw(self, frame, result):
            frame[0, 0] = (0, 255, 0)

        def close(self):
            self.closed = True

    monkeypatch.setattr(inference, "create_mediapipe", Model)
    return state


def test_disabled_worker_never_loads_models_or_owns_capture(models):
    manager = Manager()
    worker = inference.RegionInferenceWorker(manager)
    worker.start()
    try:
        time.sleep(.05)
        assert not models.created
        assert worker.snapshot() == (None, "Inference off", None)
        worker.configure(enabled=True, regions=("pose",))
        wait_for(lambda: worker.snapshot()[0] is not None)
        packet = worker.snapshot()[0]
        assert packet.sources == (2, 7)
        assert packet.frames[1][1, 1, 0] == 7
        assert packet.annotated[0][0, 0].tolist() == [0, 255, 0]
        assert not np.shares_memory(packet.frames[0], manager.workers[0].frame)
        assert len(models.created) == 2
        worker.configure(enabled=False)
        assert worker.snapshot()[0] is None
        wait_for(lambda: all(model.closed for model in models.created))
        assert not manager.stopped
    finally:
        worker.request_stop()
        worker.join(6)
    assert not worker.is_alive() and not manager.stopped


def test_switch_during_load_discards_old_mode_and_shutdown_is_nonblocking(models):
    models.gate = threading.Event()
    worker = inference.RegionInferenceWorker(Manager())
    worker.configure(enabled=True, regions=("pose",))
    worker.start()
    try:
        wait_for(models.entered.is_set)
        worker.configure(enabled=True, regions=("face",))
        assert worker.snapshot()[0] is None
        models.gate.set()
        wait_for(lambda: worker.snapshot()[0] is not None)
        assert worker.snapshot()[0].regions == ("face",)
        assert all(model.closed for model in models.created if model.mode == "pose")
        worker.configure(enabled=False)
        assert worker.snapshot()[0] is None
    finally:
        models.gate.set()
        worker.request_stop()
        worker.join(6)
    assert not worker.is_alive() and all(model.closed for model in models.created)


def test_load_failure_keeps_capture_and_can_be_retried(models):
    models.fail = True
    manager = Manager()
    worker = inference.RegionInferenceWorker(manager)
    worker.configure(enabled=True, regions=("hands", "pose", "face"))
    worker.start()
    try:
        wait_for(lambda: worker.snapshot()[2])
        assert "test-model" in worker.snapshot()[2]
        assert worker.is_alive() and not manager.stopped
        models.fail = False
        worker.configure(enabled=True, regions=("hands", "pose", "face"))
        wait_for(lambda: worker.snapshot()[0] is not None)
        assert worker.snapshot()[0].results[0]["pose"].poses == ["pose"]
    finally:
        worker.request_stop()
        worker.join(6)


def test_wilor_uses_one_runtime_for_multiple_views(monkeypatch):
    state = SimpleNamespace(loads=0, closed=False, options=None)

    class Model:
        faces = None

        def __init__(self, options, progress):
            state.loads += 1
            state.options = options
            progress("Loading test checkpoint")

        def process_views(self, frames, **kwargs):
            return tuple(SimpleNamespace(hands=[]) if frame is not None else None for frame in frames)

        def close(self):
            state.closed = True

    monkeypatch.setattr(inference, "create_wilor", Model)
    preview = importlib.import_module("handtrack.applications._wilor_preview")
    monkeypatch.setattr(preview, "draw_wilor", lambda *args, **kwargs: None)
    worker = inference.RegionInferenceWorker(Manager())
    with pytest.raises(ValueError, match="hands only"):
        worker.configure(enabled=True, model="wilor", regions=("face",))
    worker.configure(enabled=True, model="wilor", wilor_options={"device": "cuda", "batch_size": 2})
    worker.start()
    try:
        wait_for(lambda: worker.snapshot()[0] is not None)
        assert state.loads == 1 and len(worker.snapshot()[0].results) == 2
        assert state.options == {"device": "cuda", "batch_size": 2}
    finally:
        worker.request_stop()
        worker.join(6)
    assert state.closed


@pytest.mark.parametrize("backend", ["webcam", "optitrack_cam_py"])
def test_3d_view_buttons_work_with_workspace_and_inference_off(backend, app):
    from handtrack.processing._workspace_origin import WorkspaceOrigin

    suffix = "mocap_handracker_gui" if backend == "webcam" else "mocap_handtrack_gui"
    module = importlib.import_module(f"unity_hand_tracking.{backend}.{suffix}")
    window = module.StereoHandTrackerGUI()
    try:
        window.tracker = SimpleNamespace(calibration_available=True)
        window._dashboard_modes.capabilities()
        window.view_3d_panel.scene.set_workspace(WorkspaceOrigin(np.zeros(3), np.eye(3)))
        window.show()
        app.processEvents()
        assert not window.inference_checkbox.isChecked()
        assert not window.view_3d_panel.isVisible()
        assert window.auto_exposure_checkbox.isChecked()
        assert window.inference_device_combo.currentData() == "cpu"
        assert not window.inference_device_combo.isEnabled()
        controller = window._dashboard_modes
        assert not controller.uses_regions
        window.hand_pref_combo.setCurrentText("Both hands")
        assert controller.uses_regions
        assert controller.broadcast_hand_label("Left", 2) == "Left"
        assert controller.broadcast_hand_label("Right", 2) == "Right"
        window.hand_pref_combo.setCurrentText("Right")
        controller.region_checks["pose"].setChecked(True)
        assert controller.body_smoothing.isEnabled() and controller.body_smoothing.value() == 180
        assert controller.body_filter.currentData() == "lowpass"
        controller.body_smoothing.setValue(60)
        controller.body_filter.setCurrentIndex(controller.body_filter.findData("kalman"))
        assert controller.body_smoothing.isHidden() and not controller.body_smoothing.isEnabled()
        controller.body_filter.setCurrentIndex(controller.body_filter.findData("lowpass"))
        assert not controller.body_smoothing.isHidden() and controller.body_smoothing.value() == 60
        controller.region_checks["pose"].setChecked(False)

        camera_grid = window.video_widget if backend == "webcam" else window.video_grid
        assert window.control_panel.live_scroll.isAncestorOf(window.camera_view_button)
        assert window.control_panel.live_scroll.isAncestorOf(window.reconstruction_view_button)
        assert window.camera_view_button.isChecked() and camera_grid.isVisible()
        window.camera_view_button.click()
        assert not window.camera_preview_checkbox.isChecked()
        assert not camera_grid.isVisible()
        window.analysis_tabs.setCurrentIndex(1)
        window.analysis_tabs.setCurrentIndex(0)
        assert not camera_grid.isVisible()
        window.camera_preview_checkbox.click()
        assert window.camera_view_button.isChecked() and camera_grid.isVisible()

        window.reconstruction_view_button.click()
        assert window.show_3d_checkbox.isChecked()
        assert window.view_3d_panel.isVisible()
        assert window.interactive_3d_checkbox.isChecked()
        assert window.view_3d_panel.scene.isVisible()
        window.interactive_3d_checkbox.setChecked(False)
        assert not window.vis_3d_label.pixmap().isNull()
        window.show_3d_checkbox.click()
        assert not window.view_3d_panel.isVisible()
        assert not window.reconstruction_view_button.isChecked()
        window.show_3d_checkbox.setEnabled(False)
        assert not window.reconstruction_view_button.isEnabled()
        window.show_3d_checkbox.setEnabled(True)
        assert window.reconstruction_view_button.isEnabled()

        window.analysis_tabs.setCurrentIndex(1)
        window.interactive_3d_checkbox.click()
        assert window.analysis_tabs.currentIndex() == 0
        assert window.show_3d_checkbox.isChecked()
        assert window.view_3d_panel.scene.isVisible()
        for checkbox in (window.cb_3d_top, window.cb_3d_front, window.cb_3d_side, window.cb_3d_iso):
            previous = window.vis_3d_label.pixmap().cacheKey()
            assert checkbox.isEnabled()
            checkbox.click()
            assert not window.interactive_3d_checkbox.isChecked()
            assert window.vis_3d_label.isVisible()
            assert window.vis_3d_label.pixmap().cacheKey() != previous
        window.show_3d_checkbox.click()
        assert not window.view_3d_panel.isVisible()
    finally:
        window.tracker = None
        close_dashboard(window)


@pytest.mark.parametrize("backend", ["webcam", "optitrack_cam_py"])
def test_wilor_device_selection_updates_runtime_options(backend, app):
    suffix = "mocap_handracker_gui" if backend == "webcam" else "mocap_handtrack_gui"
    module = importlib.import_module(f"unity_hand_tracking.{backend}.{suffix}")
    window = module.StereoHandTrackerGUI(model="wilor", wilor_device="cpu")
    try:
        combo = window.inference_device_combo
        assert window.control_panel.settings_scroll.isAncestorOf(combo)
        assert combo.isEnabled() and combo.currentData() == "cpu"
        combo.setCurrentIndex(combo.findData("cuda"))
        assert window._wilor_options["device"] == "cuda"
        window.model_combo.setCurrentIndex(window.model_combo.findData("mediapipe"))
        assert not combo.isEnabled() and combo.currentData() == "cpu"
        window.model_combo.setCurrentIndex(window.model_combo.findData("wilor"))
        assert combo.isEnabled() and combo.currentData() == "cuda"
    finally:
        close_dashboard(window)


def test_auto_exposure_adjusts_dark_feed_and_waits_for_fresh_frames():
    from mavis_track._auto_exposure import AutoExposure

    controller = AutoExposure()
    dark = np.full((48, 64, 3), 30, dtype=np.uint8)
    bright = np.full_like(dark, 250)
    assert controller.suggest(dark, 50, 1.) == 125
    assert controller.suggest(dark, 125, 1.1) == 125
    assert controller.suggest(bright, 125, 1.2) < 125


@pytest.mark.parametrize("backend", ["webcam", "optitrack_cam_py"])
def test_dashboard_live_mode_switch_and_error_recovery(backend, app, models, monkeypatch):
    from handtrack.applications._display import ImagePreview

    module = importlib.import_module("unity_hand_tracking." + backend + "." +
                                    ("mocap_handracker_gui" if backend == "webcam" else "mocap_handtrack_gui"))
    cls = module.StereoHandTrackerGUI
    monkeypatch.setattr(cls, "start_udp_broadcast", lambda self: None)
    monkeypatch.setattr(cls, "stop_udp_broadcast", lambda self: None)
    monkeypatch.setattr(cls, "broadcast_landmarks", lambda *args, **kwargs: None)
    monkeypatch.setattr(cls, "broadcast_joint_angles", lambda *args, **kwargs: None)
    window = cls()
    controller = window._dashboard_modes
    assert window.hand_preference == window.hand_pref_combo.currentText() == "Right"
    window.hand_pref_combo.setCurrentText("Any")
    rig_packets = []
    window.broadcaster = SimpleNamespace(send_rig_pose=lambda *args: rig_packets.append(args))
    manager = Manager()
    matrix = np.array([[50., 0., 32.], [0., 50., 24.], [0., 0., 1.]])
    window.tracker = camera_rig(manager.camera_indices, [matrix, matrix], (0., -.1))
    window.tracker.cam_mgr = manager

    def project_points(mode, source):
        # The body point projects to (16, 24) in camera 7.
        origin = {"pose": [-.22, 0., 1.], "hands": [-.36, .1, 1.], "face": [-.18, -.2, 1.]}[mode]
        world = np.array([origin]) + [[0., 0., 0.], [.03, .02, .01]]
        x = 0. if source == 2 else -.1
        pixels, _ = cv2.projectPoints(world, np.zeros(3), np.array([x, 0., 0.]), matrix, np.zeros(5))
        xy = pixels.reshape(-1, 2) / [64., 48.]
        return SimpleNamespace(landmark=[SimpleNamespace(x=u, y=v, visibility=1.) for u, v in xy])

    models.project_points = project_points
    window.video_labels = [ImagePreview(), ImagePreview()]
    window.is_running = True
    try:
        assert not window.inference_checkbox.isChecked()
        checks = controller.region_checks
        assert [check.text() for check in checks.values()] == ["Hands", "Body", "Face"]
        assert controller.regions == ("hands",)
        checks["pose"].setChecked(True)
        checks["hands"].setChecked(False)
        assert window.show_3d_checkbox.isEnabled()
        window.interactive_3d_checkbox.setChecked(False)
        window.show_3d_checkbox.setChecked(True)
        assert controller.worker is None  # Choosing a mode does not enable it.
        models.gate = threading.Event()
        window.inference_checkbox.setChecked(True)
        wait_for(models.entered.is_set, app)
        controller.tick()
        assert all(label.pixmap() is not None for label in window.video_labels)
        assert "Loading" in window.status_label.text()
        models.gate.set()
        wait_for(lambda: controller.worker.snapshot()[0] is not None, app)
        controller.tick()
        assert "per-camera" in window.status_label.text()
        assert "Camera 7:" in controller.details.text()
        window.show()
        window.analysis_tabs.setCurrentIndex(1)
        panel = window.landmark_panel
        source_index = next(i for i in range(panel.source.count())
                            if panel.source.itemData(i) == ("mediapipe", 7, "body"))
        panel.source.setCurrentIndex(source_index)

        def plots_received_motion():
            controller.tick()
            samples = panel.motion.samples
            return bool(samples and np.isfinite(samples[-1].acceleration).all())

        wait_for(plots_received_motion, app)
        np.testing.assert_allclose(panel.motion.samples[-1].position, [16., 24.])
        panel.render()
        assert "px/s²" in panel.readout.text()
        if panel.curves:
            assert all(len(curves[0].getData()[0]) >= 5 for curves in panel.curves)
        window.analysis_tabs.setCurrentIndex(0)
        if backend == "webcam":
            # A failed hands runtime must not disable a different inference mode.
            window._proc_thread = SimpleNamespace(error="old hands failure", is_alive=lambda: True,
                                                 set_inference_enabled=lambda enabled: None)
            window.update_frame()
            assert window.inference_checkbox.isChecked()
            window._proc_thread = None
        pose_models = [model for model in models.created if model.mode == "pose"]
        for wanted in (("pose", "face"), ("hands", "pose", "face"), ("hands", "pose"),
                       ("hands", "face"), ("face",), ("pose",)):
            for region, check in checks.items():
                check.setChecked(region in wanted)
            def selected_packet(wanted=wanted):
                packet = controller.worker.snapshot()[0]
                return packet is not None and packet.regions == wanted

            wait_for(selected_packet, app)
            controller.tick()
            packet = controller.worker.snapshot()[0]
            assert all(tuple(view) == wanted for view in packet.results)
            expected_regions = {"pose": "body", "hands": "hand", "face": "face"}
            assert {item.region for item in packet.reconstructed} == {expected_regions[region] for region in wanted}
            assert window.show_3d_checkbox.isChecked()
            assert "Calibrated 3D active" in window.status_label.text()
            if wanted == ("hands", "pose", "face"):
                _, _, rig_body, rig_hands = rig_packets[-1]
                np.testing.assert_allclose(rig_body[0], [-.22, 0., 1.], atol=1e-6)
                assert "left" in rig_hands
                window.hand_pref_combo.setCurrentText("Right")
                controller._broadcast_rig_pose(packet)
                assert rig_packets[-1][3] == {}
                window.hand_pref_combo.setCurrentText("Any")
                assert not window.vis_3d_label.pixmap().isNull()
                window.interactive_3d_checkbox.setChecked(True)
                app.processEvents()
                assert window.view_3d_panel.interactive
                assert window.view_3d_panel.scene.isVisible() and not window.vis_3d_label.isVisible()
                assert len(window.view_3d_panel.scene._objects) == 3
                assert not window.view_3d_panel.scene.grab().isNull()
                window.analysis_tabs.setCurrentIndex(1)
                assert not window.view_3d_panel.isVisible()
                window.analysis_tabs.setCurrentIndex(0)
                assert window.view_3d_panel.scene.isVisible()
                window.interactive_3d_checkbox.setChecked(False)
                assert window.vis_3d_label.isVisible()
                with monkeypatch.context() as fixed_packet:
                    fixed_packet.setattr(controller.worker, "snapshot", lambda packet=packet: (packet, "ready", None))
                    controller.tick()
                    previous = window.vis_3d_label.pixmap().cacheKey()
                    window.cb_3d_top.click()
                    controller.tick()
                    assert window.vis_3d_label.pixmap().cacheKey() != previous
                    window.show_3d_checkbox.click()
                    assert not window.view_3d_panel.isVisible()
                    window.show_3d_checkbox.click()
                    assert window.view_3d_panel.isVisible()
                np.testing.assert_allclose(panel.observations[("mediapipe", "rig", "body")].points[0],
                                           [-.22, 0., 1.], atol=1e-6)
                assert panel.observations[("mediapipe", "rig", "face")].units == "m"
                assert panel.observations[("mediapipe", "rig", "Left")].units == "m"
            if wanted == ("pose", "face"):
                assert pose_models and all(not model.closed for model in pose_models)
                assert [model for model in models.created if model.mode == "pose"] == pose_models
                assert ("mediapipe", 7, "body") in panel.observations
                assert ("mediapipe", 7, "face", 0) in panel.observations
            if wanted == ("hands", "face"):
                assert rig_packets[-1][2] is None and set(rig_packets[-1][3]) == {"left"}
            assert window.tracker.cam_mgr is manager and not manager.stopped
        models.fail = True
        checks["face"].setChecked(True)
        wait_for(lambda: controller.worker.snapshot()[2], app)
        controller.tick()
        assert not window.inference_checkbox.isChecked()
        assert "test-model" in window.status_label.text()
        assert all(label.pixmap() is not None for label in window.video_labels)
        models.fail = False
        window.inference_checkbox.setChecked(True)
        wait_for(lambda: controller.worker.snapshot()[0] is not None, app)
        for check in checks.values():
            check.setChecked(False)
        controller.tick()
        assert window.inference_checkbox.isChecked() and not controller.enabled
        assert controller.worker.snapshot()[0] is None
        assert "select Hands, Body, or Face" in window.status_label.text()
        assert all(label.pixmap() is not None for label in window.video_labels)
        window.inference_checkbox.setChecked(False)
        checks["hands"].setChecked(True)
        assert window.show_3d_checkbox.isEnabled()
        assert not manager.stopped
        controller.stop()
        previous = controller.worker
        previous.join(6)
        checks["pose"].setChecked(True)
        checks["hands"].setChecked(False)
        window.inference_checkbox.setChecked(True)
        controller.tick()
        assert controller.worker is previous and not previous.is_alive()
        controller.start()
        wait_for(lambda: controller.worker.snapshot()[0] is not None, app)
        assert controller.worker is not previous
    finally:
        models.gate.set()
        window.tracker = None
        window.is_running = False
        close_dashboard(window)
        app.processEvents()

@pytest.mark.parametrize("backend", ["webcam", "optitrack_cam_py"])
@pytest.mark.parametrize("size,zoom", [
    ((800, 600), 100), ((800, 600), 150), ((1024, 768), 100), ((1024, 768), 150),
    ((1366, 768), 100), ((1366, 768), 150), ((1280, 720), 125), ((1024, 600), 125),
])
def test_three_camera_dashboard_fits_small_screens_and_text_zoom(backend, size, zoom, app, monkeypatch):
    from PyQt5.QtCore import QCoreApplication, QEvent, QPoint
    from PyQt5.QtWidgets import QPushButton

    from handtrack.applications._display import ImagePreview
    module = importlib.import_module("unity_hand_tracking." + backend + "." +
                                    ("mocap_handracker_gui" if backend == "webcam" else "mocap_handtrack_gui"))
    cls = module.StereoHandTrackerGUI
    monkeypatch.setattr(cls, "start_udp_broadcast", lambda self: None)
    monkeypatch.setattr(cls, "stop_udp_broadcast", lambda self: None)
    # Simulate each logical desktop size without depending on the CI monitor.
    monkeypatch.setattr(module, "fit_window_to_screen", lambda *args, **kwargs: None)
    window = cls(mode="holistic")
    panel = window.control_panel
    scroll = panel.live_scroll
    grid = getattr(window, "video_widget", None) or window.video_grid
    layout = grid.reset(3)
    window.video_labels = []
    for index in range(3):
        label = ImagePreview()
        layout.addWidget(label, index // grid.columns, index % grid.columns)
        window.video_labels.append(label)
    grid.set_image_aspect(4/3)
    window._dashboard_modes.details.setText("Camera 0: 2 hands, 1 body, 1 face\n"
                                           "Camera 1: 2 hands, 1 body, 1 face\n"
                                           "Camera 2: 2 hands, 1 body, 1 face")
    try:
        window.show()
        # Normalize the test baseline to 10pt at 96 DPI; offscreen Qt can report
        # a different logical font DPI from the real desktop used by the CLI.
        window._control_font.setPointSizeF(10.*96/window.logicalDpiY())
        window.resize(*size)
        window.text_size_spin.setValue(zoom)
        window._refresh_display()
        for _ in range(5):
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
        assert window.width() == size[0] and window.height() == size[1]
        checks = window._dashboard_modes.region_checks
        assert window._dashboard_modes.regions == ("hands", "pose", "face")
        assert all(check.font().pointSizeF() == pytest.approx(window._control_font.pointSizeF()*zoom/100)
                   for check in checks.values())
        assert all(label.width() >= 45 and label.height() >= 45 for label in window.video_labels)
        for label in window.video_labels:
            top_left = label.mapTo(grid, QPoint(0, 0))
            assert grid.rect().contains(top_left)
            assert grid.rect().contains(top_left + QPoint(label.width()-1, label.height()-1))
        record_button = window.recording.record_button if backend == "webcam" else window.record_btn
        assert all(panel.session.isAncestorOf(button) for button in (window.start_btn, record_button))
        trial = window.recording if backend == "webcam" else window
        controls = (*checks.values(), window.inference_checkbox, window.model_combo, window.camera_view_combo,
                    window.show_3d_checkbox, trial.trial_name_edit, trial.record_directory_edit,
                    *scroll.widget().findChildren(QPushButton))
        if zoom == 125:
            assert scroll.verticalScrollBar().maximum() == scroll.horizontalScrollBar().maximum() == 0, (
                panel.size(), panel.display_width(window.width()), scroll.viewport().size(),
                scroll.widget().minimumSizeHint(), panel.live_layout.minimumSize())
            for control in controls:
                top_left = control.mapTo(scroll.viewport(), QPoint())
                bottom_right = top_left + control.rect().bottomRight()
                assert scroll.viewport().rect().contains(top_left)
                assert scroll.viewport().rect().contains(bottom_right)
        for control in controls:
            scroll.ensureWidgetVisible(control)
            app.processEvents()
            center = control.mapTo(scroll.viewport(), control.rect().center())
            assert scroll.viewport().rect().contains(center)
        for section, control in (("Display", window.text_size_spin),
                                 ("Inference and smoothing", window.kalman_save_btn)):
            panel.show_settings(section)
            app.processEvents()
            panel.settings_scroll.ensureWidgetVisible(control)
            app.processEvents()
            center = control.mapTo(panel.settings_scroll.viewport(), control.rect().center())
            assert panel.settings_scroll.viewport().rect().contains(center)
            assert record_button.isVisible()
        panel.show_settings("Diagnostics")
        app.processEvents()
        assert not panel.sections["Inference and smoothing"].isChecked()
        details = window._dashboard_modes.details
        required_height = details.heightForWidth(details.width())
        assert 0 < required_height <= details.height()
        panel.tabs.setCurrentWidget(scroll)
        window.camera_view_combo.setCurrentIndex(1)
        assert grid._fill and all(label._fill for label in window.video_labels)
        # A large 3D preview image must shrink inside the existing window.
        from PyQt5.QtGui import QPixmap
        window.vis_3d_label.setPixmap(QPixmap(1920, 1080))
        window.view_3d_panel.show()
        window._refresh_display()
        app.processEvents()
        assert window.width() == size[0] and window.height() == size[1]
        assert grid.width() >= 45 and window.vis_3d_label.width() >= 45
        window.interactive_3d_checkbox.setChecked(True)
        window._refresh_display()
        app.processEvents()
        assert window.width() == size[0] and window.height() == size[1]
        assert window.view_3d_panel.scene.width() >= 45 and window.view_3d_panel.scene.height() >= 45
    finally:
        close_dashboard(window)
        app.processEvents()

@pytest.mark.parametrize("backend", ["webcam", "optitrack_cam_py"])
def test_move_to_smaller_monitor_clamps_window_to_desktop(backend, app, monkeypatch):
    from PyQt5.QtCore import QRect
    from PyQt5.QtWidgets import QApplication

    module = importlib.import_module("unity_hand_tracking." + backend + "." +
                                    ("mocap_handracker_gui" if backend == "webcam" else "mocap_handtrack_gui"))
    cls = module.StereoHandTrackerGUI
    monkeypatch.setattr(cls, "start_udp_broadcast", lambda self: None)
    monkeypatch.setattr(cls, "stop_udp_broadcast", lambda self: None)
    window = cls()
    signal = SimpleNamespace(connect=lambda callback: None, disconnect=lambda callback: None)
    screen = SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 800, 600),
                             logicalDotsPerInchChanged=signal)
    monkeypatch.setattr(QApplication, "primaryScreen", staticmethod(lambda: screen))
    try:
        window.resize(1200, 800)
        window._on_display_screen_changed(screen)
        assert window.width() <= 776 and window.height() <= 576
        assert window._display_screen is screen
    finally:
        close_dashboard(window)
        app.processEvents()


def test_webcam_calibration_notice_survives_inference_off_and_explains_2d_mode(app, monkeypatch):
    from unity_hand_tracking.webcam import mocap_handracker_gui as module
    monkeypatch.setattr(module.StereoHandTrackerGUI, 'start_udp_broadcast', lambda self: None)
    monkeypatch.setattr(module.StereoHandTrackerGUI, 'stop_udp_broadcast', lambda self: None)
    monkeypatch.setattr(module.StereoHandTrackerGUI, 'broadcast_landmarks', lambda *args: None)
    monkeypatch.setattr(module.StereoHandTrackerGUI, 'broadcast_joint_angles', lambda *args: None)
    window = module.StereoHandTrackerGUI()
    try:
        window.tracker = SimpleNamespace(cam_mgr=Manager(), calibration_available=True,
                                         calibration_file='saved-rig.npz', calibration_error=None)
        window.is_running = True
        window._dashboard_modes.start()
        for _ in range(3):
            window._dashboard_modes.tick()
        assert 'Calibration loaded' in window.calibration_label.text()
        assert 'saved-rig.npz' in window.calibration_label.toolTip()
        assert window.show_3d_checkbox.isEnabled()
        window._dashboard_modes.region_checks["pose"].setChecked(True)
        assert 'Calibration loaded' in window.calibration_label.text()
        assert 'rig 3D available' in window.calibration_label.text()
        assert window.show_3d_checkbox.isEnabled()
        assert 'selected MediaPipe regions' in window.show_3d_checkbox.toolTip()
        window._dashboard_modes.region_checks["pose"].setChecked(False)
        window.tracker.calibration_available = False
        window.tracker.calibration_error = 'focus expected 9, got 12; restore saved setting'
        window._dashboard_modes._cap_state = None
        window._dashboard_modes.capabilities()
        for _ in range(3):
            window._dashboard_modes.tick()
        assert 'focus expected 9, got 12' in window.calibration_label.text()
        assert not window.show_3d_checkbox.isEnabled()
    finally:
        window.tracker = None
        window.is_running = False
        close_dashboard(window)
        app.processEvents()

@pytest.mark.parametrize("backend, module_name", [
    ("webcam", "mocap_handracker_gui"), ("optitrack_cam_py", "mocap_handtrack_gui"),
])
@pytest.mark.parametrize("body_backend", ["rtmpose", "rtmo"])
def test_body_backend_uses_person_lock_and_calibrated_udp(backend, module_name, body_backend, app, monkeypatch):
    from mavis_track.rtmpose import RTMPoseResult

    cls = importlib.import_module(f"unity_hand_tracking.{backend}.{module_name}").StereoHandTrackerGUI
    monkeypatch.setattr(cls, "start_udp_broadcast", lambda self: None)
    monkeypatch.setattr(cls, "stop_udp_broadcast", lambda self: None)
    monkeypatch.setenv("MAVIS_RTMPOSE_MODEL", "body.onnx")
    monkeypatch.setenv("MAVIS_RTMPOSE_DETECTOR", "detector.onnx")
    monkeypatch.setenv("MAVIS_RTMO_MODEL", "rtmo.zip")
    manager = Manager()
    matrix = np.array([[60., 0., 32.], [0., 60., 24.], [0., 0., 1.]])
    offsets = (0., -.25)
    tracker = camera_rig(manager.camera_indices, [matrix, matrix], offsets)
    tracker.cam_mgr = manager
    tri_positions = np.empty((26, 3))
    tri_positions[:] = [.01, .02, 1.6]
    tri_positions[[5, 6, 8, 10, 11, 12]] = [[-.18, -.16, 1.6], [.18, -.16, 1.6],
                                            [.24, .02, 1.54], [.20, .12, 1.40],
                                            [-.12, .22, 1.6], [.12, .22, 1.6]]
    valid = np.zeros(26, dtype=bool)
    valid[[5, 6, 8, 10, 11, 12]] = True
    stamp = time.perf_counter()
    snapshots = {}
    for slot, worker in enumerate(manager.workers):
        snapshots[worker.cam_index] = (worker.frame, stamp)
        worker.get_snapshot = lambda worker=worker: snapshots[worker.cam_index]
    closed = []
    cropped = threading.Event()

    def fake_rtmpose(model, detector, threshold):
        assert (model, detector) == ("body.onnx", "detector.onnx")
        assert 0. <= threshold <= 1.
        def process(frame, _box):
            slot = manager.camera_indices.index(int(frame[0, 0, 0]))
            pixels, _ = cv2.projectPoints(tri_positions, np.zeros(3), np.array([offsets[slot], 0., 0.]),
                                          matrix, np.zeros(5))
            current = valid
            if cropped.is_set():
                current = np.zeros_like(valid)
                current[[6, 8, 10, 11 + slot]] = True
            return RTMPoseResult("halpe_26", pixels[:, 0], np.ones(26), current)
        return SimpleNamespace(detect_boxes=lambda _: np.array([[4, 3, 62, 46]]),
                               process=process, close=lambda: closed.append(True))

    def fake_rtmo(model, threshold):
        assert model == "rtmo.zip"
        rtmpose = fake_rtmpose("body.onnx", "detector.onnx", threshold)
        box = np.array([4, 3, 62, 46])
        return SimpleNamespace(
            process=lambda frame: [(box, rtmpose.process(frame, box).mediapipe_body_pixels())],
            close=rtmpose.close,
        )

    monkeypatch.setattr(inference, "create_rtmpose", fake_rtmpose)
    monkeypatch.setattr(inference, "create_rtmo", fake_rtmo)
    window = cls(mode="pose")
    controller = window._dashboard_modes
    window.tracker = tracker
    sent = []
    window.broadcaster = SimpleNamespace(send_rig_pose=lambda *args, **kwargs: sent.append((args, kwargs)))
    monkeypatch.setattr(window, "broadcast_landmarks", lambda *_: None)
    monkeypatch.setattr(window, "broadcast_joint_angles", lambda *_: None)

    def last_packet():
        if controller.worker is None:
            return None
        packet, _, error = controller.worker.snapshot()
        assert error is None, error
        return packet

    try:
        assert controller.body_backend == "mediapipe"
        assert controller.rtmpose_person_fallback.isHidden()
        controller.body_combo.setCurrentIndex(controller.body_combo.findData(body_backend))
        assert not controller.rtmpose_person_fallback.isHidden()
        assert not controller.rtmpose_person_fallback.isChecked()
        assert controller.person_selection
        assert not controller.person_combo.model().item(0).isEnabled()
        window.is_running = True
        window.inference_checkbox.setChecked(True)
        controller.apply()
        wait_for(last_packet, app)
        controller.tick()

        packet = last_packet()
        assert packet.person is not None and len(sent) == 1
        assert {obs.key[0] for obs in (*packet.observations, *packet.reconstructed)} == {body_backend}
        args, metadata = sent[0]
        assert args[1] == stamp and metadata == {"subject_id": packet.subject_id, "body_backend": body_backend}
        points = args[2]
        mp_slots = [11, 12, 14, 16, 23, 24]
        np.testing.assert_allclose(points[mp_slots], tri_positions[[5, 6, 8, 10, 11, 12]], atol=1e-6)
        assert np.isnan(np.delete(points, mp_slots, axis=0)).all()

        # The views now share only the right shoulder as a torso anchor.
        # Each still sees the right arm and one other anchor from the confirmed lock.
        cropped.set()

        def replay_at(offset):
            fresh_stamp = stamp + offset
            snapshots.update({worker.cam_index: (worker.frame, fresh_stamp) for worker in manager.workers})
            wait_for(lambda: last_packet() is not None
                     and last_packet().received_at == (fresh_stamp,) * 2, app)
            controller.tick()
            return last_packet()

        assert not replay_at(.06).reconstructed
        assert len(sent) == 1
        controller.rtmpose_person_fallback.setChecked(True)
        continued = replay_at(.12)
        assert continued.subject_id == packet.subject_id
        assert continued.person_status.startswith("Arm anchors")
        assert len(sent) == 2
        assert sent[-1][1] == metadata
        np.testing.assert_allclose(sent[-1][0][2][[12, 14, 16]], tri_positions[[6, 8, 10]], atol=1e-6)

        # Continued frames cannot refresh the torso confirmation time.
        assert not replay_at(.21).reconstructed and len(sent) == 2
        tracker.calibration_available = False
        cropped.clear()
        assert not replay_at(.26).reconstructed and len(sent) == 2
    finally:
        window.is_running = False
        window.tracker = None
        close_dashboard(window)
    assert len(closed) == 1


def test_rtmpose_rejects_impossible_shoulder_in_calibrated_matching_and_fusion():
    # With near-zero reprojection error this is still a false anatomical match.
    # The other torso anchors and the right arm agree across both cameras.
    matrix = np.array([[700., 0., 320.], [0., 700., 240.], [0., 0., 1.]])
    sources, offsets = (2, 7), (0., -.60)
    stamps = (1., 1.02)
    rig = camera_rig(sources, [matrix, matrix], offsets)
    positions = np.zeros((33, 3))
    slots = [11, 12, 14, 16, 23, 24]
    positions[slots] = [[-.2, -.16, 5.5], [.18, -.16, 1.6], [.24, .02, 1.54],
                        [.20, .12, 1.40], [-.12, .22, 1.6], [.12, .22, 1.6]]
    valid = np.isin(np.arange(33), slots)
    matching, observations = [], []
    for i, (source, offset, stamp) in enumerate(zip(sources, offsets, stamps)):
        pixels, _ = cv2.projectPoints(positions, np.zeros(3), np.array([offset, 0., 0.]), matrix, np.zeros(5))
        pixels = pixels[:, 0]
        matching.append([PersonView(i, pixels[list(TORSO)], np.ones((10, 10)), None)])
        key = ("rtmpose", source, "body")
        observations.append(LandmarkObservation(key, "", "body", "", "px", stamp, pixels, valid, key))

    groups, ambiguous = rig_people(matching, sources, stamps, rig, check_torso=True)
    assert len(groups) == 1 and not ambiguous
    np.testing.assert_allclose(groups[0][0], positions[[12, 23, 24]].mean(axis=0), atol=1e-8)

    body, = reconstruct_regions(observations, sources, stamps, rig)
    assert not body.valid[11] and np.isnan(body.points[11]).all() and body.camera_counts[11] == 0
    assert body.valid[slots[1:]].all()
    np.testing.assert_allclose(body.points[slots[1:]], positions[slots[1:]], atol=1e-8)

    # Without corroborating hips, neither contradictory shoulder can authorize a person match.
    for views in matching:
        views[0].points[2:] = np.nan
    assert rig_people(matching, sources, stamps, rig, check_torso=True) == ([], False)

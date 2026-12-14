"""Simulation of selection, crossings, and calibrated subject isolation."""

import cv2
import numpy as np

from handtrack.applications._person_selection import (
    PersonLock,
    PersonView,
    RTMPoseBoxCache,
    detect_people,
    rig_people,
    selected_pixels,
)


def group(x):
    return np.array([x, 0., 1.5]), {0: object(), 1: object()}


def test_crossing_pauses_and_requires_new_selection_even_if_only_bystander_remains():
    lock = PersonLock()
    people, selected, _ = lock.update([group(-.5), group(.5)], 1., visible_count=2)
    assert selected is None
    original, other = people
    lock.select(original)
    _, selected, _ = lock.update([group(-.35), group(.35)], 1.1, visible_count=2)
    assert selected == original
    people, selected, status = lock.update([group(-.12), group(.12)], 1.2, visible_count=2)
    assert selected is None and not people and "paused" in status
    people, selected, status = lock.update([group(.5)], 1.3, visible_count=1)
    assert selected is None and "choose again" in status
    assert original not in people and other not in people
    lock.select(next(iter(people)))
    _, selected, _ = lock.update([group(.51)], 1.4, visible_count=1)
    assert selected in people


def test_person_leaving_does_not_switch_and_short_missing_views_pause():
    lock = PersonLock()
    _, original, _ = lock.update([group(0.)], 1., visible_count=1)
    _, selected, _ = lock.update([], 1.04, visible_count=1)
    assert selected is None
    _, selected, _ = lock.update([group(.01)], 1.09, visible_count=1)
    assert selected == original
    _, selected, _ = lock.update([group(.02), group(1.)], 1.19, visible_count=2)
    assert selected == original
    for timestamp in (1.29, 1.39, 1.49):
        _, selected, status = lock.update([group(.99)], timestamp, visible_count=1)
        assert selected is None and "lost" in status


def test_isolation_masks_overlapping_pixels():
    frame = np.full((8, 8, 3), 200, dtype=np.uint8)
    near = np.zeros((8, 8), dtype=np.float32)
    far = near.copy()
    near[1:7, 1:5] = 1.
    far[1:7, 4:7] = 1.
    selected = PersonView(0, np.zeros((4, 2)), near, None)
    other = PersonView(0, np.zeros((4, 2)), far, None)
    masked, valid = selected_pixels(frame, selected, [selected, other])
    assert np.all(masked[2, 2] == 200)
    assert not masked[2, 4].any() and not masked[2, 6].any()
    assert valid[0, 2]  # A coarse mask can miss thin foreground detail near an edge.
    assert not valid[:, 4:7][far[:, 4:7] > 0].any()


def test_slow_inference_keeps_the_same_identity():
    lock = PersonLock()
    _, selected, _ = lock.update([group(0.)], 1., visible_count=1)
    _, again, status = lock.update([group(.04)], 1.7, visible_count=1)
    assert again == selected and status == "Person 1 locked"


def test_rig_association_follows_geometry_instead_of_per_camera_order():
    from types import SimpleNamespace

    k = np.array([[700., 0., 320.], [0., 700., 240.], [0., 0., 1.]])
    sources, offsets = (2, 5), (0., -.3)
    tracker = SimpleNamespace(
        camera_ids=sources, _enabled_cameras=None, camera_matrices=[k, k], dist_coeffs=[np.zeros(5)] * 2,
        R_matrices=[np.eye(3)] * 2, max_reprojection_error=3.,
        projection_matrices=[k @ np.column_stack((np.eye(3), [dx, 0., 0.])) for dx in offsets])
    shape = np.array([[-.16, 0., 0.], [.16, 0., 0.], [-.12, .33, 0.], [.12, .33, 0.]])
    people = [shape + [-.3, -.2, 1.5], shape + [.5, .1, 1.8]]
    detections = []
    for slot, dx in enumerate(offsets):
        views = []
        for ident, xyz in enumerate(people):
            points, _ = cv2.projectPoints(xyz, np.zeros(3), np.array([dx, 0., 0.]), k, np.zeros(5))
            views.append(PersonView(slot, points[:, 0], np.ones((5, 5), np.float32), ident))
        detections.append(views if slot == 0 else views[::-1])
    groups, ambiguous = rig_people(detections, sources, (1., 1.02), tracker)
    assert not ambiguous and len(groups) == 2
    for center, views in groups:
        ident = views[0].landmarks
        assert ident == views[1].landmarks
        np.testing.assert_allclose(center, people[ident].mean(axis=0), atol=1e-8)
    for view in detections[1]:
        view.points[2:] = np.nan  # Hips cropped in one view.
    groups, ambiguous = rig_people(detections, sources, (1., 1.02), tracker)
    assert not ambiguous and len(groups) == 2
    assert all(views[0].landmarks == views[1].landmarks for _, views in groups)
    assert rig_people(detections, sources, (1., 1.3), tracker) == ([], False)
    tracker.camera_ids = (*sources, 9)
    current = [PersonView(2, view.points, view.mask, view.landmarks) for view in detections[0]]
    with_late_camera, ambiguous = rig_people([*detections, current], tracker.camera_ids, (1., 1.02, 1.12), tracker)
    assert not ambiguous and len(with_late_camera) == 2
    assert all(set(views) == {0, 1} for _, views in with_late_camera)
    tracker.camera_matrices.append(k)
    tracker.dist_coeffs.append(np.zeros(5))
    tracker.R_matrices.append(np.eye(3))
    tracker.projection_matrices.append(tracker.projection_matrices[0])
    # Cameras 2 and 9 have effectively no baseline, but either can pair with 5.
    groups, ambiguous = rig_people([*detections, current], tracker.camera_ids, (1., 1.02, 1.03), tracker)
    assert not ambiguous and len(groups) == 2
    assert all(set(views) == {0, 1, 2} and views[0].landmarks == views[1].landmarks == views[2].landmarks
               for _, views in groups)


def test_selected_tasks_pose_draws_with_the_active_mediapipe_backend():
    from types import SimpleNamespace

    from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

    from handtrack.applications._region_inference import RegionInferenceWorker

    # Real Tasks landmarks exercise the adapter and real drawing code on both
    # Tasks installations and the supported Intel Mac legacy installation.
    landmarks = [NormalizedLandmark(x=.25 + (i % 5) * .1, y=.2 + (i // 5) * .08,
                                    z=0., visibility=1., presence=1.) for i in range(33)]
    frame = np.zeros((100, 100, 3), np.uint8)
    mask = SimpleNamespace(numpy_view=lambda: np.ones((100, 100), np.float32))
    detector = SimpleNamespace(detect=lambda _: SimpleNamespace(pose_landmarks=[landmarks], segmentation_masks=[mask]))
    view, = detect_people(detector, frame, 0)
    results, annotated, overlay = RegionInferenceWorker._mediapipe_view({}, frame, pose=view.landmarks)
    assert len(results["pose"].poses[0].landmark) == 33
    np.testing.assert_allclose(view.points[0], [landmarks[11].x * 100, landmarks[11].y * 100])
    assert np.any(annotated) and np.any(overlay)
    assert not frame.any()


def test_tasks_landmark_adapter_keeps_unavailable_confidence_missing():
    from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

    from mavis_track._mediapipe import _landmarks

    point, = _landmarks([NormalizedLandmark(x=.1, y=.2, z=.3, visibility=None, presence=None)]).landmark
    np.testing.assert_allclose([point.x, point.y, point.z], [.1, .2, .3], rtol=1e-6)
    if hasattr(point, "HasField"):
        assert not point.HasField("visibility") and not point.HasField("presence")
    else:
        assert point.visibility is None and point.presence is None


def test_rtmpose_box_cache_only_reuses_a_recent_single_detection_once():
    from types import SimpleNamespace

    frame = np.zeros((10, 10, 3), np.uint8)
    cached = RTMPoseBoxCache()
    single = np.array([[1, 1, 9, 9]])
    outputs = iter([single, single + 1, single + 2, np.vstack((single, single + 2)),
                    np.empty((0, 4)), single + 3, single + 4, single + 5])
    model = SimpleNamespace(detect_boxes=lambda _: next(outputs))

    np.testing.assert_array_equal(cached.detect(model, frame, 1.00), single)
    np.testing.assert_array_equal(cached.detect(model, frame, 1.06), single)
    np.testing.assert_array_equal(cached.detect(model, frame, 1.08), single + 1)
    np.testing.assert_array_equal(cached.detect(model, frame, 1.141), single + 2)
    assert len(cached.detect(model, frame[:9], 1.15)) == 2
    assert len(cached.detect(model, frame[:9], 1.16)) == 0
    np.testing.assert_array_equal(cached.detect(model, frame[:9], 1.17), single + 3)
    np.testing.assert_array_equal(cached.detect(model, frame[:9], 0.), single + 4)
    np.testing.assert_array_equal(cached.detect(model, frame[:9], None), single + 5)


def test_arm_fallback_preserves_torso_identity_and_confirmation(monkeypatch):
    from dataclasses import replace

    from handtrack.applications import _person_selection as selection

    points = np.array([[20., 22.], [44., 22.], [25., 45.], [39., 45.]])
    views = {slot: PersonView(slot, points, np.ones((64, 64)), None, 64) for slot in range(2)}
    center = np.array([0., 0., 1.6])
    different_center = center + [.4, 0., 0.]
    current = views
    calls = []

    def arm_match(*args, **kwargs):
        assert kwargs == {"check_torso": True, "arm_assisted": True}
        calls.append(True)
        return [(different_center, current)], False

    monkeypatch.setattr(selection, "rig_people", arm_match)
    lock = PersonLock()

    def continue_at(stamp, detections=None):
        if detections is None:
            detections = [[view] for view in current.values()]
        return lock.continue_with_arms(detections, (2, 7), (stamp, stamp), None, stamp)

    assert continue_at(1.) is None
    assert not calls
    _, selected, _ = lock.update([(center, views)], 1., visible_count=1)
    assert selected is not None

    assert continue_at(1.06, [[views[0], views[0]], [views[1]]]) is None
    assert not calls
    current = {0: views[0], 1: replace(views[1], points=points + 8.)}
    assert continue_at(1.06) is None

    current = {slot: replace(view, points=points + 1.) for slot, view in views.items()}
    tracks, identity, _ = continue_at(1.18)
    assert identity == selected and tracks[identity][1] == current
    np.testing.assert_array_equal(tracks[identity][0], center)
    assert lock.stamp == 1. and lock.tracks[identity][1] == views
    assert continue_at(1.181) is None

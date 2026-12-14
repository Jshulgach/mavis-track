import numpy as np

from mavis_track._torso_fallback import LeftShoulderFallback


def body():
    points = np.full((33, 3), np.nan)
    points[[11, 12, 14, 16, 23, 24]] = [
        [-.20, 0., 1.4], [.20, 0., 1.4], [.25, -.28, 1.32], [.34, -.32, 1.1],
        [-.15, 0., .90], [.15, 0., .90],
    ]
    return points


def test_estimate_preserves_observations_and_expires_on_original_reference():
    fallback = LeftShoulderFallback()
    observed = body()
    assert fallback.update("person-a", 10., observed) is None
    current = observed + [.02, .01, 0.]
    current[11] = np.nan
    expected = observed[11] + [.02, .01, 0.]
    np.testing.assert_allclose(fallback.update("person-a", 10.08, current), expected)
    np.testing.assert_allclose(fallback.update("person-a", 10.12, current), expected)
    assert np.isnan(current[11]).all()
    assert fallback.update("person-a", 10.121, current) is None


def test_estimation_requires_same_person_and_current_rig_anchors():
    fallback = LeftShoulderFallback()
    observed = body()
    current = observed.copy()
    current[11] = np.nan
    fallback.update("person-a", 1., observed)
    assert fallback.update("person-b", 1.02, current) is None
    fallback.update("person-b", 1.04, observed)
    current[24] = np.nan
    assert fallback.update("person-b", 1.06, current) is None
    current[24] = observed[24]
    assert fallback.update("person-b", 1.08, current) is None


def test_estimate_stops_when_the_shoulder_returns_or_the_pose_jumps():
    fallback = LeftShoulderFallback()
    observed = body()
    fallback.update("person-a", 1., observed)
    current = observed.copy()
    current[11] = np.nan
    assert fallback.update("person-a", 1.02, current + [.5, 0., 0.]) is None
    restored = observed + [.02, .01, 0.]
    assert fallback.update("person-a", 1.04, restored) is None
    assert fallback.update(None, None, None) is None
    assert fallback.update("person-a", 1.06, current) is None

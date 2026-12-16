"""Regression tests for offline complete-camera-blackout experiments."""

import numpy as np
import pytest

from handtrack.processing._emg_occlusion import (
    CONTEXT,
    EMBARGO_S,
    encode_emg,
    predict_blackout,
    predict_fold,
    split_frames,
    windows,
)


def fixture_track():
    rng = np.random.default_rng(51)
    t = np.arange(1600) / 50
    signal = rng.uniform(1, 20, (len(t), 6))
    points = np.repeat(np.log1p(signal[:, :3])[:, None], 2, axis=1) / 100
    return t, signal, points


def test_embargo_and_disjoint_test_frames():
    t, _, _ = fixture_track()
    all_tests = []
    for fold in range(5):
        train, test = split_frames(t, fold)
        all_tests.append(test.copy())
        assert np.min(np.abs(t[train, None] - t[test])) > EMBARGO_S
        for mask, fitting in ((train, True), (test, False)):
            mask[120] = False
            w = windows(t, mask, 24, train=fitting)
            assert len(w) > 0
            assert all(mask[k - CONTEXT : k + 26 + CONTEXT].all() for k in np.unique(w.left))
            assert (w.left < w.at).all() and (w.at < w.right).all()
            if not fitting:
                assert len(np.unique(w.at)) == len(w)
    assert (np.sum(all_tests, axis=0) == 1).all()


def test_no_hidden_label_or_test_normalization_leak():
    t, signal, points = fixture_track()
    train, test = split_frames(t, 2)
    other = signal.copy()
    other[test] *= 10
    np.testing.assert_allclose(encode_emg(other, train)[train], encode_emg(signal, train)[train])
    _, w, predicted, fitted = next(predict_fold(points, t, signal, 2, [15]))
    assert fitted.all()
    gap = w.left == w.left[0]
    truth = points[w.at]
    # The synthetic motion is driven by the signal, so the aligned model should win.
    err = np.mean((predicted - truth[:, :, None]) ** 2, axis=(0, 1, 3))
    assert err[2] < min(err[0], err[1], err[3])
    points[w.at[gap]] = np.nan
    _, _, hidden, _ = next(predict_fold(points, t, signal, 2, [15]))
    np.testing.assert_allclose(hidden[gap], predicted[gap])
    points[w.left[0], 0] = np.nan
    _, _, missing, _ = next(predict_fold(points, t, signal, 2, [15]))
    assert np.isnan(missing[gap, 0]).all() and np.isfinite(missing[gap, 1]).all()


def test_no_signal_padding_or_crossing_dropouts():
    t, signal, points = fixture_track()
    signal[705:735] = np.nan
    _, w, predicted, _ = next(predict_fold(points, t, signal, 2, [8]))
    assert np.all((w.right + CONTEXT < 705) | (w.left - CONTEXT >= 735))
    assert np.isfinite(predicted).all()


def test_real_gap_requires_both_flanks_and_never_reads_interior():
    t, signal, points = fixture_track()
    expected = predict_blackout(points, t, signal, 702, 753)
    points[703:753] = np.nan
    result = predict_blackout(points, t, signal, 702, 753)
    np.testing.assert_allclose(result, expected)
    assert np.isnan(points[703:753]).all()
    assert result.shape == (50, 2, 3, 3)
    with pytest.raises(ValueError, match="complete measured"):
        predict_blackout(points, t, signal, 703, 753)
    with pytest.raises(ValueError, match="short gap"):
        predict_blackout(points, t, signal, 702, 792)
    signal[720] = np.nan
    with pytest.raises(ValueError, match="Missing EMG"):
        predict_blackout(points, t, signal, 702, 753)


def test_cross_recording_prediction_uses_no_target_training_labels():
    t, signal, points = fixture_track()
    source = points.copy(), t, signal
    _, w, first, _ = next(predict_fold(points, t, signal, 0, [24], source=source))
    # Other test windows can supply flank context, so change only the final
    # gap when checking invariance to its own hidden measurements.
    points[w.at[-24:]] = 100
    _, _, second, _ = next(predict_fold(points, t, signal, 0, [24], source=source))
    np.testing.assert_allclose(first[-24:], second[-24:])


def test_geometry_is_independent_of_rig_origin_and_rotation():
    t, signal, points = fixture_track()
    pose = predict_blackout(points, t, signal, 650, 675)
    rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    shifted = predict_blackout(points @ rot + 1, t, signal, 650, 675)
    np.testing.assert_allclose(shifted, pose @ rot + 1)

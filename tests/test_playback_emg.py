import numpy as np
import pytest

from handtrack.applications._playback_emg import load_emg


def sidecar(tmp_path, **overrides):
    data = {"time_s": [0, 1, 2, 6, 7], "rms_uv": [[1, np.nan]] * 5, "channels": ["A-000", "A-001"]}
    np.savez(tmp_path / "signal.npz", **{**data, **overrides})
    return {"file": "signal.npz", "anchors_s": [[0, 0.3], [2, 2.32], [5, 5.35]], "window_ms": 100}


def test_registration_and_gaps(tmp_path):
    signal = load_emg(tmp_path, sidecar(tmp_path), [0, 10])
    assert signal.offset == pytest.approx(0.3)
    assert signal.scale == pytest.approx(1.01)
    assert signal.residual_ms < 1e-8
    assert signal.sample(0) is None
    assert signal.sample(2.30) == 1
    assert signal.sample(2.32) == 2
    assert signal.sample(5) is None
    assert signal.sample(7.37) == 4
    assert signal.sample(7.38) is None
    assert signal.groups() == {"A": [0, 1]}


@pytest.mark.parametrize(
    "anchors", [[[0, 1]], [[0, 1], [1, 0]], [[1, 0], [1, 1]], [[0, 0], [1, np.nan]], [[0, 20], [1, 21]]]
)
def test_reject_unpaired_or_nonoverlapping_clocks(tmp_path, anchors):
    with pytest.raises(ValueError):
        load_emg(tmp_path, dict(sidecar(tmp_path), anchors_s=anchors), [0, 10])


@pytest.mark.parametrize(
    "bad",
    [
        {"channels": ["A", "A"]},
        {"channels": ["A"]},
        {"time_s": [0, 1, 1, 2, 3]},
        {"rms_uv": [[-1, 0]] * 5},
        {"rms_uv": [[np.inf, 0]] * 5},
        {"channels": np.array(["A", "B"], dtype=object)},
    ],
)
def test_invalid_envelopes(tmp_path, bad):
    with pytest.raises(ValueError):
        load_emg(tmp_path, sidecar(tmp_path, **bad), [0, 10])

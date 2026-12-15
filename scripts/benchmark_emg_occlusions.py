"""Evaluate camera blackouts on synchronized, single-subject Studio hand takes.

Run from the installed share/mavis-track/scripts directory or with src on
PYTHONPATH. Keep predictions and optical labels outside Git with the recordings.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from handtrack.applications._playback import TIPS
from handtrack.applications._reprojection import Review, read_manifest
from handtrack.processing._emg_occlusion import predict_fold

METHODS = ("linear", "geometry", "assisted", "shifted")


def prepare(d):
    if d.mode != "hand" or not d.calibrated or d.emg is None:
        raise ValueError("Select a calibrated hand take with synchronized EMG")
    if not np.isfinite(d.subjects).all() or len(np.unique(d.subjects)) != 1:
        raise ValueError("Use a single continuous participant track")
    if not np.allclose(np.diff(d.times), 1 / d.hz, rtol=0.1):
        raise ValueError("This experiment requires a regular camera timeline")
    envelope = np.full((len(d.times), len(d.emg.channels)), np.nan)
    for i, seconds in enumerate(d.times):
        sample = d.emg.sample(seconds)
        if sample is not None:
            envelope[i] = d.emg.values[sample]
    views = d.used.sum(1)
    points = np.where((views >= 2)[..., None], d.xyz, np.nan)
    return points, d.times, envelope


def evaluate(d, destination, gaps, other=None):
    points, times, envelope = prepare(d)
    views = d.used.sum(1)
    source = None
    if other is not None:
        if set(d.videos) & set(other.videos) or d.emg.channels != other.emg.channels or d.hz != other.hz:
            raise ValueError("Transfer needs distinct recordings with matching channels and frame rates")
        source = prepare(other)
    destination.mkdir(parents=True, exist_ok=False)
    print(d.name, len(points), "frames,", np.isfinite(envelope).all(1).sum(), "paired", flush=True)
    for fold in range(5 if source is None else 1):
        for gap, w, predicted, trained in predict_fold(points, times, envelope, fold, gaps, source=source):
            # Scoring happens only after prediction. No interior camera data are
            # passed as features, even for neighboring joints or other views.
            reference = points[w.at]
            np.savez(
                destination / f"gap-{gap}-fold-{fold}.npz",
                at=w.at,
                left=w.left,
                right=w.right,
                seconds=d.times[w.at],
                time_anchored=(d.times[w.at] >= d.emg.anchors[0, 1])
                & (d.times[w.at] <= d.emg.anchors[-1, 1]),
                views=views[w.at],
                trained=trained,
                methods=METHODS,
                predicted_m=predicted.astype("f"),
                reference_m=reference.astype("f"),
            )
        print("fold", fold, "complete", flush=True)
    for gap in gaps:
        errors = []
        for path in sorted(destination.glob(f"gap-{gap}-fold-*.npz")):
            with np.load(path, allow_pickle=False) as section:
                err = section["predicted_m"] - section["reference_m"][:, :, None]
                errors.append(np.linalg.norm(err[:, TIPS], axis=-1).reshape(-1, len(METHODS)))
        if not errors:
            print(gap, "no paired windows")
            continue
        err = np.concatenate(errors) * 1000
        paired = err[np.isfinite(err).all(1)]
        if not len(paired):
            print(gap, "no paired fingertip references")
            continue
        means = paired.mean(0, dtype=float).round(3).tolist()
        print(gap, len(paired), "mean fingertip mm", dict(zip(METHODS, means)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--takes", type=int, nargs="+", default=[0], help="Zero-based take indices")
    parser.add_argument("--gaps", type=int, nargs="+", default=[3, 8, 15, 24, 50])
    parser.add_argument("--transfer", action="store_true", help="Train exclusively on the other take")
    args = parser.parse_args()
    takes = read_manifest(args.manifest)
    if args.transfer and len(args.takes) != 2:
        parser.error("Transfer requires two take indices")
    for n, i in enumerate(args.takes):
        other = Review(*takes[args.takes[1 - n]]) if args.transfer else None
        evaluate(Review(*takes[i]), args.output / f"take-{i}", args.gaps, other)


if __name__ == "__main__":
    main()

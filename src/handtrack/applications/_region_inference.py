"""Bounded, lazy per-camera region inference attached to existing capture."""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from types import SimpleNamespace

import cv2
import numpy as np

from ._landmark_sources import LandmarkObservation, mediapipe_views
from ._person_selection import (
    PersonLock,
    create_person_detector,
    detect_people,
    person_numbers,
    rig_people,
    selected_pixels,
)
from ._region_geometry import BodyPoseSmoother, reconstruct_regions


@dataclass(frozen=True)
class RegionPacket:
    sources: tuple
    frames: tuple
    annotated: tuple
    overlays: tuple
    results: tuple
    received_at: tuple
    finished_at: float
    revision: int
    model: str
    regions: tuple[str, ...]
    observations: tuple[LandmarkObservation, ...] = ()
    reconstructed: tuple[LandmarkObservation, ...] = ()
    people: tuple[int, ...] = ()
    person: int | None = None
    person_status: str | None = None
    subject_id: str | None = None


def create_mediapipe(mode, detection, tracking):
    from handtrack.tracker._mediapipe_modes import MediaPipeModeTracker
    return MediaPipeModeTracker(mode, min_detection_confidence=detection,
                                min_tracking_confidence=tracking)


def create_wilor(options, progress):
    from mavis_track.wilor import WiLoRMultiViewTracker
    return WiLoRMultiViewTracker(**options, progress=progress, source_id="dashboard")


class RegionInferenceWorker(threading.Thread):
    """Own models, processing and overlay drawing; never open/stop cameras."""

    def __init__(self, manager, *, tracker=None):
        super().__init__(daemon=True, name="dashboard-region-inference")
        self.manager = manager
        self.tracker = tracker
        self._lock = threading.RLock()
        self._stop_requested = threading.Event()
        self._revision = 0
        self._enabled = False
        self._config = None
        self._packet = None
        self.state = "Inference off"
        self.error = None
        self._models = {}
        self._model_person = None
        self._wilor = None
        self._pool = None
        self._person_detectors = []
        self._person_request = (0, None)

    def configure(self, *, enabled, model="mediapipe", regions=("hands",),
                  detection=.5, tracking=.5, wilor_options=None, smooth_body=True,
                  body_smoothing_seconds=.18, select_person=False):
        regions = tuple(regions)
        if (model not in ("mediapipe", "wilor") or (not regions and not select_person)
                or set(regions) - {"hands", "pose", "face"} or len(set(regions)) != len(regions)):
            raise ValueError("Unknown inference model or tracking region")
        if model == "wilor" and (regions != ("hands",) or select_person):
            raise ValueError("WiLoR supports hands only; select MediaPipe for body/face")
        options = dict(wilor_options or {})
        config = (model, regions, float(detection), float(tracking), tuple(sorted(options.items())),
                  float(body_smoothing_seconds) if smooth_body else 0., bool(select_person))
        with self._lock:
            if config == self._config and bool(enabled) == self._enabled:
                return
            self._config, self._enabled = config, bool(enabled)
            self._revision += 1
            self._packet = None
            if enabled:
                self.error = None
                self.state = f"Loading {model} {' + '.join(regions)}…"
            elif not self.error:
                self.state = "Inference off"

    def choose_person(self, person):
        with self._lock:
            self._person_request = (self._person_request[0] + 1, person)
            self._revision += 1
            self._packet = None

    def snapshot(self):
        with self._lock:
            return self._packet, self.state, self.error

    def request_stop(self):
        self._stop_requested.set()
        with self._lock:
            self._revision += 1
            self._packet = None
            self.state = "Stopping inference…"

    def _state(self, revision, text):
        with self._lock:
            if revision == self._revision and not self._stop_requested.is_set():
                self.state = text

    def _close_models(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        for models in self._models.values():
            self._close_detectors(models)
        self._models.clear()
        self._model_person = None
        self._close_detectors(self._person_detectors)
        self._person_detectors.clear()
        if self._wilor is not None:
            self._close_detectors([self._wilor])
            self._wilor = None

    @staticmethod
    def _close_detectors(models):
        for model in models:
            try:
                model.close()
            except Exception:
                logging.getLogger(__name__).exception("Inference model cleanup failed")

    def _sync_mediapipe_models(self, regions, source_count, detection, tracking):
        for region in self._models.keys() - set(regions):
            self._close_detectors(self._models.pop(region))
        for region in regions:
            if region not in self._models:
                detectors = self._models[region] = []
                for _ in range(source_count):
                    detectors.append(create_mediapipe(region, detection, tracking))

    @staticmethod
    def _mediapipe_view(models, frame, preview=None, pose=None, ownership=None):
        if frame is None:
            return {}, None, None
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = 0, 0, width, height
        if ownership is not None and max(width, height) > 256:
            x, y, w, h = cv2.boundingRect(ownership.astype(np.uint8))
            pad = round(.08 * max(w, h))
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
        cropped = (x0, y0, x1, y1) != (0, 0, width, height)
        reduced = frame[y0:y1, x0:x1]
        if reduced.shape[1] > 640:
            reduced = cv2.resize(reduced, (640, round(reduced.shape[0] * 640 / reduced.shape[1])))
        rgb = cv2.cvtColor(reduced, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = {}
        annotated, overlay = (frame if preview is None else preview).copy(), np.zeros_like(frame)
        if pose is not None:
            from handtrack.tracker._mediapipe_modes import MediaPipeModeTracker

            result = results["pose"] = SimpleNamespace(
                raw=SimpleNamespace(pose_landmarks=pose), hands=[], faces=[], poses=[pose])
            MediaPipeModeTracker.draw(annotated, result)
            MediaPipeModeTracker.draw(overlay, result)
        for region, model in models.items():
            result = results[region] = model.process(rgb)
            if cropped:
                # Restore the original image coordinates for overlays and triangulation.
                for landmarks in (*result.hands, *result.faces):
                    for point in landmarks.landmark:
                        point.x = (x0 + point.x * (x1 - x0)) / width
                        point.y = (y0 + point.y * (y1 - y0)) / height
                        if getattr(point, "z", None) is not None:
                            point.z *= (x1 - x0) / width
            model.draw(annotated, result)
            model.draw(overlay, result)
        return results, annotated, overlay

    def _selected_views(self, frames, sources, stamps, regions, lock, detection, tracking):
        output = [None] * len(frames)
        if not self._person_detectors:
            for _ in sources:
                self._person_detectors.append(create_person_detector())
        requested = [self._pool.submit(detect_people, detector, frame, i)
                     for i, (detector, frame) in enumerate(zip(self._person_detectors, frames))]
        detections = [future.result() for future in requested]
        calibrated = getattr(self.tracker, "calibration_available", False)
        stamp = max(stamp for stamp in stamps if stamp is not None)
        groups, ambiguous = rig_people(detections, sources, stamps, self.tracker) if calibrated else ([], False)
        tracks, selected, status = lock.update(groups, stamp, ambiguous=ambiguous,
                                               visible_count=max(map(len, detections)))
        if selected is not None:
            views, preview_id = tracks[selected][1], selected
        else:
            views, preview_id = lock.preview_views(tracks, detections, stamp)
            if views:
                if preview_id in tracks:
                    action = "stream paused; choose again" if lock.paused else "choose a person to stream"
                    status = f"Previewing Person {person_numbers(tracks)[preview_id]} · {action}"
                else:
                    status = "2D inference · " + ("waiting for matching calibrated views" if calibrated else
                                                   "calibration required for 3D streaming")
        if views:
            if preview_id != self._model_person:
                for models in self._models.values():
                    self._close_detectors(models)
                self._models.clear()
                self._model_person = preview_id
            self._sync_mediapipe_models(tuple(region for region in regions if region != "pose"),
                                        len(sources), detection, tracking)
        futures = {}
        poses, masks = {}, {}
        for slot, candidate in views.items():
            poses[slot] = SimpleNamespace(pose_landmarks=candidate.landmarks)
            models = {name: self._models[name][slot] for name in regions if name != "pose"}
            pose = candidate.landmarks if "pose" in regions else None
            masked, owner = selected_pixels(frames[slot], candidate, detections[slot]) if models else (None, None)
            if owner is not None and owner.any():
                masks[sources[slot]] = owner
            else:
                models = {}
            if models or pose is not None:
                futures[slot] = self._pool.submit(self._mediapipe_view, models,
                                                  masked if models else frames[slot], frames[slot], pose,
                                                  owner if models else None)
        for slot, future in futures.items():
            output[slot] = future.result()
        # Inferred views already own their display buffers. Allocate raw-only
        # previews for the remaining cameras instead of duplicating every frame.
        for slot, frame in enumerate(frames):
            if output[slot] is None:
                output[slot] = ({}, frame.copy(), np.zeros_like(frame)) if frame is not None else ({}, None, None)
        numbers = person_numbers(tracks)
        labelled = {ident: track[1] for ident, track in tracks.items()} or {None: views}
        for identifier, candidates in labelled.items():
            color = ((90, 235, 128) if selected is not None and identifier == selected else
                     (235, 210, 95) if identifier is not None and identifier == preview_id else (90, 180, 240))
            for slot, candidate in candidates.items():
                visible = candidate.points[np.isfinite(candidate.points).all(axis=1)]
                if not len(visible):
                    continue
                point = tuple(np.rint(visible.mean(axis=0)).astype(int))
                for image in output[slot][1:]:
                    cv2.putText(image, f"Person {numbers.get(identifier, 1)}", point, cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
        return output, tracks, selected, status, masks, poses

    @staticmethod
    def _selected_observation(observation, mask):
        if observation.region == "body":
            return observation
        if mask is None:
            return None
        xy = observation.points
        h, w = mask.shape
        inside = observation.valid & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        indices = xy[inside].astype(int)
        inside[inside] = mask[indices[:, 1], indices[:, 0]]
        if observation.region == "hand" and (len(inside) != 21 or not inside[0] or inside[[5, 9, 13, 17]].sum() < 2):
            return None
        return replace(observation, valid=inside) if inside.any() else None

    def run(self):
        loaded = None
        last_stamps = last_revision = None
        body_filter = BodyPoseSmoother()
        person_lock = PersonLock()
        last_request = 0
        last_person = None
        try:
            while not self._stop_requested.is_set():
                with self._lock:
                    enabled, revision, config = self._enabled, self._revision, self._config
                    person_request, requested_person = self._person_request
                if not enabled:
                    if loaded is not None:
                        self._close_models()
                        loaded = None
                    self._stop_requested.wait(.02)
                    continue
                try:
                    model, regions, detection, tracking, option_items, body_smoothing_seconds, select_person = config
                    region_names = " + ".join("body" if region == "pose" else region for region in regions)
                    workers = list(self.manager.workers)
                    sources = tuple(worker.cam_index if hasattr(worker, "cam_index") else i
                                    for i, worker in enumerate(workers))
                    parameters = option_items if model == "wilor" else (detection, tracking)
                    key = (model, sources, parameters, select_person)
                    if loaded != key:
                        if loaded is not None and loaded[-1] != select_person:
                            person_lock = PersonLock()
                        self._close_models()
                        self._state(revision, f"Loading {model} {region_names}…")
                        if model == "wilor":
                            self._wilor = create_wilor(
                                dict(option_items), lambda text, rev=revision: self._state(rev, text))
                        else:
                            self._pool = ThreadPoolExecutor(max_workers=max(1, min(4, len(sources))),
                                                            thread_name_prefix="region-view")
                        loaded, last_stamps = key, None
                        last_person = None
                    if model == "mediapipe" and not select_person:
                        self._sync_mediapipe_models(regions, len(sources), detection, tracking)
                    if person_request != last_request:
                        person_lock.select(requested_person)
                        last_request = person_request
                    with self._lock:
                        if revision != self._revision or not self._enabled:
                            continue
                    if revision != last_revision:
                        last_revision, last_stamps = revision, None
                        body_filter.previous = None
                    snapshots = [worker.get_snapshot() for worker in workers]
                    stamps = tuple(stamp if frame is not None else None for frame, stamp in snapshots)
                    if stamps == last_stamps or not any(frame is not None for frame, _ in snapshots):
                        self._stop_requested.wait(.01)
                        continue
                    last_stamps = stamps
                    # Own the images independently of native capture or its shutdown.
                    frames = tuple(frame.copy() if frame is not None else None for frame, _ in snapshots)
                    self._state(revision, f"Running {model} {region_names}")
                    observations = []
                    reconstructed = ()
                    people, person, person_status = (), None, None
                    if model == "wilor":
                        from ._wilor_preview import draw_wilor
                        results, annotated, overlays = [], [], []
                        for frame, result in zip(frames, self._wilor.process_views(frames, color="bgr")):
                            results.append({"hands": result} if result is not None else {})
                            image, overlay = (frame.copy(), np.zeros_like(frame)) if frame is not None else (None, None)
                            if result is not None:
                                draw_wilor(image, result, self._wilor.faces)
                                draw_wilor(overlay, result, self._wilor.faces)
                            annotated.append(image)
                            overlays.append(overlay)
                    else:
                        if select_person:
                            views, tracks, person, person_status, masks, selected_poses = self._selected_views(
                                frames, sources, stamps, regions, person_lock, detection, tracking)
                            people = tuple(sorted(tracks))
                            if person != last_person:
                                body_filter.previous = None
                            last_person = person_lock.selected
                        else:
                            tasks = [
                                self._pool.submit(self._mediapipe_view,
                                                  {region: self._models[region][index] for region in regions}, frame)
                                for index, frame in enumerate(frames)
                            ]
                            views = [task.result() for task in tasks]
                        results = tuple(view[0] for view in views)
                        annotated = tuple(view[1] for view in views)
                        overlays = tuple(view[2] for view in views)
                        poses = ([selected_poses.get(slot) for slot in range(len(sources))] if select_person else
                                 [view.get("pose") for view in results])
                        for region in regions:
                            observations.extend(mediapipe_views(
                                frames, [view.get(region) for view in results],
                                sources, stamps, mode=region, flip=True, poses=poses))
                        if select_person:
                            observations = [accepted for obs in observations
                                            if (accepted := self._selected_observation(obs, masks.get(obs.key[1])))
                                            is not None]
                        if not select_person or person is not None:
                            reconstruction_stamps = (tuple(stamp if slot in selected_poses else None
                                                           for slot, stamp in enumerate(stamps))
                                                     if select_person else stamps)
                            reconstructed = reconstruct_regions(observations, sources, reconstruction_stamps, self.tracker)
                        if body_smoothing_seconds > 0:
                            reconstructed = body_filter.apply(reconstructed, body_smoothing_seconds)
                    packet = RegionPacket(sources, frames, tuple(annotated), tuple(overlays),
                                          tuple(results), stamps, time.perf_counter(), revision, model,
                                          regions, tuple(observations), reconstructed, people, person, person_status,
                                          f"{person_lock.session}:{person}" if person is not None else None)
                    with self._lock:
                        if revision == self._revision and self._enabled and not self._stop_requested.is_set():
                            self._packet = packet
                except Exception as exc:  # noqa: BLE001 - Optional/native model boundary; preserve capture.
                    self._close_models()
                    loaded = None
                    with self._lock:
                        if revision == self._revision:
                            self.error = str(exc)
                            self.state = f"{model} {region_names} unavailable: {exc}"
                            self._enabled = False
                            self._packet = None
                    self._stop_requested.wait(.02)
        finally:
            self._close_models()
            with self._lock:
                self._packet = None

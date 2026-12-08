"""Associate one subject across calibrated camera views before region inference."""

from dataclasses import dataclass
from itertools import combinations, product
from uuid import uuid4

import cv2
import numpy as np

from mavis_track._capture import MAX_RECEIPT_SKEW

from ._region_geometry import _triangulate

TORSO = (11, 12, 23, 24)
MAX_PEOPLE = 6
MAX_LOCK_GAP = 1.5
PREVIEW_GAP = .5


def person_numbers(people):
    """Number visible people while retaining their separate session identities."""
    return dict(zip(sorted(people), range(1, len(people) + 1)))


def create_person_detector():
    import mediapipe as mp

    from mavis_track._mediapipe_models import model_path

    vision = mp.tasks.vision
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path("pose"))),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=MAX_PEOPLE,
        output_segmentation_masks=True,
    ))


@dataclass
class PersonView:
    slot: int
    points: np.ndarray
    mask: np.ndarray
    landmarks: object
    width: int = 0


def detect_people(detector, frame, slot):
    if frame is None:
        return []
    height, width = frame.shape[:2]
    reduced = cv2.resize(frame, (480, max(1, round(height * 480 / width)))) if width > 480 else frame
    import mediapipe as mp

    from mavis_track._mediapipe import _landmarks

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(reduced, cv2.COLOR_BGR2RGB))
    result = detector.detect(image)
    views = []
    for landmarks, mask in zip(result.pose_landmarks, result.segmentation_masks or []):
        points = np.array([[landmarks[i].x * width, landmarks[i].y * height]
                           if (landmarks[i].visibility or 0.) >= .5 and (landmarks[i].presence or 0.) >= .5
                           else [np.nan, np.nan]
                           for i in TORSO])
        views.append(PersonView(slot, points, mask.numpy_view().copy(), _landmarks(landmarks), width))
    return views


def _pair_center(a, b, pixels, rays, matrices, threshold):
    pair = [a, b]
    xy = np.asarray([pixels[i] for i in pair])
    valid = np.isfinite(xy).all(axis=2)
    shared = valid.all(axis=0).sum()
    if shared < 2:
        return None
    rig = _triangulate(xy, valid, np.asarray([matrices[i] for i in pair]),
                       np.asarray([rays[i] for i in pair]), threshold)
    inliers = np.isfinite(rig).all(axis=1)
    return rig[inliers].mean(axis=0) if inliers.sum() >= max(2, shared - 1) else None


def rig_people(detections, sources, stamps, tracker):
    """Return unique multi-view person groups and an unresolved-identity flag."""
    indices = {source: index for index, source in enumerate(tracker.camera_ids)
               if tracker._enabled_cameras is None or index in tracker._enabled_cameras}
    usable = {slot: stamp for slot, (source, stamp, views) in enumerate(zip(sources, stamps, detections))
              if source in indices and stamp is not None
              and any(np.isfinite(view.points).all(axis=1).sum() >= 2 for view in views)}
    if len(usable) < 2:
        return [], False
    # Prefer the largest recent synchronized group, even if a faster camera has since published.
    windows = [(end, {slot for slot, stamp in usable.items() if 0 <= end - stamp <= MAX_RECEIPT_SKEW})
               for end in set(usable.values())]
    _, matched_slots = max(windows, key=lambda window: (len(window[1]), window[0]))
    by_slot = {}
    candidate, pixels, rays, matrices, focal_lengths = [], [], [], [], []
    for slot, (source, views) in enumerate(zip(sources, detections)):
        if slot not in matched_slots:
            continue
        index = indices[source]
        k = tracker.camera_matrices[index]
        by_slot[slot] = []
        for view in views:
            if np.isfinite(view.points).all(axis=1).sum() < 2:
                continue
            undistorted = cv2.undistortPoints(view.points[:, None], k, tracker.dist_coeffs[index])[:, 0]
            direction = np.column_stack((undistorted, np.ones(len(undistorted))))
            ray = direction @ tracker.R_matrices[index]
            by_slot[slot].append(len(candidate))
            candidate.append(view)
            pixels.append((direction @ k.T)[:, :2])
            rays.append(ray / np.linalg.norm(ray, axis=1, keepdims=True))
            matrices.append(tracker.projection_matrices[index])
            focal_lengths.append(k[0, 0])

    links = {}
    neighbors = [set() for _ in candidate]
    for left, right in combinations(by_slot.values(), 2):
        for a, b in product(left, right):
            # Torso landmarks from different views are less precise than calibration corners.
            threshold = max(tracker.max_reprojection_error, .012 * min(focal_lengths[a], focal_lengths[b]))
            center = _pair_center(a, b, pixels, rays, matrices, threshold)
            if center is not None:
                links[frozenset((a, b))] = center
                neighbors[a].add(b)
                neighbors[b].add(a)

    groups = []
    seen = set()
    for first, adjacent in enumerate(neighbors):
        if first in seen or not adjacent:
            continue
        pending, component = [first], set()
        while pending:
            item = pending.pop()
            if item not in component:
                component.add(item)
                pending.extend(neighbors[item] - component)
        seen.update(component)
        views = {candidate[i].slot: candidate[i] for i in component}
        centers = [links[pair] for a, b in combinations(component, 2)
                   if (pair := frozenset((a, b))) in links]
        # Cameras close together may have too little parallax to triangulate
        # each other, while each still agrees with a more distant view.
        if len(views) != len(component) or any(np.linalg.norm(a - b) > .35 for a, b in combinations(centers, 2)):
            return [], True
        groups.append((np.mean(centers, axis=0), views))
    return groups, False


class PersonLock:
    """Keep stable session IDs, and require a fresh choice after an unsafe match."""

    def __init__(self):
        self.tracks = {}
        self.selected = None
        self.next_id = 1
        self.paused = False
        self.stamp = None
        self.session = uuid4().hex
        self.preview_id = None
        self.preview_anchor = None

    def select(self, person):
        self.selected = person
        self.paused = person is not None and person not in self.tracks

    def update(self, groups, stamp, *, ambiguous=False, visible_count=0):
        dt = stamp - self.stamp if self.stamp is not None else 0.
        prior = self.tracks
        ambiguous = ambiguous or (not groups and visible_count > 1 and self.selected is not None)
        if not groups and not ambiguous and self.selected is not None and not self.paused and 0. <= dt <= PREVIEW_GAP:
            return {}, None, "Selected person not visible in two views · paused"
        self.stamp = stamp
        if dt < 0 or dt > MAX_LOCK_GAP:
            prior = {}
        assigned = {}
        available = set(prior)
        for center, views in groups:
            # Allow slow inference batches without widening the spatial gate enough to pick up a bystander.
            radius = min(.42, .17 + 1.5 * max(dt, 0.))
            nearby = [ident for ident in prior if np.linalg.norm(center - prior[ident][0]) <= radius]
            if len(nearby) > 1 or (nearby and nearby[0] not in available):
                ambiguous = True
                continue
            if nearby:
                ident = nearby[0]
                available.remove(ident)
            else:
                ident = self.next_id
                self.next_id += 1
            assigned[ident] = (center, views)
        close = any(np.linalg.norm(a[0] - b[0]) < .45 for a, b in combinations(assigned.values(), 2))
        if ambiguous or close:
            if self.selected is not None:
                self.paused = True
            self.tracks = {}
            return {}, None, "Person match ambiguous · streaming paused"

        self.tracks = assigned
        if self.selected is not None and self.selected not in assigned:
            self.paused = True
        if self.paused:
            return assigned, None, "Selected person lost · choose again"
        if self.selected is None and len(assigned) == 1 and visible_count == 1:
            self.selected = next(iter(assigned))
        if self.selected is None:
            status = "Choose a person to stream" if visible_count > 1 else "Waiting for a person in two views"
            return assigned, None, status
        return assigned, self.selected, f"Person {person_numbers(assigned)[self.selected]} locked"

    @staticmethod
    def _nearby_views(previous, detections):
        matched = {}
        for slot, reference in previous.items():
            if slot >= len(detections):
                continue
            nearby = []
            for view in detections[slot]:
                a, b = view.points, reference.points
                valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
                if valid.any() and np.median(np.linalg.norm(a[valid] - b[valid], axis=1)) <= .12 * view.width:
                    nearby.append(view)
            if len(nearby) == 1:
                matched[slot] = nearby[0]
        return matched

    def preview_views(self, tracks, detections, stamp):
        """Resolve an inference target without arming the calibrated stream."""
        if self.paused and not tracks:
            return {}, None
        if self.selected is not None and not self.paused:
            if self.stamp is None or not 0. <= stamp - self.stamp <= PREVIEW_GAP:
                return {}, self.selected
            previous = self.tracks.get(self.selected, (None, {}))[1]
            return self._nearby_views(previous, detections), self.selected
        if tracks:
            if self.preview_id not in tracks:
                self.preview_id = min(tracks)
            views = tracks[self.preview_id][1]
            self.preview_anchor = next(iter(views.values()))
            return views, self.preview_id
        if not any(len(views) > 1 for views in detections):
            single = {slot: views[0] for slot, views in enumerate(detections) if views}
            self.preview_anchor = next(iter(single.values()), None)
            return single, None
        if self.preview_anchor is not None:
            views = self._nearby_views({self.preview_anchor.slot: self.preview_anchor}, detections)
            if views:
                self.preview_anchor = next(iter(views.values()))
            return views, None
        # One camera can still give a useful isolated preview before the rig matches.
        self.preview_anchor = next(view for views in detections for view in views)
        return {self.preview_anchor.slot: self.preview_anchor}, None


def selected_pixels(frame, selected, detections):
    """Mask ambiguous pixels too, so overlapping people cannot share a crop."""
    shape = (frame.shape[1], frame.shape[0])
    # Include fingers and loose edges that the coarse body silhouette clips.
    radius = max(1, round(min(selected.mask.shape[:2]) * (.035 if len(detections) == 1 else .018)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    owner = cv2.resize(cv2.dilate((selected.mask >= .4).astype(np.uint8), kernel), shape) > 0
    for other in detections:
        if other is not selected:
            owner &= cv2.resize(other.mask, shape) < .35
    return cv2.bitwise_and(frame, frame, mask=owner.astype(np.uint8)), owner

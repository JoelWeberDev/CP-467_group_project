"""
@Description: OC-SORT multi-object tracker (Cao et al., CVPR 2023) for vehicle tracking.

Self-contained numpy/scipy implementation of the three ideas that separate OC-SORT
from SORT:
- ORU (observation-centric re-update): when a lost track is matched again, the
  Kalman filter is re-run along a straight virtual trajectory between the last
  observation and the new one, undoing the error it built up while coasting.
- OCM (observation-centric momentum): association cost adds a direction term that
  compares the track's observed motion direction with the direction to each detection.
- OCR (observation-centric recovery): unmatched tracks get a second chance by
  matching their last observation (not the drifting prediction) to leftover detections.

Tracking is class agnostic: every detection is treated as a "vehicle", matching the
single-class plan in the progress report.

Input per frame: an (N, 5+) array [x1, y1, x2, y2, score, ...] (see Detections.to_tracker_array).
Output per frame: an (M, 5) array [x1, y1, x2, y2, track_id] of the confirmed tracks.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Box helpers
# ---------------------------------------------------------------------------

def iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy boxes -> (N, M)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = boxes_a[:, None, :4]
    b = boxes_b[None, :, :4]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def _xyxy_to_z(box: np.ndarray) -> np.ndarray:
    """[x1, y1, x2, y2] -> Kalman measurement [cx, cy, area, aspect]."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    return np.array([box[0] + w / 2.0, box[1] + h / 2.0, w * h, w / max(h, 1e-6)], dtype=np.float64)


def _x_to_xyxy(x: np.ndarray) -> np.ndarray:
    """Kalman state [cx, cy, s, r, ...] -> [x1, y1, x2, y2]."""
    s = max(float(x[2]), 1e-6)
    r = max(float(x[3]), 1e-6)
    w = np.sqrt(s * r)
    h = s / w
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0], dtype=np.float64)


def _speed_direction(box_from: np.ndarray, box_to: np.ndarray) -> np.ndarray:
    """Unit vector (dy, dx) of centre motion from box_from to box_to (OC-SORT convention)."""
    cx1, cy1 = (box_from[0] + box_from[2]) / 2.0, (box_from[1] + box_from[3]) / 2.0
    cx2, cy2 = (box_to[0] + box_to[2]) / 2.0, (box_to[1] + box_to[3]) / 2.0
    delta = np.array([cy2 - cy1, cx2 - cx1])
    return delta / (np.linalg.norm(delta) + 1e-6)


def _linear_assignment(cost: np.ndarray) -> np.ndarray:
    if cost.size == 0:
        return np.empty((0, 2), dtype=int)
    rows, cols = linear_sum_assignment(cost)
    return np.stack([rows, cols], axis=1)


# ---------------------------------------------------------------------------
# Kalman filter: constant velocity in (cx, cy, area), constant aspect ratio
# ---------------------------------------------------------------------------

class _KalmanFilter:
    def __init__(self, z: np.ndarray):
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.eye(4, 7)
        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 1000.0  # Unknown initial velocity.
        self.Q = np.eye(7)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01
        self.x = np.zeros(7)
        self.x[:4] = z
        self._frozen = None  # Saved state at the last observation (for ORU).
        self._history: list[np.ndarray | None] = []
        self._observed = True

    def predict(self) -> None:
        # Area must stay positive.
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def _update(self, z: np.ndarray) -> None:
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def update(self, z: np.ndarray | None) -> None:
        self._history.append(z)
        if z is None:
            if self._observed:
                self._frozen = (self.x.copy(), self.P.copy())
            self._observed = False
            return

        if not self._observed and self._frozen is not None:
            self._re_update(z)
        self._observed = True
        self._update(z)

    def _re_update(self, z: np.ndarray) -> None:
        """ORU: re-run the filter along a virtual linear path over the unobserved gap."""
        # Index of the last real observation before the gap.
        observed = [i for i, item in enumerate(self._history[:-1]) if item is not None]
        if not observed:
            return
        last_index = observed[-1]
        last_z = self._history[last_index]
        gap = len(self._history) - 1 - last_index
        if gap <= 0:
            return

        self.x, self.P = self._frozen
        x1, y1, s1, r1 = last_z
        w1, h1 = np.sqrt(s1 * r1), np.sqrt(s1 / r1)
        x2, y2, s2, r2 = z
        w2, h2 = np.sqrt(s2 * r2), np.sqrt(s2 / r2)
        for step in range(1, gap):
            t = step / gap
            w, h = w1 + t * (w2 - w1), h1 + t * (h2 - h1)
            virtual = np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1), w * h, w / max(h, 1e-6)])
            self._update(virtual)
            self.predict()
        # The final step is the real observation, handled by the caller.


class _Track:
    _next_id = 1

    def __init__(self, box: np.ndarray, delta_t: int):
        self.kf = _KalmanFilter(_xyxy_to_z(box))
        self.id = _Track._next_id
        _Track._next_id += 1
        self.time_since_update = 0
        self.hit_streak = 0
        self.hits = 0
        self.age = 0
        self.delta_t = delta_t
        self.last_observation = np.array([-1.0] * 5)  # [x1, y1, x2, y2, score]; -1 = none yet.
        self.observations: dict[int, np.ndarray] = {}
        self.velocity = None  # Observed motion direction (dy, dx).
        self._apply_observation(box)

    def _apply_observation(self, det: np.ndarray) -> None:
        det = np.asarray(det, dtype=np.float64)[:5]
        if self.last_observation.sum() >= 0:
            # OCM direction: compare with the observation delta_t steps back when available.
            previous = None
            for step in range(self.delta_t, 0, -1):
                if self.age - step in self.observations:
                    previous = self.observations[self.age - step]
                    break
            if previous is None:
                previous = self.last_observation
            self.velocity = _speed_direction(previous, det)
        self.last_observation = det
        self.observations[self.age] = det

    def update(self, det: np.ndarray | None) -> None:
        if det is None:
            self.kf.update(None)
            return
        self._apply_observation(det)
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(_xyxy_to_z(det))

    def predict(self) -> np.ndarray:
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return _x_to_xyxy(self.kf.x)

    def state(self) -> np.ndarray:
        return _x_to_xyxy(self.kf.x)

    def previous_observation(self) -> np.ndarray:
        """Observation k steps back used by OCM (falls back to the latest one)."""
        for step in range(self.delta_t, 0, -1):
            if self.age - step in self.observations:
                return self.observations[self.age - step]
        return self.last_observation


# ---------------------------------------------------------------------------
# OC-SORT
# ---------------------------------------------------------------------------

class OCSort:
    """Observation-centric SORT.

    Args:
        det_thresh: Minimum detection score to start or update a track.
        max_age: Frames a track may go unmatched before it is deleted.
        min_hits: Matches needed before a track is reported (ignored in the first frames).
        iou_threshold: Minimum IoU to accept a match.
        delta_t: Frame gap used to estimate the motion direction for OCM.
        inertia: Weight of the OCM direction-consistency term.
    """

    def __init__(
        self,
        det_thresh: float = 0.25,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        delta_t: int = 3,
        inertia: float = 0.2,
    ):
        self.det_thresh = det_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.delta_t = delta_t
        self.inertia = inertia
        self.tracks: list[_Track] = []
        self.frame_count = 0
        _Track._next_id = 1

    def update(self, detections: np.ndarray) -> np.ndarray:
        """Advance one frame. Returns (M, 5) [x1, y1, x2, y2, track_id]."""
        self.frame_count += 1
        dets = np.asarray(detections, dtype=np.float64)
        if dets.ndim != 2 or dets.size == 0:
            dets = np.zeros((0, 5))
        elif dets.shape[1] == 4:
            dets = np.column_stack([dets, np.ones(len(dets))])  # No scores: treat as certain.
        dets = dets[dets[:, 4] >= self.det_thresh, :5]

        # Predict every track forward; drop any whose prediction went invalid.
        predicted = np.zeros((len(self.tracks), 4))
        keep = []
        for index, track in enumerate(self.tracks):
            box = track.predict()
            if np.all(np.isfinite(box)):
                predicted[index] = box
                keep.append(index)
        self.tracks = [self.tracks[i] for i in keep]
        predicted = predicted[keep]

        velocities = np.array([t.velocity if t.velocity is not None else (0.0, 0.0) for t in self.tracks]).reshape(-1, 2)
        last_obs = np.array([t.last_observation for t in self.tracks]).reshape(-1, 5)
        k_obs = np.array([t.previous_observation() for t in self.tracks]).reshape(-1, 5)

        # Stage 1: IoU + OCM direction consistency.
        matches, unmatched_dets, unmatched_trks = self._associate(dets, predicted, velocities, k_obs)
        for d, t in matches:
            self.tracks[t].update(dets[d])

        # Stage 2 (OCR): match leftover tracks by their last observation.
        if len(unmatched_dets) and len(unmatched_trks):
            left_dets = dets[unmatched_dets]
            left_obs = last_obs[unmatched_trks]
            iou = iou_batch(left_dets, left_obs)
            if iou.max() > self.iou_threshold:
                rematched_dets, rematched_trks = set(), set()
                for d, t in _linear_assignment(-iou):
                    if iou[d, t] < self.iou_threshold:
                        continue
                    self.tracks[unmatched_trks[t]].update(dets[unmatched_dets[d]])
                    rematched_dets.add(unmatched_dets[d])
                    rematched_trks.add(unmatched_trks[t])
                unmatched_dets = [d for d in unmatched_dets if d not in rematched_dets]
                unmatched_trks = [t for t in unmatched_trks if t not in rematched_trks]

        for t in unmatched_trks:
            self.tracks[t].update(None)
        for d in unmatched_dets:
            self.tracks.append(_Track(dets[d], self.delta_t))

        outputs = []
        survivors = []
        for track in self.tracks:
            # Report the last real observation (OC-SORT default), not the KF estimate.
            if track.last_observation.sum() < 0:
                box = track.state()
            else:
                box = track.last_observation[:4]
            # Original OC-SORT re-hides a track for min_hits frames after every miss. Once a
            # track has been confirmed we keep reporting it on every matched frame instead,
            # so a single missed detection does not cost three frames of a vehicle's history.
            confirmed = track.hits >= self.min_hits or track.hit_streak >= self.min_hits
            if track.time_since_update < 1 and (confirmed or self.frame_count <= self.min_hits):
                outputs.append(np.concatenate([box, [track.id]]))
            if track.time_since_update <= self.max_age:
                survivors.append(track)
        self.tracks = survivors
        return np.array(outputs, dtype=np.float64).reshape(-1, 5)

    def _associate(self, dets, predicted, velocities, k_obs):
        if len(predicted) == 0:
            return np.empty((0, 2), dtype=int), list(range(len(dets))), []
        if len(dets) == 0:
            return np.empty((0, 2), dtype=int), [], list(range(len(predicted)))

        iou = iou_batch(dets, predicted)

        # OCM: angle between each track's observed direction and the direction from
        # its k-step-old observation to each detection.
        det_cx = (dets[:, 0] + dets[:, 2]) / 2.0
        det_cy = (dets[:, 1] + dets[:, 3]) / 2.0
        obs_cx = (k_obs[:, 0] + k_obs[:, 2]) / 2.0
        obs_cy = (k_obs[:, 1] + k_obs[:, 3]) / 2.0
        dx = det_cx[:, None] - obs_cx[None, :]
        dy = det_cy[:, None] - obs_cy[None, :]
        norm = np.sqrt(dx ** 2 + dy ** 2) + 1e-6
        dx, dy = dx / norm, dy / norm
        cos = np.clip(velocities[None, :, 0] * dy + velocities[None, :, 1] * dx, -1, 1)
        angle_diff = (np.pi / 2.0 - np.abs(np.arccos(cos))) / np.pi
        valid = (k_obs[:, 4] >= 0).astype(np.float64)[None, :]  # Tracks with no history get no term.
        has_velocity = np.array([np.any(v != 0) for v in velocities], dtype=np.float64)[None, :]
        angle_cost = angle_diff * valid * has_velocity * self.inertia * dets[:, 4:5]

        matched = _linear_assignment(-(iou + angle_cost))
        matches = [(d, t) for d, t in matched if iou[d, t] >= self.iou_threshold]
        matched_d = {d for d, _ in matches}
        matched_t = {t for _, t in matches}
        unmatched_dets = [d for d in range(len(dets)) if d not in matched_d]
        unmatched_trks = [t for t in range(len(predicted)) if t not in matched_t]
        return np.array(matches, dtype=int).reshape(-1, 2), unmatched_dets, unmatched_trks


def track_detections(
    frames_detections: list[np.ndarray],
    **tracker_kwargs,
) -> dict[int, list[tuple[int, np.ndarray]]]:
    """Run OC-SORT over a list of per-frame detection arrays.

    Returns {track_id: [(frame_index, xyxy), ...]} in frame order.
    """
    tracker = OCSort(**tracker_kwargs)
    tracks: dict[int, list[tuple[int, np.ndarray]]] = {}
    for frame_index, dets in enumerate(frames_detections):
        dets = np.asarray(dets, dtype=np.float64)
        if dets.size == 0:
            dets = np.zeros((0, 5))
        for x1, y1, x2, y2, track_id in tracker.update(dets):
            tracks.setdefault(int(track_id), []).append((frame_index, np.array([x1, y1, x2, y2])))
    return tracks

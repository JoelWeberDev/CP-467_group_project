"""
@Description: Phase 3: scores how efficiently an intersection moves traffic, from vehicle tracks.

A vehicle is "waiting" while its speed, measured in its own box sizes per second,
is below a threshold. Normalising by box size makes the threshold independent of
drone altitude and zoom: a car crawling one car-length per second looks the same
from 40 m or 120 m up.

Each vehicle's total waiting time t_i (seconds) is turned into a cost

    C(t) = t^a,  a > 1

so one vehicle waiting 60 s costs more than two waiting 30 s. The intersection score
is the average cost per vehicle

    Score = (1 / N) * sum_i C(t_i)

where N counts every vehicle seen in the region of interest, including those that
never stopped (C = 0). The cost per minute of footage, sum_i C(t_i) / minutes, is
also reported, since it is the version that grows with traffic volume.

Edge cases handled (see ScoringConfig for the knobs):
- Detection jitter: speed is measured over a sliding window (window_seconds), and
  a hysteresis band (stop below stop_speed, move again above move_speed) stops a
  jittery stationary box from flickering between waiting and moving.
- Queue creep: in heavy traffic a queued car rolls forward a few metres at a time.
  Short moves between stops do not reset the wait: t_i is the total of all
  stopped intervals, not the longest one.
- Brief stops: stopped intervals shorter than min_stop_seconds are ignored.
- Short or spurious tracks: tracks visible for under min_track_seconds are dropped.
- Parked vehicles: a vehicle stationary for its entire visible life and for longer
  than parked_seconds is treated as parked, not waiting, and excluded.
- Occlusion / ID switches: a track that ends and a new track that begins shortly
  after where the old one was heading are joined (stitch_tracks), so a waiting
  car that is briefly hidden is not counted as two short waits, and fragments
  do not inflate N.
- Censoring: vehicles already waiting when the clip starts, or still waiting when
  it ends, have an unknown true wait. They are flagged so it is visible how much
  of the score rests on them.
- Single long waits: kept on purpose. One car waiting 90 s at an empty light is
  exactly the inefficiency the score should expose, and a > 1 makes it stand out.
"""

import json
from dataclasses import asdict, dataclass, field

import numpy as np

# track_id -> [(frame_index, xyxy), ...]
Tracks = dict[int, list[tuple[int, np.ndarray]]]


@dataclass
class ScoringConfig:
    fps: float = 30.0
    exponent: float = 1.5             # a in C(t) = t^a (chosen on UAVDT val, see reports/intersection_scoring)
    window_seconds: float = 1.0       # Speed is centre displacement over this window.
    stop_speed: float = 0.15          # Box sizes / s. Below this the vehicle starts waiting.
    move_speed: float = 0.35          # Box sizes / s. Above this a waiting vehicle is moving again.
    min_stop_seconds: float = 1.0     # Ignore stops shorter than this.
    min_track_seconds: float = 2.0    # Ignore tracks visible for less than this (tuned on UAVDT val).
    parked_seconds: float = 120.0     # Stationary the whole time and longer than this -> parked.
    stitch_seconds: float = 4.0       # Max gap to join a track with one starting where it was heading (tuned on val).
    stitch_distance: float = 0.6      # Max centre distance for that join, in box sizes.
    frame_stride: int = 1             # Source frames between consecutive track frames.

    @property
    def seconds_per_frame(self) -> float:
        return self.frame_stride / self.fps


@dataclass
class VehicleResult:
    track_id: int
    first_frame: int
    last_frame: int
    visible_seconds: float
    wait_seconds: float
    cost: float
    stop_count: int
    waiting_at_start: bool
    waiting_at_end: bool
    # Per-frame waiting flag, aligned with frames first_frame..last_frame (for drawing).
    waiting: list[bool] = field(repr=False, default_factory=list)
    # Tracker IDs joined into this vehicle by stitch_tracks.
    members: list[int] = field(default_factory=list)


@dataclass
class IntersectionScore:
    score: float                  # (1/N) sum C(t_i)
    cost_per_minute: float        # sum C(t_i) / minutes of footage
    vehicles: int                 # N
    waiting_vehicles: int         # Vehicles with t_i > 0
    parked_excluded: int
    mean_wait_seconds: float      # Over all N vehicles
    mean_wait_of_waiting: float   # Over waiting vehicles only
    p90_wait_seconds: float
    max_wait_seconds: float
    throughput_per_minute: float
    censored_share_of_cost: float # Share of sum C from vehicles waiting at clip start/end
    duration_seconds: float
    config: dict

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Region of interest
# ---------------------------------------------------------------------------

def load_roi(path: str | None) -> np.ndarray | None:
    """Read an ROI polygon from JSON: {"polygon": [[x, y], ...]} or a bare list of points."""
    if path is None:
        return None
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    points = data["polygon"] if isinstance(data, dict) else data
    polygon = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    assert len(polygon) >= 3, f"EE: ROI polygon needs at least 3 points, got {len(polygon)}"
    return polygon


def save_roi(path: str, polygon: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"polygon": np.asarray(polygon).round(1).tolist()}, handle, indent=2)
        handle.write("\n")


def points_in_roi(points: np.ndarray, polygon: np.ndarray | None) -> np.ndarray:
    """Boolean mask of which (N, 2) points fall inside the polygon (all True when no ROI)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if polygon is None:
        return np.ones(len(points), dtype=bool)
    import cv2

    contour = polygon.reshape(-1, 1, 2).astype(np.float32)
    return np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0 for x, y in points], dtype=bool)


def filter_boxes_to_roi(boxes: np.ndarray, polygon: np.ndarray | None) -> np.ndarray:
    """Keep rows of an (N, >=4) xyxy array whose box centre lies inside the ROI."""
    boxes = np.asarray(boxes)
    if polygon is None or len(boxes) == 0:
        return boxes
    centres = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
    return boxes[points_in_roi(centres, polygon)]


def mask_outside_roi(image_bgr: np.ndarray, polygon: np.ndarray | None) -> np.ndarray:
    """Black out everything outside the ROI (peripheral clipping before detection)."""
    if polygon is None:
        return image_bgr
    import cv2

    mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
    return cv2.bitwise_and(image_bgr, image_bgr, mask=mask)


# ---------------------------------------------------------------------------
# Track processing
# ---------------------------------------------------------------------------

def _dense_track(observations: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill frame gaps so speed is defined on every frame. Returns (frames, boxes)."""
    observations = sorted(observations, key=lambda item: item[0])
    frames = np.array([f for f, _ in observations])
    boxes = np.array([b[:4] for _, b in observations], dtype=np.float64)
    all_frames = np.arange(frames[0], frames[-1] + 1)
    if len(all_frames) == len(frames):
        return frames, boxes
    dense = np.column_stack([np.interp(all_frames, frames, boxes[:, k]) for k in range(4)])
    return all_frames, dense


def stitch_tracks(tracks: Tracks, config: ScoringConfig, members: dict[int, list[int]] | None = None) -> Tracks:
    """Join a track that ends with one that starts where it would have been shortly after.

    Each track's end is extrapolated with its last observed velocity across the gap
    (for a stopped vehicle that is simply where it stood). A new track starting
    within stitch_distance box sizes of that point, within stitch_seconds, is taken
    to be the same vehicle.

    Waiting vehicles are the ones most often hidden (queued behind a bus, under a
    sign), and every ID switch there splits one long wait into two short ones,
    which t^a undervalues. Fragments also inflate N, the vehicle count, which pulls
    the average cost per vehicle down.
    """
    max_gap = max(1, int(round(config.stitch_seconds / config.seconds_per_frame)))
    window = max(1, int(round(config.window_seconds / config.seconds_per_frame)))

    info = {}
    for track_id, obs in tracks.items():
        frames, boxes = _dense_track(obs)
        centres = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
        sizes = np.sqrt(np.clip((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1, None))
        tail = min(window, len(frames) - 1)
        velocity = (centres[-1] - centres[-1 - tail]) / tail if tail > 0 else np.zeros(2)  # px / frame
        info[track_id] = {
            "start": frames[0], "end": frames[-1],
            "start_centre": centres[0], "end_centre": centres[-1],
            "velocity": velocity, "size": float(np.median(sizes)),
        }

    merged: Tracks = {tid: list(obs) for tid, obs in tracks.items()}
    parent = {tid: tid for tid in tracks}
    # Candidates sorted by gap, so the closest-in-time join wins.
    candidates = []
    for a, ia in info.items():
        for b, ib in info.items():
            gap = ib["start"] - ia["end"]
            if a == b or gap <= 0 or gap > max_gap:
                continue
            expected = ia["end_centre"] + ia["velocity"] * gap
            distance = np.linalg.norm(ib["start_centre"] - expected) / max(ia["size"], 1.0)
            if distance <= config.stitch_distance:
                candidates.append((gap, distance, a, b))
    used_tail, used_head = set(), set()
    for _, _, a, b in sorted(candidates):
        if a in used_tail or b in used_head:
            continue
        root = a
        while parent[root] != root:
            root = parent[root]
        if root == b:
            continue
        used_tail.add(a)
        used_head.add(b)
        merged[root].extend(merged.pop(b))
        parent[b] = root
        if members is not None:
            members.setdefault(root, [root]).extend(members.pop(b, [b]))
        # Any later joins onto b's tail now extend root.
        info[root]["end"] = info[b]["end"]
    return merged


def score_vehicle(track_id: int, observations: list[tuple[int, np.ndarray]], config: ScoringConfig,
                  clip_first: int, clip_last: int) -> VehicleResult | None:
    """Waiting time and cost for one track, or None when the track is too short."""
    frames, boxes = _dense_track(observations)
    dt = config.seconds_per_frame
    visible = len(frames) * dt
    if visible < config.min_track_seconds:
        return None

    centres = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
    sizes = np.sqrt(np.clip((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1, None))
    # Median box size: a box shrinking under occlusion should not inflate the speed.
    size = float(np.median(sizes))

    # Centred window displacement, shrinking at the track ends.
    half = max(1, int(round(config.window_seconds / dt / 2)))
    n = len(frames)
    lo = np.clip(np.arange(n) - half, 0, n - 1)
    hi = np.clip(np.arange(n) + half, 0, n - 1)
    span = np.maximum(hi - lo, 1) * dt
    speed = np.linalg.norm(centres[hi] - centres[lo], axis=1) / span / max(size, 1.0)

    # Hysteresis.
    waiting = np.zeros(n, dtype=bool)
    state = speed[0] < config.stop_speed
    for i in range(n):
        if state and speed[i] > config.move_speed:
            state = False
        elif not state and speed[i] < config.stop_speed:
            state = True
        waiting[i] = state

    # Drop stops shorter than min_stop_seconds.
    min_len = int(np.ceil(config.min_stop_seconds / dt))
    stops = []
    i = 0
    while i < n:
        if waiting[i]:
            j = i
            while j < n and waiting[j]:
                j += 1
            if j - i >= min_len:
                stops.append((i, j))
            else:
                waiting[i:j] = False
            i = j
        else:
            i += 1

    wait = float(waiting.sum() * dt)
    if wait >= visible - dt and visible > config.parked_seconds:
        return VehicleResult(track_id, int(frames[0]), int(frames[-1]), visible, -1.0, 0.0, 0, False, False, [])

    edge = max(1, int(round(config.window_seconds / dt)))
    return VehicleResult(
        track_id=track_id,
        first_frame=int(frames[0]),
        last_frame=int(frames[-1]),
        visible_seconds=visible,
        wait_seconds=wait,
        cost=float(wait ** config.exponent) if wait > 0 else 0.0,
        stop_count=len(stops),
        waiting_at_start=bool(waiting[0] and frames[0] - clip_first <= edge),
        waiting_at_end=bool(waiting[-1] and clip_last - frames[-1] <= edge),
        waiting=waiting.tolist(),
    )


def score_intersection(
    tracks: Tracks,
    num_frames: int,
    config: ScoringConfig | None = None,
    roi: np.ndarray | None = None,
    stitch: bool = True,
) -> tuple[IntersectionScore, list[VehicleResult]]:
    """Score a whole clip.

    Args:
        tracks: {track_id: [(frame_index, xyxy), ...]} from OC-SORT or ground truth.
        num_frames: Frames in the clip (in track frame units), for its duration.
        config: Scoring parameters.
        roi: Optional polygon; observations whose centre is outside it are discarded.
        stitch: Join tracks split while stopped (see stitch_tracks).
    """
    config = config or ScoringConfig()
    assert config.exponent > 1, f"EE: exponent must be > 1, got {config.exponent}"

    if roi is not None:
        clipped = {}
        for tid, obs in tracks.items():
            boxes = np.array([b[:4] for _, b in obs])
            centres = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
            inside = points_in_roi(centres, roi)
            kept = [item for item, keep in zip(obs, inside) if keep]
            if kept:
                clipped[tid] = kept
        tracks = clipped

    members: dict[int, list[int]] = {}
    if stitch:
        tracks = stitch_tracks(tracks, config, members)

    clip_last = num_frames - 1
    results, parked = [], 0
    for tid, obs in tracks.items():
        result = score_vehicle(tid, obs, config, 0, clip_last)
        if result is None:
            continue
        if result.wait_seconds < 0:
            parked += 1
            continue
        result.members = members.get(tid, [tid])
        results.append(result)

    duration = num_frames * config.seconds_per_frame
    waits = np.array([r.wait_seconds for r in results]) if results else np.zeros(0)
    costs = np.array([r.cost for r in results]) if results else np.zeros(0)
    censored = np.array([r.waiting_at_start or r.waiting_at_end for r in results], dtype=bool)
    total_cost = float(costs.sum())
    waiting_mask = waits > 0

    summary = IntersectionScore(
        score=float(costs.mean()) if len(costs) else 0.0,
        cost_per_minute=total_cost / (duration / 60.0) if duration > 0 else 0.0,
        vehicles=len(results),
        waiting_vehicles=int(waiting_mask.sum()),
        parked_excluded=parked,
        mean_wait_seconds=float(waits.mean()) if len(waits) else 0.0,
        mean_wait_of_waiting=float(waits[waiting_mask].mean()) if waiting_mask.any() else 0.0,
        p90_wait_seconds=float(np.percentile(waits, 90)) if len(waits) else 0.0,
        max_wait_seconds=float(waits.max()) if len(waits) else 0.0,
        throughput_per_minute=len(results) / (duration / 60.0) if duration > 0 else 0.0,
        censored_share_of_cost=float(costs[censored].sum() / total_cost) if total_cost > 0 else 0.0,
        duration_seconds=duration,
        config=asdict(config),
    )
    return summary, results


def exponent_sweep(results: list[VehicleResult], exponents=(1.25, 1.5, 2.0, 2.5, 3.0)) -> dict[float, float]:
    """Score for several exponents from already-computed wait times (no re-tracking needed)."""
    waits = np.array([r.wait_seconds for r in results])
    if len(waits) == 0:
        return {a: 0.0 for a in exponents}
    return {a: float(np.mean(np.where(waits > 0, waits, 0.0) ** a)) for a in exponents}

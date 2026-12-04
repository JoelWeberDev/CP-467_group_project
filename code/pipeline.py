"""
@Description: Shared building blocks for the intersection pipeline:
frames -> detections (cached) -> camera motion compensation -> OC-SORT tracks.

Detection is by far the slowest step (about 5 FPS on a laptop CPU), so detections
and camera motion are cached to an .npz file next to the outputs. Tracking and
scoring can then be re-run in seconds while tuning their parameters.

Camera motion compensation: drones drift, and in UAVDT many clips pan slowly. A
drift of 20 px/s is about half a car length per second at medium altitude, which
would hide every stopped car. Background feature points (outside detected
vehicles) are tracked between frames with Lucas-Kanade optical flow, a similarity
transform is fitted with RANSAC, and the transforms are chained so every box can be
mapped into the coordinates of the first frame. Waiting is then judged in those
stabilised coordinates, and the ROI is drawn on the first frame.
"""

import os
from collections.abc import Iterator

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------

def list_frames(source: str | list[str]) -> list[str] | None:
    """Image paths for a folder or explicit list; None for a video file."""
    if isinstance(source, list):
        return source
    if os.path.isdir(source):
        return [os.path.join(source, n) for n in sorted(os.listdir(source)) if n.lower().endswith(IMAGE_EXTENSIONS)]
    assert source.lower().endswith(VIDEO_EXTENSIONS), f"EE: unsupported source: {source}"
    return None


def source_fps(source: str | list[str], default: float = 30.0) -> float:
    if isinstance(source, str) and os.path.isfile(source):
        capture = cv2.VideoCapture(source)
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        if fps and fps > 0:
            return float(fps)
    return default


def iter_frames(
    source: str | list[str], stride: int = 1, max_frames: int | None = None, start: int = 0
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (source_frame_index, image_bgr) every `stride` frames."""
    paths = list_frames(source)
    yielded = 0
    if paths is not None:
        for index in range(start, len(paths), stride):
            if max_frames is not None and yielded >= max_frames:
                return
            image = cv2.imread(paths[index])
            assert image is not None, f"EE: could not read {paths[index]}"
            yielded += 1
            yield index, image
        return

    capture = cv2.VideoCapture(source)
    assert capture.isOpened(), f"EE: could not open video {source}"
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            if index >= start and (index - start) % stride == 0:
                if max_frames is not None and yielded >= max_frames:
                    return
                yielded += 1
                yield index, frame
            index += 1
    finally:
        capture.release()


# ---------------------------------------------------------------------------
# Camera motion
# ---------------------------------------------------------------------------

class CameraMotionEstimator:
    """Chained similarity transforms mapping each frame into first-frame coordinates."""

    def __init__(self, max_corners: int = 800, downscale: float = 0.5):
        self.max_corners = max_corners
        self.downscale = downscale
        self._prev_gray = None
        self._to_ref = np.eye(3)  # Current frame -> reference frame.

    def update(self, image_bgr: np.ndarray, vehicle_boxes: np.ndarray) -> np.ndarray:
        """Feed the next frame; returns its 2x3 transform into reference coordinates."""
        s = self.downscale
        gray = cv2.cvtColor(cv2.resize(image_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self._prev_gray is not None:
            step = self._estimate(self._prev_gray, gray, self._prev_mask)
            self._to_ref = self._to_ref @ step

        # Vehicles move on their own; their points would fight the background.
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for x1, y1, x2, y2 in np.asarray(vehicle_boxes)[:, :4] * s:
            cv2.rectangle(mask, (int(x1) - 2, int(y1) - 2), (int(x2) + 2, int(y2) + 2), 0, -1)
        self._prev_gray, self._prev_mask = gray, mask
        return self._to_ref[:2].copy()

    def _estimate(self, prev_gray, gray, prev_mask) -> np.ndarray:
        """3x3 transform mapping current-frame (full res) points to previous-frame points."""
        points = cv2.goodFeaturesToTrack(prev_gray, self.max_corners, 0.01, 8, mask=prev_mask)
        if points is None or len(points) < 10:
            return np.eye(3)
        moved, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, points, None)
        good = status.reshape(-1) == 1
        if good.sum() < 10:
            return np.eye(3)
        affine, _ = cv2.estimateAffinePartial2D(moved[good], points[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if affine is None:
            return np.eye(3)
        # Undo the downscale: x_full = x_small / s, so T_full = S^-1 T_small S.
        scale = np.diag([self.downscale, self.downscale, 1.0])
        return np.linalg.inv(scale) @ np.vstack([affine, [0, 0, 1]]) @ scale


def transform_boxes(boxes: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Map xyxy boxes through a 2x3 similarity transform (keeps them axis aligned)."""
    boxes = np.asarray(boxes, dtype=np.float64)
    if len(boxes) == 0:
        return boxes.reshape(0, 4)
    centres = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2, np.ones(len(boxes))])
    mapped = centres @ affine.T
    scale = float(np.sqrt(abs(np.linalg.det(affine[:, :2]))))
    half_w = (boxes[:, 2] - boxes[:, 0]) / 2 * scale
    half_h = (boxes[:, 3] - boxes[:, 1]) / 2 * scale
    return np.column_stack([mapped[:, 0] - half_w, mapped[:, 1] - half_h, mapped[:, 0] + half_w, mapped[:, 1] + half_h])


def stabilise_tracks(tracks: dict, transforms: np.ndarray) -> dict:
    """Apply per-frame transforms (indexed like the track frames) to every track box."""
    out = {}
    for tid, obs in tracks.items():
        out[tid] = [(f, transform_boxes(b[None, :4], transforms[f])[0]) for f, b in obs]
    return out


# ---------------------------------------------------------------------------
# Detection with caching
# ---------------------------------------------------------------------------

def detect_frames(
    detector,
    source: str | list[str],
    stride: int = 1,
    max_frames: int | None = None,
    conf: float = 0.05,
    roi_mask_polygon: np.ndarray | None = None,
    cache_path: str | None = None,
    progress: bool = True,
) -> dict:
    """Run the detector on every `stride`-th frame and estimate camera motion.

    Detections are stored at a low confidence (default 0.05) so the tracker's
    threshold can be tuned later without detecting again.

    Returns a dict with:
        detections: list of (N, 5) arrays [x1, y1, x2, y2, score] per processed frame
        transforms: (F, 2, 3) frame -> first-frame transforms
        frame_indices: (F,) source frame index of each processed frame
        frame_size: (height, width)
    """
    if cache_path and os.path.isfile(cache_path):
        return load_detection_cache(cache_path)

    from intersection_score import mask_outside_roi

    motion = CameraMotionEstimator()
    detections, transforms, indices = [], [], []
    frame_size = None
    import time

    started = time.time()
    for count, (index, image) in enumerate(iter_frames(source, stride, max_frames)):
        frame_size = image.shape[:2]
        model_input = mask_outside_roi(image, roi_mask_polygon)
        dets = detector.predict(model_input, conf=conf)
        array = dets.to_tracker_array()[:, :5]
        detections.append(array)
        transforms.append(motion.update(image, array))
        indices.append(index)
        if progress and (count + 1) % 100 == 0:
            rate = (count + 1) / (time.time() - started)
            print(f"  detected {count + 1} frames ({rate:.1f} FPS)", flush=True)

    result = {
        "detections": detections,
        "transforms": np.array(transforms).reshape(-1, 2, 3),
        "frame_indices": np.array(indices),
        "frame_size": np.array(frame_size if frame_size else (0, 0)),
    }
    if cache_path:
        save_detection_cache(cache_path, result)
    return result


def save_detection_cache(path: str, result: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    counts = np.array([len(d) for d in result["detections"]])
    flat = np.concatenate(result["detections"]) if counts.sum() else np.zeros((0, 5))
    np.savez_compressed(
        path,
        boxes=flat,
        counts=counts,
        transforms=result["transforms"],
        frame_indices=result["frame_indices"],
        frame_size=result["frame_size"],
    )


def load_detection_cache(path: str) -> dict:
    data = np.load(path)
    splits = np.cumsum(data["counts"])[:-1]
    return {
        "detections": np.split(data["boxes"], splits) if len(data["counts"]) else [],
        "transforms": data["transforms"],
        "frame_indices": data["frame_indices"],
        "frame_size": data["frame_size"],
    }


def track_cached(cache: dict, det_thresh: float = 0.3, max_age: int = 60, **tracker_kwargs) -> dict:
    """OC-SORT over cached detections. Track frames are positions in the processed sequence.

    max_age=60 (2 s at 30 FPS) was chosen on the UAVDT validation intersections: vehicles
    hidden under signs or behind buses for over a second kept their identity.
    """
    from tracking import track_detections

    dets = [d[d[:, 4] >= det_thresh] for d in cache["detections"]]
    return track_detections(dets, det_thresh=det_thresh, max_age=max_age, **tracker_kwargs)

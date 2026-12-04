"""
@Description: Platform for assessing intersections (phase 3 / 4 of the project).

Video or image sequence -> vehicle detection -> camera motion compensation ->
OC-SORT tracking -> region-of-interest clipping -> waiting-time cost function ->
report. Several assessed intersections can then be ranked against each other.

Commands:
    roi      Draw the intersection's region of interest on the first frame
             (left click adds a point, right click / z undoes, Enter saves, Esc cancels).
    assess   Score one clip and write report.json, vehicles.csv, waits.png and an
             annotated video (waiting vehicles red with their wait timer, moving green).
    compare  Rank several assessed clips by score and write ranking.md / ranking.png.

Examples:
    python code/assess_intersection.py roi footage/king_st.mp4 --output footage/king_st_roi.json
    python code/assess_intersection.py assess footage/king_st.mp4 --weights models/yolo/<run> \\
        --roi footage/king_st_roi.json --output outputs/intersections/king_st
    python code/assess_intersection.py assess data/uavdt/test/img --sequence M0403 \\
        --weights models/yolo/<run> --output outputs/intersections/M0403
    python code/assess_intersection.py compare outputs/intersections/*
"""

import argparse
import csv
import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from intersection_score import (  # noqa: E402
    ScoringConfig,
    exponent_sweep,
    load_roi,
    save_roi,
    score_intersection,
)
from pipeline import (  # noqa: E402
    detect_frames,
    iter_frames,
    list_frames,
    source_fps,
    stabilise_tracks,
    track_cached,
)

WAITING_BGR = (40, 40, 230)
MOVING_BGR = (60, 200, 60)
ROI_BGR = (255, 200, 0)


# ---------------------------------------------------------------------------
# ROI drawing
# ---------------------------------------------------------------------------

def draw_roi_interactively(image_bgr: np.ndarray) -> np.ndarray | None:
    """Let the user click a polygon on the image. Returns (K, 2) points or None if cancelled."""
    points: list[tuple[int, int]] = []
    window = "ROI: left click add, right click/z undo, Enter save, Esc cancel"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            canvas = image_bgr.copy()
            if points:
                cv2.polylines(canvas, [np.array(points, np.int32)], len(points) > 2, ROI_BGR, 2)
                for p in points:
                    cv2.circle(canvas, p, 4, ROI_BGR, -1)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10) and len(points) >= 3:
                return np.array(points, dtype=np.float32)
            if key == 27:
                return None
            if key == ord("z") and points:
                points.pop()
    finally:
        cv2.destroyWindow(window)


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------

def assess(
    source: str | list[str],
    detector,
    output_dir: str,
    config: ScoringConfig,
    roi: np.ndarray | None = None,
    roi_mode: str = "filter",
    det_thresh: float = 0.3,
    max_frames: int | None = None,
    save_video: bool = True,
    name: str | None = None,
) -> dict:
    """Score one clip and write its report files. Returns the report dict."""
    os.makedirs(output_dir, exist_ok=True)
    cache_path = os.path.join(output_dir, "detections.npz")
    cache = detect_frames(
        detector,
        source,
        stride=config.frame_stride,
        max_frames=max_frames,
        roi_mask_polygon=roi if roi_mode == "mask" else None,
        cache_path=cache_path,
    )
    num_frames = len(cache["detections"])
    assert num_frames > 0, "EE: no frames were read from the source"

    raw_tracks = track_cached(cache, det_thresh=det_thresh)
    stable_tracks = stabilise_tracks(raw_tracks, cache["transforms"])
    # The ROI is drawn on the first frame, which is the stabilised reference frame.
    summary, vehicles = score_intersection(stable_tracks, num_frames, config, roi=roi)

    report = {
        "name": name or os.path.basename(os.path.normpath(output_dir)),
        "source": source if isinstance(source, str) else os.path.dirname(source[0]),
        "frames": num_frames,
        "detector": getattr(detector, "weights", None),
        "det_thresh": det_thresh,
        "roi": roi.tolist() if roi is not None else None,
        "roi_mode": roi_mode,
        **summary.to_dict(),
        "exponent_sweep": {str(a): v for a, v in exponent_sweep(vehicles).items()},
    }
    with open(os.path.join(output_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    _write_vehicles_csv(os.path.join(output_dir, "vehicles.csv"), vehicles, config)
    _plot_waits(os.path.join(output_dir, "waits.png"), vehicles, report)
    if save_video:
        _write_video(os.path.join(output_dir, "annotated.mp4"), source, raw_tracks, vehicles, cache, config, roi, summary)
    return report


def _write_vehicles_csv(path: str, vehicles, config: ScoringConfig) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["vehicle_id", "tracker_ids", "first_second", "last_second", "visible_seconds",
                         "wait_seconds", "cost", "stops", "waiting_at_start", "waiting_at_end"])
        for v in sorted(vehicles, key=lambda v: v.first_frame):
            writer.writerow([
                v.track_id, " ".join(map(str, v.members)),
                round(v.first_frame * config.seconds_per_frame, 2), round(v.last_frame * config.seconds_per_frame, 2),
                round(v.visible_seconds, 2), round(v.wait_seconds, 2), round(v.cost, 2), v.stop_count,
                v.waiting_at_start, v.waiting_at_end,
            ])


def _plot_waits(path: str, vehicles, report: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    waits = np.array([v.wait_seconds for v in vehicles if v.wait_seconds > 0])
    censored = np.array([v.wait_seconds for v in vehicles if v.wait_seconds > 0 and (v.waiting_at_start or v.waiting_at_end)])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    if len(waits):
        bins = np.linspace(0, max(waits.max(), 1.0), 21)
        ax.hist(waits, bins=bins, color="#3b6fb6", label="all waiting vehicles")
        if len(censored):
            ax.hist(censored, bins=bins, color="#e0a030", label="cut off by clip start/end")
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "No vehicle waited", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Total waiting time per vehicle (s)")
    ax.set_ylabel("Vehicles")
    a = report["config"]["exponent"]
    ax.set_title(f"{report['name']}: score {report['score']:.1f} (a={a:g}), "
                 f"{report['waiting_vehicles']}/{report['vehicles']} vehicles waited")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _write_video(path, source, raw_tracks, vehicles, cache, config, roi, summary) -> None:
    """Annotated clip: boxes in original frame coordinates, coloured by waiting state."""
    # (frame, raw tracker id) -> (vehicle, index into its per-frame waiting list)
    owner = {}
    for v in vehicles:
        for member in v.members:
            owner[member] = v
    cumulative = {
        v.track_id: np.cumsum(np.array(v.waiting, dtype=float)) * config.seconds_per_frame for v in vehicles
    }
    by_frame: dict[int, list[tuple[np.ndarray, int]]] = {}
    for tid, obs in raw_tracks.items():
        for f, box in obs:
            by_frame.setdefault(f, []).append((box, tid))

    out_fps = config.fps / config.frame_stride
    writer = None
    roi_poly = roi.astype(np.float64) if roi is not None else None
    for position, (_, image) in enumerate(iter_frames(source, config.frame_stride, len(cache["detections"]))):
        if writer is None:
            h, w = image.shape[:2]
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
        canvas = image.copy()
        if roi_poly is not None:
            # ROI is in reference (first frame) coordinates; map it into this frame.
            to_ref = np.vstack([cache["transforms"][position], [0, 0, 1]])
            to_frame = np.linalg.inv(to_ref)
            pts = np.column_stack([roi_poly, np.ones(len(roi_poly))]) @ to_frame[:2].T
            cv2.polylines(canvas, [pts.astype(np.int32)], True, ROI_BGR, 2)

        waiting_now = 0
        for box, tid in by_frame.get(position, []):
            vehicle = owner.get(tid)
            x1, y1, x2, y2 = (int(round(c)) for c in box[:4])
            if vehicle is None:  # Outside the ROI or too short to score.
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (150, 150, 150), 1)
                continue
            i = position - vehicle.first_frame
            is_waiting = 0 <= i < len(vehicle.waiting) and vehicle.waiting[i]
            waited = cumulative[vehicle.track_id][min(max(i, 0), len(vehicle.waiting) - 1)]
            color = WAITING_BGR if is_waiting else MOVING_BGR
            waiting_now += int(is_waiting)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{vehicle.track_id}" + (f" {waited:.0f}s" if waited >= 1 else "")
            cv2.putText(canvas, label, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        seconds = position * config.seconds_per_frame
        hud = (f"t={seconds:5.1f}s  waiting now={waiting_now}  "
               f"clip score={summary.score:.1f}  vehicles={summary.vehicles}")
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(canvas, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(canvas)
    if writer is not None:
        writer.release()


# ---------------------------------------------------------------------------
# Comparing intersections
# ---------------------------------------------------------------------------

def compare(report_dirs: list[str], output_dir: str | None = None) -> str:
    reports = []
    for directory in report_dirs:
        path = os.path.join(directory, "report.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                reports.append(json.load(handle))
    assert reports, "EE: no report.json found in the given folders"
    reports.sort(key=lambda r: r["score"])

    lines = [
        "| Rank | Intersection | Score (avg cost / vehicle) | Cost / min | Vehicles | Waited | Mean wait s | Max wait s | Duration s | Cut-off share |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(reports, 1):
        lines.append(
            f"| {rank} | {r['name']} | {r['score']:.1f} | {r['cost_per_minute']:.0f} | {r['vehicles']} | "
            f"{r['waiting_vehicles']} | {r['mean_wait_seconds']:.1f} | {r['max_wait_seconds']:.1f} | "
            f"{r['duration_seconds']:.0f} | {r['censored_share_of_cost']:.0%} |"
        )
    table = "Lower score = more efficient.\n\n" + "\n".join(lines) + "\n"

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "ranking.md"), "w", encoding="utf-8") as handle:
            handle.write(table)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 0.45 * len(reports) + 1.2))
        names = [r["name"] for r in reports]
        ax.barh(names, [r["score"] for r in reports], color="#3b6fb6")
        for y, r in enumerate(reports):
            ax.text(r["score"], y, f" {r['score']:.1f}", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Intersection score: average cost per vehicle (lower is better)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "ranking.png"), dpi=130)
        plt.close(fig)
    return table


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assess traffic light efficiency from drone footage.")
    sub = parser.add_subparsers(dest="command", required=True)

    roi = sub.add_parser("roi", help="Draw and save the region of interest on the first frame.")
    roi.add_argument("source", help="Video file or image folder.")
    roi.add_argument("--sequence", default=None, help="UAVDT sequence prefix when source is a folder of many.")
    roi.add_argument("--output", required=True, help="Where to save the ROI JSON.")

    run = sub.add_parser("assess", help="Score one clip.")
    run.add_argument("source", help="Video file or image folder.")
    run.add_argument("--sequence", default=None, help="UAVDT sequence prefix (e.g. M0403) when source holds many.")
    run.add_argument("--weights", required=True, help="Detector checkpoint or run folder.")
    run.add_argument("--model", default="auto", choices=("auto", "yolo", "rf-detr"))
    run.add_argument("--output", required=True, help="Folder for the report files.")
    run.add_argument("--name", default=None, help="Display name (default: output folder name).")
    run.add_argument("--roi", default=None, help="ROI JSON from the roi command.")
    run.add_argument("--roi-mode", default="filter", choices=("filter", "mask"),
                     help="filter: drop vehicles whose centre is outside the ROI (default). "
                          "mask: also black out the outside before detection (the mask does not follow "
                          "camera drift, so use it only for steady hovering footage).")
    run.add_argument("--fps", type=float, default=None, help="Source frame rate (read from video; 30 for UAVDT).")
    run.add_argument("--stride", type=int, default=1, help="Process every Nth frame (2-3 speeds up long clips).")
    run.add_argument("--max-frames", type=int, default=None)
    run.add_argument("--det-thresh", type=float, default=0.3)
    run.add_argument("--exponent", type=float, default=ScoringConfig.exponent)
    run.add_argument("--stop-speed", type=float, default=ScoringConfig.stop_speed)
    run.add_argument("--move-speed", type=float, default=ScoringConfig.move_speed)
    run.add_argument("--no-video", action="store_true")
    run.add_argument("--device", default=None)

    cmp_ = sub.add_parser("compare", help="Rank assessed clips.")
    cmp_.add_argument("folders", nargs="+", help="Output folders of the assess command.")
    cmp_.add_argument("--output", default=None, help="Folder for ranking.md and ranking.png.")
    return parser.parse_args()


def _resolve_source(source: str, sequence: str | None) -> str | list[str]:
    if sequence is None:
        return source
    frames = [p for p in list_frames(source) if os.path.basename(p).startswith(sequence + "_")]
    assert frames, f"EE: no frames for sequence {sequence} in {source}"
    return frames


if __name__ == "__main__":
    args = _parse_args()
    if args.command == "roi":
        source = _resolve_source(args.source, args.sequence)
        _, first = next(iter_frames(source))
        polygon = draw_roi_interactively(first)
        if polygon is None:
            print("II: cancelled, nothing saved")
        else:
            save_roi(args.output, polygon)
            print(f"II: saved {len(polygon)}-point ROI to {args.output}")

    elif args.command == "assess":
        from inference import load_detector

        source = _resolve_source(args.source, args.sequence)
        fps = args.fps or source_fps(source)
        config = ScoringConfig(fps=fps, exponent=args.exponent, stop_speed=args.stop_speed,
                               move_speed=args.move_speed, frame_stride=args.stride)
        detector = load_detector(args.weights, model_type=args.model, device=args.device)
        report = assess(source, detector, args.output, config, roi=load_roi(args.roi), roi_mode=args.roi_mode,
                        det_thresh=args.det_thresh, max_frames=args.max_frames, save_video=not args.no_video,
                        name=args.name)
        keys = ("score", "cost_per_minute", "vehicles", "waiting_vehicles", "mean_wait_seconds",
                "max_wait_seconds", "censored_share_of_cost", "duration_seconds")
        print(json.dumps({k: report[k] for k in keys}, indent=2))
        print(f"II: wrote {args.output}")

    else:
        print(compare(args.folders, args.output))

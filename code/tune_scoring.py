"""
@Description: Chooses the cost function parameters (ScoringConfig) from UAVDT data.

Tuning only uses the validation sequences (train split, picked by dataset_prep with
seed 467), so the test sequences stay untouched for the final accuracy numbers.

Steps:
    speeds    Ground truth only. Per-frame vehicle speed (box sizes / s, after camera
              motion compensation) over every GT track. Stopped and moving vehicles form
              two modes; stop_speed / move_speed belong in the valley between them.
              With --weights it also measures the detector's jitter: the apparent speed
              of predicted boxes on vehicles the GT says are standing still.
    grid      Needs detection caches (from evaluate_accuracy.py --split train). Scores
              each parameter combination on GT tracks and on predicted tracks, and ranks
              them by how closely the predicted score matches the GT score.
    exponent  For a in C(t) = t^a: prediction error, share of cost from clip-edge
              (censored) waits, and ranking stability across sequences.

Examples:
    python code/tune_scoring.py speeds
    python code/evaluate_accuracy.py --weights models/yolo/<run> --split train --sequences M0101 M0204 M0501 M0702 M0901
    python code/tune_scoring.py speeds --weights models/yolo/<run>
    python code/tune_scoring.py grid --weights models/yolo/<run>
    python code/tune_scoring.py exponent --weights models/yolo/<run>
"""

import argparse
import itertools
import json
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluate_accuracy import _weights_tag, gt_to_tracks, load_ground_truth, sequence_frames  # noqa: E402
from intersection_score import ScoringConfig, _dense_track, score_intersection  # noqa: E402
from pipeline import CameraMotionEstimator, load_detection_cache, stabilise_tracks, track_cached  # noqa: E402
from tracking import iou_batch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_SEQUENCES = ("M0101", "M0204", "M0501", "M0702", "M0901")
UAVDT_FPS = 30.0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_sequence(sequence: str, uavdt_dir: str, split: str, cache_dir: str | None, motion_dir: str) -> dict:
    """GT tracks, camera transforms, and (when cached) detections for one sequence.

    Transforms come from the detection cache when there is one, so GT and predicted
    tracks are stabilised identically, as in evaluate_accuracy. Without a cache they
    are estimated with the GT boxes masking out the vehicles.
    """
    frames = sequence_frames(uavdt_dir, split, sequence)
    gt_frames = load_ground_truth(frames)
    detection_cache = os.path.join(cache_dir, f"{sequence}.npz") if cache_dir else None
    cache = load_detection_cache(detection_cache) if detection_cache and os.path.isfile(detection_cache) else None

    if cache is not None:
        transforms = cache["transforms"]
    else:
        motion_path = os.path.join(motion_dir, f"{sequence}.npz")
        if os.path.isfile(motion_path):
            transforms = np.load(motion_path)["transforms"]
        else:
            import cv2

            estimator = CameraMotionEstimator()
            transforms = np.array([estimator.update(cv2.imread(p), g[:, :4]) for p, g in zip(frames, gt_frames)])
            os.makedirs(motion_dir, exist_ok=True)
            np.savez_compressed(motion_path, transforms=transforms)

    n = min(len(gt_frames), len(transforms))
    return {
        "sequence": sequence,
        "num_frames": n,
        "gt_frames": gt_frames[:n],
        "gt_tracks": stabilise_tracks(gt_to_tracks(gt_frames[:n]), transforms),
        "cache": cache,
        "transforms": transforms,
    }


def predicted_tracks(data: dict, det_thresh: float = 0.3) -> dict:
    return stabilise_tracks(track_cached(data["cache"], det_thresh=det_thresh), data["transforms"])


def track_speeds(observations, config: ScoringConfig) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame speed in box sizes / s, computed exactly as score_vehicle does."""
    frames, boxes = _dense_track(observations)
    dt = config.seconds_per_frame
    centres = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
    size = float(np.median(np.sqrt(np.clip((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1, None))))
    half = max(1, int(round(config.window_seconds / dt / 2)))
    n = len(frames)
    lo = np.clip(np.arange(n) - half, 0, n - 1)
    hi = np.clip(np.arange(n) + half, 0, n - 1)
    span = np.maximum(hi - lo, 1) * dt
    return frames, np.linalg.norm(centres[hi] - centres[lo], axis=1) / span / max(size, 1.0)


# ---------------------------------------------------------------------------
# speeds
# ---------------------------------------------------------------------------

def speeds(datasets: list[dict], output: str, config: ScoringConfig) -> dict:
    gt_speeds = []
    for data in datasets:
        for obs in data["gt_tracks"].values():
            if len(obs) >= config.min_track_seconds * UAVDT_FPS:
                gt_speeds.append(track_speeds(obs, config)[1])
    gt_speeds = np.concatenate(gt_speeds)

    # Valley between the stopped and moving modes, on a log axis.
    log_speed = np.log10(np.clip(gt_speeds, 1e-3, None))
    bins = np.linspace(-3, 1.5, 181)
    hist, edges = np.histogram(log_speed, bins=bins, density=True)
    smooth = np.convolve(hist, np.ones(7) / 7, mode="same")
    centres = (edges[:-1] + edges[1:]) / 2
    # Stopped mode below 0.3 box sizes / s, moving mode above; the valley lies between the two peaks.
    low = np.where(centres < np.log10(0.3))[0]
    high = np.where(centres >= np.log10(0.3))[0]
    stopped_peak = low[np.argmax(smooth[low])]
    moving_peak = high[np.argmax(smooth[high])]
    between = np.arange(stopped_peak, moving_peak + 1)
    valley = float(10 ** centres[between[np.argmin(smooth[between])]])

    jitter = _detector_jitter(datasets, config)
    result = {
        "gt_frames": int(len(gt_speeds)),
        "gt_share_below": {str(t): float((gt_speeds < t).mean()) for t in (0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 1.0)},
        "gt_stopped_peak_speed": float(10 ** centres[stopped_peak]),
        "gt_moving_peak_speed": float(10 ** centres[moving_peak]),
        "gt_valley_speed": valley,
        "detector_jitter_on_stopped_vehicles": jitter,
    }

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(10 ** centres, smooth, color="#3b6fb6", label="Ground-truth tracks")
    if jitter:
        ax.axvline(jitter["p95"], color="#c0392b", ls=":", label=f"Detector jitter on stopped vehicles, p95 = {jitter['p95']:.2f}")
    ax.axvline(valley, color="#555", ls="--", label=f"Valley = {valley:.2f}")
    ax.axvline(config.stop_speed, color="#e67e22", label=f"stop_speed = {config.stop_speed}")
    ax.axvline(config.move_speed, color="#27ae60", label=f"move_speed = {config.move_speed}")
    ax.set_xscale("log")
    ax.set_xlabel("Speed (box sizes per second, camera motion removed)")
    ax.set_ylabel("Density of track frames")
    ax.set_title("Vehicle speed on UAVDT validation sequences")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(output, "speed_distribution.png"), dpi=130)
    plt.close(fig)
    return result


def _detector_jitter(datasets: list[dict], config: ScoringConfig) -> dict | None:
    """Apparent speed of predicted tracks while matched to a GT vehicle moving under 0.03 box sizes / s."""
    samples = []
    for data in datasets:
        if data["cache"] is None:
            continue
        gt_speed = {}  # (frame, gt id) -> speed
        for tid, obs in data["gt_tracks"].items():
            frames, spd = track_speeds(obs, config)
            gt_speed.update({(int(f), tid): s for f, s in zip(frames, spd)})
        gt_by_frame = {}
        for tid, obs in data["gt_tracks"].items():
            for f, box in obs:
                gt_by_frame.setdefault(f, []).append((tid, box))
        for obs in predicted_tracks(data).values():
            if len(obs) < 2 * UAVDT_FPS * config.window_seconds:
                continue
            frames, spd = track_speeds(obs, config)
            boxes = dict(obs)
            for f, s in zip(frames, spd):
                if f not in boxes or f not in gt_by_frame:
                    continue
                ids, gt_boxes = zip(*gt_by_frame[f])
                ious = iou_batch(np.asarray(boxes[f])[None, :4], np.array(gt_boxes)[:, :4])[0]
                k = int(np.argmax(ious))
                if ious[k] >= 0.5 and gt_speed.get((int(f), ids[k]), 1.0) < 0.03:
                    samples.append(s)
    if not samples:
        return None
    samples = np.array(samples)
    return {"frames": int(len(samples)), **{f"p{q}": float(np.percentile(samples, q)) for q in (50, 90, 95, 99)}}


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------

GRID = {
    "stop_speed": (0.08, 0.1, 0.12, 0.15, 0.2, 0.25),
    "move_speed": (0.25, 0.35, 0.5),
    "min_stop_seconds": (0.5, 1.0, 2.0),
    "window_seconds": (0.5, 1.0, 2.0),
}


def grid(datasets: list[dict], output: str, base: ScoringConfig) -> list[dict]:
    with_pred = [d for d in datasets if d["cache"] is not None]
    assert with_pred, "EE: no detection caches; run evaluate_accuracy.py --split train first"
    pred_tracks = {d["sequence"]: predicted_tracks(d) for d in with_pred}

    rows = []
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values))
        if params["move_speed"] <= params["stop_speed"]:
            continue
        config = replace(base, **params)
        gt_waits, pred_waits, gt_scores, pred_scores = [], [], [], []
        for d in with_pred:
            g, _ = score_intersection(d["gt_tracks"], d["num_frames"], config)
            p, _ = score_intersection(pred_tracks[d["sequence"]], d["num_frames"], config)
            gt_waits.append(g.mean_wait_seconds)
            pred_waits.append(p.mean_wait_seconds)
            gt_scores.append(g.score)
            pred_scores.append(p.score)
        gt_waits, pred_waits = np.array(gt_waits), np.array(pred_waits)
        gt_scores, pred_scores = np.array(gt_scores), np.array(pred_scores)
        rows.append({
            **params,
            # Pooled relative errors: robust when one sequence has a GT score near zero.
            "score_error": float(np.abs(pred_scores - gt_scores).sum() / max(gt_scores.sum(), 1e-9)),
            "score_bias": float((pred_scores - gt_scores).sum() / max(gt_scores.sum(), 1e-9)),
            "mean_wait_error": float(np.abs(pred_waits - gt_waits).sum() / max(gt_waits.sum(), 1e-9)),
            "gt_mean_wait": float(gt_waits.mean()),
            "pred_mean_wait": float(pred_waits.mean()),
            "per_sequence": {d["sequence"]: {"gt_score": float(gs), "pred_score": float(ps)}
                             for d, gs, ps in zip(with_pred, gt_scores, pred_scores)},
        })
    rows.sort(key=lambda r: r["score_error"] + r["mean_wait_error"])
    return rows


# ---------------------------------------------------------------------------
# exponent
# ---------------------------------------------------------------------------

def exponent_study(datasets: list[dict], config: ScoringConfig, exponents=(1.0, 1.25, 1.5, 2.0, 2.5, 3.0)) -> list[dict]:
    from scipy.stats import kendalltau

    per_seq = []
    for d in datasets:
        _, gt_vehicles = score_intersection(d["gt_tracks"], d["num_frames"], config)
        pred_vehicles = None
        if d["cache"] is not None:
            _, pred_vehicles = score_intersection(predicted_tracks(d), d["num_frames"], config)
        per_seq.append((d["sequence"], gt_vehicles, pred_vehicles))

    def score(vehicles, a):
        waits = np.array([v.wait_seconds for v in vehicles])
        return float(np.mean(np.where(waits > 0, waits, 0.0) ** a)) if len(waits) else 0.0

    def censored_share(vehicles, a):
        cost = np.array([v.wait_seconds ** a if v.wait_seconds > 0 else 0.0 for v in vehicles])
        cut = np.array([v.waiting_at_start or v.waiting_at_end for v in vehicles], dtype=bool)
        return float(cost[cut].sum() / cost.sum()) if cost.sum() > 0 else 0.0

    reference = [score(g, 1.0) for _, g, _ in per_seq]
    rows = []
    for a in exponents:
        gt = np.array([score(g, a) for _, g, _ in per_seq])
        row = {
            "exponent": a,
            "kendall_tau_vs_mean_wait": float(kendalltau(reference, gt).statistic) if len(gt) > 2 else None,
            "censored_share_of_cost": float(np.median([censored_share(g, a) for _, g, _ in per_seq])),
            "top_10pct_vehicles_share_of_cost": float(np.median([_top_share(g, a) for _, g, _ in per_seq])),
        }
        pairs = [(score(g, a), score(p, a)) for _, g, p in per_seq if p is not None]
        if pairs:
            g_arr, p_arr = np.array(pairs).T
            row["pooled_score_error"] = float(np.abs(p_arr - g_arr).sum() / max(g_arr.sum(), 1e-9))
            row["median_abs_relative_error"] = float(np.median([abs(p - g) / g for g, p in pairs if g > 0]))
        rows.append(row)
    return rows


def _top_share(vehicles, a) -> float:
    cost = np.sort([v.wait_seconds ** a if v.wait_seconds > 0 else 0.0 for v in vehicles])[::-1]
    if cost.sum() == 0:
        return 0.0
    k = max(1, int(np.ceil(0.1 * len(cost))))
    return float(cost[:k].sum() / cost.sum())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Choose ScoringConfig parameters on the UAVDT validation sequences.")
    parser.add_argument("step", choices=("speeds", "grid", "exponent"))
    parser.add_argument("--weights", default=None, help="Detector run whose evaluate_accuracy caches to use.")
    parser.add_argument("--sequences", nargs="*", default=list(VAL_SEQUENCES))
    parser.add_argument("--split", default="train", choices=("train", "test"))
    parser.add_argument("--uavdt-dir", default=os.path.join(ROOT, "data", "uavdt"))
    parser.add_argument("--output", default=os.path.join(ROOT, "outputs", "tuning"))
    parser.add_argument("--stop-speed", type=float, default=ScoringConfig.stop_speed)
    parser.add_argument("--move-speed", type=float, default=ScoringConfig.move_speed)
    parser.add_argument("--min-stop-seconds", type=float, default=ScoringConfig.min_stop_seconds)
    parser.add_argument("--window-seconds", type=float, default=ScoringConfig.window_seconds)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    os.makedirs(args.output, exist_ok=True)
    cache_dir = os.path.join(ROOT, "outputs", "cache", _weights_tag(args.weights)) if args.weights else None
    motion_dir = os.path.join(args.output, "gt_motion")
    config = ScoringConfig(fps=UAVDT_FPS, stop_speed=args.stop_speed, move_speed=args.move_speed,
                           min_stop_seconds=args.min_stop_seconds, window_seconds=args.window_seconds)

    datasets = []
    for sequence in args.sequences:
        print(f"II: loading {sequence}", flush=True)
        datasets.append(load_sequence(sequence, args.uavdt_dir, args.split, cache_dir, motion_dir))

    if args.step == "speeds":
        result = speeds(datasets, args.output, config)
    elif args.step == "grid":
        result = grid(datasets, args.output, config)
        for row in result[:10]:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "per_sequence"})
    else:
        result = exponent_study(datasets, config)
    path = os.path.join(args.output, f"{args.step}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    if args.step != "grid":
        print(json.dumps(result, indent=2))
    print(f"II: wrote {path}")

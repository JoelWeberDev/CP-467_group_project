"""
@Description: Accuracy determination (progress report timeline). Runs the full
detector -> OC-SORT -> scoring pipeline on UAVDT test sequences and compares it
with the same scoring run on the ground-truth tracks.

Two questions are answered per sequence:
1. Does OC-SORT track vehicles reliably? CLEAR MOT (MOTA, ID switches; Bernardin &
   Stiefelhagen 2008) and IDF1 (Ristani et al. 2016) of predicted tracks vs the
   UAVDT "target id" ground truth, at IoU 0.5, class agnostic.
2. How far off is the intersection score? The score from ground-truth tracks is the
   reference; the relative error of the predicted score is the experimental error
   of the tool.

The camera motion transforms estimated during detection are applied to both the
predicted and the ground-truth tracks, so the comparison isolates detection and
tracking errors.

Examples:
    python code/evaluate_accuracy.py --weights models/yolo/<run> --sequences M0403 M1303 M1401
    python code/evaluate_accuracy.py --weights models/yolo/<run> --all
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from intersection_score import ScoringConfig, exponent_sweep, score_intersection  # noqa: E402
from pipeline import detect_frames, stabilise_tracks, track_cached  # noqa: E402
from tracking import iou_batch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Test-split M-sequences that show a signalised intersection or a queue at a stop line.
INTERSECTION_SEQUENCES = ("M0403", "M1303", "M1401", "M0801", "M1009", "M0203", "M0205")


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

def sequence_frames(uavdt_dir: str, split: str, sequence: str) -> list[str]:
    img_dir = os.path.join(uavdt_dir, split, "img")
    return [os.path.join(img_dir, n) for n in sorted(os.listdir(img_dir)) if n.startswith(sequence + "_")]


def load_ground_truth(frame_paths: list[str]) -> list[np.ndarray]:
    """Per frame (N, 5) array [x1, y1, x2, y2, target_id] of every vehicle (classes merged)."""
    out = []
    for path in frame_paths:
        ann_path = path.replace(os.sep + "img" + os.sep, os.sep + "ann" + os.sep) + ".json"
        with open(ann_path, encoding="utf-8") as handle:
            ann = json.load(handle)
        rows = []
        for obj in ann["objects"]:
            if obj.get("geometryType") != "rectangle" or obj.get("classTitle") not in ("car", "truck", "bus"):
                continue
            target = next((t["value"] for t in obj.get("tags", []) if t["name"] == "target id"), None)
            if target is None:
                continue
            (ax, ay), (bx, by) = obj["points"]["exterior"]
            rows.append([min(ax, bx), min(ay, by), max(ax, bx), max(ay, by), float(target)])
        out.append(np.array(rows, dtype=np.float64).reshape(-1, 5))
    return out


def gt_to_tracks(gt_frames: list[np.ndarray]) -> dict[int, list[tuple[int, np.ndarray]]]:
    tracks = defaultdict(list)
    for frame_index, rows in enumerate(gt_frames):
        for x1, y1, x2, y2, tid in rows:
            tracks[int(tid)].append((frame_index, np.array([x1, y1, x2, y2])))
    return dict(tracks)


# ---------------------------------------------------------------------------
# MOT metrics
# ---------------------------------------------------------------------------

def mot_metrics(gt_frames: list[np.ndarray], pred_tracks: dict, iou_threshold: float = 0.5) -> dict:
    """CLEAR MOT (MOTA, IDSW, FP, FN) and IDF1 for one sequence."""
    num_frames = len(gt_frames)
    pred_frames = [[] for _ in range(num_frames)]
    for tid, obs in pred_tracks.items():
        for f, box in obs:
            pred_frames[f].append([*box[:4], tid])
    pred_frames = [np.array(p, dtype=np.float64).reshape(-1, 5) for p in pred_frames]

    tp = fp = fn = idsw = 0
    gt_total = pred_total = 0
    last_match: dict[int, int] = {}  # gt id -> pred id
    pair_frames = defaultdict(int)   # (gt id, pred id) -> frames matched (for IDF1)
    gt_count = defaultdict(int)
    pred_count = defaultdict(int)

    for gt, pred in zip(gt_frames, pred_frames):
        gt_total += len(gt)
        pred_total += len(pred)
        for g in gt[:, 4]:
            gt_count[int(g)] += 1
        for p in pred[:, 4]:
            pred_count[int(p)] += 1

        iou = iou_batch(gt[:, :4], pred[:, :4])
        # CLEAR MOT: keep last frame's pairs when still valid, then match the rest.
        matched = {}
        if iou.size:
            cost = 1.0 - iou
            for gi, g in enumerate(gt[:, 4]):
                previous = last_match.get(int(g))
                if previous is not None:
                    hits = np.where(pred[:, 4] == previous)[0]
                    if len(hits) and iou[gi, hits[0]] >= iou_threshold:
                        cost[gi, hits[0]] = -1.0  # Strong preference to continue.
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if iou[r, c] >= iou_threshold:
                    matched[r] = c
        for r, c in matched.items():
            g, p = int(gt[r, 4]), int(pred[c, 4])
            if g in last_match and last_match[g] != p:
                idsw += 1
            last_match[g] = p
        tp += len(matched)
        fn += len(gt) - len(matched)
        fp += len(pred) - len(matched)

        # IDF1 counts any IoU-valid pairing; the global identity assignment comes later.
        if iou.size:
            for r, c in zip(*np.where(iou >= iou_threshold)):
                pair_frames[(int(gt[r, 4]), int(pred[c, 4]))] += 1

    gt_ids = sorted(gt_count)
    pred_ids = sorted(pred_count)
    idtp = 0
    if gt_ids and pred_ids and pair_frames:
        gi = {g: i for i, g in enumerate(gt_ids)}
        pi = {p: i for i, p in enumerate(pred_ids)}
        weight = np.zeros((len(gt_ids), len(pred_ids)))
        for (g, p), n in pair_frames.items():
            weight[gi[g], pi[p]] = n
        rows, cols = linear_sum_assignment(-weight)
        idtp = int(weight[rows, cols].sum())

    return {
        "frames": num_frames,
        "gt_boxes": gt_total,
        "gt_ids": len(gt_ids),
        "pred_ids": len(pred_ids),
        "mota": 1.0 - (fn + fp + idsw) / max(gt_total, 1),
        "idf1": 2 * idtp / max(gt_total + pred_total, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "id_switches": idsw,
        "false_positives": fp,
        "false_negatives": fn,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_sequence(
    detector,
    sequence: str,
    uavdt_dir: str,
    cache_dir: str,
    config: ScoringConfig,
    det_thresh: float,
    split: str = "test",
) -> dict:
    frames = sequence_frames(uavdt_dir, split, sequence)
    assert frames, f"EE: no frames for {sequence} in {split}"
    cache = detect_frames(detector, frames, cache_path=os.path.join(cache_dir, f"{sequence}.npz"))
    num_frames = len(cache["detections"])
    gt_frames = load_ground_truth(frames[:num_frames])

    pred_tracks = track_cached(cache, det_thresh=det_thresh)
    gt_tracks = gt_to_tracks(gt_frames)
    tracking = mot_metrics(gt_frames, pred_tracks)

    transforms = cache["transforms"]
    gt_score, gt_vehicles = score_intersection(stabilise_tracks(gt_tracks, transforms), num_frames, config)
    pred_score, pred_vehicles = score_intersection(stabilise_tracks(pred_tracks, transforms), num_frames, config)
    gt_sweep = exponent_sweep(gt_vehicles)
    pred_sweep = exponent_sweep(pred_vehicles)

    def rel(pred, ref):
        return (pred - ref) / ref if ref else (0.0 if pred == ref else float("inf"))

    return {
        "sequence": sequence,
        "tracking": tracking,
        "ground_truth": gt_score.to_dict(),
        "predicted": pred_score.to_dict(),
        "relative_error": {
            "score": rel(pred_score.score, gt_score.score),
            "cost_per_minute": rel(pred_score.cost_per_minute, gt_score.cost_per_minute),
            "mean_wait_seconds": rel(pred_score.mean_wait_seconds, gt_score.mean_wait_seconds),
            "vehicles": rel(pred_score.vehicles, gt_score.vehicles),
        },
        "exponent_sweep": {
            str(a): {"ground_truth": gt_sweep[a], "predicted": pred_sweep[a], "relative_error": rel(pred_sweep[a], gt_sweep[a])}
            for a in gt_sweep
        },
    }


def summarise(results: list[dict]) -> str:
    """Markdown tables for the report."""
    lines = [
        "### Tracking (OC-SORT vs UAVDT ground truth, IoU 0.5)",
        "",
        "| Sequence | Frames | GT IDs | Pred IDs | MOTA | IDF1 | Precision | Recall | ID switches |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        t = r["tracking"]
        lines.append(
            f"| {r['sequence']} | {t['frames']} | {t['gt_ids']} | {t['pred_ids']} | {t['mota']:.3f} | "
            f"{t['idf1']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['id_switches']} |"
        )
    gt_boxes = sum(r["tracking"]["gt_boxes"] for r in results)
    if gt_boxes:
        mota = sum(r["tracking"]["mota"] * r["tracking"]["gt_boxes"] for r in results) / gt_boxes
        idf1 = sum(r["tracking"]["idf1"] * r["tracking"]["gt_boxes"] for r in results) / gt_boxes
        lines.append(f"| **All (box weighted)** | | | | **{mota:.3f}** | **{idf1:.3f}** | | | |")

    lines += [
        "",
        "### Intersection score: ground truth vs predicted",
        "",
        "| Sequence | N (GT / pred) | Waiting (GT / pred) | Mean wait s (GT / pred) | Score GT | Score pred | Score error |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        g, p, e = r["ground_truth"], r["predicted"], r["relative_error"]
        lines.append(
            f"| {r['sequence']} | {g['vehicles']} / {p['vehicles']} | {g['waiting_vehicles']} / {p['waiting_vehicles']} | "
            f"{g['mean_wait_seconds']:.2f} / {p['mean_wait_seconds']:.2f} | {g['score']:.1f} | {p['score']:.1f} | {e['score']:+.1%} |"
        )

    # Ranking agreement: does the tool order intersections the same way the ground truth does?
    if len(results) >= 3:
        from scipy.stats import spearmanr

        gt_scores = [r["ground_truth"]["score"] for r in results]
        pred_scores = [r["predicted"]["score"] for r in results]
        rho = spearmanr(gt_scores, pred_scores).statistic
        lines += ["", f"Spearman rank correlation of scores across sequences (GT vs predicted): **{rho:.3f}**"]

    lines += ["", "### Exponent sensitivity: median |relative score error| across sequences", "", "| a | median abs error |", "|---:|---:|"]
    exponents = list(results[0]["exponent_sweep"]) if results else []
    for a in exponents:
        errors = [abs(r["exponent_sweep"][a]["relative_error"]) for r in results
                  if np.isfinite(r["exponent_sweep"][a]["relative_error"])]
        lines.append(f"| {a} | {np.median(errors):.1%} |" if errors else f"| {a} | n/a |")
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare predicted vs ground-truth tracking and intersection scores on UAVDT.")
    parser.add_argument("--weights", required=True, help="Detector checkpoint or run folder.")
    parser.add_argument("--model", default="auto", choices=("auto", "yolo", "rf-detr"))
    parser.add_argument("--sequences", nargs="*", default=list(INTERSECTION_SEQUENCES), help="UAVDT sequences to evaluate.")
    parser.add_argument("--all", action="store_true", help="Evaluate every usable M-sequence in the split.")
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--uavdt-dir", default=os.path.join(ROOT, "data", "uavdt"))
    parser.add_argument("--output", default=None, help="Output folder (default: outputs/accuracy/<weights name>).")
    parser.add_argument("--det-thresh", type=float, default=0.3, help="Detection score needed to start/update a track.")
    parser.add_argument("--exponent", type=float, default=ScoringConfig.exponent)
    parser.add_argument("--stop-speed", type=float, default=ScoringConfig.stop_speed)
    parser.add_argument("--move-speed", type=float, default=ScoringConfig.move_speed)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _weights_tag(weights: str) -> str:
    path = os.path.normpath(weights)
    parts = path.split(os.sep)
    if os.path.isdir(path):
        return f"{parts[-2]}_{parts[-1]}" if len(parts) >= 2 else parts[-1]
    return f"{parts[-3]}_{parts[-2]}" if len(parts) >= 3 else os.path.splitext(parts[-1])[0]


if __name__ == "__main__":
    args = _parse_args()
    from dataset_prep import EXCLUDED_SEQUENCES
    from inference import load_detector

    sequences = args.sequences
    if args.all:
        img_dir = os.path.join(args.uavdt_dir, args.split, "img")
        sequences = sorted({n[:5] for n in os.listdir(img_dir) if n.startswith("M")} - EXCLUDED_SEQUENCES)

    tag = _weights_tag(args.weights)
    output = args.output or os.path.join(ROOT, "outputs", "accuracy", tag)
    cache_dir = os.path.join(ROOT, "outputs", "cache", tag)
    os.makedirs(output, exist_ok=True)

    detector = load_detector(args.weights, model_type=args.model, device=args.device)
    config = ScoringConfig(exponent=args.exponent, stop_speed=args.stop_speed, move_speed=args.move_speed)

    results = []
    for sequence in sequences:
        print(f"II: evaluating {sequence}", flush=True)
        result = evaluate_sequence(detector, sequence, args.uavdt_dir, cache_dir, config, args.det_thresh, args.split)
        results.append(result)
        t, e = result["tracking"], result["relative_error"]
        print(f"    MOTA {t['mota']:.3f}  IDF1 {t['idf1']:.3f}  score GT {result['ground_truth']['score']:.1f} "
              f"pred {result['predicted']['score']:.1f} ({e['score']:+.1%})", flush=True)

    with open(os.path.join(output, "results.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    table = summarise(results)
    with open(os.path.join(output, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write(table)
    print(table)
    print(f"II: wrote {output}")

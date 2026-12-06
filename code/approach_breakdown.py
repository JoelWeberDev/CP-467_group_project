"""
@Description: Splits an assessed intersection's waiting time by approach (arm).

Reuses the output folder of `assess_intersection.py assess` (detections.npz and
report.json), so nothing is detected again. Tracks and scores are rebuilt with the
exact settings stored in report.json, then every scored vehicle is assigned to the
approach where it first stopped (vehicles that never stopped: where they were first
seen).

Approaches are read from the ROI JSON (frame 0 coordinates):
    "approach_centre": [x, y]                  junction centre
    "approach_boundaries": [[x, y], ...]       one point per corner island, clockwise
    "approach_names": ["...", ...]             approach between boundary i and i + 1
Each boundary point defines a ray from the centre; an approach is the sector between
two neighbouring rays. Without boundaries the four image quadrants are used. A vehicle
within --centre-radius px of the centre counts as "in the junction" (e.g. left turners
waiting for a gap).

Writes approaches.json, approaches.md and timeline.png (vehicles waiting per approach
over time; the alternating blocks show the signal phases).

Example:
    python code/approach_breakdown.py outputs/intersections/lethbridge \
        --roi data/lethbridge_intersection/DJI_0233_roi.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from intersection_score import ScoringConfig, load_roi, score_intersection  # noqa: E402
from pipeline import load_detection_cache, stabilise_tracks, track_cached  # noqa: E402

QUADRANTS = ("upper-left arm", "upper-right arm", "lower-right arm", "lower-left arm")
JUNCTION = "in the junction"


class Approaches:
    """Sectors around the junction centre, split by rays through the corner islands."""

    def __init__(self, roi_json: dict, centre_radius: float):
        self.centre = np.asarray(roi_json["approach_centre"], dtype=float)
        self.radius = centre_radius
        boundaries = roi_json.get("approach_boundaries")
        if boundaries is None:  # Image quadrants: rays straight up, right, down, left.
            c = self.centre
            boundaries = [[c[0], c[1] - 1], [c[0] + 1, c[1]], [c[0], c[1] + 1], [c[0] - 1, c[1]]]
            self.names = [QUADRANTS[1], QUADRANTS[2], QUADRANTS[3], QUADRANTS[0]]
        else:
            self.names = list(roi_json["approach_names"])
        assert len(self.names) == len(boundaries), "EE: need one approach name per boundary point"
        self.angles = np.array([self._angle(np.asarray(b, dtype=float)) for b in boundaries])
        assert np.all(np.diff(np.unwrap(self.angles)) > 0), "EE: approach_boundaries must go clockwise"

    def _angle(self, point: np.ndarray) -> float:
        # Image y points down, so increasing atan2 angle is clockwise on screen.
        dx, dy = point - self.centre
        return float(np.arctan2(dy, dx))

    def of(self, point: np.ndarray) -> str:
        if np.hypot(*(point - self.centre)) <= self.radius:
            return JUNCTION
        relative = (self._angle(point) - self.angles[0]) % (2 * np.pi)
        starts = (self.angles - self.angles[0]) % (2 * np.pi)
        return self.names[int(np.searchsorted(starts, relative, side="right")) - 1]

    @property
    def order(self) -> tuple[str, ...]:
        return (*self.names, JUNCTION)


def breakdown(assess_dir: str, roi_path: str, centre_radius: float) -> dict:
    with open(os.path.join(assess_dir, "report.json"), encoding="utf-8") as handle:
        report = json.load(handle)
    with open(roi_path, encoding="utf-8") as handle:
        approaches = Approaches(json.load(handle), centre_radius)
    config = ScoringConfig(**report["config"])
    cache = load_detection_cache(os.path.join(assess_dir, "detections.npz"))
    num_frames = len(cache["detections"])
    tracks = stabilise_tracks(track_cached(cache, det_thresh=report["det_thresh"]), cache["transforms"])
    summary, vehicles = score_intersection(tracks, num_frames, config, roi=load_roi(roi_path))
    assert abs(summary.score - report["score"]) < 1e-6 * max(1.0, report["score"]), (
        "EE: rebuilt score differs from report.json; was the folder made with different settings?"
    )

    dt = config.seconds_per_frame
    groups: dict[str, list] = {}
    timeline = {}
    for v in vehicles:
        observations = {f: b for member in v.members for f, b in tracks.get(member, [])}
        waiting = np.array(v.waiting, dtype=bool)
        anchor = v.first_frame + int(np.argmax(waiting)) if waiting.any() else v.first_frame
        nearest = min(observations, key=lambda f: abs(f - anchor))
        box = observations[nearest]
        name = approaches.of(np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]))
        groups.setdefault(name, []).append(v)
        line = timeline.setdefault(name, np.zeros(num_frames))
        line[v.first_frame:v.first_frame + len(waiting)] += waiting

    total_cost = sum(v.cost for v in vehicles)
    rows = []
    for name in approaches.order:
        members = groups.get(name, [])
        if not members:
            continue
        waits = np.array([v.wait_seconds for v in members])
        costs = np.array([v.cost for v in members])
        waited = waits > 0
        rows.append({
            "approach": name,
            "vehicles": len(members),
            "waiting_vehicles": int(waited.sum()),
            "share_waiting": float(waited.mean()),
            "score": float(costs.mean()),
            "mean_wait_seconds": float(waits.mean()),
            "mean_wait_of_waiting": float(waits[waited].mean()) if waited.any() else 0.0,
            "p90_wait_seconds": float(np.percentile(waits, 90)),
            "max_wait_seconds": float(waits.max()),
            "share_of_total_cost": float(costs.sum() / total_cost) if total_cost else 0.0,
            "censored_vehicles": int(sum(v.waiting_at_start or v.waiting_at_end for v in members)),
        })

    result = {"name": report["name"], "overall_score": summary.score, "exponent": config.exponent,
              "centre": approaches.centre.tolist(), "centre_radius": centre_radius, "approaches": rows}
    with open(os.path.join(assess_dir, "approaches.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    _write_markdown(os.path.join(assess_dir, "approaches.md"), result)
    _plot_timeline(os.path.join(assess_dir, "timeline.png"), timeline, dt, report["name"], approaches.order)
    return result


def _write_markdown(path: str, result: dict) -> None:
    lines = [
        f"Waiting by approach, {result['name']} (overall score {result['overall_score']:.1f}, a = {result['exponent']:g}).",
        "",
        "| Approach | Vehicles | Waited | Score | Mean wait s | Mean wait of those who waited s | p90 s | Max s | Share of total cost | Cut off by clip |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["approaches"]:
        lines.append(
            f"| {r['approach']} | {r['vehicles']} | {r['waiting_vehicles']} ({r['share_waiting']:.0%}) | {r['score']:.1f} | "
            f"{r['mean_wait_seconds']:.1f} | {r['mean_wait_of_waiting']:.1f} | {r['p90_wait_seconds']:.1f} | "
            f"{r['max_wait_seconds']:.1f} | {r['share_of_total_cost']:.0%} | {r['censored_vehicles']} |"
        )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _plot_timeline(path: str, timeline: dict, dt: float, name: str, order: tuple[str, ...]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = ("#3b6fb6", "#e67e22", "#27ae60", "#c0392b", "#8e44ad", "#16a085")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, label in enumerate(order):
        if label in timeline:
            series = timeline[label]
            color = "#7f8c8d" if label == JUNCTION else palette[i % len(palette)]
            ax.plot(np.arange(len(series)) * dt, series, label=label, color=color, lw=1.2)
    ax.set_xlabel("Time in clip (s)")
    ax.set_ylabel("Vehicles waiting")
    ax.set_title(f"{name}: vehicles waiting per approach")
    ax.legend(fontsize=8, ncol=5, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split an assessed intersection's waiting time by approach.")
    parser.add_argument("assess_dir", help="Output folder of assess_intersection.py assess.")
    parser.add_argument("--roi", required=True, help="ROI JSON with an approach_centre entry.")
    parser.add_argument("--centre-radius", type=float, default=200.0, help="Pixels (frame 0) counted as the junction itself.")
    args = parser.parse_args()
    result = breakdown(args.assess_dir, args.roi, args.centre_radius)
    with open(os.path.join(args.assess_dir, "approaches.md"), encoding="utf-8") as handle:
        print(handle.read())

"""
@Description: Figures for reports/final_report/ (the project's final report).

Reads existing outputs only (nothing is detected again):
  outputs/intersections/lethbridge_DJI_023{2,3}/      YOLO assess folders
  outputs/intersections_rfdetr/lethbridge_DJI_023{2,3}/  RF-DETR assess folders (optional)
  outputs/accuracy/test_default/results.json         YOLO vs UAVDT ground truth
  outputs/accuracy/test_rfdetr/results.json          RF-DETR vs UAVDT ground truth (optional)

Usage:
    python code/final_report_figures.py [--out reports/final_report/figures]
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from demo_video import running_series  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"
CLIPS = [("DJI_0233", "Intersection A (DJI_0233)", BLUE), ("DJI_0232", "Intersection B (DJI_0232)", ORANGE)]


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def running_score(root: str, out: str) -> None:
    fig, (ax_total, ax_score) = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    for clip, label, colour in CLIPS:
        s = running_series(os.path.join(root, f"lethbridge_{clip}"))
        t = np.arange(s["frames"]) * s["dt"]
        ax_total.plot(t, s["total_cost"], color=colour, linewidth=2, label=label)
        ax_score.plot(t, s["score"], color=colour, linewidth=2, label=label)
        ax_score.annotate(f"{s['final_score']:.1f}", (t[-1], s["score"][-1]), xytext=(6, 0),
                          textcoords="offset points", va="center", color=TEXT, fontsize=10)
    ax_total.set_title("Total waiting cost so far, Σ wait$^{1.5}$", color=TEXT, loc="left")
    ax_score.set_title("Intersection score so far (cost per vehicle, lower = better)", color=TEXT, loc="left")
    for ax in (ax_total, ax_score):
        ax.set_xlabel("Seconds into clip", color=TEXT)
        ax.set_xlim(0, 325)
        ax.set_ylim(bottom=0)
        style(ax)
    ax_total.legend(frameon=False, loc="upper left", labelcolor=TEXT)
    fig.savefig(os.path.join(out, "lethbridge_running_score.png"), dpi=150)
    plt.close(fig)


def approaches(root: str, out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), constrained_layout=True, sharex=True)
    for ax, (clip, label, colour) in zip(axes, CLIPS):
        with open(os.path.join(root, f"lethbridge_{clip}", "approaches.json"), encoding="utf-8") as handle:
            rows = [r for r in json.load(handle)["approaches"] if r["approach"] != "in the junction"]
        names = [r["approach"].replace(" arm", "") for r in rows][::-1]
        scores = [r["score"] for r in rows][::-1]
        bars = ax.barh(names, scores, color=colour, height=0.6, edgecolor="white", linewidth=2)
        for bar, r in zip(bars, rows[::-1]):
            ax.annotate(f"{r['score']:.0f}  ·  {r['waiting_vehicles']}/{r['vehicles']} stopped  ·  "
                        f"{r['share_of_total_cost']:.0%} of cost",
                        (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT)
        ax.set_title(label, color=TEXT, loc="left")
        ax.set_xlabel("Approach score (lower = better)", color=TEXT)
        style(ax)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(0, 160)
    fig.savefig(os.path.join(out, "lethbridge_approach_scores.png"), dpi=150)
    plt.close(fig)


def wait_distribution(root: str, out: str) -> None:
    import csv

    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    for clip, label, colour in CLIPS:
        with open(os.path.join(root, f"lethbridge_{clip}", "vehicles.csv"), encoding="utf-8") as handle:
            waits = np.array([float(r["wait_seconds"]) for r in csv.DictReader(handle)])
        sorted_waits = np.sort(waits)
        share_longer = 1 - np.arange(1, len(sorted_waits) + 1) / len(sorted_waits)
        ax.step(np.concatenate([[0], sorted_waits]), np.concatenate([[1], share_longer]), where="post",
                color=colour, linewidth=2, label=f"{label}  (n = {len(waits)})")
    ax.set_xlabel("Waiting time t (s)", color=TEXT)
    ax.set_ylabel("Share of vehicles waiting longer than t", color=TEXT)
    ax.set_title("How long vehicles waited", color=TEXT, loc="left")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 75)
    style(ax)
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.savefig(os.path.join(out, "lethbridge_wait_distribution.png"), dpi=150)
    plt.close(fig)


def score_agreement(out: str, runs: list[tuple[str, str, str]]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
    low, high = 0.5, 40
    ax.plot([low, high], [low, high], color=TEXT_SECONDARY, linewidth=1, linestyle="--", label="perfect agreement")
    ax.fill_between([low, high], [low * 0.85, high * 0.85], [low * 1.15, high * 1.15], color=GRID, alpha=0.7,
                    label="±15 %")
    offsets = {}
    for path, label, colour in runs:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as handle:
            results = json.load(handle)
        gt = np.array([r["ground_truth"]["score"] for r in results])
        pred = np.array([r["predicted"]["score"] for r in results])
        ax.scatter(gt, pred, s=60, color=colour, edgecolor="white", linewidth=1.5, zorder=3, label=label)
        for r, g, p in zip(results, gt, pred):
            if label.startswith("YOLO"):
                offsets[r["sequence"]] = (g, p)
            elif abs(p / g - 1) > 0.15:  # Name the other model's outliers too.
                ax.annotate(f"{r['sequence']} ({p / g - 1:+.0%})", (g, p), xytext=(8, 4), textcoords="offset points",
                            fontsize=8, color=TEXT_SECONDARY)
    for name, (g, p) in offsets.items():
        ax.annotate(name, (g, p), xytext=(7, -10), textcoords="offset points", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Score from ground-truth tracks", color=TEXT)
    ax.set_ylabel("Score from detector + tracker", color=TEXT)
    ax.set_title("UAVDT test intersections: measured vs true score", color=TEXT, loc="left")
    style(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper left", fontsize=9)
    fig.savefig(os.path.join(out, "uavdt_score_agreement.png"), dpi=150)
    plt.close(fig)


def exponent_sensitivity(root: str, out: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8), constrained_layout=True)
    sweeps = []
    for clip, _, _ in CLIPS:
        with open(os.path.join(root, f"lethbridge_{clip}", "report.json"), encoding="utf-8") as handle:
            sweeps.append(json.load(handle)["exponent_sweep"])
    keys = sorted(sweeps[0], key=float)
    exponents = [float(k) for k in keys]
    ratio = [sweeps[1][k] / sweeps[0][k] for k in keys]
    ax.plot(exponents, ratio, color=ORANGE, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
            markeredgewidth=2)
    for a, r in zip(exponents, ratio):
        ax.annotate(f"{r:.2f}×", (a, r), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax.axhline(1, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.annotate("equal efficiency", (exponents[0], 1), xytext=(0, 5), textcoords="offset points", fontsize=9,
                color=TEXT_SECONDARY)
    ax.set_xlabel("Exponent a in C(t) = t$^a$", color=TEXT)
    ax.set_ylabel("Score B ÷ score A", color=TEXT)
    ax.set_title("Intersection B costs more at every exponent", color=TEXT, loc="left")
    ax.set_ylim(0, max(ratio) * 1.25)
    style(ax)
    fig.savefig(os.path.join(out, "lethbridge_exponent_sensitivity.png"), dpi=150)
    plt.close(fig)


def bootstrap(root: str, out: str, draws: int = 5000, block_seconds: float = 60.0) -> dict:
    """95 % intervals for each Lethbridge score and for their difference.

    Vehicles in one queue wait together, so resampling single vehicles overstates the
    sample size; whole minutes of footage (about one signal cycle) are resampled instead.
    """
    import csv

    rng = np.random.default_rng(467)
    blocks = {}
    for clip, _, _ in CLIPS:
        with open(os.path.join(root, f"lethbridge_{clip}", "vehicles.csv"), encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        cost = np.array([float(r["cost"]) for r in rows])
        block = (np.array([float(r["first_second"]) for r in rows]) // block_seconds).astype(int)
        blocks[clip] = [cost[block == b] for b in np.unique(block)]
    samples = {}
    for clip, parts in blocks.items():
        means = np.empty(draws)
        for i in range(draws):
            chosen = rng.integers(0, len(parts), len(parts))
            means[i] = np.concatenate([parts[j] for j in chosen]).mean()
        samples[clip] = means
    a, b = CLIPS[0][0], CLIPS[1][0]
    difference = samples[b] - samples[a]
    result = {
        "block_seconds": block_seconds,
        "draws": draws,
        "scores": {clip: {"score": float(np.concatenate(parts).mean()),
                          "ci95": np.percentile(samples[clip], [2.5, 97.5]).tolist(),
                          "blocks": len(parts)} for clip, parts in blocks.items()},
        "difference_b_minus_a": {"ci95": np.percentile(difference, [2.5, 97.5]).tolist(),
                                 "share_b_worse": float((difference > 0).mean())},
    }
    with open(os.path.join(out, "lethbridge_bootstrap.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    fig, ax = plt.subplots(figsize=(7.5, 2.6), constrained_layout=True)
    for y, (clip, label, colour) in enumerate(CLIPS[::-1]):
        info = result["scores"][clip]
        low, high = info["ci95"]
        ax.plot([low, high], [y, y], color=colour, linewidth=3, solid_capstyle="round")
        ax.scatter([info["score"]], [y], s=90, color=colour, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{info['score']:.1f}  (95 % CI {low:.0f}–{high:.0f})", (high, y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_yticks([0, 1], [label for _, label, _ in CLIPS[::-1]])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, 130)
    ax.set_xlabel("Intersection score (lower = better)", color=TEXT)
    ax.set_title(f"Score with 95 % bootstrap interval ({block_seconds:.0f} s blocks resampled)", color=TEXT, loc="left")
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(out, "lethbridge_score_uncertainty.png"), dpi=150)
    plt.close(fig)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="reports/final_report/figures")
    parser.add_argument("--intersections", default="outputs/intersections_rfdetr",
                        help="Assess folders used for the Lethbridge figures.")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    running_score(args.intersections, args.out)
    approaches(args.intersections, args.out)
    wait_distribution(args.intersections, args.out)
    exponent_sensitivity(args.intersections, args.out)
    print(json.dumps(bootstrap(args.intersections, args.out), indent=1))
    score_agreement(args.out, [
        ("outputs/accuracy/test_default/results.json", "YOLO26-L", BLUE),
        ("outputs/accuracy/test_rfdetr/results.json", "RF-DETR", ORANGE),
    ])
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()

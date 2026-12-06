"""Compare trained detector runs (YOLO vs RF-DETR) on their validation metrics.

Reads each run's epoch_scores.csv and run_summary.json (written by train_yolo.py /
train_rf-detr.py) and draws:

  best_epoch_metrics.png  - precision, recall, F1, mAP@0.5, mAP@0.5:0.95 at each
                            model's best epoch by validation F1, plus inference speed
  validation_curves.png   - the same metrics per epoch, best epoch marked
  comparison.md           - the numbers behind both figures

Usage:
  python code/compare_models.py --run YOLO=models/yolo/<run> --run RF-DETR=models/rf-detr/<run> \
      --out reports/model_comparison
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Categorical slots 1 and 2 of the reference palette (blue, orange), fixed per model order.
COLOURS = ["#257de0", "#f47230"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"

METRICS = [
    ("val_precision", "precision", "Precision"),
    ("val_recall", "recall", "Recall"),
    ("val_f1", "f1", "F1"),
    ("val_map_50", "map_50", "mAP@0.5"),
    ("val_map_50_95", "map_50_95", "mAP@0.5:0.95"),
]


def load_run(label: str, run_dir: str) -> dict:
    scores = pd.read_csv(os.path.join(run_dir, "epoch_scores.csv"))
    with open(os.path.join(run_dir, "run_summary.json"), encoding="utf-8") as handle:
        summary = json.load(handle)
    best = summary["best_epoch_by_val_f1"]
    return {
        "label": label,
        "run_dir": run_dir,
        "scores": scores,
        "best_epoch": best["epoch"],
        "best": best["validation"],
        "fps": (summary.get("fps") or {}).get("images_per_second"),
        "epochs": summary.get("epoch_count", len(scores)),
    }


def style_axis(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_best_epoch(runs: list[dict], path: str) -> None:
    fig, (ax, ax_fps) = plt.subplots(
        1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 1.1]}, constrained_layout=True
    )
    fig.suptitle("Validation metrics at each model's best epoch (by F1)", color=TEXT, fontsize=13)

    # Dot plot: the values sit in 0.55-0.98, so dots on a shared non-zero axis show the
    # gaps honestly where bars from zero would hide them.
    names = [name for _, _, name in METRICS]
    y_positions = list(range(len(names)))[::-1]
    offsets = [0.12, -0.12]
    for index, run in enumerate(runs):
        values = [run["best"][key] for _, key, _ in METRICS]
        ys = [y + offsets[index] for y in y_positions]
        ax.scatter(values, ys, s=70, color=COLOURS[index], edgecolor="white", linewidth=2,
                   zorder=3, label=f"{run['label']} (epoch {run['best_epoch']})")
        for value, y in zip(values, ys):
            ax.annotate(f"{value:.3f}", (value, y), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
    for y in y_positions:
        lows = [run["best"][METRICS[len(names) - 1 - y][1]] for run in runs]
        ax.plot([min(lows), max(lows)], [y + offsets[0], y + offsets[-1]], color=GRID, zorder=2)
    ax.set_yticks(y_positions, names)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Score (validation split)", color=TEXT)
    ax.grid(axis="y", visible=False)
    style_axis(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT)

    # Speed has a different scale, so it gets its own axis-starting-at-zero bar panel.
    labels = [run["label"] for run in runs]
    fps = [run["fps"] or 0 for run in runs]
    bars = ax_fps.bar(labels, fps, color=COLOURS[: len(runs)], width=0.55, edgecolor="white", linewidth=2)
    for bar, value in zip(bars, fps):
        ax_fps.annotate(f"{value:.1f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax_fps.set_title("Inference speed", color=TEXT, fontsize=11)
    ax_fps.set_ylabel("Images per second (batch 1, RTX 3060 Ti)", color=TEXT)
    ax_fps.set_ylim(0, max(fps) * 1.2)
    style_axis(ax_fps)
    ax_fps.grid(axis="x", visible=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(runs: list[dict], path: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    fig.suptitle("Validation metrics per epoch (ring = best epoch by F1)", color=TEXT, fontsize=13)
    panels = list(axes.flat)
    for ax, (column, _, name) in zip(panels, METRICS):
        for index, run in enumerate(runs):
            scores = run["scores"]
            ax.plot(scores["epoch"], scores[column], color=COLOURS[index], linewidth=2, label=run["label"])
            best_row = scores[scores["epoch"] == run["best_epoch"]]
            ax.scatter(best_row["epoch"], best_row[column], s=80, facecolor="white",
                       edgecolor=COLOURS[index], linewidth=2, zorder=4)
        ax.set_title(name, color=TEXT, fontsize=11)
        style_axis(ax)
    for ax in panels[:-1]:
        ax.set_xlabel("Epoch", color=TEXT)
    panels[0].legend(frameon=False, labelcolor=TEXT)

    # Last panel: val F1 at the best epoch vs the final epoch, i.e. how much each model
    # drifted by the end of training (slope chart, so the axis can start above zero).
    ax = panels[-1]
    for index, run in enumerate(runs):
        best_f1 = run["best"]["f1"]
        final_f1 = float(run["scores"]["val_f1"].iloc[-1])
        ax.plot([0, 1], [best_f1, final_f1], color=COLOURS[index], linewidth=2, marker="o", markersize=9,
                markeredgecolor="white", markeredgewidth=2, label=run["label"])
        ax.annotate(f"{best_f1:.3f}", (0, best_f1), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9, color=TEXT)
        ax.annotate(f"{final_f1:.3f}  {run['label']}", (1, final_f1), xytext=(8, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=9, color=TEXT)
    ax.set_xticks([0, 1], ["Best epoch", "Final epoch"])
    ax.set_xlim(-0.35, 1.6)
    ax.set_title("Val F1: best epoch vs final epoch", color=TEXT, fontsize=11)
    style_axis(ax)
    ax.grid(axis="x", visible=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_markdown(runs: list[dict], path: str) -> None:
    lines = [
        "# Detector comparison (validation split)",
        "",
        "Best epoch is chosen by validation F1. Validation = held-out UAVDT train sequences, not the test split.",
        "",
        "| Model | Epochs | Best epoch | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Final-epoch F1 | Images/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        b = run["best"]
        final_f1 = float(run["scores"]["val_f1"].iloc[-1])
        lines.append(
            f"| {run['label']} | {run['epochs']} | {run['best_epoch']} | {b['precision']:.3f} | {b['recall']:.3f} "
            f"| {b['f1']:.3f} | {b['map_50']:.3f} | {b['map_50_95']:.3f} | {final_f1:.3f} | {run['fps']:.1f} |"
        )
    lines += ["", "![Best-epoch metrics](best_epoch_metrics.png)", "", "![Validation curves](validation_curves.png)", ""]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="LABEL=run_dir (repeat, max 2)")
    parser.add_argument("--out", default="reports/model_comparison")
    args = parser.parse_args()
    assert len(args.run) <= len(COLOURS), f"EE: at most {len(COLOURS)} runs supported"
    runs = [load_run(*item.split("=", 1)) for item in args.run]
    os.makedirs(args.out, exist_ok=True)
    plot_best_epoch(runs, os.path.join(args.out, "best_epoch_metrics.png"))
    plot_curves(runs, os.path.join(args.out, "validation_curves.png"))
    write_markdown(runs, os.path.join(args.out, "comparison.md"))
    print(f"Wrote {args.out}/best_epoch_metrics.png, validation_curves.png, comparison.md")


if __name__ == "__main__":
    main()

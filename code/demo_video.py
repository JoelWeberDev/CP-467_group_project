"""
@Description: Demo video comparing two assessed intersections.

The two annotated videos play side by side, in sync: the same frame index means the
same number of seconds into each clip. Underneath, two graphs fill in as the clips play:

  left:  total waiting cost so far, sum C(t_i) = sum t_i^a, with waits counted up to
         the current moment (this always goes up);
  right: the intersection score so far, (1 / N) sum C(t_i) over the N vehicles seen
         so far. This is the volume-normalised number used to rank intersections; at
         the end of each clip it equals the score in report.json.

When one clip is shorter, its last frame is held (marked "clip ended") until the other
one finishes.

Inputs are two output folders of `assess_intersection.py assess` (annotated.mp4,
detections.npz, report.json). Tracks and scores are rebuilt from the cache with the
settings stored in report.json, so nothing is detected again.

Example:
    python code/demo_video.py \
        outputs/intersections/lethbridge_DJI_0233 outputs/intersections/lethbridge_DJI_0232 \
        --labels "Intersection A (DJI_0233)" "Intersection B (DJI_0232)" \
        --out outputs/demo/lethbridge_side_by_side.mp4
"""

import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from intersection_score import ScoringConfig, score_intersection  # noqa: E402
from pipeline import load_detection_cache, stabilise_tracks, track_cached  # noqa: E402

# Categorical slots 1 and 2 (blue, orange); text inks and surfaces from the same palette.
COLOURS = ["#257de0", "#f47230"]
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MIN_VEHICLES_FOR_SCORE = 5  # The running score is noise before a few vehicles are in.
MIN_VEHICLES_FOR_VERDICT = 20  # Only name the less efficient intersection once both have this many.


def hex_bgr(colour: str) -> tuple[int, int, int]:
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return b, g, r


def running_series(assess_dir: str) -> dict:
    """Per-frame cumulative cost, running score, vehicles seen and vehicles waiting."""
    with open(os.path.join(assess_dir, "report.json"), encoding="utf-8") as handle:
        report = json.load(handle)
    config = ScoringConfig(**report["config"])
    cache = load_detection_cache(os.path.join(assess_dir, "detections.npz"))
    num_frames = len(cache["detections"])
    tracks = stabilise_tracks(track_cached(cache, det_thresh=report["det_thresh"]), cache["transforms"])
    roi = np.asarray(report["roi"], dtype=float) if report.get("roi") is not None else None
    summary, vehicles = score_intersection(tracks, num_frames, config, roi=roi)
    assert abs(summary.score - report["score"]) < 1e-6 * max(1.0, report["score"]), (
        f"EE: rebuilt score for {assess_dir} differs from report.json"
    )

    dt = config.seconds_per_frame
    a = config.exponent
    seen = np.zeros(num_frames)
    waiting_now = np.zeros(num_frames)
    # Wait accumulated so far per vehicle, per frame, is a cumulative sum of its flags;
    # after the vehicle leaves its wait stays at the final value.
    total_cost = np.zeros(num_frames)
    for v in vehicles:
        flags = np.asarray(v.waiting, dtype=float)
        start = v.first_frame
        end = start + len(flags)
        seen[start:] += 1
        waiting_now[start:end] += flags
        waited = np.cumsum(flags) * dt
        total_cost[start:end] += waited ** a
        total_cost[end:] += waited[-1] ** a if len(waited) else 0.0
    score = np.divide(total_cost, seen, out=np.full(num_frames, np.nan), where=seen >= MIN_VEHICLES_FOR_SCORE)
    assert abs(score[-1] - summary.score) < 1e-6 * max(1.0, summary.score), "EE: running score does not end at the clip score"
    return {
        "name": report["name"],
        "dt": dt,
        "frames": num_frames,
        "total_cost": total_cost,
        "score": score,
        "seen": seen,
        "waiting_now": waiting_now,
        "final_score": summary.score,
        "exponent": a,
    }


class GraphPanel:
    """Static matplotlib background; the curves are drawn on it per frame with OpenCV."""

    def __init__(self, series: list[dict], labels: list[str], width: int, height: int, duration: float):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        dpi = 100
        fig, axes = plt.subplots(1, 2, figsize=(width / dpi, height / dpi), dpi=dpi)
        fig.patch.set_facecolor(SURFACE)
        a = series[0]["exponent"]
        titles = [
            f"Total waiting cost so far  (sum of wait$^{{{a:g}}}$)",
            "Intersection score so far  (cost per vehicle, lower = better)",
        ]
        keys = ["total_cost", "score"]
        self.ylims = []
        for ax, title, key in zip(axes, titles, keys):
            top = max(np.nanmax(s[key]) for s in series) * 1.12
            ax.set_xlim(0, duration)
            ax.set_ylim(0, top)
            self.ylims.append(top)
            ax.set_title(title, color=TEXT, fontsize=13, loc="left")
            ax.set_xlabel("Seconds into clip", color=TEXT, fontsize=11)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(TEXT_SECONDARY)
            ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT, labelsize=10)
            ax.grid(color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
        # Legend: identity never by colour alone, so names are also written at the line ends.
        for colour, label in zip(COLOURS, labels):
            axes[0].plot([], [], color=colour, linewidth=3, label=label)
        axes[0].legend(loc="upper left", frameon=False, fontsize=11, labelcolor=TEXT)
        fig.subplots_adjust(left=0.05, right=0.97, top=0.88, bottom=0.14, wspace=0.18)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        self.background = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        self.height = self.background.shape[0]
        self.axes_transforms = [ax.transData for ax in axes]
        self.keys = keys
        self.duration = duration
        plt.close(fig)

    def to_pixels(self, axis: int, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        points = self.axes_transforms[axis].transform(np.column_stack([xs, ys]))
        points[:, 1] = self.height - points[:, 1]
        return np.round(points).astype(np.int32)

    def precompute(self, series: list[dict]) -> None:
        self.pixels = []
        for s in series:
            t = np.arange(s["frames"]) * s["dt"]
            self.pixels.append([self.to_pixels(i, t, np.nan_to_num(s[k], nan=-1.0)) for i, k in enumerate(self.keys)])
        self.valid = [[~np.isnan(s[k]) for k in self.keys] for s in series]

    def render(self, frame_index: int, series: list[dict]) -> np.ndarray:
        image = self.background.copy()
        for axis in range(2):
            t_now = min(frame_index * series[0]["dt"], self.duration)
            (x0, y_bottom), (_, y_top) = self.to_pixels(axis, np.array([t_now, t_now]), np.array([0.0, self.ylims[axis]]))
            cv2.line(image, (int(x0), int(y_top)), (int(x0), int(y_bottom)), (190, 190, 190), 2, cv2.LINE_AA)
            for index, s in enumerate(series):
                upto = min(frame_index, s["frames"] - 1) + 1
                points = self.pixels[index][axis][:upto]
                points = points[self.valid[index][axis][:upto]]
                if len(points) >= 2:
                    cv2.polylines(image, [points.reshape(-1, 1, 2)], False, hex_bgr(COLOURS[index]), 3, cv2.LINE_AA)
                if len(points):
                    cv2.circle(image, tuple(int(v) for v in points[-1]), 7, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(image, tuple(int(v) for v in points[-1]), 5, hex_bgr(COLOURS[index]), -1, cv2.LINE_AA)
        return image


def draw_text_overlays(canvas: np.ndarray, frame_index: int, series: list[dict], labels: list[str],
                       tile_w: int, header_h: int, ended: list[bool], fonts: dict) -> np.ndarray:
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for index, s in enumerate(series):
        f = min(frame_index, s["frames"] - 1)
        x = index * tile_w
        draw.rectangle([x + 14, 18, x + 32, 36], fill=COLOURS[index])
        draw.text((x + 42, 12), labels[index], font=fonts["bold"], fill=TEXT)
        score = s["score"][f]
        score_text = f"score {score:5.1f}" if not np.isnan(score) else "score  —"
        details = (f"{score_text}   ·   {int(s['seen'][f])} vehicles   ·   "
                   f"{int(s['waiting_now'][f]) if not ended[index] else 0} waiting now")
        draw.text((x + 42, 46), details, font=fonts["regular"], fill=TEXT_SECONDARY)
        if ended[index]:
            draw.rectangle([x + tile_w // 2 - 260, header_h + 20, x + tile_w // 2 + 260, header_h + 96], fill=(25, 25, 25))
            draw.text((x + tile_w // 2, header_h + 58), f"Clip ended · final score {s['final_score']:.1f}",
                      font=fonts["bold"], fill=(239, 239, 239), anchor="mm")

    # Verdict line in the middle of the header once both running scores exist.
    scores = [s["score"][min(frame_index, s["frames"] - 1)] for s in series]
    t = frame_index * series[0]["dt"]
    clock = f"{int(t // 60)}:{t % 60:04.1f}"
    draw.text((image.width - 16, 12), clock, font=fonts["bold"], fill=TEXT, anchor="ra")
    counts = [s["seen"][min(frame_index, s["frames"] - 1)] for s in series]
    if not any(np.isnan(scores)) and min(counts) >= MIN_VEHICLES_FOR_VERDICT:
        worse = int(np.argmax(scores))
        ratio = scores[worse] / max(scores[1 - worse], 1e-9)
        verdict = f"Less efficient so far: {labels[worse]}  ({ratio:.1f}× the cost per vehicle)"
        draw.text((image.width // 2, image.height - 30), verdict, font=fonts["bold"], fill=TEXT, anchor="mm")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assess_dirs", nargs=2, help="Two output folders of assess_intersection.py assess.")
    parser.add_argument("--labels", nargs=2, default=None, help="Display names (default: report names).")
    parser.add_argument("--out", default="outputs/demo/side_by_side.mp4")
    parser.add_argument("--width", type=int, default=1920, help="Output width; the height follows.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Render only the start (for previews).")
    parser.add_argument("--crf", type=int, default=21, help="x264 quality (lower = better, bigger).")
    args = parser.parse_args()

    series = [running_series(d) for d in args.assess_dirs]
    labels = args.labels or [s["name"] for s in series]
    for s, label in zip(series, labels):
        print(f"{label}: {s['frames']} frames, final score {s['final_score']:.1f}")

    captures = [cv2.VideoCapture(os.path.join(d, "annotated.mp4")) for d in args.assess_dirs]
    fps = captures[0].get(cv2.CAP_PROP_FPS)
    assert all(abs(c.get(cv2.CAP_PROP_FPS) - fps) < 0.01 for c in captures), "EE: clips have different frame rates"
    assert abs(series[0]["dt"] - series[1]["dt"]) < 1e-9, "EE: clips were scored at different frame steps"

    width = args.width - args.width % 4
    tile_w = width // 2
    src_w, src_h = int(captures[0].get(cv2.CAP_PROP_FRAME_WIDTH)), int(captures[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
    tile_h = int(round(tile_w * src_h / src_w)) // 2 * 2
    header_h = 80
    graph_h = int(round(width * 0.30)) // 2 * 2
    footer_h = 60
    height = header_h + tile_h + graph_h + footer_h
    total_frames = max(s["frames"] for s in series)
    if args.max_seconds:
        total_frames = min(total_frames, int(args.max_seconds * fps))
    duration = max(s["frames"] for s in series) * series[0]["dt"]

    graph = GraphPanel(series, labels, width, graph_h, duration)
    graph.precompute(series)
    scale = width / 1920
    fonts = {"bold": ImageFont.truetype(FONT_BOLD, int(26 * scale)),
             "regular": ImageFont.truetype(FONT, int(20 * scale))}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", args.out],
        stdin=subprocess.PIPE,
    )
    last_tiles = [np.zeros((tile_h, tile_w, 3), np.uint8) for _ in captures]
    ended = [False, False]
    for frame_index in range(total_frames):
        for i, capture in enumerate(captures):
            if not ended[i]:
                ok, frame = capture.read()
                if ok and frame_index < series[i]["frames"]:
                    last_tiles[i] = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                else:
                    ended[i] = True
                    last_tiles[i] = (last_tiles[i] * 0.55).astype(np.uint8)  # Dim the held frame.
        canvas = np.full((height, width, 3), 255, np.uint8)
        canvas[header_h:header_h + tile_h, :tile_w] = last_tiles[0]
        canvas[header_h:header_h + tile_h, tile_w:tile_w * 2] = last_tiles[1]
        canvas[header_h + tile_h:header_h + tile_h + graph_h] = graph.render(frame_index, series)
        canvas = draw_text_overlays(canvas, frame_index, series, labels, tile_w, header_h, ended, fonts)
        encoder.stdin.write(canvas.tobytes())
        if frame_index % 300 == 0:
            print(f"frame {frame_index}/{total_frames}", flush=True)
    encoder.stdin.close()
    assert encoder.wait() == 0, "EE: ffmpeg failed"
    for capture in captures:
        capture.release()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

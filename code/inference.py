"""
@Description: Runs vehicle detection inference with trained YOLO or RF-DETR models
on a single image, a directory of images, or a video file.

Both detectors share one output format (Detections, with pixel-coordinate xyxy
boxes) so downstream tracking (OC-SORT / ByteTrack) and visualization work the
same way regardless of which model produced the boxes.

Examples:
    python ./code/inference.py --weights models/yolo/<run>
    python ./code/inference.py --weights models/rf-detr/<run> --source video.mp4 --output outputs/ --save-json
    python ./code/inference.py --weights models/yolo/<run> --output outputs/yolo_test --max-frames 50
"""

import argparse
import json
import os
import time
from dataclasses import dataclass

# OpenCV's bundled Qt lacks a Wayland plugin; XWayland works via xcb.
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")

# Match the UAVDT class colors used in preview_dataset.py (BGR).
CLASS_COLORS_BGR = {
    "car": (75, 25, 230),
    "truck": (75, 180, 60),
    "bus": (25, 225, 255),
    "vehicle": (200, 130, 0),
}
DEFAULT_COLOR_BGR = (255, 255, 255)


@dataclass
class Detections:
    """Standardized detections for one frame in original image pixel coordinates."""

    xyxy: np.ndarray        # (N, 4) float32: [x1, y1, x2, y2]
    confidence: np.ndarray  # (N,) float32
    class_id: np.ndarray    # (N,) int64
    class_name: list[str]   # length N

    def __len__(self) -> int:
        return len(self.class_name)

    @classmethod
    def empty(cls) -> "Detections":
        return cls(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            confidence=np.zeros((0,), dtype=np.float32),
            class_id=np.zeros((0,), dtype=np.int64),
            class_name=[],
        )

    def to_tracker_array(self) -> np.ndarray:
        """Return an (N, 6) float32 array [x1, y1, x2, y2, conf, class_id] for OC-SORT/ByteTrack."""
        if len(self) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return np.column_stack(
            [
                self.xyxy.astype(np.float32),
                self.confidence.astype(np.float32),
                self.class_id.astype(np.float32),
            ]
        )

    def to_dicts(self) -> list[dict]:
        return [
            {
                "class_id": int(cid),
                "class_name": name,
                "confidence": round(float(conf), 5),
                "xyxy": [round(float(v), 2) for v in box],
            }
            for box, conf, cid, name in zip(self.xyxy, self.confidence, self.class_id, self.class_name)
        ]


class YoloDetector:
    """Wrapper around an Ultralytics YOLO detection model."""

    model_type = "yolo"

    def __init__(
        self,
        weights: str,
        conf: float = 0.25,
        imgsz: int = 640,
        device: str | None = None,
        agnostic_nms: bool = True,
    ):
        from ultralytics import YOLO

        self.weights = resolve_weights("yolo", weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        # Class-agnostic NMS: with car/truck/bus models one vehicle can otherwise get two
        # boxes (say car + truck). Everything is a "vehicle" downstream anyway.
        self.agnostic_nms = agnostic_nms
        self.model = YOLO(self.weights)

    def predict(self, image_bgr: np.ndarray, conf: float | None = None) -> Detections:
        threshold = self.conf if conf is None else conf
        kwargs = {"imgsz": self.imgsz, "conf": threshold, "verbose": False, "agnostic_nms": self.agnostic_nms}
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model.predict(image_bgr, **kwargs)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return Detections.empty()

        result = results[0]
        boxes = result.boxes
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        confidence = boxes.conf.detach().cpu().numpy().astype(np.float32)
        class_id = boxes.cls.detach().cpu().numpy().astype(np.int64)
        names = result.names or getattr(self.model, "names", {})
        class_name = [_lookup_name(names, int(cid)) for cid in class_id]
        return Detections(xyxy=xyxy, confidence=confidence, class_id=class_id, class_name=class_name)


class RfDetrDetector:
    """Wrapper around an RF-DETR detection model."""

    model_type = "rf-detr"

    def __init__(
        self,
        weights: str,
        conf: float = 0.5,
        device: str | None = None,
        trust_checkpoint: bool = False,
    ):
        import rfdetr

        self.weights = resolve_weights("rf-detr", weights)
        self.conf = conf
        self.device = device
        load_kwargs = {"trust_checkpoint": trust_checkpoint}
        if device is not None:
            load_kwargs["device"] = device

        if os.path.isfile(self.weights):
            self.model = rfdetr.from_checkpoint(self.weights, **load_kwargs)
        else:
            # Allow loading a named pretrained variant (e.g. "RFDETRBase", "RFDETRLarge").
            variant_cls = getattr(rfdetr, self.weights, None)
            assert variant_cls is not None, f"EE: RF-DETR checkpoint or variant not found: {self.weights}"
            variant_kwargs = {"device": device} if device is not None else {}
            self.model = variant_cls(**variant_kwargs)

    def predict(self, image_bgr: np.ndarray, conf: float | None = None) -> Detections:
        threshold = self.conf if conf is None else conf
        # RF-DETR expects RGB channel order, while OpenCV frames are BGR.
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        sv_dets = self.model.predict(image_rgb, threshold=threshold, include_source_image=False)

        if sv_dets is None or len(sv_dets) == 0:
            return Detections.empty()

        xyxy = np.asarray(sv_dets.xyxy, dtype=np.float32)
        confidence = (
            np.asarray(sv_dets.confidence, dtype=np.float32)
            if sv_dets.confidence is not None
            else np.ones((len(xyxy),), dtype=np.float32)
        )
        class_id = (
            np.asarray(sv_dets.class_id, dtype=np.int64)
            if sv_dets.class_id is not None
            else np.zeros((len(xyxy),), dtype=np.int64)
        )

        raw_names = sv_dets.data.get("class_name") if hasattr(sv_dets, "data") and sv_dets.data else None
        if raw_names is not None and len(raw_names) == len(class_id):
            class_name = [str(name) for name in raw_names]
        else:
            model_names = getattr(self.model, "class_names", [])
            class_name = [_lookup_name(model_names, int(cid)) for cid in class_id]

        return Detections(xyxy=xyxy, confidence=confidence, class_id=class_id, class_name=class_name)


def load_detector(
    weights: str,
    model_type: str = "auto",
    conf: float | None = None,
    imgsz: int = 640,
    device: str | None = None,
    trust_checkpoint: bool = False,
) -> YoloDetector | RfDetrDetector:
    """Load either a YOLO or RF-DETR detector from a checkpoint file or run folder."""
    kind = _infer_model_type(weights) if model_type == "auto" else _normalize_model_type(model_type)
    if kind == "yolo":
        return YoloDetector(weights=weights, conf=0.25 if conf is None else conf, imgsz=imgsz, device=device)
    if kind == "rf-detr":
        return RfDetrDetector(
            weights=weights,
            conf=0.5 if conf is None else conf,
            device=device,
            trust_checkpoint=trust_checkpoint,
        )
    raise ValueError(f"EE: unsupported model_type {model_type!r}; expected 'yolo', 'rf-detr', or 'auto'")


def resolve_weights(model_type: str, weights: str) -> str:
    """Resolve a run directory to its best checkpoint, or return a file/pretrained name as-is."""
    kind = _normalize_model_type(model_type)
    if not os.path.isdir(weights):
        return weights

    if kind == "yolo":
        candidates = (
            os.path.join(weights, "weights", "best.pt"),
            os.path.join(weights, "weights", "last.pt"),
            os.path.join(weights, "best.pt"),
            os.path.join(weights, "last.pt"),
        )
    else:
        candidates = (
            os.path.join(weights, "checkpoint_best_total.pth"),
            os.path.join(weights, "checkpoint_best_ema.pth"),
            os.path.join(weights, "checkpoint_best_regular.pth"),
            os.path.join(weights, "last.ckpt"),
        )

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"EE: no {kind} checkpoint found in {weights}. Expected one of: {[os.path.basename(c) for c in candidates]}"
    )


def draw_detections(image_bgr: np.ndarray, detections: Detections, fps: float | None = None) -> np.ndarray:
    """Return a copy of image_bgr with bounding boxes, labels, and an optional HUD bar."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]

    hud_parts = [f"detections={len(detections)}"]
    if fps is not None:
        hud_parts.append(f"fps={fps:.1f}")
    hud_text = "  ".join(hud_parts)
    cv2.rectangle(canvas, (0, 0), (width, 28), (0, 0, 0), -1)
    cv2.putText(canvas, hud_text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    for box, conf, name in zip(detections.xyxy, detections.confidence, detections.class_name):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
        y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
        color = CLASS_COLORS_BGR.get(name, DEFAULT_COLOR_BGR)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        _draw_label(canvas, f"{name} {conf:.2f}", x1, y1, color)

    return canvas


def run_inference(
    detector: YoloDetector | RfDetrDetector,
    source: str | None = None,
    output_dir: str | None = None,
    conf: float | None = None,
    save_json: bool = False,
    show: bool = False,
    max_frames: int | None = None,
) -> dict:
    """Run inference on an image file, an image directory, or a video file.

    When source is omitted, defaults to the prepared UAVDT test images folder.
    """
    if source is None:
        source = default_test_source()
    assert os.path.exists(source), f"EE: source does not exist: {source}"
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    if os.path.isdir(source):
        return _run_on_directory(detector, source, output_dir, conf, save_json, show, max_frames)

    lower = source.lower()
    if lower.endswith(VIDEO_EXTENSIONS):
        return _run_on_video(detector, source, output_dir, conf, save_json, show, max_frames)
    if lower.endswith(IMAGE_EXTENSIONS):
        return _run_on_image(detector, source, output_dir, conf, save_json, show)
    raise ValueError(f"EE: unsupported source format: {source}")


def default_test_source() -> str:
    """Return the default prepared test images directory for this project."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = (
        os.path.join(root, "data", "uavdt_yolo", "images", "test"),
        os.path.join(root, "data", "uavdt_coco", "test"),
        os.path.join(root, "data", "uavdt", "test", "img"),
    )
    for path in candidates:
        if os.path.isdir(path):
            return path
    return candidates[0]


def _run_on_image(detector, source: str, output_dir: str | None, conf: float | None, save_json: bool, show: bool) -> dict:
    image = cv2.imread(source)
    assert image is not None, f"EE: could not read image: {source}"

    started = time.perf_counter()
    detections = detector.predict(image, conf=conf)
    elapsed = time.perf_counter() - started
    fps = 1.0 / elapsed if elapsed > 0 else 0.0

    annotated = draw_detections(image, detections, fps=fps)
    out_image = None
    out_json = None
    stem = os.path.splitext(os.path.basename(source))[0]

    if output_dir is not None:
        out_image = os.path.join(output_dir, f"{stem}_pred.jpg")
        cv2.imwrite(out_image, annotated)
        if save_json:
            out_json = os.path.join(output_dir, f"{stem}_detections.json")
            _write_json(
                out_json,
                {
                    "model": detector.model_type,
                    "weights": detector.weights,
                    "source": os.path.abspath(source),
                    "detections": detections.to_dicts(),
                },
            )

    if show:
        window = f"{detector.model_type} - {os.path.basename(source)}"
        cv2.imshow(window, annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return {
        "frames": 1,
        "total_detections": len(detections),
        "seconds": elapsed,
        "fps": fps,
        "output_path": out_image,
        "json_path": out_json,
    }


def _run_on_directory(
    detector,
    source_dir: str,
    output_dir: str | None,
    conf: float | None,
    save_json: bool,
    show: bool,
    max_frames: int | None,
) -> dict:
    image_names = sorted(name for name in os.listdir(source_dir) if name.lower().endswith(IMAGE_EXTENSIONS))
    assert image_names, f"EE: no images found in {source_dir}"
    if max_frames is not None:
        image_names = image_names[:max_frames]

    total_detections = 0
    total_infer_seconds = 0.0
    frame_records = []
    processed = 0

    if show and output_dir is None:
        print(
            f"II: {len(image_names)} images in {source_dir}. "
            "n/right next, p/left previous, ] next sequence, [ previous sequence, q quit."
        )
        index = 0
        window = f"{detector.model_type} inference"
        while True:
            name = image_names[index]
            image = cv2.imread(os.path.join(source_dir, name))
            if image is None:
                index = (index + 1) % len(image_names)
                continue

            started = time.perf_counter()
            detections = detector.predict(image, conf=conf)
            elapsed = time.perf_counter() - started
            total_infer_seconds += elapsed
            total_detections += len(detections)
            processed += 1

            frame_fps = 1.0 / elapsed if elapsed > 0 else 0.0
            annotated = draw_detections(image, detections, fps=frame_fps)
            cv2.imshow(window, annotated)
            cv2.setWindowTitle(window, f"{detector.model_type}  {index + 1}/{len(image_names)}  {name}")

            key = cv2.waitKeyEx(0)
            if key in (ord("q"), 27):
                break
            elif key in (ord("p"), 81, 65361, 2424832):
                index = (index - 1) % len(image_names)
            elif key == ord("]"):
                index = _step_sequence(image_names, index, 1)
            elif key == ord("["):
                index = _step_sequence(image_names, index, -1)
            else:
                index = (index + 1) % len(image_names)

        cv2.destroyAllWindows()
        avg_fps = processed / total_infer_seconds if total_infer_seconds > 0 else 0.0
        return {
            "frames": processed,
            "total_detections": total_detections,
            "seconds": total_infer_seconds,
            "fps": avg_fps,
            "output_path": None,
            "json_path": None,
        }

    for name in image_names:
        image_path = os.path.join(source_dir, name)
        image = cv2.imread(image_path)
        if image is None:
            continue

        started = time.perf_counter()
        detections = detector.predict(image, conf=conf)
        elapsed = time.perf_counter() - started
        total_infer_seconds += elapsed
        total_detections += len(detections)
        processed += 1

        if save_json:
            frame_records.append({"file": name, "detections": detections.to_dicts()})

        if output_dir is not None or show:
            frame_fps = 1.0 / elapsed if elapsed > 0 else 0.0
            annotated = draw_detections(image, detections, fps=frame_fps)
            if output_dir is not None:
                cv2.imwrite(os.path.join(output_dir, name), annotated)
            if show:
                cv2.imshow(detector.model_type, annotated)
                key = cv2.waitKey(0)
                if key in (ord("q"), 27):
                    break

    if show:
        cv2.destroyAllWindows()

    out_json = None
    if save_json and output_dir is not None:
        out_json = os.path.join(output_dir, "detections.json")
        _write_json(
            out_json,
            {
                "model": detector.model_type,
                "weights": detector.weights,
                "source": os.path.abspath(source_dir),
                "frames": frame_records,
            },
        )

    avg_fps = processed / total_infer_seconds if total_infer_seconds > 0 else 0.0
    return {
        "frames": processed,
        "total_detections": total_detections,
        "seconds": total_infer_seconds,
        "fps": avg_fps,
        "output_path": output_dir,
        "json_path": out_json,
    }


def _run_on_video(
    detector,
    source_video: str,
    output_dir: str | None,
    conf: float | None,
    save_json: bool,
    show: bool,
    max_frames: int | None,
) -> dict:
    cap = cv2.VideoCapture(source_video)
    assert cap.isOpened(), f"EE: could not open video: {source_video}"

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stem = os.path.splitext(os.path.basename(source_video))[0]

    writer = None
    out_video = None
    if output_dir is not None:
        out_video = os.path.join(output_dir, f"{stem}_{detector.model_type}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_video, fourcc, video_fps, (width, height))

    processed = 0
    total_detections = 0
    total_infer_seconds = 0.0
    frame_records = []

    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            started = time.perf_counter()
            detections = detector.predict(frame, conf=conf)
            elapsed = time.perf_counter() - started
            total_infer_seconds += elapsed
            total_detections += len(detections)
            processed += 1

            if save_json:
                frame_records.append({"frame_index": processed - 1, "detections": detections.to_dicts()})

            if writer is not None or show:
                inst_fps = 1.0 / elapsed if elapsed > 0 else 0.0
                annotated = draw_detections(frame, detections, fps=inst_fps)
                if writer is not None:
                    writer.write(annotated)
                if show:
                    cv2.imshow(detector.model_type, annotated)
                    if cv2.waitKey(1) in (ord("q"), 27):
                        break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    out_json = None
    if save_json and output_dir is not None:
        out_json = os.path.join(output_dir, f"{stem}_{detector.model_type}_detections.json")
        _write_json(
            out_json,
            {
                "model": detector.model_type,
                "weights": detector.weights,
                "source": os.path.abspath(source_video),
                "video_fps": video_fps,
                "width": width,
                "height": height,
                "frames": frame_records,
            },
        )

    avg_fps = processed / total_infer_seconds if total_infer_seconds > 0 else 0.0
    return {
        "frames": processed,
        "total_detections": total_detections,
        "seconds": total_infer_seconds,
        "fps": avg_fps,
        "output_path": out_video,
        "json_path": out_json,
    }


def _normalize_model_type(model_type: str) -> str:
    cleaned = model_type.strip().lower().replace("_", "-")
    if cleaned in ("yolo",):
        return "yolo"
    if cleaned in ("rf-detr", "rfdetr"):
        return "rf-detr"
    raise ValueError(f"EE: unknown model_type {model_type!r}; expected 'yolo' or 'rf-detr'")


def _infer_model_type(weights: str) -> str:
    lower = weights.lower()
    if os.path.isdir(weights):
        if os.path.isfile(os.path.join(weights, "weights", "best.pt")) or os.path.isfile(
            os.path.join(weights, "weights", "last.pt")
        ):
            return "yolo"
        for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth", "last.ckpt"):
            if os.path.isfile(os.path.join(weights, name)):
                return "rf-detr"
        if "yolo" in lower:
            return "yolo"
        if "rf-detr" in lower or "rfdetr" in lower:
            return "rf-detr"
        raise ValueError(f"EE: could not infer model type from directory {weights}; pass --model yolo or --model rf-detr")

    if lower.endswith(".pt"):
        return "yolo"
    if lower.endswith((".pth", ".ckpt")) or lower.startswith("rfdetr"):
        return "rf-detr"
    raise ValueError(f"EE: could not infer model type from {weights}; pass --model yolo or --model rf-detr")


def _lookup_name(names, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _draw_label(image: np.ndarray, text: str, left: int, top: int, color: tuple[int, int, int]) -> None:
    scale = 0.45
    thickness = 1
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    y = top - 4 if top - height - 6 >= 28 else top + height + 4
    cv2.rectangle(image, (left, y - height - 2), (left + width + 4, y + baseline), color, -1)
    cv2.putText(image, text, (left + 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _sequence_name(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    marker = "_img"
    return stem.split(marker)[0] if marker in stem else stem


def _step_sequence(names: list[str], index: int, step: int) -> int:
    current = _sequence_name(names[index])
    cursor = index
    while 0 <= cursor < len(names) and _sequence_name(names[cursor]) == current:
        cursor += step
    if step < 0 and cursor >= 0:
        previous = _sequence_name(names[cursor])
        while cursor > 0 and _sequence_name(names[cursor - 1]) == previous:
            cursor -= 1
    return min(max(cursor, 0), len(names) - 1)


def _write_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run vehicle detection inference with YOLO or RF-DETR.")
    parser.add_argument("--weights", required=True, help="Checkpoint path (.pt / .pth), run folder, or pretrained name.")
    parser.add_argument(
        "--model",
        default="auto",
        choices=("auto", "yolo", "rf-detr", "rfdetr"),
        help="Model type (auto-detected from --weights by default).",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Image file, folder of images, or video file (default: prepared UAVDT test images).",
    )
    parser.add_argument("--output", default=None, help="Directory to save annotated image(s)/video and optional JSON.")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold (defaults: 0.25 YOLO, 0.50 RF-DETR).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size for YOLO (default: 640).")
    parser.add_argument("--device", default=None, help="Torch device (e.g. 'cuda:0' or 'cpu').")
    parser.add_argument("--save-json", action="store_true", help="Save detections as JSON alongside visual output.")
    parser.add_argument("--show", action="store_true", help="Display annotated frames in a window (default when --output is omitted).")
    parser.add_argument("--no-show", action="store_true", help="Disable interactive display window.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (useful for quick video tests).")
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Allow full pickle load if RF-DETR safe checkpoint loading fails.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    source = args.source if args.source is not None else default_test_source()
    show = args.show or (args.output is None and not args.no_show)
    detector = load_detector(
        weights=args.weights,
        model_type=args.model,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        trust_checkpoint=args.trust_checkpoint,
    )
    summary = run_inference(
        detector=detector,
        source=source,
        output_dir=args.output,
        conf=args.conf,
        save_json=args.save_json,
        show=show,
        max_frames=args.max_frames,
    )
    print(
        f"II: {detector.model_type} processed {summary['frames']} frame(s), "
        f"{summary['total_detections']} detections, {summary['fps']:.2f} FPS."
    )
    if summary["output_path"]:
        print(f"II: saved output to {summary['output_path']}")
    if summary["json_path"]:
        print(f"II: saved detections to {summary['json_path']}")

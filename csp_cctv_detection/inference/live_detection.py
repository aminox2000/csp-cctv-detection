from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2
import yaml

# Ensure package imports resolve when running the script directly
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline import DetectionEngine, VideoStreamProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "defaults.yaml"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "best.pt"


def load_inference_defaults():
    with DEFAULT_CONFIG.open("r", encoding="utf-8") as handle:
        defaults = yaml.safe_load(handle)
    return defaults["inference"]


def parse_args() -> argparse.Namespace:
    defaults = load_inference_defaults()
    parser = argparse.ArgumentParser(description="Run real-time fire, smoke, and vapor leak detection.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to a YOLOv8 checkpoint.")
    parser.add_argument("--source", default="0", help="Webcam index, RTSP URL, or video file path.")
    parser.add_argument("--camera-id", default="CAM-01")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=defaults["conf"])
    parser.add_argument("--iou", type=float, default=defaults["iou"])
    parser.add_argument("--alert-conf", type=float, default=defaults["alert_conf"])
    parser.add_argument("--persistence-frames", type=int, default=defaults["persistence_frames"])
    parser.add_argument("--track-iou", type=float, default=defaults["track_iou"])
    parser.add_argument("--min-box-area-ratio", type=float, default=defaults["min_box_area_ratio"])
    parser.add_argument("--device", default="0")
    parser.add_argument("--headless", action="store_true", help="Disable the OpenCV preview window.")
    parser.add_argument("--save-video", action="store_true", help="Save annotated video to outputs/live/")
    return parser.parse_args()


def build_video_writer(frame_shape, camera_id: str) -> tuple[cv2.VideoWriter, Path]:
    output_dir = PROJECT_ROOT / "outputs" / "live"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{camera_id.lower()}_annotated.mp4"
    height, width = frame_shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        20.0,
        (width, height),
    )
    return writer, output_path


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Warning: Model checkpoint not found at {model_path}. Falling back to heuristic detector.")

    engine = DetectionEngine(
        model_path=model_path,
        camera_id=args.camera_id,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        alert_confidence=args.alert_conf,
        persistence_frames=args.persistence_frames,
        track_iou_threshold=args.track_iou,
        min_box_area_ratio=args.min_box_area_ratio,
        imgsz=args.imgsz,
        device=args.device,
    )
    processor = VideoStreamProcessor(engine=engine, source=args.source)

    writer: Optional[cv2.VideoWriter] = None
    writer_path: Optional[Path] = None

    try:
        for result in processor.frames():
            if args.save_video and writer is None:
                writer, writer_path = build_video_writer(result.annotated_frame.shape, args.camera_id)
                print(f"Saving annotated stream to: {writer_path}")

            if writer is not None:
                writer.write(result.annotated_frame)

            for alert in result.alerts:
                print(
                    f"[ALERT] {alert.timestamp} | {alert.camera_id} | "
                    f"{alert.class_name} | {alert.confidence:.2f} | {alert.image_path}"
                )

            if not args.headless:
                cv2.imshow("CSP Hazard Detection", result.annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    finally:
        processor.stop()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


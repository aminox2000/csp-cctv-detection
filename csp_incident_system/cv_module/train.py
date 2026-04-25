"""Training script for YOLOv8-based CSP incident detection."""

from __future__ import annotations

import argparse
from pathlib import Path

from project.config.settings import get_settings
from project.cv_module.dataset import generate_dataset_yaml

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise ImportError("ultralytics is required to train the detector.") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 detector for CSP plant incidents.")
    parser.add_argument("--data", type=str, default="", help="Path to Ultralytics data.yaml.")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Base weights or model name.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=8, help="Training batch size.")
    parser.add_argument("--project", type=str, default="models/checkpoints", help="Output directory.")
    parser.add_argument("--name", type=str, default="csp_incident_detector", help="Training run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    data_yaml = Path(args.data) if args.data else generate_dataset_yaml(settings)

    model = YOLO(args.weights)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        patience=15,
        hsv_h=0.01,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=8.0,
        fliplr=0.5,
        mosaic=0.2,
    )


if __name__ == "__main__":
    main()


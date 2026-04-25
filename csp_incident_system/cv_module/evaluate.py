"""Evaluation script exporting precision, recall, F1, and confusion matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from project.config.settings import get_settings
from project.cv_module.dataset import generate_dataset_yaml
from project.cv_module.utils import save_json

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise ImportError("ultralytics is required to evaluate the detector.") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the CSP incident detector.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained YOLO weights.")
    parser.add_argument("--data", type=str, default="", help="Path to Ultralytics data.yaml.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Split to evaluate.")
    return parser.parse_args()


def plot_confusion_matrix(matrix: list[list[float]], labels: list[str], output_path: Path) -> None:
    """Render confusion matrix to disk."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt=".0f", cmap="magma", xticklabels=labels, yticklabels=labels)
    plt.title("CSP Incident Detector Confusion Matrix")
    plt.ylabel("Ground Truth")
    plt.xlabel("Prediction")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    data_yaml = Path(args.data) if args.data else generate_dataset_yaml(settings)

    model = YOLO(args.weights)
    results = model.val(data=str(data_yaml), imgsz=args.imgsz, split=args.split, plots=False)
    box_metrics = getattr(results, "box", None)

    precision = float(getattr(box_metrics, "mp", 0.0))
    recall = float(getattr(box_metrics, "mr", 0.0))
    f1_score = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

    confusion_object = getattr(results, "confusion_matrix", None)
    confusion_matrix = getattr(confusion_object, "matrix", [])
    if hasattr(confusion_matrix, "tolist"):
        confusion_matrix = confusion_matrix.tolist()

    metrics_payload = {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "split": args.split,
        "weights": args.weights,
        "confusion_matrix": confusion_matrix,
    }

    metrics_output = settings.models_dir / "metrics" / f"{Path(args.weights).stem}_{args.split}_metrics.json"
    save_json(metrics_payload, metrics_output)

    if confusion_matrix:
        labels = settings.all_detection_classes + ["background"]
        matrix_output = settings.models_dir / "metrics" / f"{Path(args.weights).stem}_{args.split}_confusion.png"
        plot_confusion_matrix(confusion_matrix, labels[: len(confusion_matrix)], matrix_output)

    print(metrics_output.resolve())


if __name__ == "__main__":
    main()


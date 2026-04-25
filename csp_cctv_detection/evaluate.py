from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT_ROOT / "configs" / "data.yaml"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLOv8 model.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to a trained YOLO checkpoint.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to the YOLO data.yaml file.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default=str(PROJECT_ROOT / "outputs" / "evaluation"))
    parser.add_argument("--name", default="csp_eval")
    return parser.parse_args()


def _to_serializable(metrics_dict: Dict[str, Any]) -> Dict[str, Any]:
    serializable: Dict[str, Any] = {}
    for key, value in metrics_dict.items():
        if hasattr(value, "item"):
            serializable[key] = value.item()
        else:
            serializable[key] = value
    return serializable


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    data_path = Path(args.data)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Data yaml not found: {data_path}")

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=args.project,
        name=args.name,
        plots=True,
        save_json=True,
        exist_ok=True,
        verbose=True,
    )

    output_dir = Path(args.project) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = _to_serializable(metrics.results_dict)
    summary["map50"] = float(metrics.box.map50)
    summary["map"] = float(metrics.box.map)
    summary["precision"] = float(metrics.box.mp)
    summary["recall"] = float(metrics.box.mr)

    metrics_path = output_dir / "metrics_summary.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Evaluation summary saved to: {metrics_path}")


if __name__ == "__main__":
    main()


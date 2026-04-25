from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Dict

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "configs" / "data.yaml"
DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "best.pt"
NOOR_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "noor_finetune"
MODEL_EXPORT_PATH = PROJECT_ROOT / "models" / "noor_best.pt"
EXPECTED_CLASSES = ["Fire", "Smoke", "Vapor_Leak", "Normal"]


def load_training_defaults() -> Dict[str, Any]:
    defaults_path = PROJECT_ROOT / "configs" / "defaults.yaml"
    with defaults_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)["training"]


def parse_args() -> argparse.Namespace:
    defaults = load_training_defaults()
    parser = argparse.ArgumentParser(description="Fine-tune the hazard detector on Noor CSP CCTV data.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Previous best.pt checkpoint.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Noor dataset data.yaml path.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=defaults["batch"])
    parser.add_argument("--imgsz", type=int, default=defaults["imgsz"])
    parser.add_argument("--device", default=defaults["device"])
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--freeze", type=int, default=10, help="Freeze early layers to preserve generic features.")
    parser.add_argument("--lr0", type=float, default=0.0003, help="Lower LR to retain previously learned knowledge.")
    parser.add_argument("--project", default=str(NOOR_OUTPUT_DIR))
    parser.add_argument("--name", default="noor_adaptation")
    return parser.parse_args()


def validate_class_mapping(data_yaml: Path) -> None:
    if not data_yaml.exists():
        raise FileNotFoundError(f"Noor data.yaml not found: {data_yaml}")

    content = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = content.get("names", {})
    if isinstance(names, dict):
        ordered_names = [names[idx] for idx in sorted(names)]
    else:
        ordered_names = list(names)

    if ordered_names != EXPECTED_CLASSES:
        raise ValueError(
            "Noor data.yaml must keep the class order "
            f"{EXPECTED_CLASSES}, but received {ordered_names}."
        )


def main() -> None:
    args = parse_args()
    weights_path = Path(args.weights)
    data_path = Path(args.data)

    if not weights_path.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {weights_path}")
    validate_class_mapping(data_path)

    model = YOLO(str(weights_path))
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        patience=args.patience,
        freeze=args.freeze,
        lr0=args.lr0,
        optimizer="AdamW",
        project=args.project,
        name=args.name,
        cos_lr=True,
        amp=True,
        exist_ok=True,
        pretrained=True,
        save=True,
        verbose=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        MODEL_EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, MODEL_EXPORT_PATH)
        print(f"Fine-tuned Noor checkpoint copied to: {MODEL_EXPORT_PATH}")
    print(f"Noor fine-tuning artifacts saved to: {results.save_dir}")


if __name__ == "__main__":
    main()


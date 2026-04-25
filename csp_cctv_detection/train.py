from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Dict

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "defaults.yaml"
DEFAULT_DATA = PROJECT_ROOT / "configs" / "data.yaml"
MODELS_DIR = PROJECT_ROOT / "models"


def load_defaults() -> Dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def parse_args() -> argparse.Namespace:
    defaults = load_defaults()
    training_defaults = defaults["training"]
    augment_defaults = training_defaults["augment"]

    parser = argparse.ArgumentParser(description="Train YOLOv8 for fire, smoke, and vapor leak detection.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to the YOLO data.yaml file.")
    parser.add_argument("--model", default=defaults["model"], help="Base model or checkpoint to train from.")
    parser.add_argument("--epochs", type=int, default=training_defaults["epochs"])
    parser.add_argument("--batch", type=int, default=training_defaults["batch"])
    parser.add_argument("--imgsz", type=int, default=training_defaults["imgsz"])
    parser.add_argument("--device", default=training_defaults["device"], help="CUDA device or cpu.")
    parser.add_argument("--workers", type=int, default=training_defaults["workers"])
    parser.add_argument("--patience", type=int, default=training_defaults["patience"])
    parser.add_argument("--project", default=str(PROJECT_ROOT / training_defaults["project"]))
    parser.add_argument("--name", default=training_defaults["name"])
    parser.add_argument("--optimizer", default=training_defaults["optimizer"])
    parser.add_argument("--lr0", type=float, default=training_defaults["lr0"])
    parser.add_argument("--lrf", type=float, default=training_defaults["lrf"])
    parser.add_argument("--weight-decay", type=float, default=training_defaults["weight_decay"])
    parser.add_argument("--freeze", type=int, default=training_defaults["freeze"])
    parser.add_argument("--close-mosaic", type=int, default=training_defaults["close_mosaic"])
    parser.add_argument("--hsv-h", type=float, default=augment_defaults["hsv_h"])
    parser.add_argument("--hsv-s", type=float, default=augment_defaults["hsv_s"])
    parser.add_argument("--hsv-v", type=float, default=augment_defaults["hsv_v"])
    parser.add_argument("--degrees", type=float, default=augment_defaults["degrees"])
    parser.add_argument("--translate", type=float, default=augment_defaults["translate"])
    parser.add_argument("--scale", type=float, default=augment_defaults["scale"])
    parser.add_argument("--shear", type=float, default=augment_defaults["shear"])
    parser.add_argument("--perspective", type=float, default=augment_defaults["perspective"])
    parser.add_argument("--fliplr", type=float, default=augment_defaults["fliplr"])
    parser.add_argument("--mosaic", type=float, default=augment_defaults["mosaic"])
    parser.add_argument("--mixup", type=float, default=augment_defaults["mixup"])
    parser.add_argument("--erasing", type=float, default=augment_defaults["erasing"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {data_path}")

    model = YOLO(args.model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        weight_decay=args.weight_decay,
        freeze=args.freeze,
        close_mosaic=args.close_mosaic,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        perspective=args.perspective,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        mixup=args.mixup,
        erasing=args.erasing,
        cos_lr=True,
        amp=True,
        cache=False,
        plots=True,
        exist_ok=True,
        pretrained=True,
        save=True,
        verbose=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if best_weights.exists():
        shutil.copy2(best_weights, MODELS_DIR / "best.pt")
        print(f"Best checkpoint copied to: {MODELS_DIR / 'best.pt'}")
    print(f"Training artifacts saved to: {results.save_dir}")


if __name__ == "__main__":
    main()


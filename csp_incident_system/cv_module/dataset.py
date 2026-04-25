"""Dataset preparation helpers for YOLO-style training."""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from project.config.settings import Settings, get_settings


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(slots=True)
class AnnotationObject:
    """One annotated object stored in the project custom format."""

    class_name: str
    bbox_xyxy: list[float]
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CSPAnnotationRecord:
    """JSON annotation record used before converting to YOLO labels."""

    image_path: str
    image_width: int
    image_height: int
    split: str
    objects: list[AnnotationObject]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["objects"] = [asdict(obj) for obj in self.objects]
        return payload


def save_custom_annotation(record: CSPAnnotationRecord, output_path: str | Path) -> Path:
    """Write one annotation JSON file to disk."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    return output


def generate_dataset_yaml(settings: Settings | None = None, output_path: str | Path | None = None) -> Path:
    """Create the Ultralytics dataset configuration file."""
    settings = settings or get_settings()
    output = Path(output_path or settings.dataset_dir / "data.yaml")
    names_yaml = "\n".join(
        f"  {index}: {name}" for index, name in enumerate(settings.all_detection_classes)
    )
    content = (
        f"path: {settings.dataset_dir.resolve()}\n"
        "train: train\n"
        "val: val\n"
        "test: test\n"
        "names:\n"
        f"{names_yaml}\n"
    )
    output.write_text(content, encoding="utf-8")
    return output


def convert_xyxy_to_yolo(bbox_xyxy: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    """Convert absolute xyxy coordinates into normalized YOLO format."""
    x1, y1, x2, y2 = bbox_xyxy
    box_width = max(x2 - x1, 1.0)
    box_height = max(y2 - y1, 1.0)
    x_center = x1 + box_width / 2.0
    y_center = y1 + box_height / 2.0
    return (
        x_center / width,
        y_center / height,
        box_width / width,
        box_height / height,
    )


def convert_custom_annotations_to_yolo(
    annotations_dir: str | Path,
    labels_output_dir: str | Path,
    class_to_index: dict[str, int],
) -> list[Path]:
    """Convert the project JSON annotations into YOLO label text files."""
    annotations_path = Path(annotations_dir)
    labels_dir = Path(labels_output_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    created_files: list[Path] = []

    for annotation_file in annotations_path.glob("*.json"):
        payload = json.loads(annotation_file.read_text(encoding="utf-8"))
        width = payload["image_width"]
        height = payload["image_height"]
        yolo_lines = []
        for obj in payload.get("objects", []):
            class_name = obj["class_name"]
            if class_name not in class_to_index:
                continue
            x_center, y_center, box_width, box_height = convert_xyxy_to_yolo(
                obj["bbox_xyxy"],
                width,
                height,
            )
            yolo_lines.append(
                f"{class_to_index[class_name]} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
            )

        output_file = labels_dir / f"{annotation_file.stem}.txt"
        output_file.write_text("\n".join(yolo_lines), encoding="utf-8")
        created_files.append(output_file)

    return created_files


def merge_dataset_manifests(dataset_roots: list[str | Path], output_path: str | Path) -> Path:
    """Record provenance for all merged public and custom datasets."""
    payload = {"datasets": []}
    for dataset_root in dataset_roots:
        root = Path(dataset_root)
        payload["datasets"].append(
            {
                "name": root.name,
                "path": str(root.resolve()),
                "image_count": sum(1 for file in root.rglob("*") if file.suffix.lower() in IMAGE_EXTENSIONS),
            }
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output


def split_dataset(
    images_dir: str | Path,
    output_root: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, int]:
    """Split a flat image folder into train, val, and test partitions."""
    images_path = Path(images_dir)
    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)

    image_files = [file for file in images_path.iterdir() if file.suffix.lower() in IMAGE_EXTENSIONS]
    random.Random(seed).shuffle(image_files)

    train_cutoff = int(len(image_files) * train_ratio)
    val_cutoff = train_cutoff + int(len(image_files) * val_ratio)

    splits = {
        "train": image_files[:train_cutoff],
        "val": image_files[train_cutoff:val_cutoff],
        "test": image_files[val_cutoff:],
    }

    for split_name, files in splits.items():
        split_dir = output_root_path / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for file in files:
            shutil.copy2(file, split_dir / file.name)

    return {split_name: len(files) for split_name, files in splits.items()}

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

import albumentations as A
import cv2
import numpy as np
import yaml

from core.constants import CLASS_NAME_TO_ID, CLASS_NAMES, IMAGE_SUFFIXES, LABEL_ALIASES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "dataset"
CONFIG_DATA_PATH = PROJECT_ROOT / "configs" / "data.yaml"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "dataset_summary.json"


@dataclass
class Annotation:
    class_name: str
    bbox: Tuple[float, float, float, float]


@dataclass
class PreparedSample:
    image_path: Path
    annotations: List[Annotation]
    dataset_group: str
    source_root: Path
    primary_class: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge and normalize public fire, smoke, vapor, and normal datasets.")
    parser.add_argument("--dataset-a", nargs="+", required=True, help="Roboflow/Kaggle fire-smoke dataset roots.")
    parser.add_argument("--dataset-b", nargs="+", required=True, help="Gas/vapor leak dataset roots.")
    parser.add_argument("--dataset-c", nargs="+", required=True, help="Normal-scene dataset roots.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_ROOT), help="Output dataset directory.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--empty-normal-labels", dest="normal_as_box", action="store_false")
    parser.add_argument("--normal-as-box", dest="normal_as_box", action="store_true")
    parser.set_defaults(normal_as_box=True)
    parser.add_argument("--skip-augmentation", dest="augment_train", action="store_false")
    parser.add_argument("--augment-train", dest="augment_train", action="store_true")
    parser.set_defaults(augment_train=True)
    parser.add_argument("--max-balance-copies", type=int, default=3, help="Maximum augmentations to create per source image.")
    return parser.parse_args()


def load_image(image_path: Path) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None


def save_image(image_path: Path, image: np.ndarray) -> None:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    extension = image_path.suffix if image_path.suffix.lower() in IMAGE_SUFFIXES else ".jpg"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {image_path}")
    image_path.write_bytes(encoded.tobytes())


def clean_output_root(output_root: Path) -> None:
    expected_paths = [
        output_root / "train" / "images",
        output_root / "train" / "labels",
        output_root / "valid" / "images",
        output_root / "valid" / "labels",
        output_root / "test" / "images",
        output_root / "test" / "labels",
    ]
    for folder in expected_paths:
        folder.mkdir(parents=True, exist_ok=True)
        for item in folder.iterdir():
            if item.name == ".gitkeep":
                continue
            if item.is_file():
                item.unlink()


def find_image_files(dataset_root: Path) -> List[Path]:
    images = [path for path in dataset_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(images)


def find_dataset_yaml(dataset_root: Path) -> Optional[Path]:
    preferred = []
    fallback = []
    for candidate in dataset_root.rglob("*.yaml"):
        if candidate.name.lower() in {"data.yaml", "dataset.yaml"}:
            preferred.append(candidate)
        else:
            fallback.append(candidate)
    for candidate in dataset_root.rglob("*.yml"):
        fallback.append(candidate)
    candidates = preferred or fallback
    for candidate in candidates:
        try:
            content = yaml.safe_load(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(content, dict) and "names" in content:
            return candidate
    return None


def dataset_class_map(dataset_root: Path, dataset_group: str) -> Dict[int, str]:
    yaml_path = find_dataset_yaml(dataset_root)
    if yaml_path is None:
        if dataset_group == "A":
            return {0: "Fire", 1: "Smoke"}
        if dataset_group == "B":
            return {0: "Vapor_Leak"}
        return {0: "Normal"}

    content = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw_names = content.get("names", {})
    class_map: Dict[int, str] = {}
    if isinstance(raw_names, dict):
        iterable = raw_names.items()
    else:
        iterable = enumerate(raw_names)

    for class_id, raw_name in iterable:
        class_map[int(class_id)] = normalize_class_name(str(raw_name))
    return class_map


def normalize_class_name(raw_name: str) -> str:
    key = raw_name.strip().lower()
    key = re.sub(r"[\s\-]+", " ", key)
    candidates = [key, key.replace(" ", "_"), key.replace("_", " ")]
    for candidate in candidates:
        if candidate in LABEL_ALIASES:
            return LABEL_ALIASES[candidate]
    if raw_name.isdigit():
        numeric_class = int(raw_name)
        return CLASS_NAMES.get(numeric_class, "Normal")
    raise ValueError(f"Unsupported class label: {raw_name}")


def resolve_label_path(image_path: Path) -> Optional[Path]:
    direct_txt = image_path.with_suffix(".txt")
    direct_xml = image_path.with_suffix(".xml")
    if direct_txt.exists():
        return direct_txt
    if direct_xml.exists():
        return direct_xml

    marker = f"{os.sep}images{os.sep}"
    if marker in str(image_path):
        remapped = Path(str(image_path).replace(marker, f"{os.sep}labels{os.sep}"))
        txt = remapped.with_suffix(".txt")
        xml = remapped.with_suffix(".xml")
        if txt.exists():
            return txt
        if xml.exists():
            return xml
    return None


def parse_yolo_annotation_file(label_path: Path, class_map: Dict[int, str]) -> List[Annotation]:
    annotations: List[Annotation] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        tokens = line.strip().split()
        if len(tokens) < 5:
            continue

        raw_class = tokens[0]
        try:
            class_id = int(float(raw_class))
            class_name = class_map.get(class_id, normalize_class_name(raw_class))
        except ValueError:
            class_name = normalize_class_name(raw_class)

        bbox = tuple(float(value) for value in tokens[1:5])
        if is_valid_yolo_bbox(bbox):
            annotations.append(Annotation(class_name=class_name, bbox=bbox))
    return annotations


def parse_voc_annotation_file(label_path: Path, image_path: Path) -> List[Annotation]:
    annotations: List[Annotation] = []
    xml_root = ET.parse(label_path).getroot()
    width = xml_root.findtext("./size/width")
    height = xml_root.findtext("./size/height")
    if not width or not height:
        image = load_image(image_path)
        if image is None:
            return annotations
        height, width = image.shape[:2]
    width = float(width)
    height = float(height)
    if width <= 0 or height <= 0:
        return annotations

    for obj in xml_root.findall("object"):
        name = obj.findtext("name", default="Normal")
        class_name = normalize_class_name(name)
        bbox_node = obj.find("bndbox")
        if bbox_node is None:
            continue
        xmin = float(bbox_node.findtext("xmin", default="0"))
        ymin = float(bbox_node.findtext("ymin", default="0"))
        xmax = float(bbox_node.findtext("xmax", default="0"))
        ymax = float(bbox_node.findtext("ymax", default="0"))
        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        box_width = max(0.0, xmax - xmin) / width
        box_height = max(0.0, ymax - ymin) / height
        bbox = (x_center, y_center, box_width, box_height)
        if is_valid_yolo_bbox(bbox):
            annotations.append(Annotation(class_name=class_name, bbox=bbox))
    return annotations


def load_annotations(
    image_path: Path,
    dataset_group: str,
    class_map: Dict[int, str],
    normal_as_box: bool,
) -> List[Annotation]:
    label_path = resolve_label_path(image_path)
    annotations: List[Annotation] = []
    if label_path and label_path.suffix.lower() == ".txt":
        annotations = parse_yolo_annotation_file(label_path, class_map)
    elif label_path and label_path.suffix.lower() == ".xml":
        annotations = parse_voc_annotation_file(label_path, image_path)

    if dataset_group == "C" and not annotations and normal_as_box:
        return [Annotation(class_name="Normal", bbox=(0.5, 0.5, 1.0, 1.0))]
    return annotations


def is_valid_yolo_bbox(bbox: Tuple[float, float, float, float]) -> bool:
    x_center, y_center, width, height = bbox
    values = [x_center, y_center, width, height]
    if any(math.isnan(value) or math.isinf(value) for value in values):
        return False
    if not 0.0 <= x_center <= 1.0 or not 0.0 <= y_center <= 1.0:
        return False
    if width <= 0.0 or height <= 0.0:
        return False
    if width > 1.0 or height > 1.0:
        return False
    return True


def primary_class_for_sample(annotations: Sequence[Annotation]) -> str:
    if not annotations:
        return "Normal"
    priority = ["Fire", "Smoke", "Vapor_Leak", "Normal"]
    for class_name in priority:
        if any(annotation.class_name == class_name for annotation in annotations):
            return class_name
    return annotations[0].class_name


def collect_samples(dataset_roots: Sequence[str], dataset_group: str, normal_as_box: bool) -> Tuple[List[PreparedSample], Counter]:
    samples: List[PreparedSample] = []
    stats = Counter()
    for root_str in dataset_roots:
        root = Path(root_str)
        if not root.exists():
            raise FileNotFoundError(f"Dataset root not found: {root}")

        class_map = dataset_class_map(root, dataset_group)
        for image_path in find_image_files(root):
            image = load_image(image_path)
            if image is None:
                stats["corrupted_images"] += 1
                continue

            annotations = load_annotations(image_path, dataset_group, class_map, normal_as_box)
            if dataset_group in {"A", "B"} and not annotations:
                stats["missing_labels"] += 1
                continue

            primary_class = primary_class_for_sample(annotations)
            samples.append(
                PreparedSample(
                    image_path=image_path,
                    annotations=annotations,
                    dataset_group=dataset_group,
                    source_root=root,
                    primary_class=primary_class,
                )
            )
            stats[f"samples_{dataset_group}"] += 1
            stats[f"class_{primary_class}"] += 1
    return samples, stats


def compute_split_counts(total: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[int, int, int]:
    if total == 0:
        return 0, 0, 0

    train_count = int(round(total * train_ratio))
    val_count = int(round(total * val_ratio))
    test_count = total - train_count - val_count

    if total >= 3:
        if train_count == 0:
            train_count = 1
        if val_count == 0:
            val_count = 1
        test_count = total - train_count - val_count
        if test_count <= 0:
            if train_count >= val_count and train_count > 1:
                train_count -= 1
            elif val_count > 1:
                val_count -= 1
            test_count = total - train_count - val_count
    else:
        val_count = 0 if total < 2 else 1
        train_count = total - val_count
        test_count = 0

    return train_count, val_count, test_count


def split_samples(
    samples: Sequence[PreparedSample],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, List[PreparedSample]]:
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Train/val/test ratios must sum to 1.0.")

    buckets: Dict[str, List[PreparedSample]] = defaultdict(list)
    for sample in samples:
        buckets[sample.primary_class].append(sample)

    rng = random.Random(seed)
    split_map = {"train": [], "valid": [], "test": []}

    for class_name, bucket in buckets.items():
        rng.shuffle(bucket)
        train_count, val_count, test_count = compute_split_counts(len(bucket), train_ratio, val_ratio, test_ratio)
        split_map["train"].extend(bucket[:train_count])
        split_map["valid"].extend(bucket[train_count:train_count + val_count])
        split_map["test"].extend(bucket[train_count + val_count:train_count + val_count + test_count])

    for split_samples_list in split_map.values():
        rng.shuffle(split_samples_list)
    return split_map


def sample_filename(sample: PreparedSample, index: int) -> str:
    source_stub = sanitize_name(sample.source_root.name)
    return f"{sample.dataset_group.lower()}_{source_stub}_{index:06d}"


def sanitize_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower() or "dataset"


def export_split(split_name: str, samples: Sequence[PreparedSample], output_root: Path) -> Counter:
    split_counts = Counter()
    image_dir = output_root / split_name / "images"
    label_dir = output_root / split_name / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for index, sample in enumerate(samples, start=1):
        stem = sample_filename(sample, index)
        image_target = image_dir / f"{stem}{sample.image_path.suffix.lower()}"
        shutil.copy2(sample.image_path, image_target)

        label_target = label_dir / f"{stem}.txt"
        write_yolo_label_file(label_target, sample.annotations)

        split_counts[sample.primary_class] += 1
        split_counts[f"{split_name}_images"] += 1
    return split_counts


def write_yolo_label_file(label_path: Path, annotations: Sequence[Annotation]) -> None:
    lines = []
    for annotation in annotations:
        class_id = CLASS_NAME_TO_ID[annotation.class_name]
        x_center, y_center, width, height = annotation.bbox
        if is_valid_yolo_bbox(annotation.bbox):
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    label_path.write_text("\n".join(lines), encoding="utf-8")


def build_augmenter() -> A.Compose:
    return A.Compose(
        [
            A.OneOf(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1.0),
                    A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=1.0),
                ],
                p=0.8,
            ),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=5, p=1.0),
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                ],
                p=0.4,
            ),
            A.OneOf(
                [
                    A.RandomFog(fog_coef_range=(0.05, 0.20), alpha_coef=0.08, p=1.0),
                    A.RandomRain(blur_value=3, brightness_coefficient=0.95, slant_range=(-15, 15), p=1.0),
                ],
                p=0.45,
            ),
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.85, 1.15), translate_percent=(-0.05, 0.05), rotate=(-2, 2), p=0.8),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.25),
    )


def read_label_file(label_path: Path) -> List[Annotation]:
    annotations: List[Annotation] = []
    if not label_path.exists():
        return annotations
    for line in label_path.read_text(encoding="utf-8").splitlines():
        tokens = line.strip().split()
        if len(tokens) != 5:
            continue
        class_id = int(tokens[0])
        bbox = tuple(float(value) for value in tokens[1:])
        if is_valid_yolo_bbox(bbox):
            annotations.append(Annotation(class_name=CLASS_NAMES[class_id], bbox=bbox))
    return annotations


def balance_and_augment_train_split(output_root: Path, max_balance_copies: int) -> Counter:
    train_image_dir = output_root / "train" / "images"
    train_label_dir = output_root / "train" / "labels"
    augmenter = build_augmenter()

    samples_by_class: Dict[str, List[Tuple[Path, Path]]] = defaultdict(list)
    for label_path in sorted(train_label_dir.glob("*.txt")):
        annotations = read_label_file(label_path)
        primary_class = primary_class_for_sample(annotations)
        if primary_class == "Normal":
            continue
        image_path = train_image_dir / f"{label_path.stem}.jpg"
        if not image_path.exists():
            possible_images = list(train_image_dir.glob(f"{label_path.stem}.*"))
            if not possible_images:
                continue
            image_path = possible_images[0]
        samples_by_class[primary_class].append((image_path, label_path))

    if not samples_by_class:
        return Counter()

    target_count = max(len(items) for items in samples_by_class.values())
    augmentation_counts = Counter()

    for class_name, samples in samples_by_class.items():
        deficit = target_count - len(samples)
        if deficit <= 0:
            continue

        generated = 0
        for image_path, label_path in cycle(samples):
            if generated >= deficit:
                break
            source_image = load_image(image_path)
            if source_image is None:
                continue

            annotations = read_label_file(label_path)
            if not annotations:
                continue

            class_labels = [annotation.class_name for annotation in annotations]
            bboxes = [annotation.bbox for annotation in annotations]
            transformed = augmenter(image=source_image, bboxes=bboxes, class_labels=class_labels)
            transformed_boxes = transformed["bboxes"]
            transformed_labels = transformed["class_labels"]
            if not transformed_boxes:
                continue

            aug_index = generated + 1
            if aug_index > len(samples) * max_balance_copies:
                break

            new_stem = f"{image_path.stem}_aug_{aug_index:03d}"
            augmented_image_path = train_image_dir / f"{new_stem}.jpg"
            augmented_label_path = train_label_dir / f"{new_stem}.txt"

            save_image(augmented_image_path, transformed["image"])
            write_yolo_label_file(
                augmented_label_path,
                [
                    Annotation(class_name=label, bbox=tuple(bbox))
                    for label, bbox in zip(transformed_labels, transformed_boxes)
                ],
            )
            generated += 1

        augmentation_counts[class_name] += generated

    return augmentation_counts


def validate_exported_labels(output_root: Path) -> Counter:
    stats = Counter()
    for label_path in output_root.rglob("*.txt"):
        if label_path.name == ".gitkeep":
            continue
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            tokens = line.strip().split()
            if len(tokens) != 5:
                raise ValueError(f"Invalid label format in {label_path} on line {line_number}")

            class_id = int(tokens[0])
            if class_id not in CLASS_NAMES:
                raise ValueError(f"Unsupported class id {class_id} in {label_path}")

            bbox = tuple(float(value) for value in tokens[1:])
            if not is_valid_yolo_bbox(bbox):
                raise ValueError(f"Invalid YOLO bbox in {label_path} on line {line_number}")
            stats[f"class_{CLASS_NAMES[class_id]}"] += 1
    return stats


def write_data_yaml(output_root: Path) -> None:
    content = {
        "path": output_root.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 4,
        "names": CLASS_NAMES,
    }
    CONFIG_DATA_PATH.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")


def write_summary(summary: Dict[str, object]) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_root = Path(args.output)
    clean_output_root(output_root)

    dataset_a_samples, stats_a = collect_samples(args.dataset_a, "A", args.normal_as_box)
    dataset_b_samples, stats_b = collect_samples(args.dataset_b, "B", args.normal_as_box)
    dataset_c_samples, stats_c = collect_samples(args.dataset_c, "C", args.normal_as_box)

    all_samples = dataset_a_samples + dataset_b_samples + dataset_c_samples
    if not all_samples:
        raise RuntimeError("No valid samples were found in the provided datasets.")

    split_map = split_samples(
        samples=all_samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    export_stats = Counter()
    for split_name, samples in split_map.items():
        export_stats.update(export_split(split_name, samples, output_root))

    augmentation_stats = Counter()
    if args.augment_train:
        augmentation_stats.update(balance_and_augment_train_split(output_root, args.max_balance_copies))

    validation_stats = validate_exported_labels(output_root)
    write_data_yaml(output_root)

    summary = {
        "output_root": output_root.as_posix(),
        "total_samples": len(all_samples),
        "collection_stats": dict(stats_a + stats_b + stats_c),
        "split_stats": dict(export_stats),
        "augmentation_stats": dict(augmentation_stats),
        "label_validation_stats": dict(validation_stats),
        "data_yaml": CONFIG_DATA_PATH.as_posix(),
    }
    write_summary(summary)

    print(json.dumps(summary, indent=2))
    print(f"Prepared dataset saved to: {output_root}")
    print(f"YOLO data.yaml updated at: {CONFIG_DATA_PATH}")


if __name__ == "__main__":
    main()


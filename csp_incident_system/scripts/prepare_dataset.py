"""Dataset preparation helper for the CSP incident project."""

from __future__ import annotations

import argparse
from pathlib import Path

from project.config.settings import get_settings
from project.cv_module.dataset import (
    generate_dataset_yaml,
    merge_dataset_manifests,
    split_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare dataset manifests and YOLO configuration.")
    parser.add_argument("--images-dir", type=str, default="", help="Optional flat image directory to split.")
    parser.add_argument("--output-root", type=str, default="", help="Output dataset root.")
    parser.add_argument(
        "--dataset-roots",
        nargs="*",
        default=[],
        help="Public or local dataset roots to record in the merge manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    output_root = Path(args.output_root) if args.output_root else settings.dataset_dir
    output_root.mkdir(parents=True, exist_ok=True)

    if args.images_dir:
        split_summary = split_dataset(args.images_dir, output_root)
        print({"split_summary": split_summary})

    manifest_path = merge_dataset_manifests(
        args.dataset_roots or [settings.dataset_dir],
        output_root / "merge_manifest.json",
    )
    data_yaml = generate_dataset_yaml(settings, output_root / "data.yaml")
    print({"manifest": str(manifest_path.resolve()), "data_yaml": str(data_yaml.resolve())})


if __name__ == "__main__":
    main()


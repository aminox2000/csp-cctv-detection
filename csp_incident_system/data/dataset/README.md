# Dataset Layout

Expected structure:

```text
dataset/
├── train/
├── val/
├── test/
├── annotations/
└── data.yaml
```

- `train/`, `val/`, `test/` should each contain images and matching YOLO label files.
- `annotations/` stores the project custom JSON annotations before conversion.
- `data.yaml` is the Ultralytics dataset configuration file.

Use `python -m project.scripts.prepare_dataset` to generate the manifest and `data.yaml`.


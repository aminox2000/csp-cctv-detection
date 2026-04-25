"""Utility helpers for the computer vision module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_parent(path: str | Path) -> Path:
    """Create the parent directory for a file path."""
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    return path_obj


def save_json(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Persist a JSON document with UTF-8 encoding."""
    path = ensure_parent(output_path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


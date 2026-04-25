"""Maintenance ticket persistence helpers."""

from __future__ import annotations

import json
from pathlib import Path


def save_ticket(payload: dict, output_path: str | Path) -> Path:
    """Persist a structured maintenance ticket as JSON."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

BBox = Tuple[int, int, int, int]


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox
    area: float
    roi_stats: Dict[str, float] = field(default_factory=dict)
    track_id: Optional[int] = None
    rejected_reason: Optional[str] = None
    # --- NEW: sub-type refinement fields ---
    sub_type: Optional[str] = None
    severity: str = "INFO"
    severity_score: float = 0.0

    def display_label(self) -> str:
        """Human-readable label combining sub-type and base class."""
        if self.sub_type:
            return self.sub_type.replace("_", " ")
        return self.class_name.replace("_", " ")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": list(self.bbox),
            "area": round(self.area, 2),
            "roi_stats": self.roi_stats,
            "track_id": self.track_id,
            "rejected_reason": self.rejected_reason,
            "sub_type": self.sub_type,
            "severity": self.severity,
            "severity_score": round(self.severity_score, 3),
        }


@dataclass
class AlertRecord:
    timestamp: str
    camera_id: str
    class_name: str
    confidence: float
    image_path: str = ""
    track_id: Optional[int] = None
    bbox: Optional[BBox] = None
    # --- NEW fields ---
    sub_type: Optional[str] = None
    severity: str = "INFO"
    severity_score: float = 0.0

    def to_csv_row(self) -> List[str]:
        return [
            self.timestamp,
            self.camera_id,
            self.class_name,
            self.sub_type or "",
            self.severity,
            f"{self.confidence:.4f}",
            f"{self.severity_score:.3f}",
            self.image_path,
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "camera_id": self.camera_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "image_path": self.image_path,
            "track_id": self.track_id,
            "bbox": list(self.bbox) if self.bbox else None,
            "sub_type": self.sub_type,
            "severity": self.severity,
            "severity_score": round(self.severity_score, 3),
        }


@dataclass
class ProcessedFrameResult:
    timestamp: str
    camera_id: str
    annotated_frame: Any
    detections: List[Detection]
    alerts: List[AlertRecord]
    active_alarms: List[Dict[str, Any]]
    counts: Dict[str, int]

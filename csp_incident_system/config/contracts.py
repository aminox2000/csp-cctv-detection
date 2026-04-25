"""Shared data contracts used across the project."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return a consistent UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(slots=True)
class BoundingBox:
    """Axis-aligned bounding box in image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(slots=True)
class DetectionResult:
    """A single object detection emitted by the CV module."""

    class_name: str
    confidence: float
    bbox: BoundingBox
    frame_index: int
    timestamp_seconds: float
    camera_id: str
    is_incident: bool = True
    source: str = "cctv"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bbox"] = self.bbox.to_dict()
        return data


@dataclass(slots=True)
class IncidentEvent:
    """Aggregated incident used by the downstream RAG and reporting modules."""

    event_id: str
    detected_class: str
    confidence: float
    timestamp_iso: str
    camera_id: str
    location: str
    frame_index: int
    timestamp_seconds: float
    bbox: BoundingBox
    video_source: str
    severity_hint: str | None = None
    evidence: list[DetectionResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bbox"] = self.bbox.to_dict()
        data["evidence"] = [item.to_dict() for item in self.evidence]
        return data


@dataclass(slots=True)
class RetrievedDocument:
    """One document chunk returned by the semantic search layer."""

    document_id: str
    title: str
    source_type: str
    chunk_text: str
    similarity_score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LLMExplanation:
    """Structured response returned by the explanation module."""

    technical_explanation: str
    probable_cause: str
    severity_level: str
    recommended_actions: list[str]
    maintenance_priority: str
    response_window_minutes: int
    incident_summary: str
    model_name: str
    generated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ReportArtifacts:
    """Generated communication assets for an incident."""

    email_subject: str
    email_body: str
    pdf_report_path: str
    maintenance_ticket_path: str
    report_json_path: str
    generated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PipelineOutput:
    """Top-level payload produced by the end-to-end system."""

    incident: IncidentEvent
    retrieved_documents: list[RetrievedDocument]
    explanation: LLMExplanation
    artifacts: ReportArtifacts
    annotated_video_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident": self.incident.to_dict(),
            "retrieved_documents": [doc.to_dict() for doc in self.retrieved_documents],
            "explanation": self.explanation.to_dict(),
            "artifacts": self.artifacts.to_dict(),
            "annotated_video_path": self.annotated_video_path,
        }


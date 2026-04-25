"""Pydantic schemas for the FastAPI layer."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BoundingBoxSchema(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class IncidentSchema(BaseModel):
    event_id: str
    detected_class: str
    confidence: float
    timestamp_iso: str
    camera_id: str
    location: str
    frame_index: int
    timestamp_seconds: float
    bbox: BoundingBoxSchema
    video_source: str
    severity_hint: str | None = None


class RetrievedDocumentSchema(BaseModel):
    document_id: str
    title: str
    source_type: str
    chunk_text: str
    similarity_score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrieveContextRequest(BaseModel):
    query: str
    top_k: int = Field(default=4, ge=1, le=10)


class GenerateReportRequest(BaseModel):
    incident: IncidentSchema
    retrieved_documents: list[RetrievedDocumentSchema] | None = None


class SendEmailRequest(BaseModel):
    subject: str
    body: str
    recipients: list[str]
    attachments: list[str] = Field(default_factory=list)


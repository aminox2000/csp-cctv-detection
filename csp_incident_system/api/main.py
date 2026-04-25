"""FastAPI entrypoint exposing prediction, retrieval, reporting, and email endpoints."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from project.api.dependencies import get_pipeline
from project.api.schemas import GenerateReportRequest, RetrieveContextRequest, SendEmailRequest
from project.config.contracts import BoundingBox, IncidentEvent, RetrievedDocument
from project.pipeline import IncidentResponsePipeline
from project.reports.emailer import send_email

app = FastAPI(
    title="CSP Incident Detection and Response API",
    version="1.0.0",
    description="Detect fire, smoke, and HTF vapor leaks, retrieve context, explain incidents, and generate reports.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict-video")
async def predict_video(
    file: UploadFile = File(...),
    camera_id: str = Form("CAM-HTF-07"),
    max_frames: int = Form(0),
    pipeline: IncidentResponsePipeline = Depends(get_pipeline),
) -> dict:
    """Run the video detection pipeline on an uploaded video."""
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_path = Path(temp_file.name)

    try:
        result = pipeline.analyze_video(
            video_path=temp_path,
            camera_id=camera_id,
            source_name=file.filename,
            max_frames=max_frames or None,
        )
        incidents = [incident.to_dict() for incident in result["incidents"]]
        return {
            "camera_id": result["camera_id"],
            "processed_frames": result["processed_frames"],
            "fps": result["fps"],
            "incidents": incidents,
            "detections": result["detections"],
            "annotated_video_path": result["annotated_video_path"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/retrieve-context")
def retrieve_context(
    request: RetrieveContextRequest,
    pipeline: IncidentResponsePipeline = Depends(get_pipeline),
) -> dict:
    """Retrieve semantically relevant knowledge snippets."""
    documents = pipeline.retriever.retrieve(request.query, request.top_k)
    return {"documents": [document.to_dict() for document in documents]}


def _incident_from_payload(payload) -> IncidentEvent:
    return IncidentEvent(
        event_id=payload.event_id,
        detected_class=payload.detected_class,
        confidence=payload.confidence,
        timestamp_iso=payload.timestamp_iso,
        camera_id=payload.camera_id,
        location=payload.location,
        frame_index=payload.frame_index,
        timestamp_seconds=payload.timestamp_seconds,
        bbox=BoundingBox(**payload.bbox.model_dump()),
        video_source=payload.video_source,
        severity_hint=payload.severity_hint,
        evidence=[],
    )


@app.post("/generate-report")
def generate_report(
    request: GenerateReportRequest,
    pipeline: IncidentResponsePipeline = Depends(get_pipeline),
) -> dict:
    """Generate explanation, email preview, PDF, and maintenance ticket."""
    incident = _incident_from_payload(request.incident)
    if request.retrieved_documents:
        retrieved_documents = [
            RetrievedDocument(**document.model_dump()) for document in request.retrieved_documents
        ]
        explanation = pipeline.explainer.explain_incident(incident, retrieved_documents)
        artifacts = pipeline.report_service.generate_all(incident, retrieved_documents, explanation)
        return {
            "incident": incident.to_dict(),
            "retrieved_documents": [document.to_dict() for document in retrieved_documents],
            "explanation": explanation.to_dict(),
            "artifacts": artifacts.to_dict(),
        }

    output = pipeline.enrich_incident(incident)
    return output.to_dict()


@app.post("/send-email")
def send_email_endpoint(
    request: SendEmailRequest,
    pipeline: IncidentResponsePipeline = Depends(get_pipeline),
) -> dict:
    """Dispatch an email through SMTP or return a preview-only status."""
    return send_email(
        settings=pipeline.settings,
        subject=request.subject,
        body=request.body,
        recipients=request.recipients,
        attachments=request.attachments,
    )


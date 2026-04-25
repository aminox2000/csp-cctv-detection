"""Application service orchestrating CV, RAG, LLM, and reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from project.config.contracts import IncidentEvent, PipelineOutput
from project.config.settings import Settings, get_settings
from project.cv_module.model import load_detector
from project.llm_module.service import IncidentExplainer
from project.rag_module.retriever import IncidentRetriever
from project.reports.service import ReportService
from project.video_processing.pipeline import VideoPipeline


class IncidentResponsePipeline:
    """High-level use case layer shared by the API and dashboard."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.detector = load_detector(self.settings)
        self.video_pipeline = VideoPipeline(self.settings, self.detector)
        self.retriever = IncidentRetriever(self.settings)
        self.explainer = IncidentExplainer(self.settings)
        self.report_service = ReportService(self.settings)

    def analyze_video(
        self,
        video_path: str | Path,
        camera_id: str | None = None,
        source_name: str | None = None,
        max_frames: int | None = None,
    ) -> dict[str, Any]:
        """Run frame-level inference and return raw pipeline output."""
        return self.video_pipeline.process_video(
            video_path=video_path,
            camera_id=camera_id or self.settings.default_camera_id,
            source_name=source_name,
            max_frames=max_frames,
        )

    def enrich_incident(self, incident: IncidentEvent) -> PipelineOutput:
        """Retrieve knowledge, generate explanation, and produce report assets."""
        retrieved_documents = self.retriever.retrieve_for_incident(incident)
        explanation = self.explainer.explain_incident(incident, retrieved_documents)
        artifacts = self.report_service.generate_all(incident, retrieved_documents, explanation)
        return PipelineOutput(
            incident=incident,
            retrieved_documents=retrieved_documents,
            explanation=explanation,
            artifacts=artifacts,
        )

    def run_full_workflow(
        self,
        video_path: str | Path,
        camera_id: str | None = None,
        source_name: str | None = None,
        max_frames: int | None = None,
    ) -> PipelineOutput | None:
        """Execute the complete incident response workflow for one video source."""
        detection_result = self.analyze_video(
            video_path=video_path,
            camera_id=camera_id,
            source_name=source_name,
            max_frames=max_frames,
        )
        incidents = detection_result.get("incidents", [])
        if not incidents:
            return None

        incident = incidents[0]
        pipeline_output = self.enrich_incident(incident)
        pipeline_output.annotated_video_path = detection_result.get("annotated_video_path")
        return pipeline_output

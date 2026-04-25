"""Reporting application service."""

from __future__ import annotations

import json
from pathlib import Path

from project.config.contracts import IncidentEvent, LLMExplanation, ReportArtifacts, RetrievedDocument
from project.config.settings import Settings
from project.reports.templates import (
    render_email_body,
    render_email_subject,
    render_report_payload,
    render_ticket_payload,
)
from project.reports.ticketing import save_ticket


class ReportService:
    """Generate all operator-facing artifacts for a detected incident."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate_all(
        self,
        incident: IncidentEvent,
        retrieved_documents: list[RetrievedDocument],
        explanation: LLMExplanation,
    ) -> ReportArtifacts:
        """Generate email preview, PDF, ticket file, and JSON report."""
        prefix = f"{self.settings.report_prefix()}_{incident.event_id}"
        output_dir = self.settings.report_output_dir
        pdf_path = output_dir / f"{prefix}.pdf"
        fallback_report_path = output_dir / f"{prefix}_report.txt"
        ticket_path = output_dir / f"{prefix}_ticket.json"
        report_json_path = output_dir / f"{prefix}_report.json"

        email_subject = render_email_subject(incident, explanation)
        email_body = render_email_body(incident, retrieved_documents, explanation)
        report_payload = render_report_payload(incident, retrieved_documents, explanation)
        ticket_payload = render_ticket_payload(incident, explanation)

        try:
            from project.reports.pdf_generator import generate_pdf_report

            generate_pdf_report(pdf_path, incident, explanation, retrieved_documents)
            pdf_artifact_path = pdf_path
        except Exception:
            fallback_report_path.write_text(
                f"{email_subject}\n\n{email_body}",
                encoding="utf-8",
            )
            pdf_artifact_path = fallback_report_path

        save_ticket(ticket_payload, ticket_path)
        report_json_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        return ReportArtifacts(
            email_subject=email_subject,
            email_body=email_body,
            pdf_report_path=str(pdf_artifact_path.resolve()),
            maintenance_ticket_path=str(ticket_path.resolve()),
            report_json_path=str(report_json_path.resolve()),
        )

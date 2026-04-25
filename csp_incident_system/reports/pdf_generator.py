"""PDF report generation using reportlab."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from project.config.contracts import IncidentEvent, LLMExplanation, RetrievedDocument


def generate_pdf_report(
    output_path: str | Path,
    incident: IncidentEvent,
    explanation: LLMExplanation,
    retrieved_documents: list[RetrievedDocument],
) -> Path:
    """Create a PDF incident report."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("CSP Incident Report", styles["Title"]),
        Spacer(1, 12),
        Paragraph(f"<b>Incident ID:</b> {incident.event_id}", styles["BodyText"]),
        Paragraph(f"<b>Type:</b> {incident.detected_class}", styles["BodyText"]),
        Paragraph(f"<b>Location:</b> {incident.location}", styles["BodyText"]),
        Paragraph(f"<b>Camera:</b> {incident.camera_id}", styles["BodyText"]),
        Paragraph(f"<b>Timestamp:</b> {incident.timestamp_iso}", styles["BodyText"]),
        Paragraph(f"<b>Confidence:</b> {incident.confidence:.2f}", styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("<b>Technical Explanation</b>", styles["Heading2"]),
        Paragraph(explanation.technical_explanation, styles["BodyText"]),
        Spacer(1, 8),
        Paragraph("<b>Probable Cause</b>", styles["Heading2"]),
        Paragraph(explanation.probable_cause, styles["BodyText"]),
        Spacer(1, 8),
        Paragraph("<b>Recommended Actions</b>", styles["Heading2"]),
    ]

    for action in explanation.recommended_actions:
        story.append(Paragraph(f"- {action}", styles["BodyText"]))

    story.append(Spacer(1, 12))
    story.append(Paragraph("<b>Retrieved Documents</b>", styles["Heading2"]))
    for document in retrieved_documents:
        story.append(
            Paragraph(
                f"- {document.title} ({document.source_type}, similarity {document.similarity_score:.3f})",
                styles["BodyText"],
            )
        )

    document = SimpleDocTemplate(str(output), pagesize=A4)
    document.build(story)
    return output


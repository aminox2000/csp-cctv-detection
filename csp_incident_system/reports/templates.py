"""Text templates for emails, tickets, and JSON reports."""

from __future__ import annotations

from project.config.contracts import IncidentEvent, LLMExplanation, RetrievedDocument


def render_email_subject(incident: IncidentEvent, explanation: LLMExplanation) -> str:
    """Create a concise operational email subject."""
    return (
        f"[{explanation.severity_level.upper()}] {incident.detected_class.replace('_', ' ').title()} | "
        f"{incident.location} | {incident.camera_id}"
    )


def render_email_body(
    incident: IncidentEvent,
    retrieved_documents: list[RetrievedDocument],
    explanation: LLMExplanation,
) -> str:
    """Render the email body shared with operations and maintenance teams."""
    references = "\n".join(
        f"- {document.title} ({document.source_type}, score={document.similarity_score:.3f})"
        for document in retrieved_documents
    )
    actions = "\n".join(f"- {action}" for action in explanation.recommended_actions)
    return f"""
Dear Operations Team,

An incident has been automatically detected by the Multimodal Intelligent Incident Detection and Response System.

Incident Type: {incident.detected_class.replace('_', ' ').title()}
Location: {incident.location}
Camera ID: {incident.camera_id}
Timestamp: {incident.timestamp_iso}
Confidence: {incident.confidence:.2f}
Severity: {explanation.severity_level}
Maintenance Priority: {explanation.maintenance_priority}

Technical Explanation:
{explanation.technical_explanation}

Probable Cause:
{explanation.probable_cause}

Recommended Actions:
{actions}

Retrieved References:
{references or "- No historical context available."}

System Summary:
{explanation.incident_summary}

Regards,
CSP Incident Intelligence System
""".strip()


def render_report_payload(
    incident: IncidentEvent,
    retrieved_documents: list[RetrievedDocument],
    explanation: LLMExplanation,
) -> dict:
    """Create a serializable incident report payload."""
    return {
        "incident": incident.to_dict(),
        "explanation": explanation.to_dict(),
        "retrieved_documents": [document.to_dict() for document in retrieved_documents],
    }


def render_ticket_payload(incident: IncidentEvent, explanation: LLMExplanation) -> dict:
    """Build a structured maintenance ticket."""
    return {
        "ticket_id": incident.event_id.replace("INC", "MTK"),
        "title": f"{incident.detected_class.replace('_', ' ').title()} inspection at {incident.location}",
        "priority": explanation.maintenance_priority,
        "status": "OPEN",
        "assigned_team": "Operations & Maintenance",
        "due_within_minutes": explanation.response_window_minutes,
        "description": explanation.incident_summary,
        "checklist": explanation.recommended_actions,
    }


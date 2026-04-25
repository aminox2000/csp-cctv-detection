"""Prompt templates for incident explanation."""

from __future__ import annotations

import json

from project.config.contracts import IncidentEvent, RetrievedDocument


SYSTEM_PROMPT = """
You are an incident analysis assistant for a Concentrated Solar Power (CSP) plant.
Your job is to explain CCTV-detected incidents for plant operators and maintenance teams.
Use the retrieved maintenance history and procedures to provide concise, operationally useful guidance.
Always return valid JSON with keys:
technical_explanation, probable_cause, severity_level, recommended_actions, maintenance_priority,
response_window_minutes, incident_summary.
""".strip()


def build_user_prompt(incident: IncidentEvent, retrieved_documents: list[RetrievedDocument]) -> str:
    """Compose the downstream prompt using incident facts plus retrieved evidence."""
    evidence = [
        {
            "title": document.title,
            "source_type": document.source_type,
            "similarity_score": round(document.similarity_score, 4),
            "chunk_text": document.chunk_text,
        }
        for document in retrieved_documents
    ]
    return json.dumps(
        {
            "incident": incident.to_dict(),
            "retrieved_documents": evidence,
            "instruction": (
                "Explain what likely happened, estimate severity, list concrete actions in order, "
                "assign a maintenance priority, and keep the summary suitable for an operations email."
            ),
        },
        ensure_ascii=False,
        indent=2,
    )


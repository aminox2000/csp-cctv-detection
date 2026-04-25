"""Small smoke tests for report templating."""

from project.config.contracts import BoundingBox, IncidentEvent, LLMExplanation
from project.reports.templates import render_email_subject, render_ticket_payload


def test_render_email_subject_contains_core_fields() -> None:
    incident = IncidentEvent(
        event_id="INC-1",
        detected_class="smoke",
        confidence=0.8,
        timestamp_iso="2026-04-18T12:30:00+00:00",
        camera_id="CAM-HTF-07",
        location="HTF pipe corridor B-12",
        frame_index=10,
        timestamp_seconds=0.4,
        bbox=BoundingBox(0, 0, 10, 10),
        video_source="demo.mp4",
    )
    explanation = LLMExplanation(
        technical_explanation="Smoke detected.",
        probable_cause="HTF seepage.",
        severity_level="medium",
        recommended_actions=["Inspect area."],
        maintenance_priority="P2",
        response_window_minutes=15,
        incident_summary="Short summary",
        model_name="template-fallback",
    )
    subject = render_email_subject(incident, explanation)
    assert "SMOKE" in subject.upper()
    assert "CAM-HTF-07" in subject


def test_render_ticket_payload_priority() -> None:
    incident = IncidentEvent(
        event_id="INC-2",
        detected_class="fire",
        confidence=0.95,
        timestamp_iso="2026-04-18T12:30:00+00:00",
        camera_id="CAM-RCV-02",
        location="Receiver tower lower manifold",
        frame_index=24,
        timestamp_seconds=1.0,
        bbox=BoundingBox(2, 3, 14, 20),
        video_source="receiver.mp4",
    )
    explanation = LLMExplanation(
        technical_explanation="Fire detected.",
        probable_cause="Ignition near hot surface.",
        severity_level="high",
        recommended_actions=["Isolate area."],
        maintenance_priority="P1",
        response_window_minutes=5,
        incident_summary="Urgent incident.",
        model_name="template-fallback",
    )
    payload = render_ticket_payload(incident, explanation)
    assert payload["priority"] == "P1"


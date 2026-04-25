"""Structured incident explanation service with LLM and template fallback."""

from __future__ import annotations

import json
from typing import Any

from project.config.contracts import IncidentEvent, LLMExplanation, RetrievedDocument
from project.config.settings import Settings
from project.llm_module.prompts import SYSTEM_PROMPT, build_user_prompt

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - runtime dependency
    OpenAI = None


class IncidentExplainer:
    """Generate technical explanations from detections and retrieved context."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key and OpenAI else None

    def explain_incident(
        self,
        incident: IncidentEvent,
        retrieved_documents: list[RetrievedDocument],
    ) -> LLMExplanation:
        """Use the configured LLM when available, otherwise use a deterministic fallback."""
        if self.client is not None:
            try:
                return self._explain_with_llm(incident, retrieved_documents)
            except Exception:
                pass
        return self._template_fallback(incident, retrieved_documents)

    def _explain_with_llm(
        self,
        incident: IncidentEvent,
        retrieved_documents: list[RetrievedDocument],
    ) -> LLMExplanation:
        """Call the LLM and parse the JSON response."""
        completion = self.client.chat.completions.create(
            model=self.settings.openai_model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(incident, retrieved_documents)},
            ],
        )
        content = completion.choices[0].message.content or "{}"
        payload = json.loads(content)
        return self._payload_to_explanation(payload, model_name=self.settings.openai_model)

    def _template_fallback(
        self,
        incident: IncidentEvent,
        retrieved_documents: list[RetrievedDocument],
    ) -> LLMExplanation:
        """Deterministic explanation for offline demos or missing API credentials."""
        severity = incident.severity_hint or self._severity_from_class(incident.detected_class, incident.confidence)
        response_window_minutes = self._response_window(incident.detected_class)
        similar_titles = ", ".join(document.title for document in retrieved_documents[:2]) or "local CSP procedures"
        probable_cause = self._probable_cause_from_class(incident.detected_class)
        recommended_actions = self._recommended_actions(incident.detected_class, severity)
        technical_explanation = (
            f"{incident.detected_class.replace('_', ' ').title()} was detected near {incident.location} "
            f"by camera {incident.camera_id} with confidence {incident.confidence:.2f}. "
            f"Retrieved references suggest alignment with {similar_titles}."
        )
        incident_summary = (
            f"{incident.detected_class.replace('_', ' ').title()} detected near {incident.location}. "
            f"Estimated severity: {severity}. Dispatch field inspection within {response_window_minutes} minutes."
        )
        return LLMExplanation(
            technical_explanation=technical_explanation,
            probable_cause=probable_cause,
            severity_level=severity,
            recommended_actions=recommended_actions,
            maintenance_priority=self._priority_from_severity(severity),
            response_window_minutes=response_window_minutes,
            incident_summary=incident_summary,
            model_name="template-fallback",
        )

    def _payload_to_explanation(self, payload: dict[str, Any], model_name: str) -> LLMExplanation:
        """Normalize model output to the internal contract."""
        return LLMExplanation(
            technical_explanation=payload.get("technical_explanation", ""),
            probable_cause=payload.get("probable_cause", ""),
            severity_level=payload.get("severity_level", "medium"),
            recommended_actions=payload.get("recommended_actions", []),
            maintenance_priority=payload.get("maintenance_priority", "P2"),
            response_window_minutes=int(payload.get("response_window_minutes", 15)),
            incident_summary=payload.get("incident_summary", ""),
            model_name=model_name,
        )

    def _severity_from_class(self, detected_class: str, confidence: float) -> str:
        if detected_class in {"fire", "vapor_leak"} and confidence >= 0.6:
            return "high"
        if detected_class == "smoke" and confidence < 0.5:
            return "medium"
        return "medium"

    def _priority_from_severity(self, severity: str) -> str:
        mapping = {"high": "P1", "medium": "P2", "low": "P3"}
        return mapping.get(severity, "P2")

    def _response_window(self, detected_class: str) -> int:
        mapping = {"fire": 5, "smoke": 15, "vapor_leak": 10}
        return mapping.get(detected_class, 20)

    def _probable_cause_from_class(self, detected_class: str) -> str:
        mapping = {
            "fire": "Localized ignition, overheated insulation, or HTF spray contacting a hot surface.",
            "smoke": "Early combustion, insulation degradation, or a small HTF seepage heating nearby surfaces.",
            "vapor_leak": "Pressurized HTF seepage, flange seal degradation, or valve packing failure.",
        }
        return mapping.get(detected_class, "Requires on-site verification.")

    def _recommended_actions(self, detected_class: str, severity: str) -> list[str]:
        common = [
            "Acknowledge the alarm and notify the control room supervisor.",
            "Cross-check adjacent camera feeds and DCS alarms for confirmation.",
        ]
        by_class = {
            "fire": [
                "Isolate the affected area and prepare emergency response team deployment.",
                "Verify HTF isolation valves and fire suppression readiness immediately.",
                "Stop nearby maintenance activity until the zone is declared safe.",
            ],
            "smoke": [
                "Dispatch inspection personnel with thermal PPE and gas detection equipment.",
                "Inspect insulation, flanges, and pipe supports in the visible plume area.",
                "Escalate to shutdown decision if smoke density increases or hot surfaces are exposed.",
            ],
            "vapor_leak": [
                "Inspect HTF flange packings and expansion joints in the affected loop.",
                "Prepare controlled isolation of the suspected section if plume growth continues.",
                "Check drain pans and nearby infrared temperature tags for corroboration.",
            ],
        }
        if severity == "high":
            return common + by_class.get(detected_class, [])[:3]
        return common + by_class.get(detected_class, [])[:2]


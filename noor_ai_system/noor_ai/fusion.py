from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from noor_ai.llm import InsightLLM


class NoorDecisionEngine:
    """Fuse sales predictions, CV insights and RAG context into one decision."""

    def __init__(self, llm: InsightLLM) -> None:
        self.llm = llm

    def combine(
        self,
        predictions: Optional[List[float]] = None,
        cv_features: Optional[Dict[str, Any]] = None,
        rag_context: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        predictions = predictions or []
        cv_features = cv_features or {}
        rag_context = rag_context or []
        mean_prediction = float(np.mean(predictions)) if predictions else 0.0
        demand_score = self._normalize(mean_prediction, low=20, high=120)
        visibility_score = float(cv_features.get("shelf_coverage", 0.0)) * 2.0
        competition_penalty = min(float(cv_features.get("competition_index", 0)) * 0.08, 0.3)
        context_score = min(len(rag_context) / 5.0, 1.0)

        final_score = max(0.0, min(1.0, 0.55 * demand_score + 0.25 * visibility_score + 0.2 * context_score - competition_penalty))
        action = self._action(final_score, cv_features)
        payload = {
            "prediction_summary": {
                "mean_prediction": mean_prediction,
                "min_prediction": float(np.min(predictions)) if predictions else 0.0,
                "max_prediction": float(np.max(predictions)) if predictions else 0.0,
            },
            "vision_features": cv_features,
            "rag_context": rag_context,
            "decision_score": final_score,
            "action": action,
        }
        payload["llm_explanation"] = self.llm.explain_decision(payload)
        return payload

    @staticmethod
    def _normalize(value: float, low: float, high: float) -> float:
        return max(0.0, min(1.0, (value - low) / max(1e-8, high - low)))

    @staticmethod
    def _action(score: float, cv_features: Dict[str, Any]) -> str:
        if not cv_features.get("product_presence", True):
            return "verifier_disponibilite_rayon"
        if score >= 0.72:
            return "augmenter_stock_et_soutenir_promotion"
        if score >= 0.45:
            return "maintenir_stock_et_surveillance"
        return "reduire_reassort_et_tester_promotion_ciblee"

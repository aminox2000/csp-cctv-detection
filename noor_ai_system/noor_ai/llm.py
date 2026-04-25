from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional production dependency
    OpenAI = None


class InsightLLM:
    """Generate business insights from ML, CV and RAG context."""

    def __init__(self, provider: str = "offline", api_key: Optional[str] = None, model: str = "gpt-4o-mini") -> None:
        self.provider = provider
        self.model = model
        self.client = OpenAI(api_key=api_key) if OpenAI is not None and provider == "openai" and api_key else None

    def answer(self, question: str, sources: List[Dict[str, Any]]) -> str:
        context = "\n".join(f"- {source['text']}" for source in sources[:5])
        if self.client is not None:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are NOOR AI, a concise retail decision intelligence assistant."},
                    {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
                ],
            )
            return response.choices[0].message.content or ""

        if not sources:
            return "Je n'ai pas encore de base documentaire indexee. Ajoutez des documents puis reconstruisez l'index RAG."
        return f"Reponse basee sur le contexte disponible: {sources[0]['text'][:650]}"

    def explain_decision(self, payload: Dict[str, Any]) -> str:
        if self.client is not None:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Generate operational sales recommendations in French."},
                    {"role": "user", "content": str(payload)},
                ],
            )
            return response.choices[0].message.content or ""

        prediction = payload.get("prediction_summary", {})
        vision = payload.get("vision_features", {})
        context_count = len(payload.get("rag_context", []))
        avg_prediction = prediction.get("mean_prediction")
        return (
            f"Decision NOOR AI: prevision moyenne {avg_prediction:.2f} ventes. "
            f"Presence produit={vision.get('product_presence', 'inconnue')}, "
            f"couverture rayon={vision.get('shelf_coverage', 0):.2f}, "
            f"{context_count} contexte(s) documentaire(s) utilises. "
            "Priorite: ajuster stock et promotion selon la demande prevue, puis verifier la visibilite rayon."
        )

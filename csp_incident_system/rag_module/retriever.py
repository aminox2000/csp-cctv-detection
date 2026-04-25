"""Incident-focused retrieval service."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from project.config.contracts import IncidentEvent, RetrievedDocument
from project.config.settings import Settings
from project.rag_module.chunking import build_chunks
from project.rag_module.loader import KnowledgeDocument, load_corpus
from project.rag_module.vector_store import FaissVectorStore


class IncidentRetriever:
    """Retrieves similar incidents and procedures relevant to a detected event."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.vector_store = FaissVectorStore(settings)

    def build_index(self, force_rebuild: bool = False) -> None:
        """Build or rebuild the FAISS index from the knowledge base."""
        if (
            not force_rebuild
            and self.vector_store.index_path.exists()
            and self.vector_store.metadata_path.exists()
        ):
            return
        documents = load_corpus(self.settings.knowledge_base_dir)
        chunks = build_chunks(documents, self.settings.rag_chunk_size, self.settings.rag_chunk_overlap)
        self.vector_store.build(chunks)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedDocument]:
        """Retrieve context using semantic search, with keyword fallback."""
        top_k = top_k or self.settings.rag_top_k
        try:
            self.build_index()
            return self.vector_store.search(query, top_k=top_k)
        except Exception:
            documents = load_corpus(self.settings.knowledge_base_dir)
            return self._keyword_fallback(query, documents, top_k)

    def retrieve_for_incident(self, incident: IncidentEvent) -> list[RetrievedDocument]:
        """Build a focused search query from the detected incident."""
        query = (
            f"{incident.detected_class} detected at {incident.location} camera {incident.camera_id}. "
            f"Confidence {incident.confidence:.2f}. Need historical incident examples, HTF leak procedures, "
            "CSP plant response steps, and maintenance actions."
        )
        return self.retrieve(query, self.settings.rag_top_k)

    def _keyword_fallback(
        self,
        query: str,
        documents: list[KnowledgeDocument],
        top_k: int,
    ) -> list[RetrievedDocument]:
        """Simple lexical backup retrieval when embeddings are unavailable."""
        query_tokens = Counter(token.lower().strip(".,:;!?") for token in query.split())
        scored: list[tuple[int, KnowledgeDocument]] = []
        for document in documents:
            text_tokens = Counter(token.lower().strip(".,:;!?") for token in document.text.split())
            score = sum(min(count, text_tokens[token]) for token, count in query_tokens.items())
            if score > 0:
                scored.append((score, document))
        scored.sort(key=lambda item: item[0], reverse=True)

        results: list[RetrievedDocument] = []
        for score, document in scored[:top_k]:
            results.append(
                RetrievedDocument(
                    document_id=document.document_id,
                    title=document.title,
                    source_type=document.source_type,
                    chunk_text=document.text[:650],
                    similarity_score=float(score),
                    metadata=document.metadata,
                )
            )
        return results

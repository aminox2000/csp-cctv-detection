"""FAISS-backed semantic search storage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from project.config.contracts import RetrievedDocument
from project.config.settings import Settings
from project.rag_module.chunking import KnowledgeChunk

try:
    import faiss
except ImportError:  # pragma: no cover - runtime dependency
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - runtime dependency
    SentenceTransformer = None


class FaissVectorStore:
    """Persist and query embedding vectors using FAISS."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.index_path = settings.vector_store_dir / "csp_knowledge.faiss"
        self.metadata_path = settings.vector_store_dir / "csp_knowledge_chunks.json"
        self.index = None
        self.metadata: list[dict] = []
        self.model = None

    def _load_model(self) -> None:
        if self.model is None:
            if SentenceTransformer is None:
                raise ImportError("sentence-transformers is required for semantic retrieval.")
            self.model = SentenceTransformer(self.settings.rag_embedding_model)

    def _encode(self, texts: list[str]) -> np.ndarray:
        self._load_model()
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype("float32")

    def build(self, chunks: list[KnowledgeChunk]) -> None:
        """Build a FAISS index from chunked documents."""
        if faiss is None:
            raise ImportError("faiss-cpu is required for vector indexing.")
        texts = [chunk.text for chunk in chunks]
        embeddings = self._encode(texts)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.metadata = [chunk.to_dict() for chunk in chunks]
        self.save()

    def save(self) -> None:
        """Write index and metadata to disk."""
        if self.index is None:
            raise ValueError("No FAISS index has been built.")
        self.settings.vector_store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        self.metadata_path.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    def load(self) -> None:
        """Load the vector store from disk."""
        if faiss is None:
            raise ImportError("faiss-cpu is required for vector indexing.")
        if not self.index_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError("Vector store files are missing. Build the index first.")
        self.index = faiss.read_index(str(self.index_path))
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def search(self, query: str, top_k: int) -> list[RetrievedDocument]:
        """Retrieve the best matching chunks for a query."""
        if self.index is None:
            self.load()
        query_vector = self._encode([query])
        scores, indices = self.index.search(query_vector, top_k)

        retrieved_documents: list[RetrievedDocument] = []
        for score, index in zip(scores[0], indices[0], strict=False):
            if index < 0 or index >= len(self.metadata):
                continue
            chunk = self.metadata[index]
            retrieved_documents.append(
                RetrievedDocument(
                    document_id=chunk["document_id"],
                    title=chunk["title"],
                    source_type=chunk["source_type"],
                    chunk_text=chunk["text"],
                    similarity_score=float(score),
                    metadata=chunk.get("metadata", {}),
                )
            )
        return retrieved_documents


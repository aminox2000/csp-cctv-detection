from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import faiss
except Exception:  # pragma: no cover - optional production dependency
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional production dependency
    SentenceTransformer = None


class RAGStore:
    """Embeddings plus vector retrieval backed by FAISS when available."""

    def __init__(self, index_path: Path, embedding_model: str, top_k: int = 5) -> None:
        self.index_path = Path(index_path)
        self.embedding_model_name = embedding_model
        self.top_k = top_k
        self.documents: List[Dict[str, str]] = []
        self.index: Any = None
        self.embeddings: np.ndarray | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.encoder = SentenceTransformer(embedding_model) if SentenceTransformer is not None else None

    def build(self, chunks: List[Dict[str, str]]) -> None:
        self.documents = chunks
        if not chunks:
            self.embeddings = np.empty((0, 0), dtype="float32")
            return

        texts = [chunk["text"] for chunk in chunks]
        self.embeddings = self._embed(texts)
        if faiss is not None and self.encoder is not None:
            dim = self.embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(self.embeddings.astype("float32"))
        self.save()

    def retrieve(self, query: str, top_k: int | None = None) -> List[Dict[str, Any]]:
        if not self.documents:
            self.load()
        if not self.documents:
            return []

        k = top_k or self.top_k
        query_embedding = self._embed([query])
        if self.index is not None:
            scores, indices = self.index.search(query_embedding.astype("float32"), min(k, len(self.documents)))
            return [self._source_result(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if idx >= 0]

        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        order = np.argsort(scores)[::-1][:k]
        return [self._source_result(int(idx), float(scores[idx])) for idx in order]

    def save(self) -> None:
        self.index_path.mkdir(parents=True, exist_ok=True)
        payload = {
            "documents": self.documents,
            "embeddings": self.embeddings,
            "vectorizer": self.vectorizer,
            "uses_faiss": self.index is not None,
        }
        with (self.index_path / "rag_store.pkl").open("wb") as file:
            pickle.dump(payload, file)
        if faiss is not None and self.index is not None:
            faiss.write_index(self.index, str(self.index_path / "faiss.index"))

    def load(self) -> bool:
        payload_path = self.index_path / "rag_store.pkl"
        if not payload_path.exists():
            return False
        with payload_path.open("rb") as file:
            payload = pickle.load(file)
        self.documents = payload["documents"]
        self.embeddings = payload["embeddings"]
        self.vectorizer = payload.get("vectorizer")
        faiss_path = self.index_path / "faiss.index"
        if faiss is not None and faiss_path.exists():
            self.index = faiss.read_index(str(faiss_path))
        return True

    def _embed(self, texts: List[str]) -> np.ndarray:
        if self.encoder is not None:
            vectors = self.encoder.encode(texts, normalize_embeddings=True)
            return np.asarray(vectors, dtype="float32")

        if self.vectorizer is None:
            self.vectorizer = TfidfVectorizer(max_features=1024)
            vectors = self.vectorizer.fit_transform(texts)
        else:
            vectors = self.vectorizer.transform(texts)
        arr = vectors.toarray().astype("float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)

    def _source_result(self, idx: int, score: float) -> Dict[str, Any]:
        doc = self.documents[idx]
        return {"source": doc["source"], "text": doc["text"], "score": score}

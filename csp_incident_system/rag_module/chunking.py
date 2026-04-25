"""Chunking logic for semantic retrieval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from project.rag_module.loader import KnowledgeDocument


@dataclass(slots=True)
class KnowledgeChunk:
    """Chunked document stored in the vector index."""

    chunk_id: str
    document_id: str
    title: str
    source_type: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping windows by character length."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def build_chunks(documents: list[KnowledgeDocument], chunk_size: int, overlap: int) -> list[KnowledgeChunk]:
    """Convert source documents into retrieval chunks."""
    chunks: list[KnowledgeChunk] = []
    for document in documents:
        for index, piece in enumerate(chunk_text(document.text, chunk_size, overlap), start=1):
            chunk_id = f"{document.document_id}_chunk_{index:03d}"
            chunk_metadata = dict(document.metadata)
            chunk_metadata["source_path"] = document.path
            chunk_metadata["chunk_index"] = index
            chunks.append(
                KnowledgeChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    title=document.title,
                    source_type=document.source_type,
                    text=piece,
                    metadata=chunk_metadata,
                )
            )
    return chunks


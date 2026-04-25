"""Knowledge base document loading utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - runtime dependency
    PdfReader = None


@dataclass(slots=True)
class KnowledgeDocument:
    """One source document before chunking."""

    document_id: str
    title: str
    source_type: str
    text: str
    path: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_text_from_path(path: Path) -> str:
    """Read supported document types into plain text."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return json.dumps(payload, indent=2, ensure_ascii=False)
    if suffix == ".pdf":
        if PdfReader is None:
            raise ImportError("pypdf is required to ingest PDF knowledge documents.")
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return ""


def infer_source_type(path: Path) -> str:
    """Infer semantic document type from its parent folder."""
    parent_name = path.parent.name.lower()
    mapping = {
        "incident_reports": "historical_incident",
        "maintenance_manuals": "maintenance_manual",
        "procedures": "procedure",
        "safety_instructions": "safety_instruction",
        "emails": "maintenance_email",
    }
    return mapping.get(parent_name, "knowledge_document")


def load_corpus(root_dir: str | Path) -> list[KnowledgeDocument]:
    """Load all supported knowledge documents from disk."""
    root = Path(root_dir)
    documents: list[KnowledgeDocument] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md", ".json", ".pdf"}:
            continue
        text = read_text_from_path(path)
        if not text.strip():
            continue
        documents.append(
            KnowledgeDocument(
                document_id=path.stem,
                title=path.stem.replace("_", " ").title(),
                source_type=infer_source_type(path),
                text=text,
                path=str(path.resolve()),
                metadata={"relative_path": str(path.relative_to(root))},
            )
        )
    return documents

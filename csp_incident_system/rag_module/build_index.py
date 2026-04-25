"""Command line helper to build the FAISS knowledge index."""

from __future__ import annotations

from project.config.settings import get_settings
from project.rag_module.retriever import IncidentRetriever


def main() -> None:
    settings = get_settings()
    retriever = IncidentRetriever(settings)
    retriever.build_index(force_rebuild=True)
    print(settings.vector_store_dir.resolve())


if __name__ == "__main__":
    main()


"""Dependency providers for FastAPI."""

from __future__ import annotations

from functools import lru_cache

from project.config.logging_config import setup_logging
from project.config.settings import Settings, get_settings
from project.pipeline import IncidentResponsePipeline


@lru_cache(maxsize=1)
def get_pipeline() -> IncidentResponsePipeline:
    """Create the shared application pipeline once per process."""
    settings: Settings = get_settings()
    setup_logging(settings.log_level)
    return IncidentResponsePipeline(settings)


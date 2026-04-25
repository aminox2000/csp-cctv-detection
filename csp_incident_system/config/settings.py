"""Environment-aware settings for the CSP incident platform."""

from __future__ import annotations

import os
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    def load_dotenv(*_args, **_kwargs) -> bool:  # type: ignore[misc]
        return False

from project.config.contracts import utc_now_iso


def _to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    """Project configuration with sane defaults for a PFE/demo environment."""

    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    environment: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    plant_name: str = field(default_factory=lambda: os.getenv("PLANT_NAME", "NOOR-inspired CSP Plant"))
    default_camera_id: str = field(default_factory=lambda: os.getenv("DEFAULT_CAMERA_ID", "CAM-HTF-07"))
    default_location: str = field(default_factory=lambda: os.getenv("DEFAULT_LOCATION", "HTF pipe corridor B-12"))
    yolo_model_name: str = field(default_factory=lambda: os.getenv("YOLO_MODEL_NAME", "yolov8n.pt"))
    detector_weights_path: str = field(default_factory=lambda: os.getenv("DETECTOR_WEIGHTS_PATH", ""))
    detector_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("DETECTOR_CONFIDENCE_THRESHOLD", "0.35"))
    )
    detector_iou_threshold: float = field(default_factory=lambda: float(os.getenv("DETECTOR_IOU_THRESHOLD", "0.45")))
    persistence_frames: int = field(default_factory=lambda: int(os.getenv("INCIDENT_PERSISTENCE_FRAMES", "3")))
    frame_stride: int = field(default_factory=lambda: int(os.getenv("FRAME_STRIDE", "4")))
    max_frames: int = field(default_factory=lambda: int(os.getenv("MAX_FRAMES", "0")))
    rag_embedding_model: str = field(
        default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    rag_chunk_size: int = field(default_factory=lambda: int(os.getenv("RAG_CHUNK_SIZE", "420")))
    rag_chunk_overlap: int = field(default_factory=lambda: int(os.getenv("RAG_CHUNK_OVERLAP", "80")))
    rag_top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "4")))
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    smtp_server: str | None = field(default_factory=lambda: os.getenv("SMTP_SERVER"))
    smtp_port: int = field(default_factory=lambda: int(os.getenv("SMTP_PORT", "587")))
    smtp_username: str | None = field(default_factory=lambda: os.getenv("SMTP_USERNAME"))
    smtp_password: str | None = field(default_factory=lambda: os.getenv("SMTP_PASSWORD"))
    smtp_sender: str = field(default_factory=lambda: os.getenv("SMTP_SENDER", "no-reply@csp-plant.local"))
    default_email_recipients: list[str] = field(
        default_factory=lambda: [item.strip() for item in os.getenv("DEFAULT_EMAIL_RECIPIENTS", "ops@plant.local").split(",")]
    )
    save_annotated_video: bool = field(default_factory=lambda: _to_bool(os.getenv("SAVE_ANNOTATED_VIDEO"), True))
    allow_heuristic_detector: bool = field(default_factory=lambda: _to_bool(os.getenv("ALLOW_HEURISTIC_DETECTOR"), True))
    allow_template_llm_fallback: bool = field(default_factory=lambda: _to_bool(os.getenv("ALLOW_TEMPLATE_LLM"), True))
    incident_classes: list[str] = field(default_factory=lambda: ["fire", "smoke", "vapor_leak"])
    nuisance_classes: list[str] = field(default_factory=lambda: ["dust", "shadow", "steam", "weather_glare"])
    all_detection_classes: list[str] = field(
        default_factory=lambda: ["fire", "smoke", "vapor_leak", "dust", "shadow", "steam", "weather_glare"]
    )
    data_dir: Path = field(init=False)
    dataset_dir: Path = field(init=False)
    knowledge_base_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    report_output_dir: Path = field(init=False)
    vector_store_dir: Path = field(init=False)
    sample_inputs_dir: Path = field(init=False)
    plant_profile_yaml_path: Path = field(init=False)
    plant_profile_json_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data_dir = self.root_dir / "data"
        self.dataset_dir = self.data_dir / "dataset"
        self.knowledge_base_dir = self.data_dir / "knowledge_base"
        self.models_dir = self.root_dir / "models"
        self.report_output_dir = self.root_dir / "reports" / "generated"
        self.vector_store_dir = self.models_dir / "vector_store"
        self.sample_inputs_dir = self.data_dir / "sample_inputs"
        self.plant_profile_yaml_path = self.root_dir / "config" / "plant_profile.yaml"
        self.plant_profile_json_path = self.root_dir / "config" / "plant_profile.json"

        self.report_output_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)

    @property
    def detector_weights(self) -> Path | None:
        if not self.detector_weights_path:
            return None
        return (self.root_dir / self.detector_weights_path).resolve()

    def load_plant_profile(self) -> dict[str, Any]:
        """Load plant-specific camera and zone metadata."""
        if self.plant_profile_json_path.exists():
            return json.loads(self.plant_profile_json_path.read_text(encoding="utf-8"))
        if self.plant_profile_yaml_path.exists():
            try:
                import yaml  # local optional import
            except ImportError:
                return {}
            with self.plant_profile_yaml_path.open("r", encoding="utf-8") as file:
                return yaml.safe_load(file) or {}
        return {}

    def camera_location(self, camera_id: str) -> str:
        """Resolve a camera identifier to a plant location string."""
        profile = self.load_plant_profile()
        cameras = profile.get("cameras", {})
        camera_data = cameras.get(camera_id, {})
        return camera_data.get("zone", self.default_location)

    def report_prefix(self) -> str:
        return utc_now_iso().replace(":", "-")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings from .env only once."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    return Settings()

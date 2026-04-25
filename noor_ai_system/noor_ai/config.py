from functools import lru_cache
import os
from pathlib import Path
from typing import Optional

try:
    from pydantic import Field
    from pydantic_settings import BaseSettings, SettingsConfigDict
except Exception:  # pragma: no cover - supports training before API deps are installed
    Field = None
    BaseSettings = object
    SettingsConfigDict = None


class Settings(BaseSettings):
    """Runtime configuration for NOOR AI."""

    if SettingsConfigDict is not None:
        model_config = SettingsConfigDict(env_file=".env", env_prefix="NOOR_", extra="ignore")

    app_name: str = "NOOR AI"
    data_dir: Path = Field(default=Path("data")) if Field else Path("data")
    artifacts_dir: Path = Field(default=Path("artifacts")) if Field else Path("artifacts")
    sales_csv: Path = Field(default=Path("sales_data.csv")) if Field else Path("sales_data.csv")
    documents_dir: Path = Field(default=Path("data/documents")) if Field else Path("data/documents")
    images_dir: Path = Field(default=Path("data/images")) if Field else Path("data/images")
    rag_index_path: Path = Field(default=Path("artifacts/rag_index")) if Field else Path("artifacts/rag_index")
    sales_model_path: Path = Field(default=Path("artifacts/sales_model.joblib")) if Field else Path("artifacts/sales_model.joblib")
    lstm_model_path: Path = Field(default=Path("artifacts/lstm_sales_model.pt")) if Field else Path("artifacts/lstm_sales_model.pt")
    llm_provider: str = "offline"
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    yolo_model: str = "yolov8n.pt"
    top_k: int = 5

    if SettingsConfigDict is None:
        def __init__(self) -> None:
            self.app_name = os.getenv("NOOR_APP_NAME", self.app_name)
            self.data_dir = Path(os.getenv("NOOR_DATA_DIR", str(self.data_dir)))
            self.artifacts_dir = Path(os.getenv("NOOR_ARTIFACTS_DIR", str(self.artifacts_dir)))
            self.sales_csv = Path(os.getenv("NOOR_SALES_CSV", str(self.sales_csv)))
            self.documents_dir = Path(os.getenv("NOOR_DOCUMENTS_DIR", str(self.documents_dir)))
            self.images_dir = Path(os.getenv("NOOR_IMAGES_DIR", str(self.images_dir)))
            self.rag_index_path = Path(os.getenv("NOOR_RAG_INDEX_PATH", str(self.rag_index_path)))
            self.sales_model_path = Path(os.getenv("NOOR_SALES_MODEL_PATH", str(self.sales_model_path)))
            self.lstm_model_path = Path(os.getenv("NOOR_LSTM_MODEL_PATH", str(self.lstm_model_path)))
            self.llm_provider = os.getenv("NOOR_LLM_PROVIDER", self.llm_provider)
            self.openai_api_key = os.getenv("NOOR_OPENAI_API_KEY", self.openai_api_key or "") or None
            self.openai_model = os.getenv("NOOR_OPENAI_MODEL", self.openai_model)
            self.embedding_provider = os.getenv("NOOR_EMBEDDING_PROVIDER", self.embedding_provider)
            self.embedding_model = os.getenv("NOOR_EMBEDDING_MODEL", self.embedding_model)
            self.yolo_model = os.getenv("NOOR_YOLO_MODEL", self.yolo_model)
            self.top_k = int(os.getenv("NOOR_TOP_K", str(self.top_k)))

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings

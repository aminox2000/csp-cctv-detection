from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SalesRecord(BaseModel):
    date: str
    produit: str
    prix: float
    promotions: float = 0.0
    stock: float
    region: str = "Global"


class PredictionRequest(BaseModel):
    records: List[SalesRecord]
    include_decision: bool = True


class PredictionResponse(BaseModel):
    predictions: List[float]
    model: str
    metrics: Dict[str, float] = Field(default_factory=dict)
    decision: Optional[Dict[str, Any]] = None


class ImageAnalysisResponse(BaseModel):
    objects: List[Dict[str, Any]]
    features: Dict[str, Any]
    recommendations: List[str]


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    include_decision: bool = True


class AskResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    decision: Optional[Dict[str, Any]] = None

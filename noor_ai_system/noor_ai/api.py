from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile

from noor_ai.config import get_settings
from noor_ai.data_pipeline import DataPipeline
from noor_ai.fusion import NoorDecisionEngine
from noor_ai.llm import InsightLLM
from noor_ai.rag import RAGStore
from noor_ai.sales_prediction import SalesPredictor
from noor_ai.schemas import AskRequest, AskResponse, ImageAnalysisResponse, PredictionRequest, PredictionResponse
from noor_ai.vision import ProductVisionAnalyzer


settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0")

pipeline = DataPipeline(settings.sales_csv, settings.images_dir, settings.documents_dir)
sales_predictor = SalesPredictor(settings.artifacts_dir)
vision_analyzer = ProductVisionAnalyzer(settings.yolo_model)
rag_store = RAGStore(settings.rag_index_path, settings.embedding_model, settings.top_k)
llm = InsightLLM(settings.llm_provider, settings.openai_api_key, settings.openai_model)
decision_engine = NoorDecisionEngine(llm)


@app.on_event("startup")
def startup() -> None:
    settings.ensure_dirs()
    sales_predictor.load()
    rag_store.load()


@app.post("/train", summary="Train sales models and rebuild RAG index")
def train_pipeline() -> Dict[str, Any]:
    try:
        sales_df = pipeline.prepare_sales()
        metrics = sales_predictor.train(sales_df)
        documents = pipeline.load_documents()
        chunks = pipeline.chunk_documents(documents)
        rag_store.build(chunks)
        return {"status": "ok", "metrics": metrics, "rag_chunks": len(chunks)}
    except Exception as exc:  # pragma: no cover - API boundary
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        records = pd.DataFrame([record.model_dump() for record in request.records])
        predictions = sales_predictor.predict(records).astype(float).tolist()
        decision = decision_engine.combine(predictions=predictions) if request.include_decision else None
        return PredictionResponse(
            predictions=predictions,
            model=sales_predictor.best_result.name if sales_predictor.best_result else "loaded_model",
            metrics=sales_predictor.metrics,
            decision=decision,
        )
    except Exception as exc:  # pragma: no cover - API boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analyze-image", response_model=ImageAnalysisResponse)
def analyze_image(file: UploadFile = File(...)) -> ImageAnalysisResponse:
    suffix = Path(file.filename or "image.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        analysis = vision_analyzer.analyze(tmp_path)
        recommendations = vision_analyzer.recommendations(analysis["features"])
        return ImageAnalysisResponse(objects=analysis["objects"], features=analysis["features"], recommendations=recommendations)
    except Exception as exc:  # pragma: no cover - API boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        sources: List[Dict[str, Any]] = rag_store.retrieve(request.question, request.top_k)
        answer = llm.answer(request.question, sources)
        decision = decision_engine.combine(rag_context=sources) if request.include_decision else None
        return AskResponse(answer=answer, sources=sources, decision=decision)
    except Exception as exc:  # pragma: no cover - API boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "sales_model_loaded": sales_predictor.pipeline is not None,
        "rag_loaded": bool(rag_store.documents),
        "vision_backend": "yolov8" if vision_analyzer.model is not None else "fallback",
    }

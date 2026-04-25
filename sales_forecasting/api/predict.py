from pathlib import Path
import json
import sys

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from vercel_sales_service import predict_sales_row


app = FastAPI(title="Sales Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def healthcheck():
    return {"status": "ok", "message": "Sales prediction endpoint is ready."}


@app.post("/")
async def predict_csv(file: UploadFile = File(...), payload: str = Form(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Le fichier doit etre au format CSV.")

    try:
        content = await file.read()
        df = pd.read_csv(pd.io.common.BytesIO(content))
        row_payload = json.loads(payload)
        return predict_sales_row(df, row_payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Le payload de prediction est invalide.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prediction: {exc}") from exc

# NOOR AI

NOOR AI is a modular Python system for real-time commercial decision support:

- sales prediction with XGBoost or a scikit-learn gradient boosting fallback
- LSTM time-series forecasting with PyTorch when installed
- YOLOv8 product image analysis with a safe fallback if Ultralytics is unavailable
- RAG over business documents using sentence-transformers plus FAISS, or TF-IDF fallback
- LLM insight generation through OpenAI, or deterministic offline explanations
- FastAPI endpoints and a Streamlit dashboard

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\train_noor_ai.py
uvicorn noor_ai.api:app --reload
```

Dashboard:

```powershell
streamlit run noor_ai\dashboard.py
```

## Environment

Create a `.env` file when using OpenAI:

```text
NOOR_LLM_PROVIDER=openai
NOOR_OPENAI_API_KEY=your_key
NOOR_OPENAI_MODEL=gpt-4o-mini
```

## API

Train and rebuild indexes:

```http
POST /train
```

Predict sales:

```http
POST /predict
{
  "records": [
    {
      "date": "2026-05-01",
      "produit": "Produit_A",
      "prix": 19.99,
      "promotions": 10,
      "stock": 120,
      "region": "Nord"
    }
  ]
}
```

Analyze a product image:

```http
POST /analyze-image
Content-Type: multipart/form-data
file=<image>
```

Ask business questions:

```http
POST /ask
{
  "question": "Quelles actions recommander pour une baisse des ventes ?",
  "top_k": 5
}
```

## Data layout

The default sales file is `sales_data.csv` and must include:

```text
date, produit, prix, promotions, stock, region, ventes
```

Optional files:

- `data/images`: product images
- `data/documents`: `.txt`, `.md`, `.csv` documents for RAG
- `artifacts`: trained models and vector indexes

## Production notes

- Run `/train` from a scheduled job for continuous updates.
- Track `mae`, `rmse`, prediction bias and drift with `noor_ai.monitoring`.
- Use a managed vector DB such as Pinecone by replacing `RAGStore` while keeping the retrieval interface.
- Use the OpenAI provider for higher-quality recommendations; offline mode keeps local tests deterministic.

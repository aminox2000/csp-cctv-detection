from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.analyze import app as analyze_app
from api.predict import app as predict_app


app = FastAPI(title="Local Vercel Preview")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/api/analyze", analyze_app)
app.mount("/api/predict", predict_app)


@app.get("/")
def root():
    return {"status": "ok", "message": "Local Vercel preview is running."}

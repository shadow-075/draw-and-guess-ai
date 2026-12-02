"""FastAPI service.  Run from the repository root:

    uvicorn backend.app.main:app --reload --port 8000

Environment variables (all optional)
    DNG_MODEL_PATH       path to the .pt checkpoint        (default models/cnn.pt)
    DNG_ALLOWED_ORIGINS  comma separated CORS origins      (default "*")
    DNG_TORCH_THREADS    CPU threads used by PyTorch       (default 1)
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.schemas import PredictRequest, PredictResponse
from sketchml.config import MODELS_DIR, ROOT
from sketchml.inference import load_predictor

log = logging.getLogger("drawguess")
logging.basicConfig(level=logging.INFO)

MODEL_PATH = Path(os.getenv("DNG_MODEL_PATH", MODELS_DIR / "cnn.pt"))
state: dict = {"predictor": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The model is loaded ONCE at start-up. It is never trained here.
    torch.set_num_threads(int(os.getenv("DNG_TORCH_THREADS", "1")))
    try:
        state["predictor"] = load_predictor(MODEL_PATH)
        # warm-up so the first real request is not slow
        state["predictor"].predict([[[0.0, 0.0], [1.0, 1.0]]], 1)
        log.info("Loaded %s model with %d classes from %s", state["predictor"].arch,
                 len(state["predictor"].classes), MODEL_PATH)
    except Exception as e:  # keep serving /health so the problem is visible in the UI
        state["error"] = str(e)
        log.error("Model could not be loaded: %s", e)
    yield


app = FastAPI(title="Draw & Guess AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("DNG_ALLOWED_ORIGINS", "*").split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_predictor():
    if state["predictor"] is None:
        raise HTTPException(503, detail=f"Model not loaded: {state['error']}")
    return state["predictor"]


@app.get("/health")
def health():
    p = state["predictor"]
    return {"status": "ok" if p else "model_not_loaded", "model_loaded": p is not None,
            "model": p.arch if p else None, "num_classes": len(p.classes) if p else 0,
            "error": state["error"]}


@app.get("/classes")
def classes():
    return {"classes": get_predictor().classes}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Strokes in -> top-k class probabilities out.  (Plain `def`: FastAPI runs it in a
    worker thread, so the CPU-bound forward pass does not block the event loop.)"""
    predictor = get_predictor()
    t0 = time.perf_counter()
    preds = predictor.predict(req.strokes, req.top_k)
    return {"predictions": preds, "num_strokes": len(req.strokes), "model": predictor.arch,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


# Optional single-service deployment: if the React app was built (frontend/dist),
# serve it from the same server. Registered LAST so it cannot shadow the API routes.
DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {"app": "Draw & Guess AI API", "docs": "/docs", "health": "/health"}

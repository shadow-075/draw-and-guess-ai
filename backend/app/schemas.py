"""Request/response models. Pydantic validates input BEFORE it reaches the model,
which protects a small free-tier server from oversized or malformed payloads."""
from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator

MAX_STROKES = 100
MAX_POINTS = 6000


class PredictRequest(BaseModel):
    # strokes -> points -> [x, y]; any coordinate system (the server re-normalises)
    strokes: list[list[list[float]]] = Field(..., description="list of strokes; each stroke is a list of [x, y]")
    top_k: int = Field(5, ge=1, le=10)

    @field_validator("strokes")
    @classmethod
    def check_strokes(cls, v):
        if not v:
            raise ValueError("strokes must contain at least one stroke")
        if len(v) > MAX_STROKES:
            raise ValueError(f"at most {MAX_STROKES} strokes are accepted")
        total = 0
        for s in v:
            total += len(s)
            for p in s:
                if len(p) < 2 or not all(math.isfinite(c) for c in p[:2]):
                    raise ValueError("every point must be [x, y] with finite numbers")
        if total == 0:
            raise ValueError("strokes contain no points")
        if total > MAX_POINTS:
            raise ValueError(f"at most {MAX_POINTS} points are accepted")
        return v


class Prediction(BaseModel):
    label: str
    confidence: float


class PredictResponse(BaseModel):
    predictions: list[Prediction]
    num_strokes: int
    latency_ms: float
    model: str

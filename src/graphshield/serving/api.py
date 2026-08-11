from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graphshield.serving.predictor import Predictor

PROJECT_ROOT = Path(os.getenv("GRAPHSHIELD_ROOT", Path(__file__).resolve().parents[3]))
FAST_MODEL = Path(os.getenv("GRAPHSHIELD_FAST_MODEL", PROJECT_ROOT / "models" / "fast_path.joblib"))
GRAPH_MODEL = Path(os.getenv("GRAPHSHIELD_GRAPH_MODEL", PROJECT_ROOT / "models" / "graph_enriched_path.joblib"))
DB_PATH = Path(os.getenv("GRAPHSHIELD_DB", PROJECT_ROOT / "artifacts" / "predictions.db"))

app = FastAPI(title="GraphShield AML API", version="0.1.0")
_predictors: dict[str, Predictor] = {}


class ScoreRequest(BaseModel):
    request_id: str | None = None
    features: dict[str, float] = Field(min_length=1)


class ScoreResponse(BaseModel):
    request_id: str
    model_name: str
    risk_score: float
    threshold: float
    decision: Literal["allow", "review"]
    created_at: str


def get_predictor(path_type: str) -> Predictor:
    if path_type not in _predictors:
        model_path = FAST_MODEL if path_type == "fast" else GRAPH_MODEL
        if not model_path.exists():
            raise RuntimeError(f"Model artifact not found: {model_path}. Run scripts/run_all.py first.")
        _predictors[path_type] = Predictor(model_path, DB_PATH)
    return _predictors[path_type]


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "fast_model_exists": FAST_MODEL.exists(), "graph_model_exists": GRAPH_MODEL.exists()}


@app.get("/v1/model-info/{path_type}")
def model_info(path_type: Literal["fast", "graph"]) -> dict[str, object]:
    predictor = get_predictor(path_type)
    return {"path_type": path_type, "model_name": predictor.bundle["model_name"], "feature_columns": predictor.feature_columns,
            "threshold": predictor.bundle["threshold"]}


@app.post("/v1/score/{path_type}", response_model=ScoreResponse)
def score(path_type: Literal["fast", "graph"], request: ScoreRequest) -> dict[str, object]:
    try:
        predictor = get_predictor(path_type)
        return predictor.score(request.request_id or str(uuid.uuid4()), request.features)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

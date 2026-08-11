from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from graphshield.evaluation.metrics import apply_platt_scaler


class Predictor:
    def __init__(self, model_path: str | Path, db_path: str | Path) -> None:
        self.bundle = joblib.load(model_path)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_db()

    @property
    def feature_columns(self) -> list[str]:
        return list(self.bundle["feature_columns"])

    def _initialize_db(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    decision TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def score(self, request_id: str, features: dict[str, float]) -> dict[str, Any]:
        missing = [column for column in self.feature_columns if column not in features]
        extras = [column for column in features if column not in self.feature_columns]
        if missing:
            raise ValueError(f"Missing features: {missing[:10]}")
        if extras:
            raise ValueError(f"Unexpected features: {extras[:10]}")
        row = np.asarray([[float(features[column]) for column in self.feature_columns]], dtype=np.float32)
        raw = self.bundle["model"].predict_proba(row)[:, 1]
        score = float(apply_platt_scaler(self.bundle["calibrator"], raw)[0])
        threshold = float(self.bundle["threshold"])
        decision = "review" if score >= threshold else "allow"
        created_at = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "INSERT INTO predictions(request_id, model_name, risk_score, decision, created_at) VALUES (?, ?, ?, ?, ?)",
                (request_id, self.bundle["model_name"], score, decision, created_at),
            )
        return {
            "request_id": request_id,
            "model_name": self.bundle["model_name"],
            "risk_score": score,
            "threshold": threshold,
            "decision": decision,
            "created_at": created_at,
        }

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


@dataclass
class ModelSpec:
    name: str
    estimator: object


def build_tabular_models(scale_pos_weight: float, seed: int = 42) -> list[ModelSpec]:
    return [
        ModelSpec(
            "logistic_regression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=800,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
        ),
        ModelSpec(
            "random_forest",
            RandomForestClassifier(
                n_estimators=180,
                max_depth=12,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
        ModelSpec(
            "xgboost",
            XGBClassifier(
                n_estimators=220,
                max_depth=5,
                learning_rate=0.045,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                min_child_weight=2,
                scale_pos_weight=float(scale_pos_weight),
                objective="binary:logistic",
                eval_metric="aucpr",
                random_state=seed,
                n_jobs=4,
            ),
        ),
    ]


def class_weight_ratio(y: np.ndarray) -> float:
    positives = max(int(np.sum(y == 1)), 1)
    negatives = max(int(np.sum(y == 0)), 1)
    return negatives / positives

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    if len(y_true) == 0:
        return 0.0
    k = min(k, len(y_true))
    top = np.argsort(-y_prob)[:k]
    return float(np.mean(y_true[top]))


def evaluate_binary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    k: int = 100,
    false_negative_cost: float = 20.0,
    false_positive_cost: float = 1.0,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "precision_at_k": precision_at_k(y_true, y_prob, k),
        "threshold": float(threshold),
        "expected_cost": float(false_negative_cost * fn + false_positive_cost * fp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "support": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
    }


def choose_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    false_negative_cost: float = 20.0,
    false_positive_cost: float = 1.0,
) -> float:
    best_threshold = 0.5
    best_cost = float("inf")
    for threshold in np.linspace(0.02, 0.98, 97):
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cost = false_negative_cost * fn + false_positive_cost * fp
        if cost < best_cost:
            best_cost = float(cost)
            best_threshold = float(threshold)
    return best_threshold


def fit_platt_scaler(y_true: np.ndarray, y_prob: np.ndarray):
    from sklearn.linear_model import LogisticRegression

    eps = 1e-6
    logits = np.log(np.clip(y_prob, eps, 1 - eps) / np.clip(1 - y_prob, eps, 1 - eps)).reshape(-1, 1)
    model = LogisticRegression(random_state=42)
    model.fit(logits, y_true)
    return model


def apply_platt_scaler(model, y_prob: np.ndarray) -> np.ndarray:
    eps = 1e-6
    logits = np.log(np.clip(y_prob, eps, 1 - eps) / np.clip(1 - y_prob, eps, 1 - eps)).reshape(-1, 1)
    return model.predict_proba(logits)[:, 1]

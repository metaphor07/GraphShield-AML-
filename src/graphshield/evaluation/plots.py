from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, ConfusionMatrixDisplay


def plot_temporal_labels(nodes: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grouped = nodes[nodes["label"] >= 0].groupby(["time_step", "label"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    grouped.plot(ax=ax)
    ax.set_title("Labelled transactions over time")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Count")
    ax.legend(["Licit", "Illicit"])
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_model_comparison(results: Mapping[str, dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(results)
    values = [results[n]["test"]["average_precision"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(names, values)
    ax.set_ylabel("Test average precision (PR-AUC)")
    ax.set_title("Temporal test performance")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_pr_curves(y_true: np.ndarray, probabilities: Mapping[str, np.ndarray], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, probs in probabilities.items():
        PrecisionRecallDisplay.from_predictions(y_true, probs, name=name, ax=ax)
    ax.set_title("Precision–recall curves on temporal test split")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, (y_prob >= threshold).astype(int), ax=ax)
    ax.set_title("Champion confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

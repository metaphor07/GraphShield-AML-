from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LABEL_MAP = {"1": 1, "2": 0, "unknown": -1}


def load_elliptic(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the three official Elliptic CSV files.

    The feature file has no header. Its first two columns are transaction ID and
    time step; every remaining column is kept anonymous.
    """
    data_dir = Path(data_dir)
    feature_path = data_dir / "elliptic_txs_features.csv"
    class_path = data_dir / "elliptic_txs_classes.csv"
    edge_path = data_dir / "elliptic_txs_edgelist.csv"
    missing = [str(p) for p in (feature_path, class_path, edge_path) if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing official Elliptic files:\n" + "\n".join(missing))

    raw_features = pd.read_csv(feature_path, header=None)
    if raw_features.shape[1] < 3:
        raise ValueError("Feature CSV must contain transaction ID, time step and features")
    feature_cols = [f"feature_{i:03d}" for i in range(1, raw_features.shape[1] - 1)]
    raw_features.columns = ["transaction_id", "time_step", *feature_cols]

    labels = pd.read_csv(class_path, dtype={"class": str}).rename(columns={"txId": "transaction_id"})
    if not {"transaction_id", "class"}.issubset(labels.columns):
        raise ValueError("Class CSV must contain txId and class columns")
    labels["label"] = labels["class"].astype(str).str.strip().map(LABEL_MAP)
    if labels["label"].isna().any():
        bad = labels.loc[labels["label"].isna(), "class"].unique().tolist()
        raise ValueError(f"Unexpected label values: {bad}")

    nodes = raw_features.merge(
        labels[["transaction_id", "class", "label"]],
        on="transaction_id",
        how="left",
        validate="one_to_one",
    )
    edges = pd.read_csv(edge_path).rename(
        columns={"txId1": "source_transaction_id", "txId2": "target_transaction_id"}
    )
    required = {"source_transaction_id", "target_transaction_id"}
    if not required.issubset(edges.columns):
        raise ValueError(f"Edge CSV must contain {required}")
    return nodes, edges


def validate_data(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict[str, Any]:
    feature_cols = [c for c in nodes.columns if c.startswith("feature_")]
    node_ids = set(nodes["transaction_id"].tolist())
    arr = nodes[feature_cols].to_numpy(dtype=np.float64, copy=False)
    report: dict[str, Any] = {
        "node_count": int(len(nodes)),
        "edge_count": int(len(edges)),
        "feature_count": int(len(feature_cols)),
        "time_step_min": int(nodes["time_step"].min()),
        "time_step_max": int(nodes["time_step"].max()),
        "number_of_time_steps": int(nodes["time_step"].nunique()),
        "label_counts": {str(k): int(v) for k, v in nodes["label"].value_counts(dropna=False).items()},
        "duplicate_transaction_ids": int(nodes["transaction_id"].duplicated().sum()),
        "missing_labels_after_join": int(nodes["label"].isna().sum()),
        "missing_feature_values": int(nodes[feature_cols].isna().sum().sum()),
        "infinite_feature_values": int(np.isinf(arr).sum()),
        "duplicate_edges": int(edges.duplicated().sum()),
        "self_loops": int((edges["source_transaction_id"] == edges["target_transaction_id"]).sum()),
        "edges_with_missing_source": int((~edges["source_transaction_id"].isin(node_ids)).sum()),
        "edges_with_missing_target": int((~edges["target_transaction_id"].isin(node_ids)).sum()),
    }
    report["is_valid"] = all(
        report[key] == 0
        for key in [
            "duplicate_transaction_ids",
            "missing_labels_after_join",
            "missing_feature_values",
            "infinite_feature_values",
            "edges_with_missing_source",
            "edges_with_missing_target",
        ]
    )
    return report


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

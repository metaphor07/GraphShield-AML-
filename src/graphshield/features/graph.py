from __future__ import annotations

import numpy as np
import pandas as pd


def _mapped_edges(nodes: pd.DataFrame, edges: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    id_to_idx = {int(tx): i for i, tx in enumerate(nodes["transaction_id"].to_numpy())}
    src = edges["source_transaction_id"].map(id_to_idx)
    dst = edges["target_transaction_id"].map(id_to_idx)
    valid = src.notna() & dst.notna()
    return (
        src[valid].astype(np.int64).to_numpy(),
        dst[valid].astype(np.int64).to_numpy(),
    )


def build_graph_features(nodes: pd.DataFrame, edges: pd.DataFrame, train_end: int = 30) -> pd.DataFrame:
    """Build point-in-time-safe graph features from incoming historical context.

    Important: outgoing degree is intentionally excluded because future outgoing
    transactions may not be known when the current transaction is scored.
    """
    src_idx, dst_idx = _mapped_edges(nodes, edges)
    labels = nodes["label"].to_numpy()
    times = nodes["time_step"].to_numpy()

    # Only retain edges that do not travel backward in time.
    causal = times[src_idx] <= times[dst_idx]
    src_idx = src_idx[causal]
    dst_idx = dst_idx[causal]

    n = len(nodes)
    incoming_degree = np.bincount(dst_idx, minlength=n).astype(np.float32)

    # Strictly use labels from the training period for label-derived graph features.
    historical_label_edge = (times[src_idx] <= train_end) & (labels[src_idx] >= 0)
    hist_src = src_idx[historical_label_edge]
    hist_dst = dst_idx[historical_label_edge]

    illicit_count = np.bincount(hist_dst[labels[hist_src] == 1], minlength=n).astype(np.float32)
    licit_count = np.bincount(hist_dst[labels[hist_src] == 0], minlength=n).astype(np.float32)
    known_count = illicit_count + licit_count
    illicit_ratio = illicit_count / np.maximum(known_count, 1.0)

    return pd.DataFrame(
        {
            "graph_prior_in_degree": np.log1p(incoming_degree),
            "graph_prior_known_neighbors": np.log1p(known_count),
            "graph_prior_illicit_neighbors": np.log1p(illicit_count),
            "graph_prior_illicit_ratio": illicit_ratio,
        },
        index=nodes.index,
    )


def build_edge_index(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    undirected: bool = False,
    causal: bool = True,
) -> np.ndarray:
    """Create a GraphSAGE edge index.

    By default, direction is preserved and backward-in-time edges are removed so
    a node cannot receive messages from a future successor during training or inference.
    """
    src_idx, dst_idx = _mapped_edges(nodes, edges)

    if causal:
        times = nodes["time_step"].to_numpy()
        keep = times[src_idx] <= times[dst_idx]
        src_idx = src_idx[keep]
        dst_idx = dst_idx[keep]

    edge_index = np.vstack([src_idx, dst_idx])
    if undirected:
        edge_index = np.concatenate([edge_index, edge_index[::-1]], axis=1)
    return edge_index

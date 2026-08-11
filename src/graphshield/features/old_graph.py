from __future__ import annotations

import numpy as np
import pandas as pd


def build_graph_features(nodes: pd.DataFrame, edges: pd.DataFrame, train_end: int = 30) -> pd.DataFrame:
    """Build leakage-conscious topology and prior-labelled-neighbour features."""
    id_to_idx = {int(tx): i for i, tx in enumerate(nodes["transaction_id"].to_numpy())}
    src = edges["source_transaction_id"].map(id_to_idx)
    dst = edges["target_transaction_id"].map(id_to_idx)
    valid = src.notna() & dst.notna()
    src_idx = src[valid].astype(np.int64).to_numpy()
    dst_idx = dst[valid].astype(np.int64).to_numpy()

    n = len(nodes)
    in_degree = np.bincount(dst_idx, minlength=n).astype(np.float32)
    out_degree = np.bincount(src_idx, minlength=n).astype(np.float32)
    labels = nodes["label"].to_numpy()
    times = nodes["time_step"].to_numpy()

    prior = (times[src_idx] < times[dst_idx]) & (times[src_idx] <= train_end) & (labels[src_idx] >= 0)
    psrc, pdst = src_idx[prior], dst_idx[prior]
    illicit_count = np.bincount(pdst[labels[psrc] == 1], minlength=n).astype(np.float32)
    licit_count = np.bincount(pdst[labels[psrc] == 0], minlength=n).astype(np.float32)
    known_count = illicit_count + licit_count
    illicit_ratio = illicit_count / np.maximum(known_count, 1.0)

    return pd.DataFrame(
        {
            "graph_in_degree": np.log1p(in_degree),
            "graph_out_degree": np.log1p(out_degree),
            "graph_total_degree": np.log1p(in_degree + out_degree),
            "graph_prior_known_neighbors": np.log1p(known_count),
            "graph_prior_illicit_neighbors": np.log1p(illicit_count),
            "graph_prior_illicit_ratio": illicit_ratio,
        },
        index=nodes.index,
    )


def build_edge_index(nodes: pd.DataFrame, edges: pd.DataFrame, undirected: bool = True) -> np.ndarray:
    id_to_idx = {int(tx): i for i, tx in enumerate(nodes["transaction_id"].to_numpy())}
    src = edges["source_transaction_id"].map(id_to_idx)
    dst = edges["target_transaction_id"].map(id_to_idx)
    valid = src.notna() & dst.notna()
    edge_index = np.vstack(
        [src[valid].astype(np.int64).to_numpy(), dst[valid].astype(np.int64).to_numpy()]
    )
    if undirected:
        edge_index = np.concatenate([edge_index, edge_index[::-1]], axis=1)
    return edge_index

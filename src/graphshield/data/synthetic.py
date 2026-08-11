from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticConfig:
    n_nodes: int = 6000
    n_features: int = 24
    seed: int = 42


def generate_verification_dataset(config: SyntheticConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a deterministic temporal graph used only for pipeline verification.

    It intentionally mimics class imbalance, unknown labels, temporal drift and
    fraud-ring homophily. Metrics produced on it are never presented as Elliptic
    benchmark results.
    """
    rng = np.random.default_rng(config.seed)
    n = config.n_nodes
    transaction_id = np.arange(10_000_000, 10_000_000 + n, dtype=np.int64)
    time_step = np.tile(np.arange(1, 50), int(np.ceil(n / 49)))[:n]
    rng.shuffle(time_step)

    community = rng.integers(0, 120, size=n)
    fraud_communities = set(rng.choice(np.arange(120), size=14, replace=False).tolist())
    base_fraud = np.array([c in fraud_communities for c in community], dtype=np.float32)
    temporal_risk = (time_step >= 35).astype(np.float32) * 0.25
    logits = -3.2 + 2.6 * base_fraud + temporal_risk + rng.normal(0, 0.55, size=n)
    fraud_prob = 1.0 / (1.0 + np.exp(-logits))
    true_label = (rng.random(n) < fraud_prob).astype(np.int64)

    labelled = rng.random(n) < 0.36
    label = np.where(labelled, true_label, -1)
    # Guarantee both classes in each split.
    for low, high in [(1, 30), (31, 39), (40, 49)]:
        idx = np.where((time_step >= low) & (time_step <= high))[0]
        label[idx[:8]] = 0
        label[idx[8:16]] = 1
        true_label[idx[:8]] = 0
        true_label[idx[8:16]] = 1

    x = rng.normal(0, 1, size=(n, config.n_features)).astype(np.float32)
    x[:, 0] += true_label * 2.2
    x[:, 1] += true_label * 1.4 + base_fraud * 0.7
    x[:, 2] += np.log1p(time_step) * 0.35
    x[:, 3] += (time_step >= 35) * 0.6
    x[:, 4] += community / 120.0
    x[:, 5] += true_label * x[:, 0] * 0.25

    node_rows = {
        "transaction_id": transaction_id,
        "time_step": time_step,
        **{f"feature_{i+1:03d}": x[:, i] for i in range(config.n_features)},
        "class": np.where(label == 1, "1", np.where(label == 0, "2", "unknown")),
        "label": label,
    }
    nodes = pd.DataFrame(node_rows)

    by_community: dict[int, np.ndarray] = {
        c: np.where(community == c)[0] for c in np.unique(community)
    }
    edges: set[tuple[int, int]] = set()
    for target in range(n):
        candidates = by_community[int(community[target])]
        prior_same = candidates[time_step[candidates] <= time_step[target]]
        degree = int(rng.integers(1, 5))
        if len(prior_same) > 0:
            for src in rng.choice(prior_same, size=min(degree, len(prior_same)), replace=False):
                if int(src) != target:
                    edges.add((int(transaction_id[src]), int(transaction_id[target])))
        if rng.random() < 0.35:
            src = int(rng.integers(0, n))
            if src != target and time_step[src] <= time_step[target]:
                edges.add((int(transaction_id[src]), int(transaction_id[target])))

    edge_df = pd.DataFrame(edges, columns=["source_transaction_id", "target_transaction_id"])
    return nodes.sort_values("transaction_id").reset_index(drop=True), edge_df.reset_index(drop=True)

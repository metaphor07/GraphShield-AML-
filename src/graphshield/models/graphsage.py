from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn


class SageLayer(nn.Module):
    """Mean-aggregation GraphSAGE layer implemented with core PyTorch only."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.neighbor_linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        aggregate = torch.zeros_like(x)
        aggregate.index_add_(0, dst, x[src])
        degree = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        degree.index_add_(0, dst, torch.ones(dst.size(0), device=x.device, dtype=x.dtype))
        aggregate = aggregate / degree.clamp_min(1.0).unsqueeze(1)
        return self.self_linear(x) + self.neighbor_linear(aggregate)


class GraphSAGE(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.35,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.sage1 = SageLayer(in_dim, hidden_dim)
        self.sage2 = SageLayer(hidden_dim, hidden_dim // 2)
        self.dropout = nn.Dropout(dropout)
        self.residual = residual
        classifier_dim = hidden_dim // 2 + (in_dim if residual else 0)
        self.classifier = nn.Linear(classifier_dim, 1)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.sage1(x, edge_index))
        h = self.dropout(h)
        h = torch.relu(self.sage2(h, edge_index))
        return h

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.encode(x, edge_index)
        if self.residual:
            h = torch.cat([h, x], dim=1)
        return self.classifier(h).squeeze(1)


@dataclass
class GraphSageResult:
    model: GraphSAGE
    probabilities: np.ndarray
    embeddings: np.ndarray
    history: list[dict[str, float]]


def train_graphsage(
    features: np.ndarray,
    edge_index: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    epochs: int = 100,
    hidden_dim: int = 128,
    dropout: float = 0.35,
    learning_rate: float = 0.002,
    weight_decay: float = 5e-4,
    patience: int = 15,
    residual: bool = True,
    seed: int = 42,
) -> GraphSageResult:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    edge = torch.as_tensor(edge_index, dtype=torch.long, device=device)
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    tr = torch.as_tensor(train_mask, dtype=torch.bool, device=device)
    va = torch.as_tensor(validation_mask, dtype=torch.bool, device=device)

    model = GraphSAGE(
        x.size(1),
        hidden_dim=hidden_dim,
        dropout=dropout,
        residual=residual,
    ).to(device)

    positives = max(float((y[tr] == 1).sum()), 1.0)
    negatives = max(float((y[tr] == 0).sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_state = None
    best_val_ap = -float("inf")
    stale = 0
    history: list[dict[str, float]] = []

    y_val = y[va].detach().cpu().numpy().astype(np.int64)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge)
        train_loss = loss_fn(logits[tr], y[tr])
        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x, edge)
            val_loss = float(loss_fn(val_logits[va], y[va]).item())
            val_prob = torch.sigmoid(val_logits[va]).cpu().numpy()
            val_ap = float(average_precision_score(y_val, val_prob))

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss.item()),
                "validation_loss": val_loss,
                "validation_average_precision": val_ap,
            }
        )

        # Select the checkpoint using the same ranking metric used by the project.
        if val_ap > best_val_ap + 1e-4:
            best_val_ap = val_ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(x, edge)
        probabilities = torch.sigmoid(logits).cpu().numpy()
        embeddings = model.encode(x, edge).cpu().numpy()

    return GraphSageResult(
        model=model,
        probabilities=probabilities,
        embeddings=embeddings,
        history=history,
    )

from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_masks(nodes: pd.DataFrame, train_end: int = 30, validation_end: int = 39) -> dict[str, np.ndarray]:
    labelled = nodes["label"].to_numpy() >= 0
    t = nodes["time_step"].to_numpy()
    masks = {
        "train": labelled & (t <= train_end),
        "validation": labelled & (t > train_end) & (t <= validation_end),
        "test": labelled & (t > validation_end),
    }
    for name, mask in masks.items():
        values = nodes.loc[mask, "label"].unique()
        if len(values) < 2:
            raise ValueError(f"Temporal split '{name}' does not contain both classes")
    return masks

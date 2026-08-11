from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    cuts = np.quantile(reference, np.linspace(0, 1, bins + 1))
    cuts[0], cuts[-1] = -np.inf, np.inf
    cuts = np.unique(cuts)
    if len(cuts) < 3:
        return 0.0
    ref_hist = np.histogram(reference, bins=cuts)[0] / max(len(reference), 1)
    cur_hist = np.histogram(current, bins=cuts)[0] / max(len(current), 1)
    ref_hist = np.clip(ref_hist, 1e-6, None)
    cur_hist = np.clip(cur_hist, 1e-6, None)
    return float(np.sum((cur_hist - ref_hist) * np.log(cur_hist / ref_hist)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, feature_columns: list[str]) -> dict[str, Any]:
    features: dict[str, Any] = {}
    for column in feature_columns:
        ref = reference[column].to_numpy(dtype=float)
        cur = current[column].to_numpy(dtype=float)
        ks = ks_2samp(ref, cur)
        psi = population_stability_index(ref, cur)
        features[column] = {"psi": psi, "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                            "drift_flag": bool(psi >= 0.2 or (ks.statistic >= 0.15 and ks.pvalue < 0.01))}
    flagged = [name for name, values in features.items() if values["drift_flag"]]
    return {"features": features, "flagged_features": flagged, "flagged_fraction": len(flagged) / max(len(feature_columns), 1)}

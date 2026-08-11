from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from graphshield.serving.predictor import Predictor


def main() -> None:
    data = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "verification_dataset.csv")
    test = data[data["time_step"] >= 40].sort_values("time_step").head(200)
    predictor = Predictor(PROJECT_ROOT / "models" / "graph_enriched_path.joblib", PROJECT_ROOT / "artifacts" / "replay_predictions.db")
    rows = []
    for _, row in test.iterrows():
        features = {column: float(row[column]) for column in predictor.feature_columns}
        rows.append(predictor.score(str(int(row["transaction_id"])), features))
    output = PROJECT_ROOT / "reports" / "results" / "replay_summary.json"
    summary = {"events_replayed": len(rows), "review_count": sum(r["decision"] == "review" for r in rows),
               "mean_risk_score": sum(r["risk_score"] for r in rows) / max(len(rows), 1)}
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

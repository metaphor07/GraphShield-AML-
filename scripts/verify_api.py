from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from graphshield.serving.api import app


def main() -> None:
    client = TestClient(app)
    health = client.get("/health")
    health.raise_for_status()
    dataset = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "verification_dataset.csv")
    fast_info = client.get("/v1/model-info/fast").json()
    graph_info = client.get("/v1/model-info/graph").json()
    fast_features = {name: float(dataset.iloc[0][name]) for name in fast_info["feature_columns"]}
    graph_features = {name: float(dataset.iloc[0][name]) for name in graph_info["feature_columns"]}
    fast = client.post("/v1/score/fast", json={"request_id": "verify-fast", "features": fast_features})
    graph = client.post("/v1/score/graph", json={"request_id": "verify-graph", "features": graph_features})
    fast.raise_for_status(); graph.raise_for_status()
    payload = {"health": health.json(), "fast_prediction": fast.json(), "graph_prediction": graph.json()}
    output = PROJECT_ROOT / "reports" / "results" / "api_verification.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

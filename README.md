# GraphShield AML

**Temporal graph risk scoring and ML-engineering prototype for illicit Bitcoin transaction investigation.**

GraphShield compares transaction-local machine-learning models, handcrafted graph features and a custom GraphSAGE implementation under chronological evaluation. It provides calibrated risk scores, cost-sensitive thresholding, fast and graph-enriched API paths, replay, drift monitoring, automated tests and Docker packaging.

> The included synthetic mode is a deterministic **pipeline verification fixture**. Its metrics are not Elliptic benchmark results and must never be used as résumé performance claims. Run `--mode real` on the official files before inserting numerical metrics.

## Architecture

```mermaid
flowchart LR
    A[Elliptic CSVs or verification fixture] --> B[Schema validation]
    B --> C[Temporal train / validation / test split]
    C --> D1[Local features]
    C --> D2[Leakage-conscious graph features]
    D1 --> E1[Logistic / Random Forest / XGBoost]
    D2 --> E2[Graph-enriched XGBoost]
    C --> E3[Custom PyTorch GraphSAGE]
    E3 --> E4[Shuffled-edge ablation]
    E1 --> F[Calibration and cost-sensitive threshold]
    E2 --> F
    E3 --> F
    E4 --> F
    F --> G[Model comparison and champion selection]
    G --> H1[FastAPI fast path]
    G --> H2[FastAPI graph-enriched path]
    H1 --> I[SQLite prediction log]
    H2 --> I
    I --> J[Replay and drift reports]
```

## Minimal technology stack

- Python
- Pandas and NumPy
- Scikit-learn and XGBoost
- Core PyTorch (custom GraphSAGE; no graph library required)
- FastAPI and SQLite
- Docker and Pytest

## What is implemented

- Official Elliptic CSV loader with dynamic anonymous feature naming
- Strict label handling: illicit `1`, licit `0`, unknown `-1`
- Data validation and JSON report
- Chronological split: time steps 1–30 / 31–39 / 40–49
- Logistic regression, random forest and XGBoost
- Local-only and graph-enriched feature settings
- Leakage-conscious prior-neighbour features
- Two-layer mean-aggregation GraphSAGE in core PyTorch
- Real-edge versus shuffled-edge ablation
- Platt calibration and cost-sensitive threshold selection
- PR-AUC, ROC-AUC, precision, recall, F1, Brier score and Precision@K
- Fast and graph-enriched saved model paths
- FastAPI endpoints, input contract and SQLite logging
- Chronological replay and drift monitoring
- Tests, plots, model card and Dockerfile

## Setup

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

## 1. Verify the entire repository immediately

This runs every modelling component on deterministic graph data:

```bash
python scripts/run_all.py --mode synthetic
pytest -q
python scripts/verify_api.py
python scripts/replay.py
python scripts/run_monitoring.py
```

Generated outputs:

```text
reports/results/data_validation.json
reports/results/model_comparison.json
reports/results/model_card.json
reports/results/api_verification.json
reports/results/replay_summary.json
reports/results/drift_report.json
reports/figures/model_comparison.png
reports/figures/precision_recall_curves.png
reports/figures/champion_confusion_matrix.png
reports/figures/temporal_label_distribution.png
models/fast_path.joblib
models/graph_enriched_path.joblib
models/graphsage.pt
```

## 2. Download the official Elliptic dataset

PyTorch Geometric's official dataset class downloads the three CSVs from its dataset mirror. This repository uses the same file endpoints:

```bash
python scripts/download_data.py --output data/raw/elliptic
```

Manual placement also works:

```text
data/raw/elliptic/elliptic_txs_features.csv
data/raw/elliptic/elliptic_txs_edgelist.csv
data/raw/elliptic/elliptic_txs_classes.csv
```

## 3. Run on official data

```bash
python scripts/run_all.py --mode real --data-dir data/raw/elliptic --epochs 18
```

The raw feature file is large. CPU execution may take substantially longer than synthetic verification. The code names feature columns dynamically because the released attributes are anonymous.

## 4. Start the API

```bash
uvicorn graphshield.serving.api:app --reload
```

Open `/docs` for interactive API documentation.

Endpoints:

```text
GET  /health
GET  /v1/model-info/fast
GET  /v1/model-info/graph
POST /v1/score/fast
POST /v1/score/graph
```

## 5. Docker

```bash
docker build -t graphshield-aml .
docker run --rm -p 8000:8000 graphshield-aml
```

## Evaluation discipline

The final test set is used for reporting only after model and threshold choices are made on validation data. Unknown labels are excluded from supervised loss. The edge-shuffling ablation tests whether genuine graph structure adds value.

## Honest limitations

- The task concerns illicit Bitcoin transaction risk, not ordinary card-payment fraud.
- Labels are incomplete and unknown does not mean licit.
- Synthetic mode verifies software only.
- The API demonstrates model-serving contracts; a real graph service would require a continuously updated graph store and point-in-time features.
- A risk score is not proof of criminal activity.

## References

- Weber et al., *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*, KDD 2019.
- PyTorch Geometric `EllipticBitcoinDataset` source and dataset mirror.
- GraphSAGE: Hamilton, Ying and Leskovec, *Inductive Representation Learning on Large Graphs*, NeurIPS 2017.

## Résumé wording

See [`docs/resume_bullets.md`](docs/resume_bullets.md). Add numerical results only after a successful official-data run.

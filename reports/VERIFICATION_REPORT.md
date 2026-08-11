# Verification report

## Execution status

- Unit tests: **5 passed**
- End-to-end synthetic verification: **passed**
- FastAPI health and both scoring paths: **passed**
- Chronological replay: **200 events processed**
- SQLite prediction logging: **passed**
- Drift monitor: **passed**, correctly flagging the deliberately shifted temporal features
- Dockerfile: created; Docker runtime was unavailable in the execution environment, so image build was not executed here

## Verification fixture result

The synthetic fixture selected `xgboost_graph_enriched` on validation average precision. Its test average precision was approximately `0.8704`.

**This number is not an Elliptic benchmark result and must not appear on the résumé.** It verifies that the full training, calibration, model selection, persistence, API and monitoring pipeline executes correctly.

## Official metadata check

The actual downloaded label and edge files contained:

- 203,769 transaction labels
- 4,545 illicit labels
- 42,019 licit labels
- 157,205 unknown labels
- 234,355 directed edges
- no duplicate edges
- no self-loops

## Remaining real-data action

Run the included downloader on a normal local/Colab environment and execute:

```bash
python scripts/download_data.py --output data/raw/elliptic
python scripts/run_all.py --mode real --data-dir data/raw/elliptic --epochs 18
```

Only the resulting `data_mode: real` metrics may be inserted into the numerical résumé bullet.

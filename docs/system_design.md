# System design

## Offline layer

1. Load and validate node features, labels and directed edges.
2. Preserve unknown nodes as graph context but remove them from supervised loss.
3. Split labelled nodes chronologically into train, validation and test periods.
4. Train local-feature baselines, graph-enriched baselines and GraphSAGE.
5. Calibrate probabilities and choose thresholds from validation data using false-negative and false-positive costs.
6. Select separate fast-path and graph-enriched serving champions.

## Online demonstration layer

- `/v1/score/fast` accepts only local transaction attributes.
- `/v1/score/graph` also accepts precomputed topology features.
- Each response contains the model version, calibrated risk score, threshold and review decision.
- Predictions are logged to SQLite for replay and monitoring.

## Production-scale extension

At larger scale, replace local replay with an event broker, SQLite with an operational database, and synchronous graph features with a point-in-time graph/feature service. These are architectural extensions, not claims about the current repository.

# Interview defence notes

1. **Why temporal evaluation?** It approximates predicting future activity from past data and reduces future-pattern leakage.
2. **Why PR-AUC?** Illicit transactions are rare; PR-AUC focuses on positive-class retrieval quality.
3. **Why XGBoost before a GNN?** Tabular boosting is a strong baseline and may outperform a more complex graph model.
4. **What does GraphSAGE do?** Each layer combines a node's own representation with the mean representation of its neighbours.
5. **Why an edge-shuffling ablation?** It tests whether real graph structure contributes beyond model capacity and node features.
6. **Why no SMOTE?** Interpolated synthetic rows can violate temporal and graph structure.
7. **What is calibration?** It aligns scores with observed frequencies so risk thresholds are meaningful.
8. **How is train–serve skew reduced?** Training and API use the same saved feature column contract and model bundle.
9. **Why two serving paths?** Local features can be scored immediately; graph context may arrive later.
10. **Largest limitation?** Elliptic is a partially labelled Bitcoin graph, not ordinary bank-card traffic.

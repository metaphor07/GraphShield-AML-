# Project status

## Completed and executed

- Data ingestion and validation
- Temporal split and leakage-conscious graph features
- Logistic regression, random forest and XGBoost baselines
- Custom two-layer PyTorch GraphSAGE
- Shuffled-edge ablation
- Probability calibration and cost-sensitive thresholding
- Model comparison and champion selection
- Saved fast-path, graph-enriched and GraphSAGE artifacts
- FastAPI serving and SQLite logging
- Chronological replay and drift monitoring
- Automated tests and GitHub Actions workflow
- Dockerfile, Windows scripts, architecture diagram and résumé wording

## Execution evidence

See `reports/VERIFICATION_REPORT.md` and `reports/results/`.

## Resume rule

The two implementation bullets in `docs/resume_bullets.md` are usable now. The numerical benchmark bullet remains blocked until `scripts/run_all.py --mode real` completes on the official feature matrix.

# Decision log

## Temporal split instead of random split
The intended deployment predicts later transactions using past observations. Random splitting can mix future patterns into training and overstate generalisation.

## Unknown is not licit
Unknown transactions are excluded from supervised loss but remain available as graph context.

## Strong baselines before GraphSAGE
Logistic regression, random forest and XGBoost establish whether graph learning adds value beyond simpler models.

## Core PyTorch GraphSAGE
The mean-aggregation GraphSAGE layer is implemented with `index_add_` in core PyTorch, reducing the stack and making message passing explainable line by line.

## Two serving paths
The fast path uses transaction-local features. The graph-enriched path uses local features plus leakage-conscious topology features. Full GraphSAGE remains an offline challenger because isolated API requests do not contain a complete graph state.

## Synthetic verification is not benchmark evidence
The included deterministic fixture validates every pipeline component. Resume metrics must be replaced by results from the official Elliptic feature file before numerical performance claims are made.

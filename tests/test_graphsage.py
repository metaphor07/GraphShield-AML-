from graphshield.data.synthetic import SyntheticConfig, generate_verification_dataset
from graphshield.data.split import temporal_masks
from graphshield.features.graph import build_edge_index
from graphshield.models.graphsage import train_graphsage


def test_graphsage_forward_training():
    nodes, edges = generate_verification_dataset(SyntheticConfig(n_nodes=500, n_features=8, seed=11))
    masks = temporal_masks(nodes)
    feature_cols = [c for c in nodes if c.startswith("feature_")]
    result = train_graphsage(
        nodes[feature_cols].to_numpy(),
        build_edge_index(nodes, edges),
        nodes["label"].to_numpy(),
        masks["train"],
        masks["validation"],
        epochs=2,
        hidden_dim=12,
    )
    assert result.probabilities.shape[0] == len(nodes)
    assert result.embeddings.shape[0] == len(nodes)

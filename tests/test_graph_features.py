from graphshield.data.synthetic import SyntheticConfig, generate_verification_dataset
from graphshield.features.graph import build_edge_index, build_graph_features


def test_graph_features_and_edge_index():
    nodes, edges = generate_verification_dataset(SyntheticConfig(n_nodes=500, n_features=8, seed=9))
    features = build_graph_features(nodes, edges)
    edge_index = build_edge_index(nodes, edges)
    assert len(features) == len(nodes)
    assert edge_index.shape[0] == 2
    assert features.isna().sum().sum() == 0

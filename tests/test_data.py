from graphshield.data.io import validate_data
from graphshield.data.synthetic import SyntheticConfig, generate_verification_dataset
from graphshield.data.split import temporal_masks


def test_synthetic_data_is_valid():
    nodes, edges = generate_verification_dataset(SyntheticConfig(n_nodes=800, n_features=10, seed=7))
    report = validate_data(nodes, edges)
    assert report["is_valid"]
    assert report["feature_count"] == 10
    assert report["node_count"] == 800


def test_temporal_split_has_no_overlap():
    nodes, _ = generate_verification_dataset(SyntheticConfig(n_nodes=800, n_features=10, seed=7))
    masks = temporal_masks(nodes)
    assert not (masks["train"] & masks["validation"]).any()
    assert not (masks["train"] & masks["test"]).any()
    assert not (masks["validation"] & masks["test"]).any()

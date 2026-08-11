import numpy as np

from graphshield.evaluation.metrics import choose_threshold, evaluate_binary


def test_metrics_are_bounded():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.7, 0.9])
    threshold = choose_threshold(y, p)
    metrics = evaluate_binary(y, p, threshold=threshold, k=2)
    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["precision_at_k"] <= 1

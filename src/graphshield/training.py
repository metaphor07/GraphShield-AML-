from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone

from graphshield.data.io import save_json, validate_data
from graphshield.data.split import temporal_masks
from graphshield.evaluation.metrics import (
    apply_platt_scaler,
    choose_threshold,
    evaluate_binary,
    fit_platt_scaler,
)
from graphshield.evaluation.plots import (
    plot_confusion,
    plot_model_comparison,
    plot_pr_curves,
    plot_temporal_labels,
)
from graphshield.features.graph import build_edge_index, build_graph_features
from graphshield.models.graphsage import train_graphsage
from graphshield.models.tabular import build_tabular_models, class_weight_ratio


@dataclass(frozen=True)
class TrainingConfig:
    train_end: int = 30
    validation_end: int = 39
    precision_at_k: int = 100
    false_negative_cost: float = 20.0
    false_positive_cost: float = 1.0
    graphsage_epochs: int = 100
    graphsage_hidden_dim: int = 128
    graphsage_dropout: float = 0.35
    graphsage_learning_rate: float = 0.002
    graphsage_weight_decay: float = 5e-4
    graphsage_patience: int = 15
    seed: int = 42


def _probability(model: object, x: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)


def _record_experiment(path: Path, name: str, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"model": name, **payload}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def run_training(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    output_root: str | Path,
    config: TrainingConfig,
    data_mode: str,
) -> dict[str, Any]:
    root = Path(output_root)
    reports = root / "reports"
    figures = reports / "figures"
    results_dir = reports / "results"
    artifacts = root / "artifacts"
    models_dir = root / "models"
    processed = root / "data" / "processed"
    for directory in (figures, results_dir, artifacts, models_dir, processed):
        directory.mkdir(parents=True, exist_ok=True)

    validation = validate_data(nodes, edges)
    save_json(validation, results_dir / "data_validation.json")
    if not validation["is_valid"]:
        raise ValueError(f"Data validation failed: {validation}")

    all_feature_cols = [c for c in nodes.columns if c.startswith("feature_")]

    # The paper describes 166 node attributes: time_step + 165 predictive columns.
    # Of those, the first 94 local attributes include time_step, so after keeping
    # time_step separate for temporal splitting we have 93 anonymous local features
    # and 72 precomputed neighborhood-aggregate features. We deliberately do not use
    # time_step as a model input.
    if data_mode == "real":
        if len(all_feature_cols) != 165:
            raise ValueError(
                f"Expected 165 predictive Elliptic feature columns (time_step is stored separately) but found {len(all_feature_cols)}. "
                "Check the official feature file."
            )
        local_feature_cols = all_feature_cols[:93]
        aggregate_feature_cols = all_feature_cols[93:]
    else:
        local_feature_cols = all_feature_cols
        aggregate_feature_cols = []

    graph_features = build_graph_features(nodes, edges, train_end=config.train_end)
    graph_feature_cols = list(graph_features.columns)
    enriched = pd.concat([nodes.reset_index(drop=True), graph_features.reset_index(drop=True)], axis=1)
    masks = temporal_masks(enriched, config.train_end, config.validation_end)

    local_x = enriched[local_feature_cols].to_numpy(dtype=np.float32)
    all_original_x = enriched[all_feature_cols].to_numpy(dtype=np.float32)
    graph_x = enriched[local_feature_cols + graph_feature_cols].to_numpy(dtype=np.float32)
    labels = enriched["label"].to_numpy(dtype=np.int64)
    ratio = class_weight_ratio(labels[masks["train"]])

    experiment_log = results_dir / "experiments.jsonl"
    if experiment_log.exists():
        experiment_log.unlink()
    all_results: dict[str, dict[str, Any]] = {}
    test_probs: dict[str, np.ndarray] = {}
    trained_models: dict[str, object] = {}

    feature_sets: list[tuple[str, np.ndarray, list[str]]] = [
        ("local_93" if data_mode == "real" else "local", local_x, local_feature_cols),
    ]
    if data_mode == "real":
        feature_sets.append(("all_165", all_original_x, all_feature_cols))
    feature_sets.append(("graph_enriched", graph_x, local_feature_cols + graph_feature_cols))

    for feature_set_name, matrix, columns in feature_sets:
        for spec in build_tabular_models(ratio, seed=config.seed):
            name = f"{spec.name}_{feature_set_name}"
            start = time.perf_counter()
            model = clone(spec.estimator)
            model.fit(matrix[masks["train"]], labels[masks["train"]])
            fit_seconds = time.perf_counter() - start
            val_raw = _probability(model, matrix[masks["validation"]])
            scaler = fit_platt_scaler(labels[masks["validation"]], val_raw)
            val_prob = apply_platt_scaler(scaler, val_raw)
            threshold = choose_threshold(
                labels[masks["validation"]],
                val_prob,
                config.false_negative_cost,
                config.false_positive_cost,
            )
            test_prob = apply_platt_scaler(scaler, _probability(model, matrix[masks["test"]]))
            result = {
                "feature_set": feature_set_name,
                "fit_seconds": float(fit_seconds),
                "validation": evaluate_binary(
                    labels[masks["validation"]], val_prob, threshold, config.precision_at_k,
                    config.false_negative_cost, config.false_positive_cost,
                ),
                "test": evaluate_binary(
                    labels[masks["test"]], test_prob, threshold, config.precision_at_k,
                    config.false_negative_cost, config.false_positive_cost,
                ),
            }
            all_results[name] = result
            test_probs[name] = test_prob
            trained_models[name] = (model, scaler, columns)
            _record_experiment(experiment_log, name, result)

    # Causal directed graph: a transaction receives messages from predecessors only.
    edge_index = build_edge_index(enriched, edges, undirected=False, causal=True)
    train_mean = local_x[masks["train"]].mean(axis=0)
    train_std = local_x[masks["train"]].std(axis=0) + 1e-6
    scaled_local = (local_x - train_mean) / train_std

    sage = train_graphsage(
        scaled_local,
        edge_index,
        labels,
        masks["train"],
        masks["validation"],
        epochs=config.graphsage_epochs,
        hidden_dim=config.graphsage_hidden_dim,
        dropout=config.graphsage_dropout,
        learning_rate=config.graphsage_learning_rate,
        weight_decay=config.graphsage_weight_decay,
        patience=config.graphsage_patience,
        residual=True,
        seed=config.seed,
    )
    sage_val_raw = sage.probabilities[masks["validation"]]
    sage_scaler = fit_platt_scaler(labels[masks["validation"]], sage_val_raw)
    sage_val = apply_platt_scaler(sage_scaler, sage_val_raw)
    sage_threshold = choose_threshold(
        labels[masks["validation"]], sage_val,
        config.false_negative_cost, config.false_positive_cost,
    )
    sage_test = apply_platt_scaler(sage_scaler, sage.probabilities[masks["test"]])
    sage_result = {
        "feature_set": "local_93_plus_causal_graph" if data_mode == "real" else "local_plus_causal_graph",
        "epochs_ran": len(sage.history),
        "validation": evaluate_binary(
            labels[masks["validation"]], sage_val, sage_threshold, config.precision_at_k,
            config.false_negative_cost, config.false_positive_cost,
        ),
        "test": evaluate_binary(
            labels[masks["test"]], sage_test, sage_threshold, config.precision_at_k,
            config.false_negative_cost, config.false_positive_cost,
        ),
    }
    all_results["graphsage_residual"] = sage_result
    test_probs["graphsage_residual"] = sage_test
    _record_experiment(experiment_log, "graphsage_residual", sage_result)

    # Shuffled-edge ablation uses the same training budget for a fair comparison.
    rng = np.random.default_rng(config.seed)
    shuffled_edge = edge_index.copy()
    rng.shuffle(shuffled_edge[1])
    shuffled = train_graphsage(
        scaled_local,
        shuffled_edge,
        labels,
        masks["train"],
        masks["validation"],
        epochs=config.graphsage_epochs,
        hidden_dim=config.graphsage_hidden_dim,
        dropout=config.graphsage_dropout,
        learning_rate=config.graphsage_learning_rate,
        weight_decay=config.graphsage_weight_decay,
        patience=config.graphsage_patience,
        residual=True,
        seed=config.seed,
    )
    shuffled_val_raw = shuffled.probabilities[masks["validation"]]
    shuffled_scaler = fit_platt_scaler(labels[masks["validation"]], shuffled_val_raw)
    shuffled_val = apply_platt_scaler(shuffled_scaler, shuffled_val_raw)
    shuffled_threshold = choose_threshold(
        labels[masks["validation"]], shuffled_val,
        config.false_negative_cost, config.false_positive_cost,
    )
    shuffled_test = apply_platt_scaler(shuffled_scaler, shuffled.probabilities[masks["test"]])
    shuffled_result = {
        "feature_set": "local_93_plus_shuffled_causal_graph" if data_mode == "real" else "local_plus_shuffled_graph",
        "epochs_ran": len(shuffled.history),
        "validation": evaluate_binary(
            labels[masks["validation"]], shuffled_val, shuffled_threshold, config.precision_at_k,
            config.false_negative_cost, config.false_positive_cost,
        ),
        "test": evaluate_binary(
            labels[masks["test"]], shuffled_test, shuffled_threshold, config.precision_at_k,
            config.false_negative_cost, config.false_positive_cost,
        ),
    }
    all_results["graphsage_residual_shuffled_edges"] = shuffled_result
    test_probs["graphsage_residual_shuffled_edges"] = shuffled_test
    _record_experiment(experiment_log, "graphsage_residual_shuffled_edges", shuffled_result)

    tabular_names = [name for name in all_results if not name.startswith("graphsage")]
    local_suffix = "_local_93" if data_mode == "real" else "_local"
    fast_name = max(
        [n for n in tabular_names if n.endswith(local_suffix)],
        key=lambda n: all_results[n]["validation"]["average_precision"],
    )
    enriched_name = max(
        [n for n in tabular_names if n.endswith("_graph_enriched")],
        key=lambda n: all_results[n]["validation"]["average_precision"],
    )
    overall_name = max(all_results, key=lambda n: all_results[n]["validation"]["average_precision"])

    fast_model, fast_calibrator, fast_columns = trained_models[fast_name]
    enriched_model, enriched_calibrator, enriched_columns = trained_models[enriched_name]
    joblib.dump(
        {
            "model": fast_model,
            "calibrator": fast_calibrator,
            "feature_columns": fast_columns,
            "threshold": all_results[fast_name]["validation"]["threshold"],
            "model_name": fast_name,
        },
        models_dir / "fast_path.joblib",
    )
    joblib.dump(
        {
            "model": enriched_model,
            "calibrator": enriched_calibrator,
            "feature_columns": enriched_columns,
            "threshold": all_results[enriched_name]["validation"]["threshold"],
            "model_name": enriched_name,
        },
        models_dir / "graph_enriched_path.joblib",
    )
    torch.save(
        {
            "state_dict": sage.model.state_dict(),
            "feature_mean": train_mean,
            "feature_std": train_std,
            "feature_columns": local_feature_cols,
            "hidden_dim": config.graphsage_hidden_dim,
            "dropout": config.graphsage_dropout,
            "residual": True,
            "threshold": sage_threshold,
        },
        models_dir / "graphsage.pt",
    )
    joblib.dump(sage_scaler, models_dir / "graphsage_calibrator.joblib")

    enriched.to_csv(processed / "verification_dataset.csv", index=False)
    edges.to_csv(processed / "verification_edges.csv", index=False)
    np.savez_compressed(processed / "split_masks.npz", **masks)

    summary = {
        "data_mode": data_mode,
        "verification_only": data_mode != "real",
        "config": asdict(config),
        "validation_report": validation,
        "fast_path_champion": fast_name,
        "graph_enriched_champion": enriched_name,
        "overall_champion": overall_name,
        "results": all_results,
        "graphsage_edge_ablation_delta_ap": float(
            all_results["graphsage_residual"]["test"]["average_precision"]
            - all_results["graphsage_residual_shuffled_edges"]["test"]["average_precision"]
        ),
        "local_feature_columns": local_feature_cols,
        "aggregate_feature_columns": aggregate_feature_cols,
        "graph_feature_columns": graph_feature_cols,
    }
    save_json(summary, results_dir / "model_comparison.json")
    save_json(
        {
            "model_name": enriched_name,
            "intended_use": "Investigation-prioritisation prototype",
            "limitations": [
                "Does not establish criminal activity",
                "Unknown labels are excluded from supervised loss",
                "Synthetic mode metrics are verification-only",
                "Real deployment requires point-in-time feature availability and governance",
            ],
            "data_mode": data_mode,
        },
        results_dir / "model_card.json",
    )

    plot_temporal_labels(enriched, figures / "temporal_label_distribution.png")
    plot_model_comparison(all_results, figures / "model_comparison.png")
    plot_pr_curves(labels[masks["test"]], test_probs, figures / "precision_recall_curves.png")
    champion_prob = test_probs[overall_name]
    plot_confusion(
        labels[masks["test"]], champion_prob,
        all_results[overall_name]["validation"]["threshold"],
        figures / "champion_confusion_matrix.png",
    )
    return summary

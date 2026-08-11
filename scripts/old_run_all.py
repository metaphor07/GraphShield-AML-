from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from graphshield.data.io import load_elliptic
from graphshield.data.synthetic import SyntheticConfig, generate_verification_dataset
from graphshield.training import TrainingConfig, run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GraphShield end-to-end")
    parser.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "elliptic")
    parser.add_argument("--nodes", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=18)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "real":
        nodes, edges = load_elliptic(args.data_dir)
    else:
        nodes, edges = generate_verification_dataset(SyntheticConfig(n_nodes=args.nodes, n_features=24, seed=42))
    summary = run_training(nodes, edges, PROJECT_ROOT, TrainingConfig(graphsage_epochs=args.epochs), args.mode)
    print(json.dumps({
        "data_mode": summary["data_mode"],
        "verification_only": summary["verification_only"],
        "fast_path_champion": summary["fast_path_champion"],
        "graph_enriched_champion": summary["graph_enriched_champion"],
        "overall_champion": summary["overall_champion"],
        "overall_test_average_precision": summary["results"][summary["overall_champion"]]["test"]["average_precision"],
        "results_path": "reports/results/model_comparison.json",
    }, indent=2))


if __name__ == "__main__":
    main()

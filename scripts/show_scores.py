from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results" / "model_comparison.json"


def fmt(value: float) -> str:
    return f"{value:.4f}"


def main() -> None:
    if not RESULTS.exists():
        raise FileNotFoundError(
            f"No result file found at {RESULTS}. Run scripts/run_all.py first."
        )

    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    champion = data["overall_champion"]
    champion_test = data["results"][champion]["test"]

    print("=" * 72)
    print("GraphShield AML — Score Summary")
    print("=" * 72)
    print(f"Data mode            : {data['data_mode']}")
    print(f"Verification only    : {data['verification_only']}")
    print(f"Fast-path champion   : {data['fast_path_champion']}")
    print(f"Graph-path champion  : {data['graph_enriched_champion']}")
    print(f"Overall champion     : {champion}")
    print("-" * 72)
    print("OVERALL CHAMPION — TEST METRICS")
    print(f"PR-AUC / Avg Precision : {fmt(champion_test['average_precision'])}")
    print(f"ROC-AUC                : {fmt(champion_test['roc_auc'])}")
    print(f"Precision              : {fmt(champion_test['precision'])}")
    print(f"Recall                 : {fmt(champion_test['recall'])}")
    print(f"F1                     : {fmt(champion_test['f1'])}")
    print(f"Precision@K            : {fmt(champion_test['precision_at_k'])}")
    print(f"Brier score            : {fmt(champion_test['brier_score'])}")
    print(f"Decision threshold     : {fmt(champion_test['threshold'])}")
    print("-" * 72)
    print("MODEL LEADERBOARD")
    print(f"{'Model':38} {'Val PR-AUC':>12} {'Test PR-AUC':>12} {'Recall':>9} {'F1':>9}")
    print("-" * 84)
    ordered = sorted(
        data["results"].items(),
        key=lambda item: item[1]["validation"]["average_precision"],
        reverse=True,
    )
    for name, result in ordered:
        val_ap = result["validation"]["average_precision"]
        test = result["test"]
        print(
            f"{name:38} {val_ap:12.4f} {test['average_precision']:12.4f} "
            f"{test['recall']:9.4f} {test['f1']:9.4f}"
        )

    print("=" * 84)
    if data["verification_only"]:
        print("IMPORTANT: These are synthetic verification metrics. Do NOT use them on your resume.")
        print("Run the official Elliptic data pipeline first.")
    else:
        print("This result file is from data_mode='real'. These are the metrics to inspect for resume use.")
    print(f"Full results: {RESULTS}")


if __name__ == "__main__":
    main()

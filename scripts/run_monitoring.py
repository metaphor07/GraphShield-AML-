from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from graphshield.monitoring.drift import drift_report


def main() -> None:
    data = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "verification_dataset.csv")
    feature_columns = [c for c in data.columns if c.startswith("feature_")]
    reference = data[data["time_step"] <= 30]
    current = data[data["time_step"] >= 40]
    report = drift_report(reference, current, feature_columns)
    output = PROJECT_ROOT / "reports" / "results" / "drift_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"flagged_features": report["flagged_features"], "flagged_fraction": report["flagged_fraction"]}, indent=2))


if __name__ == "__main__":
    main()

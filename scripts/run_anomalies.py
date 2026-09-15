from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from crimenet.analytics.anomalies import (
    detect_call_bursts,
    detect_colocation_lift,
    detect_dormant_reactivation,
    detect_fan_in_out,
    detect_rapid_pass_through,
    detect_structuring,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run six explainable anomaly detectors")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    target = run_dir / "12_anomalies.jsonl"
    if target.exists():
        raise FileExistsError(f"append-only anomaly artifact already exists: {target}")
    calls = pd.read_parquet(run_dir / "04_cdr_calls.parquet")
    transactions = pd.read_parquet(run_dir / "05_txn_edges.parquet")
    anomalies = [
        *detect_colocation_lift(calls),
        *detect_structuring(transactions),
        *detect_rapid_pass_through(transactions),
        *detect_call_bursts(calls),
        *detect_dormant_reactivation(calls),
        *detect_fan_in_out(transactions),
    ]
    anomalies.sort(key=lambda item: (item.detector, item.anomaly_id))
    target.write_text(
        "".join(
            json.dumps(item.model_dump(mode="json"), separators=(",", ":"), sort_keys=True)
            + "\n"
            for item in anomalies
        ),
        encoding="utf-8",
    )
    print(
        "P6_ANOMALIES_COMPLETE",
        json.dumps(dict(Counter(item.detector for item in anomalies)), sort_keys=True),
    )


if __name__ == "__main__":
    main()

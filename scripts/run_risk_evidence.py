from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from crimenet.analytics.assemble import assemble_person_risk
from crimenet.schema.artifacts import AnomalyRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble corroborated person risk and evidence")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    risk_path = run_dir / "13_risk.parquet"
    evidence_path = run_dir / "14_evidence.jsonl"
    for path in (risk_path, evidence_path):
        if path.exists():
            raise FileExistsError(f"append-only risk artifact already exists: {path}")
    nodes = pd.read_parquet(run_dir / "09_nodes.parquet")
    edges = pd.read_parquet(run_dir / "10_edges.parquet")
    metrics = pd.read_parquet(run_dir / "11_metrics.parquet")
    anomalies = [
        AnomalyRecord.model_validate_json(line)
        for line in (run_dir / "12_anomalies.jsonl").read_text().splitlines()
        if line
    ]
    result = assemble_person_risk(nodes, edges, metrics, anomalies)
    pd.DataFrame(result.risk_rows).to_parquet(risk_path, index=False)
    evidence_path.write_text(
        "".join(
            json.dumps(item.model_dump(mode="json"), separators=(",", ":"), sort_keys=True)
            + "\n"
            for item in result.evidence
        ),
        encoding="utf-8",
    )
    print(
        "P6_RISK_COMPLETE",
        json.dumps(
            {
                "person_count": len(result.risk_rows),
                "evidence_count": len(result.evidence),
                "top_score": max((int(row["score"]) for row in result.risk_rows), default=0),
            },
            sort_keys=True,
        ),
    )


if __name__ == "__main__":
    main()

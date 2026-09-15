from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from crimenet.analytics.centrality import compute_person_metrics, read_graph_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute frozen Sutra graph metrics")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    target = run_dir / "11_metrics.parquet"
    if target.exists():
        raise FileExistsError(f"append-only analytics artifact already exists: {target}")
    nodes, edges = read_graph_parquet(
        str(run_dir / "09_nodes.parquet"),
        str(run_dir / "10_edges.parquet"),
    )
    metrics = compute_person_metrics(nodes, edges)
    pd.DataFrame([metric.model_dump(mode="json") for metric in metrics]).to_parquet(
        target,
        index=False,
    )
    print(
        "P6_METRICS_COMPLETE",
        json.dumps(
            {
                "person_count": len(metrics),
                "bridge_count": sum(metric.bridge for metric in metrics),
                "max_degree": max((metric.degree for metric in metrics), default=0),
            },
            sort_keys=True,
        ),
    )


if __name__ == "__main__":
    main()

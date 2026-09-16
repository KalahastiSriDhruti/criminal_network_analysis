from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from crimenet.graph.build import build_graph
from crimenet.graph.neo4j_loader import load_graph
from crimenet.graph.parquet import write_graph_parquet
from crimenet.schema.artifacts import (
    CallRecord,
    ERCluster,
    FIRDocument,
    FIRMention,
    FIRRelation,
    IdentityRegistryRecord,
    SightingRecord,
    TransactionRecord,
)


def _jsonl(path: Path, model: type) -> list:
    if not path.exists():
        return []
    return [
        model.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _parquet(path: Path, model: type) -> list:
    return [model.model_validate(row) for row in pd.read_parquet(path).to_dict(orient="records")]


def build_artifacts(run_dir: Path) -> tuple[Path, Path]:
    graph = build_graph(
        clusters=_jsonl(run_dir / "08_er_clusters.jsonl", ERCluster),
        mentions=_jsonl(run_dir / "03_fir_entities.jsonl", FIRMention),
        firs=_jsonl(run_dir / "01_fir_docs.jsonl", FIRDocument),
        calls=_parquet(run_dir / "04_cdr_calls.parquet", CallRecord),
        transactions=_parquet(run_dir / "05_txn_edges.parquet", TransactionRecord),
        sightings=_jsonl(run_dir / "06_sightings.jsonl", SightingRecord),
        relations=_jsonl(run_dir / "03b_fir_relations.jsonl", FIRRelation),
        identities=_jsonl(
            run_dir / "00_identity_registry.jsonl", IdentityRegistryRecord
        ),
    )
    return write_graph_parquet(run_dir, graph.nodes, graph.edges)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and optionally load Sutra graph artifacts")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="write 09/10 artifacts but do not connect to Neo4j",
    )
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    node_path = run_dir / "09_nodes.parquet"
    edge_path = run_dir / "10_edges.parquet"
    if node_path.exists() != edge_path.exists():
        raise RuntimeError("09_nodes and 10_edges must either both exist or both be absent")
    if not node_path.exists():
        node_path, edge_path = build_artifacts(run_dir)

    summary: dict[str, object] = {
        "run_dir": str(run_dir),
        "node_count": len(pd.read_parquet(node_path)),
        "edge_count": len(pd.read_parquet(edge_path)),
        "loaded": False,
    }
    if not args.build_only:
        uri = os.environ.get("NEO4J_URI")
        username = os.environ.get("NEO4J_USERNAME")
        password = os.environ.get("NEO4J_PASSWORD")
        if not all((uri, username, password)):
            raise RuntimeError("NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD are required")
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(uri, auth=(username, password))
        try:
            node_count, edge_count = load_graph(
                driver,
                node_path=node_path,
                edge_path=edge_path,
                constraints_path=(
                    Path(__file__).resolve().parents[1]
                    / "src/crimenet/graph/cypher/00_constraints.cypher"
                ),
            )
        finally:
            driver.close()
        summary.update(
            {"node_count": node_count, "edge_count": edge_count, "loaded": True}
        )
    print("P5_GRAPH_COMPLETE", json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

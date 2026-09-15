from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from crimenet.schema.edges import EdgeRecord
from crimenet.schema.nodes import NodeRecord


def write_graph_parquet(
    output_dir: Path,
    nodes: tuple[NodeRecord, ...],
    edges: tuple[EdgeRecord, ...],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    node_path = output_dir / "09_nodes.parquet"
    edge_path = output_dir / "10_edges.parquet"
    for path in (node_path, edge_path):
        if path.exists():
            raise FileExistsError(f"append-only graph artifact already exists: {path}")

    node_rows = [
        {
            "node_id": node.node_id,
            "label": str(node.label),
            "attrs_json": json.dumps(node.attrs, separators=(",", ":"), sort_keys=True),
            "provenance": str(node.provenance),
            "confidence": node.confidence,
        }
        for node in nodes
    ]
    edge_rows = [
        {
            "src": edge.src,
            "dst": edge.dst,
            "type": str(edge.type),
            "ts": edge.ts.isoformat() if hasattr(edge.ts, "isoformat") else edge.ts,
            "weight": edge.weight,
            "attrs_json": json.dumps(edge.attrs, separators=(",", ":"), sort_keys=True),
            "source_refs_json": json.dumps(edge.source_refs, separators=(",", ":")),
            "confidence": edge.confidence,
            "provenance": str(edge.provenance),
        }
        for edge in edges
    ]
    pd.DataFrame(node_rows).to_parquet(node_path, index=False)
    pd.DataFrame(edge_rows).to_parquet(edge_path, index=False)
    return node_path, edge_path

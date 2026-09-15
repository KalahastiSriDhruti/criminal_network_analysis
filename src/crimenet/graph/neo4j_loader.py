from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import TypeVar

import pandas as pd

T = TypeVar("T")

ALLOWED_LABELS = frozenset(
    {"Person", "Phone", "Account", "Vehicle", "Location", "Organisation", "Camera", "FIR"}
)
ALLOWED_EDGE_TYPES = frozenset(
    {
        "CALLED",
        "TRANSACTED_WITH",
        "CO_LOCATED",
        "ASSOCIATED_WITH",
        "MENTIONED_IN",
        "OWNS",
        "OBSERVED_AT",
        "USES",
        "MEMBER_OF",
    }
)


def batched(values: list[T], size: int = 5000) -> Iterator[list[T]]:
    if size < 1:
        raise ValueError("batch size must be positive")
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _rows(path: Path, *, edge: bool) -> list[dict]:
    rows = pd.read_parquet(path).to_dict(orient="records")
    for row in rows:
        row["attrs"] = json.loads(row.pop("attrs_json"))
        if edge:
            row["source_refs"] = json.loads(row.pop("source_refs_json"))
            row["source_key"] = "|".join(row["source_refs"])
    return rows


def _node_query(label: str) -> str:
    if label not in ALLOWED_LABELS:
        raise ValueError(f"unsupported Neo4j label: {label}")
    return f"""
UNWIND $rows AS r
MERGE (node:`{label}` {{node_id: r.node_id}})
SET node += r.attrs, node.provenance = r.provenance, node.confidence = r.confidence
RETURN count(node) AS loaded
"""


def _edge_query(edge_type: str) -> str:
    if edge_type not in ALLOWED_EDGE_TYPES:
        raise ValueError(f"unsupported Neo4j relationship type: {edge_type}")
    return f"""
UNWIND $rows AS r
MATCH (a {{node_id: r.src}})
MATCH (b {{node_id: r.dst}})
MERGE (a)-[rel:`{edge_type}` {{source_key: r.source_key}}]->(b)
SET rel += r.attrs,
    rel.ts = CASE WHEN r.ts = 'Unknown' THEN 'Unknown' ELSE datetime(r.ts) END,
    rel.weight = r.weight, rel.source_refs = r.source_refs,
    rel.confidence = r.confidence, rel.provenance = r.provenance
RETURN count(rel) AS loaded
"""


def apply_cypher_file(session: object, path: Path) -> None:
    statements = [statement.strip() for statement in path.read_text().split(";") if statement.strip()]
    for statement in statements:
        session.run(statement).consume()


def load_graph(
    driver: object,
    *,
    node_path: Path,
    edge_path: Path,
    constraints_path: Path,
    batch_size: int = 5000,
) -> tuple[int, int]:
    node_rows = _rows(node_path, edge=False)
    edge_rows = _rows(edge_path, edge=True)
    nodes_by_label: dict[str, list[dict]] = defaultdict(list)
    edges_by_type: dict[str, list[dict]] = defaultdict(list)
    for row in node_rows:
        nodes_by_label[row.pop("label")].append(row)
    for row in edge_rows:
        edges_by_type[row.pop("type")].append(row)
    with driver.session() as session:
        apply_cypher_file(session, constraints_path)
        session.run("MATCH (n) DETACH DELETE n").consume()
        for label, rows in sorted(nodes_by_label.items()):
            query = _node_query(label)
            for chunk in batched(rows, batch_size):
                session.execute_write(
                    lambda tx, query=query, rows=chunk: tx.run(query, rows=rows).consume()
                )
        for edge_type, rows in sorted(edges_by_type.items()):
            query = _edge_query(edge_type)
            for chunk in batched(rows, batch_size):
                session.execute_write(
                    lambda tx, query=query, rows=chunk: tx.run(query, rows=rows).consume()
                )
    return len(node_rows), len(edge_rows)

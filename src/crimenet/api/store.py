from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import pandas as pd


class RunStore:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir.resolve()
        if not self.run_dir.is_dir():
            raise FileNotFoundError(f"Sutra run directory not found: {self.run_dir}")
        self.nodes = pd.read_parquet(self.run_dir / "09_nodes.parquet")
        self.edges = pd.read_parquet(self.run_dir / "10_edges.parquet")
        self.metrics = pd.read_parquet(self.run_dir / "11_metrics.parquet")
        self.risk = pd.read_parquet(self.run_dir / "13_risk.parquet")
        self.anomalies = self._jsonl("12_anomalies.jsonl")
        self.evidence = {row["person_id"]: row for row in self._jsonl("14_evidence.jsonl")}
        self.er_queue = self._jsonl("08_er_review_queue.jsonl")
        ledger_path = self.run_dir / "15_ledger.json"
        self.ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"metrics": []}
        self.node_by_id = {
            row.node_id: self._node_record(row) for row in self.nodes.itertuples(index=False)
        }

    def _jsonl(self, name: str) -> list[dict]:
        path = self.run_dir / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line]

    @staticmethod
    def _decode(value: object) -> object:
        if isinstance(value, str) and value[:1] in {"{", "["}:
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    def _node_record(self, row: object) -> dict:
        values = row._asdict()
        attrs = self._decode(values.pop("attrs_json", values.pop("attrs", {})))
        return {**values, "attrs": attrs}

    def _edge_record(self, row: object) -> dict:
        values = row._asdict()
        values["attrs"] = self._decode(values.pop("attrs_json", values.pop("attrs", {})))
        values["source_refs"] = self._decode(
            values.pop("source_refs_json", values.pop("source_refs", []))
        )
        if hasattr(values.get("ts"), "isoformat"):
            values["ts"] = values["ts"].isoformat()
        return values

    def suspects(
        self, *, min_score: int = 0, community: str | None = None, limit: int = 20
    ) -> list[dict]:
        frame = self.risk.loc[self.risk["score"] >= min_score].copy()
        if community:
            people = set(self.metrics.loc[self.metrics["community"] == community, "node_id"])
            frame = frame.loc[frame["person_id"].isin(people)]
        frame = frame.sort_values(["score", "person_id"], ascending=[False, True]).head(limit)
        output = []
        for row in frame.to_dict(orient="records"):
            key = "contributions_json" if "contributions_json" in row else "contributions"
            row["contributions"] = self._decode(row.pop(key, "[]"))
            output.append(row)
        return output

    def entity(self, node_id: str) -> dict | None:
        node = self.node_by_id.get(node_id)
        if not node:
            return None
        metric_rows = self.metrics.loc[self.metrics["node_id"] == node_id]
        metric = metric_rows.iloc[0].to_dict() if len(metric_rows) else {}
        return {**node, "metrics": metric}

    def timeline(self, node_id: str) -> list[dict]:
        rows = self.edges.loc[(self.edges["src"] == node_id) | (self.edges["dst"] == node_id)]
        output = [self._edge_record(row) for row in rows.itertuples(index=False)]
        return sorted(output, key=lambda row: (str(row.get("ts", "Unknown")), row["type"]))

    def subgraph(
        self,
        root: str,
        *,
        hops: int,
        edge_types: set[str],
        min_confidence: float,
        node_limit: int = 400,
    ) -> dict:
        if root not in self.node_by_id:
            raise KeyError(root)
        frame = self.edges.loc[self.edges["confidence"] >= min_confidence]
        if edge_types:
            frame = frame.loc[frame["type"].isin(edge_types)]
        adjacency: dict[str, list[tuple[str, int]]] = {}
        records = [self._edge_record(row) for row in frame.itertuples(index=False)]
        for index, edge in enumerate(records):
            adjacency.setdefault(edge["src"], []).append((edge["dst"], index))
            adjacency.setdefault(edge["dst"], []).append((edge["src"], index))
        distance = {root: 0}
        selected_edges: set[int] = set()
        queue = deque([root])
        while queue and len(distance) < node_limit:
            node = queue.popleft()
            if distance[node] >= hops:
                continue
            for neighbor, edge_index in adjacency.get(node, []):
                selected_edges.add(edge_index)
                if neighbor not in distance and len(distance) < node_limit:
                    distance[neighbor] = distance[node] + 1
                    queue.append(neighbor)
        return {
            "nodes": [self.node_by_id[node] for node in sorted(distance)],
            "edges": [
                records[index]
                for index in sorted(selected_edges)
                if records[index]["src"] in distance and records[index]["dst"] in distance
            ],
            "truncated": len(distance) >= node_limit,
        }

    def communities(self) -> list[dict]:
        return [
            {
                "community": community,
                "size": len(group),
                "top_members": list(
                    group.sort_values("pagerank", ascending=False)["node_id"].head(5)
                ),
            }
            for community, group in self.metrics.groupby("community", sort=True)
        ]

    def raw(self, ref: str) -> dict | None:
        if "#" not in ref:
            return None
        filename, locator = ref.split("#", 1)
        allowed = {
            "01_fir_docs.jsonl": ("fir_id", "jsonl"),
            "03_fir_entities.jsonl": ("mention_id", "jsonl"),
            "03b_fir_relations.jsonl": ("fir_id", "jsonl"),
            "04_cdr_calls.parquet": ("call_id", "parquet"),
            "05_txn_edges.parquet": ("txn_id", "parquet"),
            "06_sightings.jsonl": ("sighting_id", "jsonl"),
        }
        if filename not in allowed:
            return None
        key, kind = allowed[filename]
        record_id = locator.rsplit(":", 1)[0] if filename == "01_fir_docs.jsonl" else locator
        if kind == "jsonl":
            match = next(
                (row for row in self._jsonl(filename) if str(row.get(key)) == record_id),
                None,
            )
        else:
            frame = pd.read_parquet(self.run_dir / filename)
            rows = frame.loc[frame[key].astype(str) == record_id]
            match = rows.iloc[0].to_dict() if len(rows) else None
        return {"ref": ref, "record": match} if match else None

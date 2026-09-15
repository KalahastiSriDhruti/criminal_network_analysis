from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from crimenet.analytics.centrality import person_communication_projection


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
        self.er_clusters = self._jsonl("08_er_clusters.jsonl")
        ledger_path = self.run_dir / "15_ledger.json"
        self.ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"metrics": []}
        self.node_by_id = {
            row.node_id: self._node_record(row) for row in self.nodes.itertuples(index=False)
        }
        self._edge_meta: list[tuple[str, str, str, float]] | None = None
        self._adjacency: dict[str, list[int]] | None = None
        self._source_cache: dict[str, object] = {}
        self._communities_cache: list[dict] | None = None

    def _jsonl(self, name: str) -> list[dict]:
        path = self.run_dir / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line]

    @staticmethod
    def _decode(value: object) -> object:
        if isinstance(value, str) and value[:1] in {"{", "["}:
            try:
                return RunStore._decode(json.loads(value))
            except json.JSONDecodeError:
                return value
        if isinstance(value, Mapping):
            return {str(key): RunStore._decode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [RunStore._decode(item) for item in value]
        if hasattr(value, "tolist"):
            return RunStore._decode(value.tolist())
        return value

    def _ensure_graph_index(self) -> None:
        if self._edge_meta is not None and self._adjacency is not None:
            return
        meta: list[tuple[str, str, str, float]] = []
        adjacency: dict[str, list[int]] = {}
        for index, row in enumerate(
            self.edges[["src", "dst", "type", "confidence"]].itertuples(index=False)
        ):
            edge = (str(row.src), str(row.dst), str(row.type), float(row.confidence))
            meta.append(edge)
            adjacency.setdefault(edge[0], []).append(index)
            adjacency.setdefault(edge[1], []).append(index)
        self._edge_meta = meta
        self._adjacency = adjacency

    def _edge_at(self, index: int) -> dict:
        return self._edge_record(self.edges.iloc[index])

    def _compact_edge_at(self, index: int, source_ref_limit: int = 3) -> dict:
        edge = self._edge_at(index)
        refs = edge["source_refs"]
        edge["source_ref_count"] = len(refs)
        edge["source_refs"] = refs[:source_ref_limit]
        edge["source_refs_truncated"] = len(refs) > source_ref_limit
        return edge

    def _compact_node(self, node_id: str, source_ref_limit: int = 3) -> dict:
        node = {**self.node_by_id[node_id], "attrs": dict(self.node_by_id[node_id]["attrs"])}
        refs = node["attrs"].get("source_refs", [])
        node["attrs"]["source_ref_count"] = len(refs)
        node["attrs"]["source_refs"] = refs[:source_ref_limit]
        node["attrs"]["source_refs_truncated"] = len(refs) > source_ref_limit
        return node

    def _edge_allowed(
        self,
        edge_index: int,
        *,
        edge_types: set[str],
        min_confidence: float,
        date_from: str | None = None,
        date_to: str | None = None,
        include_colocated: bool = True,
    ) -> bool:
        assert self._edge_meta is not None
        _, _, edge_type, confidence = self._edge_meta[edge_index]
        if confidence < min_confidence or (edge_types and edge_type not in edge_types):
            return False
        if not include_colocated and edge_type == "CO_LOCATED":
            return False
        if date_from is None and date_to is None:
            return True
        timestamp = str(self.edges.iloc[edge_index]["ts"])
        if timestamp == "Unknown":
            return False
        return not ((date_from and timestamp < date_from) or (date_to and timestamp > date_to))

    def _node_record(self, row: object) -> dict:
        values = row._asdict()
        attrs = self._decode(values.pop("attrs_json", values.pop("attrs", {})))
        return {**values, "attrs": attrs}

    def _edge_record(self, row: object) -> dict:
        values = row._asdict() if hasattr(row, "_asdict") else row.to_dict()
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
        edge_limit: int = 1000,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> dict:
        if root not in self.node_by_id:
            raise KeyError(root)
        self._ensure_graph_index()
        assert self._edge_meta is not None and self._adjacency is not None
        distance = {root: 0}
        selected_edges: set[int] = set()
        queue = deque([root])
        while queue and len(distance) < node_limit:
            node = queue.popleft()
            if distance[node] >= hops:
                continue
            for edge_index in self._adjacency.get(node, []):
                src, dst, _, _ = self._edge_meta[edge_index]
                if not self._edge_allowed(
                    edge_index,
                    edge_types=edge_types,
                    min_confidence=min_confidence,
                    date_from=date_from,
                    date_to=date_to,
                ):
                    continue
                neighbor = dst if src == node else src
                selected_edges.add(edge_index)
                if neighbor not in distance and len(distance) < node_limit:
                    distance[neighbor] = distance[node] + 1
                    queue.append(neighbor)
        eligible_edges = [
            index
            for index in selected_edges
            if self._edge_meta[index][0] in distance and self._edge_meta[index][1] in distance
        ]
        eligible_edges.sort(
            key=lambda index: (
                max(
                    distance[self._edge_meta[index][0]],
                    distance[self._edge_meta[index][1]],
                ),
                index,
            )
        )
        returned_edges = eligible_edges[:edge_limit]
        return {
            "nodes": [self._compact_node(node) for node in sorted(distance)],
            "edges": [self._compact_edge_at(index) for index in returned_edges],
            "truncated": len(distance) >= node_limit or len(eligible_edges) > edge_limit,
            "limits": {"nodes": node_limit, "edges": edge_limit},
        }

    def shortest_path(
        self,
        source: str,
        target: str,
        *,
        max_hops: int,
        edge_types: set[str],
        min_confidence: float,
        include_colocated: bool = False,
    ) -> dict | None:
        paths = self.shortest_paths(
            source,
            target,
            max_hops=max_hops,
            edge_types=edge_types,
            min_confidence=min_confidence,
            include_colocated=include_colocated,
            limit=1,
        )
        return paths[0] if paths else None

    def shortest_paths(
        self,
        source: str,
        target: str,
        *,
        max_hops: int,
        edge_types: set[str],
        min_confidence: float,
        include_colocated: bool = False,
        limit: int = 5,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:
        if source not in self.node_by_id or target not in self.node_by_id:
            raise KeyError(source if source not in self.node_by_id else target)
        self._ensure_graph_index()
        assert self._edge_meta is not None and self._adjacency is not None
        distance = {source: 0}
        parents: dict[str, list[tuple[str, int]]] = {source: []}
        queue = deque([(source, 0)])
        target_depth: int | None = None
        while queue:
            node, depth = queue.popleft()
            if depth >= max_hops or (target_depth is not None and depth >= target_depth):
                continue
            for edge_index in self._adjacency.get(node, []):
                src, dst, _, _ = self._edge_meta[edge_index]
                if not self._edge_allowed(
                    edge_index,
                    edge_types=edge_types,
                    min_confidence=min_confidence,
                    date_from=date_from,
                    date_to=date_to,
                    include_colocated=include_colocated,
                ):
                    continue
                neighbor = dst if src == node else src
                next_depth = depth + 1
                if neighbor not in distance:
                    distance[neighbor] = next_depth
                    parents[neighbor] = [(node, edge_index)]
                    queue.append((neighbor, depth + 1))
                    if neighbor == target:
                        target_depth = next_depth
                elif distance[neighbor] == next_depth and len(parents[neighbor]) < limit:
                    parents[neighbor].append((node, edge_index))
        if target not in distance:
            return []

        paths: list[tuple[list[str], list[int]]] = []

        def recover(node: str, nodes: list[str], edges: list[int]) -> None:
            if len(paths) >= limit:
                return
            if node == source:
                paths.append((list(reversed(nodes)), list(reversed(edges))))
                return
            for parent, edge_index in parents[node]:
                recover(parent, [*nodes, parent], [*edges, edge_index])

        recover(target, [target], [])
        output = []
        seen: set[tuple[str, ...]] = set()
        for node_ids, edge_indices in paths:
            signature = tuple(node_ids)
            if signature in seen:
                continue
            seen.add(signature)
            output.append(
                {
                    "source": source,
                    "target": target,
                    "hops": len(edge_indices),
                    "nodes": [self.node_by_id[node_id] for node_id in node_ids],
                    "edges": [self._edge_at(index) for index in edge_indices],
                }
            )
        return output[:limit]

    def communities(self) -> list[dict]:
        if self._communities_cache is not None:
            return self._communities_cache
        projection = person_communication_projection(self.nodes, self.edges)
        summaries = [
            {
                "community": community,
                "size": len(group),
                "cohesion": float(projection.subgraph(group["node_id"]).size(weight=None))
                / max(len(group) * (len(group) - 1) / 2, 1),
                "dominant_edge_type": "CALLED" if len(group) > 1 else "Unknown",
                "top_members": list(
                    group.sort_values("pagerank", ascending=False)["node_id"].head(5)
                ),
            }
            for community, group in self.metrics.groupby("community", sort=True)
        ]
        self._communities_cache = summaries
        return summaries

    def review_queue(self, decisions: dict[str, dict]) -> list[dict]:
        mentions = {row["mention_id"]: row for row in self._jsonl("03_fir_entities.jsonl")}
        cluster_by_ref = {
            member: row["canonical_id"]
            for row in self.er_clusters
            for member in row.get("member_refs", [])
        }
        from .reviews import pair_id

        output = []
        for row in self.er_queue:
            review_id = pair_id(row["pair"])
            left, right = row["pair"]
            output.append(
                {
                    **row,
                    "pair_id": review_id,
                    "left_record": mentions.get(left),
                    "right_record": mentions.get(right),
                    "left_entity_id": cluster_by_ref.get(left),
                    "right_entity_id": cluster_by_ref.get(right),
                    "decision": decisions.get(review_id),
                }
            )
        return output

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
        span: list[int] | None = None
        if filename == "01_fir_docs.jsonl":
            record_id, span_text = locator.rsplit(":", 1)
            if "-" in span_text:
                start, end = span_text.split("-", 1)
                if start.isdigit() and end.isdigit():
                    span = [int(start), int(end)]
        else:
            record_id = locator
        if kind == "jsonl":
            if filename not in self._source_cache:
                self._source_cache[filename] = self._jsonl(filename)
            rows = self._source_cache[filename]
            assert isinstance(rows, list)
            if filename == "03b_fir_relations.jsonl" and locator.count(":") >= 2:
                match = next(
                    (
                        row
                        for row in rows
                        if ":".join(
                            (
                                str(row.get("fir_id")),
                                str(row.get("head_mention")),
                                str(row.get("tail_mention")),
                            )
                        )
                        == locator
                    ),
                    None,
                )
            else:
                match = next(
                    (row for row in rows if str(row.get(key)) == record_id),
                    None,
                )
        else:
            if filename not in self._source_cache:
                self._source_cache[filename] = pd.read_parquet(self.run_dir / filename)
            frame = self._source_cache[filename]
            assert isinstance(frame, pd.DataFrame)
            rows = frame.loc[frame[key].astype(str) == record_id]
            match = rows.iloc[0].to_dict() if len(rows) else None
        if not match:
            return None
        output = {"ref": ref, "record": self._decode(match)}
        if span is not None:
            output["span"] = span
            text = str(match.get("text", ""))
            output["excerpt"] = text[span[0] : span[1]]
        return output

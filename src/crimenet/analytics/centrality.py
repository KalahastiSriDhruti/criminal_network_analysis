from __future__ import annotations

import json
from collections import defaultdict

import networkx as nx
import pandas as pd

from crimenet.schema.artifacts import MetricRow


def person_communication_projection(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
) -> nx.Graph:
    """Project Phone CALLED Phone paths onto their source-linked Person owners."""

    people = set(nodes.loc[nodes["label"] == "Person", "node_id"])
    graph = nx.Graph()
    graph.add_nodes_from(sorted(people))
    phone_owners: dict[str, set[str]] = defaultdict(set)
    uses = edges.loc[edges["type"] == "USES"]
    for row in uses.itertuples(index=False):
        if row.src in people:
            phone_owners[row.dst].add(row.src)
        elif row.dst in people:
            phone_owners[row.src].add(row.dst)

    calls = edges.loc[edges["type"] == "CALLED"]
    for row in calls.itertuples(index=False):
        for left in phone_owners.get(row.src, ()):
            for right in phone_owners.get(row.dst, ()):
                if left == right:
                    continue
                if graph.has_edge(left, right):
                    graph[left][right]["weight"] += 1.0
                else:
                    graph.add_edge(left, right, weight=1.0)
    return graph


def _reachable_pairs(graph: nx.Graph) -> int:
    return sum(len(component) * (len(component) - 1) // 2 for component in nx.connected_components(graph))


def kpp_neg_fragmentation(graph: nx.Graph) -> dict[str, float]:
    baseline = _reachable_pairs(graph)
    component_size = {
        node: len(component)
        for component in nx.connected_components(graph)
        for node in component
    }
    scores: dict[str, float] = {}
    for node in graph:
        possible_without_node = baseline - (component_size[node] - 1)
        reduced = graph.copy()
        reduced.remove_node(node)
        lost_pairs = possible_without_node - _reachable_pairs(reduced)
        scores[node] = lost_pairs / possible_without_node if possible_without_node else 0.0
    return scores


def pagerank_power(
    graph: nx.Graph,
    *,
    alpha: float = 0.85,
    tolerance: float = 1e-10,
    max_iterations: int = 500,
) -> dict[str, float]:
    """Dependency-free weighted PageRank power iteration."""

    node_count = len(graph)
    if node_count == 0:
        return {}
    rank = {node: 1.0 / node_count for node in graph}
    weighted_degree = {
        node: sum(float(data.get("weight", 1.0)) for _, _, data in graph.edges(node, data=True))
        for node in graph
    }
    for _ in range(max_iterations):
        dangling = sum(rank[node] for node, degree in weighted_degree.items() if degree == 0)
        updated = {
            node: (1 - alpha) / node_count + alpha * dangling / node_count for node in graph
        }
        for source in graph:
            if weighted_degree[source] == 0:
                continue
            for target, data in graph[source].items():
                weight = float(data.get("weight", 1.0))
                updated[target] += alpha * rank[source] * weight / weighted_degree[source]
        if sum(abs(updated[node] - rank[node]) for node in graph) < tolerance:
            return updated
        rank = updated
    raise RuntimeError("PageRank power iteration did not converge")


def compute_person_metrics(nodes: pd.DataFrame, edges: pd.DataFrame) -> tuple[MetricRow, ...]:
    graph = person_communication_projection(nodes, edges)
    if not graph:
        return ()
    degree = dict(graph.degree())
    betweenness = nx.betweenness_centrality(graph, normalized=True, weight=None)
    pagerank = pagerank_power(graph)
    if graph.number_of_edges():
        eigenvector = nx.eigenvector_centrality(graph, max_iter=1000, weight="weight")
        communities = list(nx.community.greedy_modularity_communities(graph, weight="weight"))
    else:
        eigenvector = {node: 0.0 for node in graph}
        communities = [frozenset({node}) for node in sorted(graph)]
    community_by_node = {
        node: f"C-{index:03d}"
        for index, community in enumerate(
            sorted(communities, key=lambda members: (-len(members), min(members)))
        )
        for node in community
    }
    fragmentation = kpp_neg_fragmentation(graph)
    articulation = set(nx.articulation_points(graph))
    return tuple(
        MetricRow(
            node_id=node,
            degree=float(degree[node]),
            betweenness=betweenness[node],
            eigenvector=eigenvector[node],
            pagerank=pagerank[node],
            kpp_neg=fragmentation[node],
            community=community_by_node[node],
            bridge=node in articulation,
        )
        for node in sorted(graph)
    )


def read_graph_parquet(node_path: str, edge_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = pd.read_parquet(node_path)
    edges = pd.read_parquet(edge_path)
    # Validate JSON contracts before analytics so malformed provenance never disappears silently.
    for value in nodes["attrs_json"]:
        json.loads(value)
    for value in edges["attrs_json"]:
        json.loads(value)
    return nodes, edges

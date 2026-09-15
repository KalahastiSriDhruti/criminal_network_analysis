import json

import pandas as pd

from crimenet.analytics.centrality import compute_person_metrics, person_communication_projection


def _frames():
    nodes = pd.DataFrame(
        [
            {"node_id": "p1", "label": "Person", "attrs_json": "{}"},
            {"node_id": "p2", "label": "Person", "attrs_json": "{}"},
            {"node_id": "p3", "label": "Person", "attrs_json": "{}"},
            {"node_id": "f1", "label": "Phone", "attrs_json": "{}"},
            {"node_id": "f2", "label": "Phone", "attrs_json": "{}"},
            {"node_id": "f3", "label": "Phone", "attrs_json": "{}"},
        ]
    )
    rows = [
        ("p1", "f1", "USES"),
        ("p2", "f2", "USES"),
        ("p3", "f3", "USES"),
        ("f1", "f2", "CALLED"),
        ("f2", "f3", "CALLED"),
    ]
    edges = pd.DataFrame(
        [
            {"src": src, "dst": dst, "type": edge_type, "attrs_json": json.dumps({})}
            for src, dst, edge_type in rows
        ]
    )
    return nodes, edges


def test_person_projection_uses_explicit_phone_ownership() -> None:
    nodes, edges = _frames()
    graph = person_communication_projection(nodes, edges)
    assert set(graph.edges()) == {("p1", "p2"), ("p2", "p3")}


def test_middle_actor_is_bridge_and_highest_kpp_neg() -> None:
    metrics = {row.node_id: row for row in compute_person_metrics(*_frames())}
    assert metrics["p2"].bridge is True
    assert metrics["p2"].betweenness > metrics["p1"].betweenness
    assert metrics["p2"].kpp_neg > metrics["p1"].kpp_neg

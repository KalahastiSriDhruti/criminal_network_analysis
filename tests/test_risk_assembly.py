from __future__ import annotations

import json

import pandas as pd

from crimenet.analytics.assemble import assemble_person_risk


def test_risk_assembly_requires_two_sources_and_complete_evidence() -> None:
    nodes = pd.DataFrame(
        [
            {"node_id": "p1", "label": "Person", "attrs_json": json.dumps({"source_refs": ["fir#1"]})},
            {"node_id": "p2", "label": "Person", "attrs_json": json.dumps({"source_refs": ["fir#2"]})},
            {"node_id": "f1", "label": "Phone", "attrs_json": json.dumps({"value": "9876543210"})},
        ]
    )
    edges = pd.DataFrame(
        [
            {"src": "p1", "dst": "FIR-1", "type": "MENTIONED_IN", "source_refs_json": '["fir#1"]'},
            {"src": "p1", "dst": "f1", "type": "USES", "source_refs_json": '["rel#1"]'},
            {"src": "f1", "dst": "other", "type": "CALLED", "source_refs_json": '["call#1"]'},
            {"src": "p2", "dst": "FIR-2", "type": "MENTIONED_IN", "source_refs_json": '["fir#2"]'},
        ]
    )
    metrics = pd.DataFrame(
        [
            {"node_id": "p1", "betweenness": 1.0, "pagerank": 1.0, "kpp_neg": 0.1, "bridge": True},
            {"node_id": "p2", "betweenness": 0.0, "pagerank": 0.0, "kpp_neg": 0.0, "bridge": False},
        ]
    )
    result = assemble_person_risk(nodes, edges, metrics, [])
    rows = {row["person_id"]: row for row in result.risk_rows}
    assert rows["p1"]["label"] == "Potential Suspect"
    assert rows["p2"]["label"] == "Insufficient evidence"
    assessment = next(item for item in result.evidence if item.person_id == "p1")
    assert len(assessment.contributions) >= 2
    assert all(item.source_refs for item in assessment.evidence)

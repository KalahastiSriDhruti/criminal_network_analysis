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


def test_risk_assembly_uses_owned_account_transactions_with_provenance() -> None:
    nodes = pd.DataFrame(
        [
            {"node_id": "p1", "label": "Person", "attrs_json": '{"source_refs":["fir#1"]}'},
            {"node_id": "phone1", "label": "Phone", "attrs_json": '{"value":"9876543210"}'},
            {"node_id": "account1", "label": "Account", "attrs_json": '{"value":"SUTRA1"}'},
            {"node_id": "account2", "label": "Account", "attrs_json": '{"value":"SUTRA2"}'},
        ]
    )
    edges = pd.DataFrame(
        [
            {"src": "p1", "dst": "FIR-1", "type": "MENTIONED_IN", "weight": 1.0, "attrs_json": "{}", "source_refs_json": '["fir#1"]'},
            {"src": "p1", "dst": "phone1", "type": "USES", "weight": 1.0, "attrs_json": "{}", "source_refs_json": '["rel#1"]'},
            {"src": "p1", "dst": "account1", "type": "OWNS", "weight": 1.0, "attrs_json": "{}", "source_refs_json": '["registry#1"]'},
            {"src": "account2", "dst": "account1", "type": "TRANSACTED_WITH", "weight": 500000.0, "attrs_json": '{"amount_inr":500000,"is_flagged":true,"typology":"structuring"}', "source_refs_json": '["txn#1"]'},
        ]
    )
    metrics = pd.DataFrame(
        [
            {"node_id": "p1", "betweenness": 0.0, "pagerank": 0.0, "kpp_neg": 0.0, "bridge": False},
        ]
    )
    result = assemble_person_risk(nodes, edges, metrics, [])
    row = result.risk_rows[0]
    contributions = json.loads(row["contributions_json"])
    finance = {
        item["feature"]: item for item in contributions if item["feature"] in {
            "aml_flagged_inbound_inr", "structuring_detected"
        }
    }
    assert set(finance) == {"aml_flagged_inbound_inr", "structuring_detected"}
    assert all(item["source_refs"] == ["txn#1"] for item in finance.values())
    assert row["n_sources"] == 3

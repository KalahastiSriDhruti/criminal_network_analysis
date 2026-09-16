from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pandas as pd

from crimenet.graph.build import build_graph
from crimenet.graph.neo4j_loader import _edge_query, _node_query, batched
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
from crimenet.schema.enums import CrimeType, PlateStatus, ReviewState


def _fixture_graph():
    fir = FIRDocument(
        fir_id="FIR-1",
        station="Central",
        date=date(2026, 1, 1),
        text="A" * 100,
        crime_type_hint=CrimeType.THEFT,
        ipc_sections_raw=["BNS 303"],
    )
    person = FIRMention(
        mention_id="person-1",
        fir_id="FIR-1",
        type="PERSON",
        surface="Ravi Kumar",
        normalised="ravi kumar",
        span=(10, 20),
        confidence=0.95,
        source_ref="01_fir_docs.jsonl#FIR-1:10-20",
    )
    phone = FIRMention(
        mention_id="phone-1",
        fir_id="FIR-1",
        type="PHONE",
        surface="+91 98765 43210",
        normalised="9876543210",
        span=(30, 43),
        confidence=1.0,
        source_ref="01_fir_docs.jsonl#FIR-1:30-43",
    )
    cluster = ERCluster(
        canonical_id="entity-ravi",
        member_refs=["person-1"],
        merge_evidence=[],
        confidence=0.95,
        review_state=ReviewState.SKIPPED,
    )
    relation = FIRRelation(
        fir_id="FIR-1",
        head_mention="person-1",
        tail_mention="phone-1",
        relation="USES_PHONE",
        confidence=0.9,
        evidence_span=(10, 43),
    )
    call = CallRecord(
        ts=datetime(2026, 1, 1, 8, tzinfo=UTC),
        call_id="CALL-1",
        caller_msisdn="9876543210",
        callee_msisdn="9000000000",
        duration_s=60,
        tower_id="T-1",
        imei="IMEI-1",
    )
    transaction = TransactionRecord(
        ts=datetime(2026, 1, 1, 9, tzinfo=UTC),
        txn_id="TXN-1",
        src_account="SUTRA-1",
        dst_account="SUTRA-2",
        amount_inr=2500,
        channel="UPI",
        saml_typology="none",
        is_flagged=False,
    )
    identity = IdentityRegistryRecord(
        registry_id="REG-1",
        phones=["9876543210"],
        accounts=["SUTRA-1"],
        source_ref="00_identity_registry.jsonl#REG-1",
    )
    sighting = SightingRecord(
        ts=datetime(2026, 1, 1, 10, tzinfo=UTC),
        sighting_id="S-1",
        camera_id="CAM-1",
        crop_path="crops/1.jpg",
        plate_read="KA01AB1234",
        plate_conf=0.98,
        plate_status=PlateStatus.READ,
        vehicle_id="V-1",
    )
    return build_graph(
        clusters=[cluster],
        mentions=[person, phone],
        firs=[fir],
        calls=[call],
        transactions=[transaction],
        sightings=[sighting],
        relations=[relation],
        identities=[identity],
    )


def test_build_graph_creates_typed_provenanced_records() -> None:
    graph = _fixture_graph()
    node_labels = {str(node.label) for node in graph.nodes}
    edge_types = {str(edge.type) for edge in graph.edges}
    assert {"Person", "Phone", "Account", "Vehicle", "Camera", "FIR"} <= node_labels
    assert {
        "MENTIONED_IN",
        "USES",
        "OWNS",
        "CALLED",
        "TRANSACTED_WITH",
        "OBSERVED_AT",
    } <= edge_types
    assert all(node.attrs["source_refs"] for node in graph.nodes)
    assert all(edge.source_refs for edge in graph.edges)
    assert "null" not in json.dumps(
        [node.model_dump(mode="json") for node in graph.nodes]
        + [edge.model_dump(mode="json") for edge in graph.edges]
    )


def test_parquet_contract_has_no_nulls(tmp_path) -> None:
    graph = _fixture_graph()
    node_path, edge_path = write_graph_parquet(tmp_path, graph.nodes, graph.edges)
    nodes = pd.read_parquet(node_path)
    edges = pd.read_parquet(edge_path)
    assert not nodes.isna().any().any()
    assert not edges.isna().any().any()
    assert json.loads(nodes.iloc[0].attrs_json)["source_refs"]
    assert json.loads(edges.iloc[0].source_refs_json)


def test_loader_batches_and_rejects_dynamic_cypher_tokens() -> None:
    assert list(batched(list(range(11)), 5)) == [list(range(5)), list(range(5, 10)), [10]]
    assert "`Person`" in _node_query("Person")
    assert "`CALLED`" in _edge_query("CALLED")
    for invalid in ("Person) MATCH (n)", "CALLED]->()"):
        try:
            _node_query(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid dynamic label was accepted")

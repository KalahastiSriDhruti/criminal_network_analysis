from __future__ import annotations

import json
from pathlib import Path

from crimenet.api.audit import append_audit
from crimenet.api.case_export import build_case_record, render_case_pdf
from crimenet.api.extract import extract_adhoc
from crimenet.api.main import app
from crimenet.api.reviews import append_decision, pair_id, read_decisions
from crimenet.api.store import RunStore


def test_api_routes_are_registered() -> None:
    paths = {route.path for route in app.routes}
    assert {
        "/health",
        "/suspects",
        "/suspects/{person_id}/evidence",
        "/entities/{entity_id}",
        "/entities/{entity_id}/timeline",
        "/graph/subgraph",
        "/graph/paths",
        "/communities",
        "/anomalies",
        "/er/queue",
        "/er/queue/{review_pair_id}",
        "/extract/adhoc",
        "/raw/{ref:path}",
        "/eval/ledger",
        "/export/{entity_id}",
    } <= paths
    assert "/docs" not in paths
    export_route = next(route for route in app.routes if route.path == "/export/{entity_id}")
    assert export_route.methods == {"POST"}
    cors = next(item for item in app.user_middleware if item.cls.__name__ == "CORSMiddleware")
    assert "http://127.0.0.1:5173" in cors.kwargs["allow_origins"]


def test_run_store_serves_ranked_entities_and_subgraphs() -> None:
    store = RunStore(Path(__file__).parent / "fixtures/stub_run")
    suspects = store.suspects(limit=3)
    assert len(suspects) == 3
    node_id = suspects[0]["person_id"]
    assert store.entity(node_id)
    result = store.subgraph(
        node_id,
        hops=1,
        edge_types=set(),
        min_confidence=0.0,
        node_limit=2,
        edge_limit=1,
    )
    assert 1 <= len(result["nodes"]) <= 2
    assert len(result["edges"]) <= 1
    assert store.ledger["metrics"]
    target = result["edges"][0]["dst"]
    path = store.shortest_path(
        node_id,
        target,
        max_hops=2,
        edge_types=set(),
        min_confidence=0.0,
    )
    assert path and path["hops"] == 1


def test_shortest_path_respects_type_filter() -> None:
    store = RunStore(Path(__file__).parent / "fixtures/stub_run")
    result = store.shortest_path(
        "P-0001",
        "P-0003",
        max_hops=2,
        edge_types={"CALLED"},
        min_confidence=0.0,
    )
    assert result and result["hops"] == 2
    assert {edge["type"] for edge in result["edges"]} == {"CALLED"}


def test_audit_log_is_append_only(monkeypatch, tmp_path) -> None:
    target = tmp_path / "audit.jsonl"
    monkeypatch.setenv("SUTRA_AUDIT_LOG", str(target))
    append_audit(actor="analyst", route="/suspects", method="GET", status=200)
    append_audit(actor="analyst", route="/entities/P-1", method="GET", status=404)
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["route"] == "/suspects"
    assert rows[1]["status"] == 404


def test_review_decisions_are_append_only(monkeypatch, tmp_path) -> None:
    target = tmp_path / "decisions.jsonl"
    monkeypatch.setenv("SUTRA_ER_DECISIONS", str(target))
    pair = ["mention-a", "mention-b"]
    accepted = append_decision(
        pair=pair,
        decision="accepted",
        actor="administrator",
        reason="Same verified phone",
    )
    rejected = append_decision(
        pair=pair,
        decision="rejected",
        actor="administrator",
        reason="Conflicting identity documents",
    )
    rows = target.read_text().splitlines()
    assert len(rows) == 2
    assert accepted["pair_id"] == rejected["pair_id"] == pair_id(pair)
    assert read_decisions()[pair_id(pair)]["decision"] == "rejected"


def test_adhoc_extraction_is_explicitly_rule_only() -> None:
    result = extract_adhoc(
        "ADHOC-1",
        "The caller used mobile 9876543210 and vehicle KA 01 AB 1234 for Rs 5 lakh.",
    )
    assert result["mode"] == "rule_fallback"
    assert result["model_used"] is False
    assert {row["type"] for row in result["mentions"]} >= {"PHONE", "VEHICLE", "AMOUNT"}
    assert result["relations"] == []


def test_case_export_resolves_evidence_and_renders_pdf() -> None:
    store = RunStore(Path(__file__).parent / "fixtures/stub_run")
    case = build_case_record(store, "P-0001")
    assert case is not None
    assert case["risk_evidence"]["person_id"] == "P-0001"
    assert case["resolved_sources"]
    assert case["unresolved_source_refs"] == []
    assert render_case_pdf(case).startswith(b"%PDF-")


def test_raw_fir_reference_returns_exact_span() -> None:
    store = RunStore(Path(__file__).parent / "fixtures/stub_run")
    result = store.raw("01_fir_docs.jsonl#FIR-2026-0001:10-20")
    assert result is not None
    assert result["span"] == [10, 20]
    assert result["excerpt"] == result["record"]["text"][10:20]

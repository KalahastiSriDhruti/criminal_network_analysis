from __future__ import annotations

import json
from pathlib import Path

from crimenet.api.audit import append_audit
from crimenet.api.main import app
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
        "/communities",
        "/anomalies",
        "/er/queue",
        "/raw/{ref:path}",
        "/eval/ledger",
    } <= paths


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
    )
    assert result["nodes"]
    assert store.ledger["metrics"]


def test_audit_log_is_append_only(monkeypatch, tmp_path) -> None:
    target = tmp_path / "audit.jsonl"
    monkeypatch.setenv("SUTRA_AUDIT_LOG", str(target))
    append_audit(actor="analyst", route="/suspects", method="GET", status=200)
    append_audit(actor="analyst", route="/entities/P-1", method="GET", status=404)
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["route"] == "/suspects"
    assert rows[1]["status"] == 404

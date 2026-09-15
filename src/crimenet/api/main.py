from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request

from .audit import append_audit
from .store import RunStore

app = FastAPI(title="Sutra API", version="0.2.0")


@dataclass(frozen=True)
class Actor:
    name: str
    role: str


def require_token(request: Request, authorization: str = Header(default="")) -> Actor:
    supplied = authorization.removeprefix("Bearer ")
    tokens = {
        os.getenv("API_TOKEN", ""): Actor("analyst", "analyst"),
        os.getenv("ADMIN_API_TOKEN", ""): Actor("administrator", "admin"),
    }
    actor = next(
        (
            value
            for token, value in tokens.items()
            if token and secrets.compare_digest(supplied, token)
        ),
        None,
    )
    if actor is None:
        raise HTTPException(status_code=401, detail="Valid bearer token required")
    request.state.actor = actor.name
    return actor


@lru_cache(maxsize=1)
def get_store() -> RunStore:
    default = Path(__file__).resolve().parents[3] / "tests/fixtures/stub_run"
    return RunStore(Path(os.getenv("SUTRA_RUN", str(default))))


AUTH_DEPENDENCY = Depends(require_token)
STORE_DEPENDENCY = Depends(get_store)
MIN_SCORE_QUERY = Query(0, ge=0, le=100)
RESULT_LIMIT_QUERY = Query(20, ge=1, le=100)
ANOMALY_LIMIT_QUERY = Query(100, ge=1, le=1000)
HOPS_QUERY = Query(1, ge=1, le=4)
CONFIDENCE_QUERY = Query(0.6, ge=0, le=1)


@app.middleware("http")
async def audit_requests(request: Request, call_next):
    response = await call_next(request)
    actor = getattr(request.state, "actor", "unauthenticated")
    entity_id = request.path_params.get(
        "entity_id", request.path_params.get("person_id", "Unknown")
    )
    append_audit(
        actor=actor,
        route=request.url.path,
        method=request.method,
        status=response.status_code,
        entity_id=entity_id,
    )
    return response


@app.get("/health")
def health(_: Actor = AUTH_DEPENDENCY) -> dict[str, str]:
    return {"status": "ok", "time": datetime.now(UTC).isoformat()}


@app.get("/suspects")
def suspects(
    min_score: int = MIN_SCORE_QUERY,
    community: str | None = None,
    limit: int = RESULT_LIMIT_QUERY,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> list[dict]:
    return store.suspects(min_score=min_score, community=community, limit=limit)


@app.get("/suspects/{person_id}/evidence")
def evidence(
    person_id: str,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> dict:
    if person_id not in store.evidence:
        raise HTTPException(status_code=404, detail="Evidence record not found")
    return store.evidence[person_id]


@app.get("/entities/{entity_id}")
def entity(
    entity_id: str,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> dict:
    result = store.entity(entity_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Entity not found")
    return result


@app.get("/entities/{entity_id}/timeline")
def timeline(
    entity_id: str,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> list[dict]:
    if entity_id not in store.node_by_id:
        raise HTTPException(status_code=404, detail="Entity not found")
    return store.timeline(entity_id)


@app.get("/graph/subgraph")
def subgraph(
    root: str,
    hops: int = HOPS_QUERY,
    types: str = "",
    min_conf: float = CONFIDENCE_QUERY,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> dict:
    try:
        return store.subgraph(
            root,
            hops=hops,
            edge_types={value for value in types.split(",") if value},
            min_confidence=min_conf,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Root entity not found") from exc


@app.get("/communities")
def communities(
    _: Actor = AUTH_DEPENDENCY, store: RunStore = STORE_DEPENDENCY
) -> list[dict]:
    return store.communities()


@app.get("/anomalies")
def anomalies(
    detector: str | None = None,
    limit: int = ANOMALY_LIMIT_QUERY,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> list[dict]:
    rows = store.anomalies
    if detector:
        rows = [row for row in rows if row["detector"] == detector]
    return rows[:limit]


@app.get("/er/queue")
def er_queue(
    _: Actor = AUTH_DEPENDENCY, store: RunStore = STORE_DEPENDENCY
) -> list[dict]:
    return store.er_queue


@app.get("/raw/{ref:path}")
def raw(
    ref: str,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> dict:
    result = store.raw(ref)
    if result is None:
        raise HTTPException(status_code=404, detail="Source reference not found")
    return result


@app.get("/eval/ledger")
def ledger(
    _: Actor = AUTH_DEPENDENCY, store: RunStore = STORE_DEPENDENCY
) -> dict:
    return store.ledger

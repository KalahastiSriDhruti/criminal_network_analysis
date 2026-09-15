from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .audit import append_audit
from .case_export import build_case_record, render_case_pdf
from .extract import extract_adhoc
from .reviews import append_decision, pair_id, read_decisions
from .store import RunStore

app = FastAPI(
    title="Sutra API",
    version="0.3.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "SUTRA_CORS_ORIGINS",
            "http://127.0.0.1:4173,http://127.0.0.1:5173,http://localhost:5173",
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


@dataclass(frozen=True)
class Actor:
    name: str
    role: str


class ReviewDecision(BaseModel):
    decision: Literal["accepted", "rejected"]
    reason: str = Field(min_length=1, max_length=1000)


class AdhocDocument(BaseModel):
    fir_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=100_000)


def require_token(request: Request, authorization: str = Header(default="")) -> Actor:
    supplied = authorization.removeprefix("Bearer ")
    tokens = {
        os.getenv("API_TOKEN", ""): Actor("analyst", "analyst"),
        os.getenv("ADMIN_API_TOKEN", ""): Actor("supervisor", "supervisor"),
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


TOKEN_DEPENDENCY = Depends(require_token)


def require_admin(actor: Actor = TOKEN_DEPENDENCY) -> Actor:
    if actor.role != "supervisor":
        raise HTTPException(status_code=403, detail="Supervisor role required")
    return actor


@lru_cache(maxsize=1)
def get_store() -> RunStore:
    default = Path(__file__).resolve().parents[3] / "data/runs/latest"
    return RunStore(Path(os.getenv("SUTRA_RUN", str(default))))


AUTH_DEPENDENCY = TOKEN_DEPENDENCY
ADMIN_DEPENDENCY = Depends(require_admin)
STORE_DEPENDENCY = Depends(get_store)
MIN_SCORE_QUERY = Query(0, ge=0, le=100)
RESULT_LIMIT_QUERY = Query(20, ge=1, le=100)
ANOMALY_LIMIT_QUERY = Query(100, ge=1, le=1000)
HOPS_QUERY = Query(1, ge=1, le=4)
NODE_LIMIT_QUERY = Query(80, ge=2, le=400)
EDGE_LIMIT_QUERY = Query(1000, ge=1, le=5000)
CONFIDENCE_QUERY = Query(0.6, ge=0, le=1)
MAX_PATH_HOPS_QUERY = Query(4, ge=1, le=8)
PATH_LIMIT_QUERY = Query(5, ge=1, le=5)
DATE_FROM_QUERY = Query(None, alias="from")
DATE_TO_QUERY = Query(None, alias="to")


@app.middleware("http")
async def audit_requests(request: Request, call_next):
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        actor = getattr(request.state, "actor", "unauthenticated")
        entity_id = request.path_params.get(
            "entity_id", request.path_params.get("person_id", "Unknown")
        )
        append_audit(
            actor=actor,
            route=request.url.path,
            method=request.method,
            status=status,
            entity_id=entity_id,
        )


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
    node_limit: int = NODE_LIMIT_QUERY,
    edge_limit: int = EDGE_LIMIT_QUERY,
    date_from: str | None = DATE_FROM_QUERY,
    date_to: str | None = DATE_TO_QUERY,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> dict:
    try:
        return store.subgraph(
            root,
            hops=hops,
            edge_types={value for value in types.split(",") if value},
            min_confidence=min_conf,
            node_limit=node_limit,
            edge_limit=edge_limit,
            date_from=date_from,
            date_to=date_to,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Root entity not found") from exc


@app.get("/graph/paths")
def graph_path(
    source: str,
    target: str,
    max_hops: int = MAX_PATH_HOPS_QUERY,
    types: str = "",
    min_conf: float = CONFIDENCE_QUERY,
    include_colocated: bool = False,
    limit: int = PATH_LIMIT_QUERY,
    date_from: str | None = DATE_FROM_QUERY,
    date_to: str | None = DATE_TO_QUERY,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> dict:
    try:
        paths = store.shortest_paths(
            source,
            target,
            max_hops=max_hops,
            edge_types={value for value in types.split(",") if value},
            min_confidence=min_conf,
            include_colocated=include_colocated,
            limit=limit,
            date_from=date_from,
            date_to=date_to,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Source or target entity not found") from exc
    if not paths:
        raise HTTPException(status_code=404, detail="No path found within the requested limits")
    return {"source": source, "target": target, "count": len(paths), "paths": paths}


@app.get("/communities")
def communities(
    _: Actor = AUTH_DEPENDENCY, store: RunStore = STORE_DEPENDENCY
) -> list[dict]:
    return store.communities()


@app.get("/anomalies")
def anomalies(
    detector: str | None = None,
    since: str | None = None,
    limit: int = ANOMALY_LIMIT_QUERY,
    _: Actor = AUTH_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> list[dict]:
    rows = store.anomalies
    if detector:
        rows = [row for row in rows if row["detector"] == detector]
    if since:
        rows = [
            row
            for row in rows
            if str(row.get("occurred_at", row.get("ts", "Unknown"))) != "Unknown"
            and str(row.get("occurred_at", row.get("ts"))) >= since
        ]
    return rows[:limit]


@app.get("/er/queue")
def er_queue(
    _: Actor = AUTH_DEPENDENCY, store: RunStore = STORE_DEPENDENCY
) -> list[dict]:
    decisions = read_decisions()
    return store.review_queue(decisions)


@app.post("/er/queue/{review_pair_id}")
def decide_er_pair(
    review_pair_id: str,
    body: ReviewDecision,
    actor: Actor = ADMIN_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> dict:
    review = next(
        (row for row in store.er_queue if pair_id(row["pair"]) == review_pair_id),
        None,
    )
    if review is None:
        raise HTTPException(status_code=404, detail="Review pair not found")
    return append_decision(
        pair=review["pair"],
        decision=body.decision,
        actor=actor.name,
        reason=body.reason,
    )


@app.post("/extract/adhoc")
def adhoc(
    body: AdhocDocument,
    _: Actor = AUTH_DEPENDENCY,
) -> dict:
    return extract_adhoc(body.fir_id, body.text)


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


@app.post("/export/{entity_id}", response_model=None)
def export_case(
    entity_id: str,
    format: Literal["json", "pdf"] = "json",
    _: Actor = ADMIN_DEPENDENCY,
    store: RunStore = STORE_DEPENDENCY,
) -> dict | Response:
    case = build_case_record(store, entity_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Entity not found")
    if format == "json":
        return case
    return Response(
        render_case_pdf(case),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="sutra-case-export.pdf"'},
    )

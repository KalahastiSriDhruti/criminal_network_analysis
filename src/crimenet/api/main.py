from __future__ import annotations

import os
import secrets
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, Header, HTTPException

app = FastAPI(title="Sutra API", version="0.1.0")


def require_token(authorization: str = Header(default="")) -> str:
    configured = os.getenv("API_TOKEN", "")
    supplied = authorization.removeprefix("Bearer ")
    if not configured or not secrets.compare_digest(supplied, configured):
        raise HTTPException(status_code=401, detail="Valid bearer token required")
    return "analyst"


@app.get("/health")
def health(_: str = Depends(require_token)) -> dict[str, str]:
    return {"status": "ok", "time": datetime.now(UTC).isoformat()}


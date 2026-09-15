from __future__ import annotations

import fcntl
import json
import os
from datetime import UTC, datetime
from pathlib import Path


def append_audit(*, actor: str, route: str, method: str, status: int, entity_id: str = "Unknown") -> None:
    path = Path(os.getenv("SUTRA_AUDIT_LOG", "logs/api_audit.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": datetime.now(UTC).isoformat(),
        "actor": actor,
        "route": route,
        "method": method,
        "status": status,
        "entity_id": entity_id or "Unknown",
    }
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

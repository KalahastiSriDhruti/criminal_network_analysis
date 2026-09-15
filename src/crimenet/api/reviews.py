from __future__ import annotations

import fcntl
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path


def pair_id(pair: list[str] | tuple[str, str]) -> str:
    if len(pair) != 2:
        raise ValueError("entity-resolution review pairs must contain exactly two references")
    canonical = sorted(str(value) for value in pair)
    payload = "\x1f".join(canonical).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def decision_path() -> Path:
    default = Path(__file__).resolve().parents[3] / "logs/er_decisions.jsonl"
    return Path(os.getenv("SUTRA_ER_DECISIONS", str(default)))


def read_decisions(path: Path | None = None) -> dict[str, dict]:
    target = path or decision_path()
    if not target.exists():
        return {}
    decisions: dict[str, dict] = {}
    for line in target.read_text().splitlines():
        if line:
            row = json.loads(line)
            decisions[row["pair_id"]] = row
    return decisions


def append_decision(
    *,
    pair: list[str] | tuple[str, str],
    decision: str,
    actor: str,
    reason: str,
    path: Path | None = None,
) -> dict:
    if decision not in {"accepted", "rejected"}:
        raise ValueError("decision must be accepted or rejected")
    target = path or decision_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "pair_id": pair_id(pair),
        "pair": list(pair),
        "decision": decision,
        "reason": reason.strip() or "No reason provided",
        "actor": actor,
        "decided_at": datetime.now(UTC).isoformat(),
    }
    with target.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return row

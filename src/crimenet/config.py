from __future__ import annotations

import importlib.metadata
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from crimenet.schema.artifacts import RunManifest


@dataclass(frozen=True)
class RunContext:
    id: str
    git_sha: str
    directory: Path
    manifest: RunManifest


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def init_run(
    *,
    root: str | Path = ".",
    initials: str,
    notebook: str,
    params: dict[str, object] | None = None,
    require_clean: bool = True,
    run_number: int = 1,
) -> RunContext:
    project = Path(root).resolve()
    if require_clean and _git(project, "status", "--porcelain"):
        raise RuntimeError("Refusing to start a traceable run from a dirty working tree")
    sha = _git(project, "rev-parse", "HEAD")
    now = datetime.now(UTC)
    run_id = f"{now.date().isoformat()}_r{run_number:02d}_{initials.lower()}"
    directory = project / "data" / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    packages = {}
    for name in ("pydantic", "pandas", "networkx", "faker"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "Unknown"
    manifest = RunManifest(
        run_id=run_id,
        git_sha=sha,
        notebook=notebook,
        started_at=now,
        package_versions=packages,
        params=params or {"mode": "default"},
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return RunContext(id=run_id, git_sha=sha, directory=directory, manifest=manifest)


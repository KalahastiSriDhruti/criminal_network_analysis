from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import google.auth
from google.colab import auth
from googleapiclient.discovery import build

from crimenet.dataops.google_drive import ensure_folder, ensure_layout, upload_file

DRIVE_ROOT_ID = "1ltT6SE1Zscslh4vGJw-K2ww-KKH9auFJ"
RUN_ID = "2026-09-12_r04_syn"
BUNDLE = Path("/content/sutra-r04-world.zip")
STAGE = Path("/content/sutra-r04-world")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if not BUNDLE.is_file():
    raise FileNotFoundError(BUNDLE)
if STAGE.exists():
    raise FileExistsError(STAGE)
STAGE.mkdir(parents=True)
resolved_stage = STAGE.resolve()
with zipfile.ZipFile(BUNDLE) as bundle:
    for member in bundle.infolist():
        destination = (STAGE / member.filename).resolve()
        if not destination.is_relative_to(resolved_stage):
            raise ValueError(f"archive member escapes extraction root: {member.filename}")
    bundle.extractall(STAGE)

run_dir = STAGE / "data" / "runs" / RUN_ID
truth_dir = STAGE / "truth" / RUN_ID
if not run_dir.is_dir() or not truth_dir.is_dir():
    raise ValueError("world bundle does not contain the expected run and truth directories")
expected = {}
for line in (run_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines():
    checksum, name = line.split("  ", 1)
    expected[name] = checksum
actual = {path.name: sha256(path) for path in run_dir.iterdir() if path.name != "checksums.sha256"}
if actual != expected:
    raise ValueError({"expected": expected, "actual": actual})

auth.authenticate_user()
credentials, _ = google.auth.default()
drive = build("drive", "v3", credentials=credentials, cache_discovery=False)
layout = ensure_layout(drive, DRIVE_ROOT_ID)
run_target = ensure_folder(drive, parent_id=layout["runs"], name=RUN_ID)
truth_target = ensure_folder(drive, parent_id=layout["truth"], name=RUN_ID)
run_uploads = [
    upload_file(drive, local_path=path, target_parent_id=run_target)
    for path in sorted(run_dir.iterdir())
    if path.is_file()
]
truth_uploads = [
    upload_file(drive, local_path=path, target_parent_id=truth_target)
    for path in sorted(truth_dir.iterdir())
    if path.is_file()
]
result = {
    "bundle_sha256": sha256(BUNDLE),
    "run": run_uploads,
    "run_id": RUN_ID,
    "truth": truth_uploads,
}
print("WORLD_UPLOAD_COMPLETE", json.dumps(result, sort_keys=True))

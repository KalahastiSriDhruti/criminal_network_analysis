from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

DRIVE_ROOT_ID = "1ltT6SE1Zscslh4vGJw-K2ww-KKH9auFJ"
VERI_FILE_ID = "1WFe5Cx1ic3T0zgGDl5PWEErcrxYkstNs"
VERI_SIZE = 991_444_158
VERI_MD5 = "3ea10500a1b0190dcad2d6b2602910b4"
SOURCE_BUNDLE = Path("/content/sutra-colab-source-e39b0e8.zip")
ROOT = Path("/content/criminal_network_analysis")
ARCHIVE = Path("/content/VeRi.zip")
EXTRACTION_ROOT = Path("/content/veri776_images")
ARTIFACT_DIR = Path("/content/veri776_clip_baseline")


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


if not SOURCE_BUNDLE.is_file():
    raise FileNotFoundError(SOURCE_BUNDLE)
if ROOT.exists():
    raise FileExistsError(f"source extraction root already exists: {ROOT}")
with zipfile.ZipFile(SOURCE_BUNDLE) as source:
    source.extractall(ROOT)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-e",
        str(ROOT),
        "transformers==4.57.6",
        "Pillow>=10,<13",
    ],
    check=True,
)

import google.auth
from google.colab import auth
from googleapiclient.discovery import build

from crimenet.dataops.google_drive import (
    download_file,
    ensure_folder,
    ensure_layout,
    upload_file,
)

auth.authenticate_user()
credentials, _ = google.auth.default()
drive = build("drive", "v3", credentials=credentials, cache_discovery=False)
asset = drive.files().get(
    fileId=VERI_FILE_ID,
    fields="id,name,size,md5Checksum,webViewLink",
).execute()
if int(asset["size"]) != VERI_SIZE or asset["md5Checksum"] != VERI_MD5:
    raise ValueError(f"private VeRi archive metadata changed: {asset}")
if not ARCHIVE.exists():
    download_file(drive, file_id=VERI_FILE_ID, target_path=ARCHIVE)
if ARCHIVE.stat().st_size != VERI_SIZE or digest(ARCHIVE, "md5") != VERI_MD5:
    raise ValueError("downloaded VeRi archive failed size/MD5 verification")

with zipfile.ZipFile(ARCHIVE) as bundle:
    names = bundle.namelist()
    split_counts = {
        split: sum(
            name.startswith(f"VeRi/{split}/") and name.lower().endswith((".jpg", ".jpeg", ".png"))
            for name in names
        )
        for split in ("image_train", "image_test", "image_query")
    }
    readme = bundle.read("VeRi/ReadMe.txt").decode("utf-8", errors="replace")
if not all(split_counts.values()):
    raise ValueError(f"official VeRi split missing: {split_counts}")
print("VERI_LAYOUT", json.dumps({"entries": len(names), "splits": split_counts}, sort_keys=True))
print("VERI_README", readme)

if ARTIFACT_DIR.exists():
    raise FileExistsError(f"append-only output exists: {ARTIFACT_DIR}")
subprocess.run(
    [
        sys.executable,
        str(ROOT / "scripts" / "run_veri_reid.py"),
        str(ARCHIVE),
        str(ARTIFACT_DIR),
        "--extraction-root",
        str(EXTRACTION_ROOT),
        "--batch-size",
        "64",
        "--device",
        "cuda",
    ],
    check=True,
)

metrics_path = ARTIFACT_DIR / "veri776_clip_metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
layout = ensure_layout(drive, DRIVE_ROOT_ID)
target_id = ensure_folder(drive, parent_id=layout["artifacts"], name="veri776_clip_baseline")
uploaded = [
    upload_file(drive, local_path=path, target_parent_id=target_id)
    for path in sorted(ARTIFACT_DIR.iterdir())
]
result = {
    "archive": asset,
    "artifact_sha256": {path.name: digest(path, "sha256") for path in ARTIFACT_DIR.iterdir()},
    "drive": uploaded,
    "metrics": metrics,
    "source_bundle_sha256": digest(SOURCE_BUNDLE, "sha256"),
    "splits": split_counts,
}
print("VERI_COMPLETE", json.dumps(result, sort_keys=True))

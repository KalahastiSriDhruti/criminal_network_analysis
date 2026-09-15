from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import google.auth
import torch
from google.colab import auth
from googleapiclient.discovery import build

from crimenet.dataops.google_drive import (
    download_file,
    ensure_folder,
    ensure_layout,
    upload_file,
)

DRIVE_ROOT_ID = "1ltT6SE1Zscslh4vGJw-K2ww-KKH9auFJ"
RUN_ID = "2026-09-12_r04_syn"
DOCUMENTS = {
    "id": "13ElManEiN71j3_7zX-FNWJBw4R_XTwdR",
    "name": "01_fir_docs.jsonl",
    "md5": "d8a33637a95b7c39f81dfab8b1186c0f",
}
GOLD = {
    "id": "1easljHi5qpiugwnJTSmGqm-8XF9ofv-7",
    "name": "ner_gold.jsonl",
    "md5": "5ac2da932f348341644de624a6f5a677",
}
ROOT = Path("/content/criminal_network_analysis")
INPUT = Path("/content/sutra_b2_input")
OUTPUT = Path("/content/sutra_b2_entities_r04")


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


if not torch.cuda.is_available():
    raise RuntimeError("B2 requires a CUDA accelerator; reconnect Colab to a T4 before running")
if not (ROOT / "scripts" / "run_entity_finetune.py").is_file():
    raise FileNotFoundError("extract the current Sutra source bundle to /content first")
if OUTPUT.exists():
    raise FileExistsError(f"append-only output exists: {OUTPUT}")

auth.authenticate_user()
credentials, _ = google.auth.default()
drive = build("drive", "v3", credentials=credentials, cache_discovery=False)
INPUT.mkdir(parents=True, exist_ok=True)
for spec in (DOCUMENTS, GOLD):
    target = INPUT / spec["name"]
    metadata = drive.files().get(
        fileId=spec["id"], fields="id,name,size,md5Checksum,webViewLink"
    ).execute()
    if metadata.get("md5Checksum") != spec["md5"]:
        raise ValueError(f"Drive input checksum changed: {metadata}")
    download_file(drive, file_id=spec["id"], target_path=target)
    if digest(target, "md5") != spec["md5"]:
        raise ValueError(f"downloaded input failed MD5 verification: {target}")

subprocess.run(
    [
        sys.executable,
        str(ROOT / "scripts" / "run_entity_finetune.py"),
        str(INPUT / DOCUMENTS["name"]),
        str(INPUT / GOLD["name"]),
        str(OUTPUT),
        "--epochs",
        "3",
        "--batch-size",
        "16",
        "--learning-rate",
        "3e-5",
        "--max-length",
        "256",
        "--stride",
        "128",
        "--seed",
        "260903",
    ],
    check=True,
)

model_archive = Path(shutil.make_archive(str(OUTPUT / "inlegalbert_fir_entities_r04"), "zip", OUTPUT / "model"))
layout = ensure_layout(drive, DRIVE_ROOT_ID)
target_id = ensure_folder(
    drive,
    parent_id=layout["models/nlp"],
    name="inlegalbert_fir_entities_r04",
)
artifacts = [
    model_archive,
    OUTPUT / "metrics.json",
    OUTPUT / "splits.json",
    OUTPUT / "validation_predictions.jsonl",
    OUTPUT / "test_predictions.jsonl",
]
uploaded = [upload_file(drive, local_path=path, target_parent_id=target_id) for path in artifacts]
metrics = json.loads((OUTPUT / "metrics.json").read_text())
result = {
    "artifact_sha256": {path.name: digest(path, "sha256") for path in artifacts},
    "drive": uploaded,
    "metrics": metrics,
    "run_id": RUN_ID,
}
print("B2_COMPLETE", json.dumps(result, sort_keys=True))

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

FOLDER_MIME = "application/vnd.google-apps.folder"
DRIVE_LAYOUT = (
    "datasets/raw",
    "datasets/raw/ucinet",
    "datasets/raw/vehiclex",
    "datasets/raw/veri_776",
    "datasets/processed",
    "models/nlp",
    "models/vision",
    "models/onnx",
    "runs",
    "artifacts",
    "logs",
)


def _quote_query(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def find_child(service: Any, *, parent_id: str, name: str, mime_type: str | None = None) -> dict:
    clauses = [
        f"'{_quote_query(parent_id)}' in parents",
        f"name = '{_quote_query(name)}'",
        "trashed = false",
    ]
    if mime_type:
        clauses.append(f"mimeType = '{_quote_query(mime_type)}'")
    result = (
        service.files()
        .list(
            q=" and ".join(clauses),
            fields="files(id,name,mimeType,md5Checksum,size,webViewLink)",
            pageSize=10,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )
    files = result.get("files", [])
    return files[0] if files else {}


def ensure_folder(service: Any, *, parent_id: str, name: str) -> str:
    existing = find_child(service, parent_id=parent_id, name=name, mime_type=FOLDER_MIME)
    if existing:
        return str(existing["id"])
    created = (
        service.files()
        .create(
            body={"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]},
            fields="id",
            supportsAllDrives=True,
        )
        .execute()
    )
    return str(created["id"])


def ensure_layout(
    service: Any, root_id: str, paths: Iterable[str] = DRIVE_LAYOUT
) -> dict[str, str]:
    resolved: dict[str, str] = {".": root_id}
    for path in paths:
        parent_id = root_id
        prefix: list[str] = []
        for part in path.split("/"):
            prefix.append(part)
            key = "/".join(prefix)
            if key not in resolved:
                resolved[key] = ensure_folder(service, parent_id=parent_id, name=part)
            parent_id = resolved[key]
    return resolved


def copy_drive_asset(
    service: Any,
    *,
    source_file_id: str,
    target_parent_id: str,
    target_name: str,
) -> dict:
    """Idempotently copy an accessible Drive file into the Sutra storage tree."""

    existing = find_child(service, parent_id=target_parent_id, name=target_name)
    if existing:
        return existing
    return (
        service.files()
        .copy(
            fileId=source_file_id,
            body={"name": target_name, "parents": [target_parent_id]},
            fields="id,name,mimeType,md5Checksum,size,webViewLink",
            supportsAllDrives=True,
        )
        .execute()
    )

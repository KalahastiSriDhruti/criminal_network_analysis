from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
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
    "truth",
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


def _md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upload_file(
    service: Any,
    *,
    local_path: str | Path,
    target_parent_id: str,
    target_name: str | None = None,
    media_factory: Any | None = None,
) -> dict:
    """Upload once, returning an identical remote file and rejecting remote mutation."""

    source = Path(local_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    name = target_name or source.name
    size = source.stat().st_size
    checksum = _md5(source)
    existing = find_child(service, parent_id=target_parent_id, name=name)
    if existing:
        remote_size = int(existing.get("size", -1))
        remote_md5 = existing.get("md5Checksum")
        if remote_size == size and remote_md5 == checksum:
            return existing
        raise FileExistsError(
            f"append-only Drive target differs from local file: {name}"
        )

    if media_factory is None:
        from googleapiclient.http import MediaFileUpload

        media_factory = MediaFileUpload
    media = media_factory(str(source), resumable=True)
    return (
        service.files()
        .create(
            body={"name": name, "parents": [target_parent_id]},
            media_body=media,
            fields="id,name,mimeType,md5Checksum,size,webViewLink",
            supportsAllDrives=True,
        )
        .execute()
    )


def download_file(
    service: Any,
    *,
    file_id: str,
    target_path: str | Path,
    downloader_factory: Any | None = None,
) -> Path:
    """Download a Drive file to a new local path using an atomic final rename."""

    target = Path(target_path)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.part")
    if partial.exists():
        raise FileExistsError(partial)

    if downloader_factory is None:
        from googleapiclient.http import MediaIoBaseDownload

        downloader_factory = MediaIoBaseDownload
    request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    with partial.open("xb") as handle:
        downloader = downloader_factory(handle, request)
        complete = False
        while not complete:
            _, complete = downloader.next_chunk()
    partial.replace(target)
    return target

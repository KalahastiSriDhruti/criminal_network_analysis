from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from crimenet.dataops.google_drive import download_file, upload_file


class _Request:
    def __init__(self, value: object) -> None:
        self.value = value

    def execute(self) -> object:
        return self.value


class _Files:
    def __init__(self, existing: list[dict] | None = None, content: bytes = b"") -> None:
        self.existing = existing or []
        self.content = content
        self.created: list[dict] = []

    def list(self, **_: object) -> _Request:
        return _Request({"files": self.existing})

    def create(self, **kwargs: object) -> _Request:
        self.created.append(kwargs)
        body = kwargs["body"]
        return _Request({"id": "new-id", "name": body["name"]})

    def get_media(self, **_: object) -> bytes:
        return self.content


class _Service:
    def __init__(self, files: _Files) -> None:
        self._files = files

    def files(self) -> _Files:
        return self._files


class _Downloader:
    def __init__(self, buffer: object, request: bytes) -> None:
        self.buffer = buffer
        self.request = request

    def next_chunk(self) -> tuple[None, bool]:
        self.buffer.write(self.request)
        return None, True


def test_upload_is_idempotent_only_for_identical_content(tmp_path: Path) -> None:
    local = tmp_path / "artifact.jsonl"
    local.write_bytes(b'{"ok":true}\n')
    checksum = hashlib.md5(local.read_bytes(), usedforsecurity=False).hexdigest()
    remote = {
        "id": "same-id",
        "name": local.name,
        "size": str(local.stat().st_size),
        "md5Checksum": checksum,
    }
    files = _Files(existing=[remote])

    assert upload_file(
        _Service(files), local_path=local, target_parent_id="parent"
    ) == remote
    assert not files.created

    remote["md5Checksum"] = "different"
    with pytest.raises(FileExistsError, match="append-only Drive target differs"):
        upload_file(_Service(files), local_path=local, target_parent_id="parent")


def test_upload_and_download_new_files(tmp_path: Path) -> None:
    local = tmp_path / "weights.bin"
    local.write_bytes(b"weights")
    files = _Files(content=b"remote artifact")
    media_calls: list[tuple[str, bool]] = []

    def media_factory(path: str, *, resumable: bool) -> object:
        media_calls.append((path, resumable))
        return {"path": path}

    created = upload_file(
        _Service(files),
        local_path=local,
        target_parent_id="models",
        media_factory=media_factory,
    )
    assert created == {"id": "new-id", "name": "weights.bin"}
    assert media_calls == [(str(local), True)]

    target = tmp_path / "runs" / "01_fir_docs.jsonl"
    assert download_file(
        _Service(files),
        file_id="file-id",
        target_path=target,
        downloader_factory=_Downloader,
    ) == target
    assert target.read_bytes() == b"remote artifact"
    with pytest.raises(FileExistsError):
        download_file(
            _Service(files),
            file_id="file-id",
            target_path=target,
            downloader_factory=_Downloader,
        )

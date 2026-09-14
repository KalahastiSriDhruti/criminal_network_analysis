from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

EMBEDDING_DIM = 512
VEHICLEX_NAME = re.compile(
    r"^(?P<vehicle>\d{5})_c(?P<camera>\d{3})_(?P<sequence>\d+)\.(?:jpe?g|png)$",
    re.IGNORECASE,
)
VERI776_NAME = re.compile(
    r"^(?P<vehicle>\d{4})_c(?P<camera>\d{3})_(?P<sequence>\d+)_(?P<frame>\d+)\.(?:jpe?g|png)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VehicleXRef:
    image_id: str
    vehicle_id: str
    camera_id: str
    sequence: int


@dataclass(frozen=True)
class VeRi776Ref:
    image_id: str
    vehicle_id: str
    camera_id: str
    sequence: int
    frame: int


def parse_vehiclex_filename(path: str | Path) -> VehicleXRef:
    name = Path(path).name
    match = VEHICLEX_NAME.fullmatch(name)
    if not match:
        raise ValueError(f"not a VehicleX id_cam_num filename: {name}")
    return VehicleXRef(
        image_id=name,
        vehicle_id=match.group("vehicle"),
        camera_id=match.group("camera"),
        sequence=int(match.group("sequence")),
    )


def parse_veri776_filename(path: str | Path) -> VeRi776Ref:
    name = Path(path).name
    match = VERI776_NAME.fullmatch(name)
    if not match:
        raise ValueError(f"not a VeRi-776 id_cam_timestamp_frame filename: {name}")
    return VeRi776Ref(
        image_id=name,
        vehicle_id=match.group("vehicle"),
        camera_id=match.group("camera"),
        sequence=int(match.group("sequence")),
        frame=int(match.group("frame")),
    )


def select_vehiclex_balanced(
    image_paths: Iterable[str | Path],
    *,
    max_images: int = 4_800,
    max_cameras_per_vehicle: int = 4,
) -> list[tuple[VehicleXRef, Path]]:
    """Select a deterministic, camera-balanced VehicleX evaluation subset.

    Only the earliest sequence for each vehicle-camera pair is retained. Each vehicle then
    contributes at most ``max_cameras_per_vehicle`` images before the global image cap is
    applied. This prevents identities with many frames from dominating the CMC baseline.
    """

    if max_images < 1:
        raise ValueError("max_images must be positive")
    if max_cameras_per_vehicle < 1:
        raise ValueError("max_cameras_per_vehicle must be positive")

    by_vehicle_camera: dict[tuple[str, str], list[tuple[VehicleXRef, Path]]] = defaultdict(list)
    for raw_path in image_paths:
        path = Path(raw_path)
        ref = parse_vehiclex_filename(path)
        by_vehicle_camera[(ref.vehicle_id, ref.camera_id)].append((ref, path))

    per_vehicle: dict[str, list[tuple[VehicleXRef, Path]]] = defaultdict(list)
    for rows in by_vehicle_camera.values():
        chosen = min(rows, key=lambda item: (item[0].sequence, str(item[1])))
        per_vehicle[chosen[0].vehicle_id].append(chosen)

    selected: list[tuple[VehicleXRef, Path]] = []
    for vehicle_id in sorted(per_vehicle):
        vehicle_rows = sorted(
            per_vehicle[vehicle_id], key=lambda item: (item[0].camera_id, str(item[1]))
        )
        selected.extend(vehicle_rows[:max_cameras_per_vehicle])
        if len(selected) >= max_images:
            break
    return selected[:max_images]


def l2_normalise(embeddings: NDArray[np.floating]) -> NDArray[np.float32]:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("vehicle embeddings must be a 2D matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("vehicle embeddings must contain only finite values")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero-length vehicle embeddings cannot be normalised")
    return matrix / norms


def validate_embedding_artifacts(
    ids: list[str], embeddings: NDArray[np.floating], *, tolerance: float = 2e-3
) -> NDArray[np.float32]:
    matrix = np.asarray(embeddings)
    if matrix.ndim != 2 or matrix.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"expected embedding shape [N, {EMBEDDING_DIM}], got {matrix.shape}")
    if matrix.shape[0] != len(ids):
        raise ValueError("embedding rows and id count differ")
    if len(ids) != len(set(ids)):
        raise ValueError("vehicle embedding ids must be unique")
    if not all(isinstance(item, str) and item.strip() for item in ids):
        raise ValueError("vehicle embedding ids must be non-empty strings")
    if not np.isfinite(matrix).all():
        raise ValueError("vehicle embeddings must contain only finite values")
    norms = np.linalg.norm(matrix.astype(np.float32), axis=1)
    if not np.allclose(norms, 1.0, atol=tolerance, rtol=0):
        raise ValueError("vehicle embeddings must be L2-normalised")
    return matrix.astype(np.float32, copy=False)


def write_embedding_artifacts(
    output_dir: str | Path,
    ids: list[str],
    embeddings: NDArray[np.floating],
    *,
    stem: str = "07_vehicle",
) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    array_path = output / f"{stem}_embed.npy"
    ids_path = output / f"{stem}_ids.json"
    existing = [path for path in (array_path, ids_path) if path.exists()]
    if existing:
        raise FileExistsError(f"append-only embedding artifact exists: {existing[0]}")

    matrix = validate_embedding_artifacts(ids, embeddings).astype(np.float16)
    validate_embedding_artifacts(ids, matrix)
    with array_path.open("xb") as handle:
        np.save(handle, matrix, allow_pickle=False)
    with ids_path.open("x", encoding="utf-8") as handle:
        json.dump(ids, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
    return array_path, ids_path


def load_embedding_artifacts(
    array_path: str | Path, ids_path: str | Path
) -> tuple[list[str], NDArray[np.float32]]:
    ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))
    if not isinstance(ids, list):
        raise TypeError("vehicle id artifact must be a JSON list")
    matrix = np.load(Path(array_path), allow_pickle=False)
    return ids, validate_embedding_artifacts(ids, matrix)

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from crimenet.vision.clip import MODEL_ID, embed_clip
from crimenet.vision.embeddings import (
    EMBEDDING_DIM,
    select_vehiclex_balanced,
    write_embedding_artifacts,
)
from crimenet.vision.gallery import cross_camera_cmc_at_one

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


def _extract_archive(archive: Path, image_root: Path, *, reuse: bool) -> None:
    if image_root.exists():
        if reuse:
            return
        raise FileExistsError(
            f"extraction directory already exists: {image_root}; pass --reuse-extracted to reuse it"
        )
    image_root.mkdir(parents=True)
    resolved_root = image_root.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            destination = (image_root / member.filename).resolve()
            if not destination.is_relative_to(resolved_root):
                raise ValueError(f"archive member escapes extraction root: {member.filename}")
        bundle.extractall(image_root)


def run(
    archive: Path,
    output_dir: Path,
    image_root: Path,
    *,
    max_images: int,
    max_cameras_per_vehicle: int,
    batch_size: int,
    device: str | None,
    reuse_extracted: bool,
) -> dict[str, object]:
    if output_dir.exists():
        raise FileExistsError(f"append-only output directory already exists: {output_dir}")
    if not archive.is_file():
        raise FileNotFoundError(archive)
    _extract_archive(archive, image_root, reuse=reuse_extracted)
    image_paths = sorted(
        path for path in image_root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
    )
    selected = select_vehiclex_balanced(
        image_paths,
        max_images=max_images,
        max_cameras_per_vehicle=max_cameras_per_vehicle,
    )
    refs = [item[0] for item in selected]
    paths = [item[1] for item in selected]
    if not paths:
        raise ValueError("VehicleX archive contains no parseable images")
    vehicle_count = len({ref.vehicle_id for ref in refs})
    print("C1_INDEX", "archive_images", len(image_paths), "selected", len(paths), "vehicles", vehicle_count)

    embeddings = embed_clip(paths, batch_size=batch_size, device_name=device)
    metric = cross_camera_cmc_at_one(embeddings, refs)
    output_dir.mkdir(parents=True)
    array_path, ids_path = write_embedding_artifacts(
        output_dir,
        [ref.image_id for ref in refs],
        embeddings,
        stem="vehiclex_clip_baseline",
    )
    metrics = {
        "archive_images": len(image_paths),
        "cmc_at_1": metric.value,
        "correct_queries": metric.correct_queries,
        "dataset": "VehicleX adapted to VeRi-776",
        "eligible_queries": metric.eligible_queries,
        "embedding_dim": EMBEDDING_DIM,
        "images": len(paths),
        "model": MODEL_ID,
        "protocol": "cross-camera CMC@1; one image per vehicle-camera pair",
        "vehicles": vehicle_count,
    }
    metrics_path = output_dir / "vehiclex_clip_baseline_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("C1_ARTIFACTS", array_path, ids_path, metrics_path)
    print("C1_METRICS", json.dumps(metrics, sort_keys=True))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the VehicleX zero-training CLIP ReID baseline")
    parser.add_argument("archive", type=Path, help="VeRi_ReID_Simulation.zip path")
    parser.add_argument("output_dir", type=Path, help="new append-only artifact directory")
    parser.add_argument(
        "--image-root", type=Path, default=Path("/content/vehiclex_images"), help="extraction path"
    )
    parser.add_argument("--max-images", type=int, default=4_800)
    parser.add_argument("--max-cameras-per-vehicle", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", help="torch device override, for example cuda or cpu")
    parser.add_argument("--reuse-extracted", action="store_true")
    args = parser.parse_args()
    run(
        args.archive,
        args.output_dir,
        args.image_root,
        max_images=args.max_images,
        max_cameras_per_vehicle=args.max_cameras_per_vehicle,
        batch_size=args.batch_size,
        device=args.device,
        reuse_extracted=args.reuse_extracted,
    )


if __name__ == "__main__":
    main()

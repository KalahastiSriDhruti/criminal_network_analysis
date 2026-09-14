from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from crimenet.vision.clip import MODEL_ID, embed_clip
from crimenet.vision.embeddings import parse_veri776_filename, write_embedding_artifacts
from crimenet.vision.gallery import cross_camera_map_cmc_at_one

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


def _extract_archive(archive: Path, extraction_root: Path, *, reuse: bool) -> None:
    if extraction_root.exists():
        if reuse:
            return
        raise FileExistsError(
            f"extraction directory already exists: {extraction_root}; pass --reuse-extracted"
        )
    extraction_root.mkdir(parents=True)
    resolved_root = extraction_root.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            destination = (extraction_root / member.filename).resolve()
            if not destination.is_relative_to(resolved_root):
                raise ValueError(f"archive member escapes extraction root: {member.filename}")
        bundle.extractall(extraction_root)


def _unique_directory(root: Path, name: str) -> Path:
    matches = sorted(path for path in root.rglob(name) if path.is_dir())
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {name} directory, found {matches}")
    return matches[0]


def _images(directory: Path) -> list[Path]:
    paths = sorted(path for path in directory.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"no images found in {directory}")
    return paths


def run(
    archive: Path,
    output_dir: Path,
    extraction_root: Path,
    *,
    batch_size: int,
    device: str | None,
    reuse_extracted: bool,
) -> dict[str, object]:
    if output_dir.exists():
        raise FileExistsError(f"append-only output directory already exists: {output_dir}")
    if not archive.is_file():
        raise FileNotFoundError(archive)
    _extract_archive(archive, extraction_root, reuse=reuse_extracted)
    query_paths = _images(_unique_directory(extraction_root, "image_query"))
    gallery_paths = _images(_unique_directory(extraction_root, "image_test"))
    query_refs = [parse_veri776_filename(path) for path in query_paths]
    gallery_refs = [parse_veri776_filename(path) for path in gallery_paths]
    print(
        "VERI_INDEX",
        "queries",
        len(query_paths),
        "gallery",
        len(gallery_paths),
        "vehicles",
        len({ref.vehicle_id for ref in query_refs}),
    )

    combined = embed_clip(query_paths + gallery_paths, batch_size=batch_size, device_name=device)
    query_embeddings = combined[: len(query_paths)]
    gallery_embeddings = combined[len(query_paths) :]
    retrieval = cross_camera_map_cmc_at_one(
        query_embeddings, query_refs, gallery_embeddings, gallery_refs
    )

    output_dir.mkdir(parents=True)
    query_array, query_ids = write_embedding_artifacts(
        output_dir,
        [ref.image_id for ref in query_refs],
        query_embeddings,
        stem="veri776_clip_query",
    )
    gallery_array, gallery_ids = write_embedding_artifacts(
        output_dir,
        [ref.image_id for ref in gallery_refs],
        gallery_embeddings,
        stem="veri776_clip_gallery",
    )
    metrics: dict[str, object] = {
        "cmc_at_1": retrieval.cmc_at_one,
        "correct_at_1": retrieval.correct_at_one,
        "dataset": "VeRi-776 official query/test split",
        "eligible_queries": retrieval.eligible_queries,
        "embedding_dim": int(combined.shape[1]),
        "gallery_images": len(gallery_paths),
        "mean_average_precision": retrieval.mean_average_precision,
        "model": MODEL_ID,
        "protocol": "official query/gallery; same-identity same-camera gallery images excluded",
        "query_images": len(query_paths),
    }
    metrics_path = output_dir / "veri776_clip_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "VERI_ARTIFACTS",
        query_array,
        query_ids,
        gallery_array,
        gallery_ids,
        metrics_path,
    )
    print("VERI_METRICS", json.dumps(metrics, sort_keys=True))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the official VeRi-776 CLIP baseline")
    parser.add_argument("archive", type=Path, help="official VeRi.zip path")
    parser.add_argument("output_dir", type=Path, help="new append-only artifact directory")
    parser.add_argument(
        "--extraction-root", type=Path, default=Path("/content/veri776_images")
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", help="torch device override, for example cuda or cpu")
    parser.add_argument("--reuse-extracted", action="store_true")
    args = parser.parse_args()
    run(
        args.archive,
        args.output_dir,
        args.extraction_root,
        batch_size=args.batch_size,
        device=args.device,
        reuse_extracted=args.reuse_extracted,
    )


if __name__ == "__main__":
    main()

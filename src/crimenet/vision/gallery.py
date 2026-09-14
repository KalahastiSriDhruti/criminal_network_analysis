from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from crimenet.vision.embeddings import VehicleXRef, VeRi776Ref, validate_embedding_artifacts

VehicleRef = VehicleXRef | VeRi776Ref


@dataclass(frozen=True)
class CMCAtOne:
    eligible_queries: int
    correct_queries: int
    value: float


def cross_camera_cmc_at_one(
    embeddings: NDArray[np.floating], refs: list[VehicleRef]
) -> CMCAtOne:
    ids = [ref.image_id for ref in refs]
    matrix = validate_embedding_artifacts(ids, embeddings)
    similarities = matrix @ matrix.T
    eligible = 0
    correct = 0
    for query_index, query in enumerate(refs):
        candidates = [
            index
            for index, gallery in enumerate(refs)
            if index != query_index and gallery.camera_id != query.camera_id
        ]
        if not candidates or not any(
            refs[index].vehicle_id == query.vehicle_id for index in candidates
        ):
            continue
        eligible += 1
        best = max(candidates, key=lambda index: float(similarities[query_index, index]))
        correct += int(refs[best].vehicle_id == query.vehicle_id)
    if not eligible:
        raise ValueError("CMC@1 requires at least one cross-camera gallery candidate")
    return CMCAtOne(eligible, correct, correct / eligible)


@dataclass(frozen=True)
class RetrievalMetrics:
    eligible_queries: int
    correct_at_one: int
    cmc_at_one: float
    mean_average_precision: float


def cross_camera_map_cmc_at_one(
    query_embeddings: NDArray[np.floating],
    query_refs: list[VehicleRef],
    gallery_embeddings: NDArray[np.floating],
    gallery_refs: list[VehicleRef],
) -> RetrievalMetrics:
    """Evaluate the official query/gallery protocol without same-ID, same-camera matches."""

    queries = validate_embedding_artifacts(
        [f"query/{ref.image_id}" for ref in query_refs], query_embeddings
    )
    gallery = validate_embedding_artifacts(
        [f"gallery/{ref.image_id}" for ref in gallery_refs], gallery_embeddings
    )
    if len(query_refs) != len(queries) or len(gallery_refs) != len(gallery):
        raise ValueError("embedding rows and reference counts differ")

    average_precisions: list[float] = []
    correct_at_one = 0
    for query, query_vector in zip(query_refs, queries, strict=True):
        valid = np.asarray(
            [
                not (
                    candidate.vehicle_id == query.vehicle_id
                    and candidate.camera_id == query.camera_id
                )
                for candidate in gallery_refs
            ],
            dtype=bool,
        )
        relevant = np.asarray(
            [
                candidate.vehicle_id == query.vehicle_id
                and candidate.camera_id != query.camera_id
                for candidate in gallery_refs
            ],
            dtype=bool,
        )
        if not relevant.any():
            continue
        valid_indices = np.flatnonzero(valid)
        scores = gallery[valid_indices] @ query_vector
        order = valid_indices[np.argsort(-scores, kind="stable")]
        ranked_relevant = relevant[order]
        correct_at_one += int(bool(ranked_relevant[0]))
        positive_ranks = np.flatnonzero(ranked_relevant) + 1
        precision_at_hits = np.arange(1, len(positive_ranks) + 1) / positive_ranks
        average_precisions.append(float(precision_at_hits.mean()))

    eligible = len(average_precisions)
    if not eligible:
        raise ValueError("retrieval evaluation requires a cross-camera positive for at least one query")
    return RetrievalMetrics(
        eligible_queries=eligible,
        correct_at_one=correct_at_one,
        cmc_at_one=correct_at_one / eligible,
        mean_average_precision=float(np.mean(average_precisions)),
    )

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from crimenet.vision.embeddings import VehicleXRef, validate_embedding_artifacts


@dataclass(frozen=True)
class CMCAtOne:
    eligible_queries: int
    correct_queries: int
    value: float


def cross_camera_cmc_at_one(
    embeddings: NDArray[np.floating], refs: list[VehicleXRef]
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

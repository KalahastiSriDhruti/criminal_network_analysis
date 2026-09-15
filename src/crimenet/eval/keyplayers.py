from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RecallAtK:
    k: int
    hits: int
    denominator: int
    recall: float


def recall_at_k(ranked_ids: list[str], gold_ids: set[str], *, k: int = 10) -> RecallAtK:
    """Recall within a fixed result budget.

    The denominator is capped at ``k`` so a gold set larger than the retrieval budget
    can still attain 1.0 when every available slot is relevant.
    """

    if k < 1:
        raise ValueError("k must be positive")
    if not gold_ids:
        raise ValueError("gold key-player set must not be empty")
    top = ranked_ids[:k]
    hits = len(set(top) & gold_ids)
    denominator = min(k, len(gold_ids))
    return RecallAtK(k=k, hits=hits, denominator=denominator, recall=hits / denominator)

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

from crimenet.schema.artifacts import NERSpan


@dataclass(frozen=True)
class SpanPRF:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    support: int

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _key(span: NERSpan) -> tuple[str, int, int, str]:
    return span.fir_id, span.start, span.end, span.label.strip().upper()


def _unique_keys(
    spans: Iterable[NERSpan], labels: frozenset[str]
) -> set[tuple[str, int, int, str]]:
    keys = [_key(span) for span in spans if span.label.strip().upper() in labels]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate exact spans are not valid evaluation input")
    return set(keys)


def exact_span_prf(
    predicted: Iterable[NERSpan],
    gold: Iterable[NERSpan],
    *,
    labels: Iterable[str],
) -> SpanPRF:
    """Compute micro exact-span PRF for an explicit set of labels."""

    scope = frozenset(label.strip().upper() for label in labels if label.strip())
    if not scope:
        raise ValueError("at least one evaluation label is required")
    predicted_keys = _unique_keys(predicted, scope)
    gold_keys = _unique_keys(gold, scope)
    if not gold_keys:
        raise ValueError(f"gold data has no spans for requested labels: {sorted(scope)}")

    true_positives = len(predicted_keys & gold_keys)
    false_positives = len(predicted_keys - gold_keys)
    false_negatives = len(gold_keys - predicted_keys)
    precision_denominator = true_positives + false_positives
    precision = true_positives / precision_denominator if precision_denominator else 0.0
    recall = true_positives / (true_positives + false_negatives)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return SpanPRF(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
        support=len(gold_keys),
    )

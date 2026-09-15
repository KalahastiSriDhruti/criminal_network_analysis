from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from crimenet.resolve.blocking import RecordPair, canonical_pair


@dataclass(frozen=True)
class EntityResolutionMetrics:
    pairwise_precision: float
    pairwise_recall: float
    pairwise_f1: float
    b3_precision: float
    b3_recall: float
    b3_f1: float
    cluster_count_error: int
    blocking_pair_completeness: float
    blocking_fraction: float


def _pairs(labels: dict[str, str]) -> set[RecordPair]:
    groups: dict[str, list[str]] = {}
    for ref, label in labels.items():
        groups.setdefault(label, []).append(ref)
    return {
        canonical_pair(left, right)
        for members in groups.values()
        for left, right in combinations(sorted(members), 2)
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 1.0


def evaluate_entity_resolution(
    predicted_labels: dict[str, str],
    truth_labels: dict[str, str],
    *,
    blocked_pairs: set[RecordPair] | frozenset[RecordPair],
) -> EntityResolutionMetrics:
    if set(predicted_labels) != set(truth_labels):
        raise ValueError("predicted and truth labels must cover the same record references")
    predicted_pairs = _pairs(predicted_labels)
    truth_pairs = _pairs(truth_labels)
    true_positive = len(predicted_pairs & truth_pairs)
    pair_precision = _safe_ratio(true_positive, len(predicted_pairs))
    pair_recall = _safe_ratio(true_positive, len(truth_pairs))
    pair_f1 = _safe_ratio(2 * pair_precision * pair_recall, pair_precision + pair_recall)

    predicted_clusters: dict[str, set[str]] = {}
    truth_clusters: dict[str, set[str]] = {}
    for ref, truth_label in truth_labels.items():
        predicted_clusters.setdefault(predicted_labels[ref], set()).add(ref)
        truth_clusters.setdefault(truth_label, set()).add(ref)
    b3_precision = sum(
        len(predicted_clusters[predicted_labels[ref]] & truth_clusters[truth_labels[ref]])
        / len(predicted_clusters[predicted_labels[ref]])
        for ref in truth_labels
    ) / len(truth_labels)
    b3_recall = sum(
        len(predicted_clusters[predicted_labels[ref]] & truth_clusters[truth_labels[ref]])
        / len(truth_clusters[truth_labels[ref]])
        for ref in truth_labels
    ) / len(truth_labels)
    b3_f1 = _safe_ratio(2 * b3_precision * b3_recall, b3_precision + b3_recall)
    full_pairs = len(truth_labels) * (len(truth_labels) - 1) // 2
    return EntityResolutionMetrics(
        pairwise_precision=pair_precision,
        pairwise_recall=pair_recall,
        pairwise_f1=pair_f1,
        b3_precision=b3_precision,
        b3_recall=b3_recall,
        b3_f1=b3_f1,
        cluster_count_error=abs(len(predicted_clusters) - len(truth_clusters)),
        blocking_pair_completeness=_safe_ratio(len(set(blocked_pairs) & truth_pairs), len(truth_pairs)),
        blocking_fraction=_safe_ratio(len(blocked_pairs), full_pairs),
    )

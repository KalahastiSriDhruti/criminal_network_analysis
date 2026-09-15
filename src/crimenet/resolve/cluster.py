from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from crimenet.schema.artifacts import ERCluster, MergeEvidence
from crimenet.schema.enums import ReviewState

from .blocking import RecordPair, candidate_pairs, canonical_pair
from .features import PairFeatures, extract_features
from .model import DEFAULT_MODEL, DecisionBand, LinearResolutionModel
from .records import IdentityRecord


@dataclass(frozen=True)
class PairDecision:
    pair: RecordPair
    features: PairFeatures
    probability: float
    band: DecisionBand
    deterministic_reason: str = ""


@dataclass(frozen=True)
class ResolutionResult:
    clusters: tuple[ERCluster, ...]
    pair_decisions: tuple[PairDecision, ...]
    blocked_pair_count: int
    full_pair_count: int


class _UnionFind:
    def __init__(self, refs: set[str]) -> None:
        self.parent = {ref: ref for ref in refs}
        self.members = {ref: {ref} for ref in refs}

    def find(self, ref: str) -> str:
        while self.parent[ref] != ref:
            self.parent[ref] = self.parent[self.parent[ref]]
            ref = self.parent[ref]
        return ref

    def union(self, left: str, right: str) -> str:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return left_root
        if (len(self.members[left_root]), left_root) < (len(self.members[right_root]), right_root):
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.members[left_root].update(self.members.pop(right_root))
        return left_root


def _strong_reason(features: PairFeatures) -> str:
    if features.values["exact_msisdn_match"] or features.values["shared_phone"]:
        return "shared_phone"
    if features.values["plate_match"] or features.values["shared_vehicle"]:
        return "shared_vehicle"
    return ""


def _cluster_id(member_refs: list[str]) -> str:
    digest = hashlib.sha256("\x1f".join(member_refs).encode()).hexdigest()[:16]
    return f"entity-{digest}"


def party_must_not_links(records: list[IdentityRecord]) -> set[RecordPair]:
    """Protect distinct named parties within the same FIR from accidental merging."""

    by_fir: dict[str, list[IdentityRecord]] = defaultdict(list)
    for record in records:
        if record.fir_id and record.party_key:
            by_fir[record.fir_id].append(record)
    return {
        canonical_pair(left.ref_id, right.ref_id)
        for fir_records in by_fir.values()
        for left, right in combinations(fir_records, 2)
        if left.party_key != right.party_key
    }


def _evidence(decision: PairDecision, records: dict[str, IdentityRecord]) -> list[MergeEvidence]:
    source_refs = [records[ref].source_ref for ref in decision.pair]
    evidence = [
        MergeEvidence(feature=name, value=value, source_refs=source_refs)
        for name, value in decision.features.values.items()
        if value > 0 and (name not in {"temporal_compatibility"} or value >= 0.75)
    ]
    if decision.deterministic_reason and not any(
        item.feature == decision.deterministic_reason for item in evidence
    ):
        evidence.insert(
            0,
            MergeEvidence(
                feature=decision.deterministic_reason,
                value=1.0,
                source_refs=source_refs,
            ),
        )
    return evidence


def resolve_records(
    records: list[IdentityRecord],
    *,
    model: LinearResolutionModel = DEFAULT_MODEL,
    must_not_links: set[RecordPair] | None = None,
    max_cluster_size: int = 8,
) -> ResolutionResult:
    """Resolve records into accepted clusters and retain every scored decision."""

    if max_cluster_size < 1:
        raise ValueError("max_cluster_size must be positive")
    by_id = {record.ref_id: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("entity-resolution ref_id values must be unique")
    prohibited = party_must_not_links(records)
    prohibited.update(canonical_pair(*pair) for pair in (must_not_links or set()))
    for left, right in prohibited:
        if left not in by_id or right not in by_id:
            raise ValueError("must-not-link references an unknown record")

    pairs = candidate_pairs(records)
    decisions: list[PairDecision] = []
    for pair in sorted(pairs):
        left, right = (by_id[ref] for ref in pair)
        features = extract_features(left, right)
        reason = _strong_reason(features)
        probability = 1.0 if reason else model.score(features)
        band = DecisionBand.AUTO_MERGE if reason else model.decision(probability)
        if pair in prohibited:
            band = DecisionBand.NO_MERGE
            probability = 0.0
            reason = "must_not_link"
        decisions.append(
            PairDecision(
                pair=pair,
                features=features,
                probability=probability,
                band=band,
                deterministic_reason=reason,
            )
        )

    union_find = _UnionFind(set(by_id))
    accepted: list[PairDecision] = []
    for decision in sorted(decisions, key=lambda item: (-item.probability, item.pair)):
        if decision.band != DecisionBand.AUTO_MERGE:
            continue
        left_root, right_root = (union_find.find(ref) for ref in decision.pair)
        if left_root == right_root:
            accepted.append(decision)
            continue
        proposed = union_find.members[left_root] | union_find.members[right_root]
        if len(proposed) > max_cluster_size:
            raise ValueError(
                f"merge {decision.pair} would create cluster size {len(proposed)} "
                f"above maximum {max_cluster_size}"
            )
        if any(
            canonical_pair(left, right) in prohibited
            for left in proposed
            for right in proposed
            if left < right
        ):
            continue
        union_find.union(*decision.pair)
        accepted.append(decision)

    grouped: dict[str, list[str]] = {}
    for ref in sorted(by_id):
        grouped.setdefault(union_find.find(ref), []).append(ref)
    clusters: list[ERCluster] = []
    for members in sorted(grouped.values(), key=lambda values: values[0]):
        relevant = [decision for decision in accepted if set(decision.pair) <= set(members)]
        evidence = [item for decision in relevant for item in _evidence(decision, by_id)]
        pending = any(
            decision.band == DecisionBand.REVIEW
            and bool(set(decision.pair) & set(members))
            for decision in decisions
        )
        confidence = min((decision.probability for decision in relevant), default=1.0)
        clusters.append(
            ERCluster(
                canonical_id=_cluster_id(members),
                member_refs=members,
                merge_evidence=evidence,
                confidence=confidence,
                review_state=(
                    ReviewState.PENDING
                    if pending
                    else ReviewState.ACCEPTED
                    if len(members) > 1
                    else ReviewState.SKIPPED
                ),
            )
        )
    n = len(records)
    return ResolutionResult(
        clusters=tuple(clusters),
        pair_decisions=tuple(decisions),
        blocked_pair_count=len(pairs),
        full_pair_count=n * (n - 1) // 2,
    )

from __future__ import annotations

import math
from dataclasses import dataclass

from .normalise import surname
from .records import IdentityRecord

FEATURE_NAMES = (
    "exact_msisdn_match",
    "msisdn_edit_distance_1",
    "plate_match",
    "name_jaro_winkler",
    "name_token_set_ratio",
    "surname_match",
    "alias_overlap",
    "same_fir",
    "shared_phone",
    "shared_account",
    "shared_vehicle",
    "context_cosine",
    "temporal_compatibility",
    "district_match",
)


@dataclass(frozen=True)
class PairFeatures:
    values: dict[str, float]

    def __post_init__(self) -> None:
        if tuple(self.values) != FEATURE_NAMES:
            raise ValueError("pair features must contain the 14 canonical features in order")
        if any(value < 0.0 or value > 1.0 for value in self.values.values()):
            raise ValueError("pair feature values must fall in [0, 1]")


def _edit_distance_at_most_one(left: str, right: str) -> bool:
    if not left or not right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) > len(right):
        left, right = right, left
    i = j = edits = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            i += 1
            j += 1
            continue
        edits += 1
        if edits > 1:
            return False
        if len(left) == len(right):
            i += 1
        j += 1
    return edits + (len(right) - j) <= 1


def jaro_winkler(left: str, right: str) -> float:
    if left == right:
        return 1.0 if left else 0.0
    if not left or not right:
        return 0.0
    radius = max(len(left), len(right)) // 2 - 1
    radius = max(0, radius)
    left_matches = [False] * len(left)
    right_matches = [False] * len(right)
    matches = 0
    for i, char in enumerate(left):
        start = max(0, i - radius)
        stop = min(i + radius + 1, len(right))
        for j in range(start, stop):
            if right_matches[j] or char != right[j]:
                continue
            left_matches[i] = True
            right_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    left_order = [left[i] for i, matched in enumerate(left_matches) if matched]
    right_order = [right[j] for j, matched in enumerate(right_matches) if matched]
    transpositions = sum(a != b for a, b in zip(left_order, right_order, strict=True)) / 2
    jaro = (
        matches / len(left)
        + matches / len(right)
        + (matches - transpositions) / matches
    ) / 3
    prefix = 0
    for a, b in zip(left, right):
        if a != b or prefix == 4:
            break
        prefix += 1
    return min(1.0, jaro + prefix * 0.1 * (1.0 - jaro))


def token_set_ratio(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return 2 * len(left_tokens & right_tokens) / (len(left_tokens) + len(right_tokens))


def cosine_similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (left_norm * right_norm)))


def extract_features(left: IdentityRecord, right: IdentityRecord) -> PairFeatures:
    left_name = left.normalised_name
    right_name = right.normalised_name
    phone_pairs = [
        (a, b) for a in left.normalised_phones for b in right.normalised_phones if a and b
    ]
    primary_exact = bool(
        left.normalised_primary_phone
        and left.normalised_primary_phone == right.normalised_primary_phone
    )
    shared_phone = bool(left.normalised_phones & right.normalised_phones)
    phone_edit_one = any(
        a != b and _edit_distance_at_most_one(a, b) for a, b in phone_pairs
    )
    aliases_left = left.normalised_aliases | frozenset({left_name})
    aliases_right = right.normalised_aliases | frozenset({right_name})
    temporal = 0.5
    if left.observed_at and right.observed_at:
        delta_days = abs((left.observed_at - right.observed_at).total_seconds()) / 86400
        temporal = math.exp(-delta_days / 3650)

    values = {
        "exact_msisdn_match": float(primary_exact),
        "msisdn_edit_distance_1": float(phone_edit_one),
        "plate_match": float(bool(left.normalised_vehicles & right.normalised_vehicles)),
        "name_jaro_winkler": jaro_winkler(left_name, right_name),
        "name_token_set_ratio": token_set_ratio(left_name, right_name),
        "surname_match": float(bool(surname(left_name)) and surname(left_name) == surname(right_name)),
        "alias_overlap": float(bool(aliases_left & aliases_right)),
        "same_fir": float(bool(left.fir_id) and left.fir_id == right.fir_id),
        "shared_phone": float(shared_phone),
        "shared_account": float(bool(left.normalised_accounts & right.normalised_accounts)),
        "shared_vehicle": float(bool(left.normalised_vehicles & right.normalised_vehicles)),
        "context_cosine": cosine_similarity(left.context_embedding, right.context_embedding),
        "temporal_compatibility": temporal,
        "district_match": float(
            bool(left.normalised_district)
            and left.normalised_district == right.normalised_district
        ),
    }
    return PairFeatures(values=values)

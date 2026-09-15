from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from itertools import combinations

from .features import jaro_winkler
from .normalise import double_metaphone, name_initial, phone_last4, surname
from .records import IdentityRecord

RecordPair = tuple[str, str]


def canonical_pair(left: str, right: str) -> RecordPair:
    if left == right:
        raise ValueError("a candidate pair requires two different records")
    return (left, right) if left < right else (right, left)


def blocking_keys(record: IdentityRecord) -> frozenset[str]:
    keys: set[str] = set()
    for phone in record.normalised_phones:
        suffix = phone_last4(phone)
        if suffix:
            keys.add(f"phone4:{suffix}")
    for plate in record.normalised_vehicles:
        keys.add(f"plate:{plate}")

    family_name = surname(record.surface_name)
    for phonetic in double_metaphone(family_name):
        if phonetic:
            keys.add(f"surname_dm:{phonetic}")

    initial = name_initial(record.surface_name)
    if initial and record.normalised_district:
        keys.add(f"initial_district:{initial}:{record.normalised_district}")
    return frozenset(keys)


def candidate_pairs(
    records: Iterable[IdentityRecord],
    *,
    max_full_block_size: int = 4,
    oversized_name_floor: float = 0.79,
) -> frozenset[RecordPair]:
    """Union blocking passes while pruning collision-heavy oversized blocks.

    Small blocks retain their full Cartesian pairs. Larger surname/initial blocks use
    a permissive name-similarity canopy; this preserves typo candidates without allowing
    common surnames or initials to dominate the comparison budget.
    """

    materialised = list(records)
    by_id = {record.ref_id: record for record in materialised}
    if max_full_block_size < 2:
        raise ValueError("max_full_block_size must be at least two")
    buckets: dict[str, list[str]] = defaultdict(list)
    seen_ids: set[str] = set()
    for record in materialised:
        if record.ref_id in seen_ids:
            raise ValueError(f"duplicate entity-resolution ref_id: {record.ref_id}")
        seen_ids.add(record.ref_id)
        for key in blocking_keys(record):
            buckets[key].append(record.ref_id)

    pairs: set[RecordPair] = set()
    for refs in buckets.values():
        for left, right in combinations(sorted(refs), 2):
            if len(refs) <= max_full_block_size or jaro_winkler(
                by_id[left].normalised_name,
                by_id[right].normalised_name,
            ) >= oversized_name_floor:
                pairs.add(canonical_pair(left, right))
    return frozenset(pairs)

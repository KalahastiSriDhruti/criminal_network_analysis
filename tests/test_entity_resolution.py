from __future__ import annotations

from datetime import UTC, datetime

import pytest

from crimenet.eval.entity_resolution import evaluate_entity_resolution
from crimenet.resolve.blocking import candidate_pairs
from crimenet.resolve.cluster import resolve_records
from crimenet.resolve.features import FEATURE_NAMES, extract_features, jaro_winkler
from crimenet.resolve.model import DecisionBand
from crimenet.resolve.normalise import normalise_name
from crimenet.resolve.records import IdentityRecord


def _record(ref: str, name: str, **kwargs: object) -> IdentityRecord:
    return IdentityRecord(
        ref_id=ref,
        source_ref=f"03_fir_entities.jsonl#{ref}",
        surface_name=name,
        **kwargs,
    )


def test_indian_name_normalisation_preserves_useful_initials() -> None:
    assert normalise_name("Shri R. Kumar") == "r kumar"
    assert normalise_name("Smt. Anjali Devi W/o Raj") == "anjali devi raj"


def test_blocking_unions_phone_plate_phonetic_and_district_keys() -> None:
    records = [
        _record("a", "R Kumar", phones=("+91 98765 43210",)),
        _record("b", "Kumar R", phones=("98-000-43210",)),
        _record("c", "A Singh", vehicles=("KA-01-AB-1234",)),
        _record("d", "Z Rao", vehicles=("KA01AB1234",)),
        _record("e", "Priya Nair", district="Mysuru"),
        _record("f", "P. Nair", district="mysuru"),
    ]
    pairs = candidate_pairs(records)
    assert ("a", "b") in pairs
    assert ("c", "d") in pairs
    assert ("e", "f") in pairs


def test_feature_vector_has_exactly_fourteen_explainable_values() -> None:
    left = _record(
        "a",
        "Ravi Kumar",
        primary_phone="9876543210",
        accounts=("SUTRA-01",),
        district="Bengaluru",
        observed_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    right = _record(
        "b",
        "Kumar Ravi",
        primary_phone="9876543211",
        accounts=("sutra01",),
        district="bengaluru",
        observed_at=datetime(2026, 2, 1, tzinfo=UTC),
    )
    features = extract_features(left, right)
    assert tuple(features.values) == FEATURE_NAMES
    assert len(features.values) == 14
    assert features.values["msisdn_edit_distance_1"] == 1
    assert features.values["shared_account"] == 1
    assert jaro_winkler("ravi kumar", "ravi kumar") == 1


def test_strong_identifier_merge_has_provenance() -> None:
    records = [
        _record("a", "Ravi Kumar", primary_phone="9876543210"),
        _record("b", "R. Kumar", primary_phone="+91 98765 43210"),
        _record("c", "Meera Singh", district="Delhi"),
    ]
    result = resolve_records(records)
    merged = next(cluster for cluster in result.clusters if set(cluster.member_refs) == {"a", "b"})
    assert merged.merge_evidence
    assert any(item.feature == "shared_phone" for item in merged.merge_evidence)
    assert all(item.source_refs for item in merged.merge_evidence)
    assert next(item for item in result.pair_decisions if item.pair == ("a", "b")).band == DecisionBand.AUTO_MERGE


def test_must_not_link_stops_transitive_merge() -> None:
    records = [
        _record("a", "A Kumar", primary_phone="9876543210"),
        _record("b", "B Kumar", primary_phone="9876543210"),
        _record("c", "C Kumar", primary_phone="9876543210"),
    ]
    result = resolve_records(records, must_not_links={("a", "c")})
    assert all(not {"a", "c"} <= set(cluster.member_refs) for cluster in result.clusters)


def test_distinct_fir_parties_create_automatic_must_not_link() -> None:
    records = [
        _record(
            "complainant",
            "Ravi Kumar",
            fir_id="FIR-1",
            party_key="complainant",
            primary_phone="9876543210",
        ),
        _record(
            "respondent",
            "R. Kumar",
            fir_id="FIR-1",
            party_key="respondent",
            primary_phone="9876543210",
        ),
    ]
    result = resolve_records(records)
    assert all(len(cluster.member_refs) == 1 for cluster in result.clusters)
    assert result.pair_decisions[0].deterministic_reason == "must_not_link"


def test_cluster_size_guard_fails_loudly() -> None:
    records = [
        _record(str(index), f"Person {index}", primary_phone="9876543210")
        for index in range(9)
    ]
    with pytest.raises(ValueError, match="above maximum 8"):
        resolve_records(records)


def test_pairwise_b3_and_blocking_metrics() -> None:
    truth = {"a": "one", "b": "one", "c": "two", "d": "two"}
    predicted = {"a": "x", "b": "x", "c": "y", "d": "z"}
    metrics = evaluate_entity_resolution(
        predicted,
        truth,
        blocked_pairs=frozenset({("a", "b"), ("c", "d")}),
    )
    assert metrics.pairwise_precision == 1
    assert metrics.pairwise_recall == 0.5
    assert metrics.b3_f1 > 0.8
    assert metrics.blocking_pair_completeness == 1
    assert metrics.cluster_count_error == 1

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from crimenet.schema.artifacts import FIRDocument
from crimenet.schema.enums import CrimeType
from crimenet.synth.fir_render import INCIDENT_DETAILS, NARRATIVE_FRAMES, render_fir
from crimenet.synth.world import RUN_NUMBERS, build_world, load_and_map_covert_edges


def _digest_tree(root: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.iterdir()
        if path.is_file()
    }


def test_stub_world_matches_contract_and_is_reproducible(tmp_path: Path) -> None:
    project = Path(__file__).resolve().parents[1]
    first_root, second_root = tmp_path / "first", tmp_path / "second"
    first = build_world(
        profile="stub",
        seed=260903,
        output_root=first_root,
        project_root=project,
        truth_root=tmp_path / "truth-first",
    )
    second = build_world(
        profile="stub",
        seed=260903,
        output_root=second_root,
        project_root=project,
        truth_root=tmp_path / "truth-second",
    )
    assert _digest_tree(first) == _digest_tree(second)
    lines = (first / "01_fir_docs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 20
    for line in lines:
        FIRDocument.model_validate(json.loads(line))
    assert len(pd.read_parquet(first / "04_cdr_calls.parquet")) == 20
    assert len(pd.read_parquet(first / "05_txn_edges.parquet")) == 20


def test_each_crime_has_five_plausible_templates_and_exact_offsets() -> None:
    import random
    from datetime import date

    assert len(NARRATIVE_FRAMES) == 5
    assert set(INCIDENT_DETAILS) == set(CrimeType)
    for crime_type, details in INCIDENT_DETAILS.items():
        assert len(details) == 5
        for template_index in range(5):
            rendered = render_fir(
                fir_id=f"FIR-{crime_type.value}-{template_index}",
                incident_date=date(2026, 8, 1),
                station="Central",
                subject_name="Ramesh Kumar",
                subject_phone="+917000000000",
                vehicle_plate="TS-09-AB-1234",
                crime_type=crime_type,
                rng=random.Random(template_index),
                template_index=template_index,
                noise_kinds=frozenset(),
            )
            assert "complainant" in rendered.document.text.lower()
            assert all(section in rendered.document.text for section in rendered.document.ipc_sections_raw)
            assert {span.label for span in rendered.spans} == {
                "AMOUNT",
                "DATE",
                "LOCATION",
                "ORGANISATION",
                "PERSON",
                "PHONE",
                "PROVISION",
                "STATUTE",
                "VEHICLE",
            }
            for span in rendered.spans:
                assert rendered.document.text[span.start : span.end] == span.text


def test_full_world_uses_new_immutable_run_number() -> None:
    assert RUN_NUMBERS["full"] == 4


def test_noise_plan_hits_declared_rates_and_is_an_er_answer_key(tmp_path: Path) -> None:
    project = Path(__file__).resolve().parents[1]
    truth_root = tmp_path / "truth"
    build_world(
        profile="smoke",
        seed=260903,
        output_root=tmp_path / "runs",
        project_root=project,
        truth_root=truth_root,
    )
    rows = [
        json.loads(line)
        for line in (truth_root / "2026-09-12_r02_syn" / "noise_log.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["kind"]] = counts.get(row["kind"], 0) + 1
        assert row["person_id"].startswith("P-")
        assert row["original"] != row["rendered"]
    assert counts["alias_assignment"] == round(60 * 0.12)
    assert counts["name_misspelling"] + counts["two_spelling"] == round(24 * 0.15)
    assert counts["phone_digit_dropped"] == round(24 * 0.10)
    assert counts["vehicle_plate_omitted"] == round(24 * 0.20)
    assert counts["two_spelling"] == round(18 * 0.08)


def test_published_topology_is_rekeyed_to_synthetic_people(tmp_path: Path) -> None:
    source = tmp_path / "edges.csv"
    pd.DataFrame(
        [
            {"network": "n", "layer": "calls", "src": "real:A", "dst": "real:B", "weight": 2, "phase": 1},
            {"network": "n", "layer": "calls", "src": "real:B", "dst": "real:C", "weight": 1, "phase": 2},
        ]
    ).to_csv(source, index=False)
    persons = [{"person_id": "P-0001"}, {"person_id": "P-0002"}, {"person_id": "P-0003"}]
    edges = load_and_map_covert_edges(source, persons, covert_persons=3)
    assert edges
    assert all(edge["src"].startswith("P-") and edge["dst"].startswith("P-") for edge in edges)
    assert "real:A" not in str(edges)

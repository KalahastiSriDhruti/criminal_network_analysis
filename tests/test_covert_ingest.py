from __future__ import annotations

from pathlib import Path

import pandas as pd

from crimenet.ingest.covert import infer_phase, normalise_csv

ROOT = Path(__file__).resolve().parents[1]


def test_caviar_phase_is_preserved_from_matrix_filename(tmp_path: Path) -> None:
    source = tmp_path / "CAVIAR_phase_11.csv"
    pd.DataFrame(
        {
            "name": ["A", "B", "C"],
            "A": [0, 2, 0],
            "B": [1, 0, 3],
            "C": [0, 4, 0],
        }
    ).to_csv(source, index=False)
    edges = normalise_csv(
        source,
        network="caviar",
        layer="communications",
        directed=True,
    )
    assert infer_phase(source) == 11
    assert {(edge.src, edge.dst, edge.weight) for edge in edges} == {
        ("A", "B", 1.0),
        ("B", "A", 2.0),
        ("B", "C", 4.0),
        ("C", "B", 3.0),
    }
    assert {edge.phase for edge in edges} == {11}


def test_undirected_matrix_emits_one_edge_per_pair(tmp_path: Path) -> None:
    source = tmp_path / "noordin.csv"
    pd.DataFrame({"name": ["A", "B"], "A": [0, 1], "B": [1, 0]}).to_csv(
        source, index=False
    )
    edges = normalise_csv(source, network="noordin_top")
    assert len(edges) == 1
    assert {edges[0].src, edges[0].dst} == {"A", "B"}


def test_two_mode_meeting_matrix_projects_people_and_keeps_event_phase(tmp_path: Path) -> None:
    source = tmp_path / "ndrangheta_meetings.csv"
    pd.DataFrame(
        {
            "person": ["A", "B", "C"],
            "meeting one": [1, 1, 0],
            "meeting two": [1, 1, 1],
        }
    ).to_csv(source, index=False)
    edges = normalise_csv(source, network="ndrangheta", layer="coattendance")
    assert {(edge.src, edge.dst, edge.phase) for edge in edges} == {
        ("A", "B", 1),
        ("A", "B", 2),
        ("A", "C", 2),
        ("B", "C", 2),
    }


def test_committed_seven_network_dataset_preserves_temporal_phases() -> None:
    edges = pd.read_csv(ROOT / "data" / "covert" / "edges.csv")
    assert list(edges.columns) == ["network", "layer", "src", "dst", "weight", "phase"]
    assert len(edges) == 4_630
    assert set(edges["network"]) == {
        "caviar",
        "noordin_top",
        "hijackers_911",
        "london_gang",
        "montreal_street_gangs",
        "ndrangheta_mafia_2",
        "cocaine_dealing",
    }
    caviar_phases = set(edges.loc[edges["network"].eq("caviar"), "phase"])
    assert caviar_phases == set(range(1, 12))

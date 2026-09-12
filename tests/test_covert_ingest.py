from __future__ import annotations

from pathlib import Path

import pandas as pd

from crimenet.ingest.covert import infer_phase, normalise_csv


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

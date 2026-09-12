from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from crimenet.schema.artifacts import FIRDocument
from crimenet.synth.world import build_world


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

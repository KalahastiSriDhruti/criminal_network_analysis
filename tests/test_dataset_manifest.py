from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_register_has_explicit_access_and_licence_state() -> None:
    register = yaml.safe_load((ROOT / "manifests" / "datasets.yaml").read_text(encoding="utf-8"))
    required = {"id", "purpose", "access", "status", "licence", "expected_size_mb", "url", "sha256"}
    assert register["version"] == 1
    assert register["datasets"]
    for dataset in register["datasets"]:
        assert required == set(dataset)
        assert all(value not in (None, "") for value in dataset.values())


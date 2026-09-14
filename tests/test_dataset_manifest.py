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


def test_shared_storage_manifest_points_to_approved_drive_and_fallback() -> None:
    storage = yaml.safe_load((ROOT / "manifests" / "storage.yaml").read_text(encoding="utf-8"))
    assert storage["root_folder_id"] == "1ltT6SE1Zscslh4vGJw-K2ww-KKH9auFJ"
    assert "datasets/raw" in storage["layout"]
    assert "datasets/raw/ucinet" in storage["layout"]
    assert "datasets/raw/vehiclex" in storage["layout"]
    assert "models/vision" in storage["layout"]
    assert "truth" in storage["layout"]
    vehiclex = storage["assets"]["vehiclex_veri_simulation"]
    assert vehiclex["source_file_id"] == "1wLmUWY5clm88Jcmu1e5ITMYNCht_mnds"
    assert vehiclex["size_bytes"] == 628_762_581
    source_ids = [
        asset["source_file_id"]
        for asset in storage["assets"].values()
        if "source_file_id" in asset
    ]
    assert len(source_ids) == len(set(source_ids)) == 9
    veri = storage["assets"]["veri_776"]
    assert veri["target_file_id"] == "1WFe5Cx1ic3T0zgGDl5PWEErcrxYkstNs"
    assert veri["size_bytes"] == 991_444_158
    assert veri["md5"] == "3ea10500a1b0190dcad2d6b2602910b4"

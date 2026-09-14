from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crimenet.vision.embeddings import (
    EMBEDDING_DIM,
    l2_normalise,
    load_embedding_artifacts,
    parse_vehiclex_filename,
    parse_veri776_filename,
    select_vehiclex_balanced,
    write_embedding_artifacts,
)
from crimenet.vision.gallery import cross_camera_cmc_at_one, cross_camera_map_cmc_at_one


def test_vehiclex_filename_parser_uses_published_id_camera_format() -> None:
    ref = parse_vehiclex_filename("nested/00001_c023_33.jpg")
    assert (ref.vehicle_id, ref.camera_id, ref.sequence) == ("00001", "023", 33)
    with pytest.raises(ValueError):
        parse_vehiclex_filename("vehicle-1.jpg")


def test_veri776_filename_parser_uses_official_id_camera_timestamp_format() -> None:
    ref = parse_veri776_filename("image_train/0002_c001_00030600_0.jpg")
    assert (ref.vehicle_id, ref.camera_id, ref.sequence, ref.frame) == (
        "0002",
        "001",
        30600,
        0,
    )
    with pytest.raises(ValueError):
        parse_veri776_filename("00002_c001_1.jpg")


def test_embedding_contract_round_trip_is_float16_and_append_only(tmp_path: Path) -> None:
    raw = np.zeros((2, EMBEDDING_DIM), dtype=np.float32)
    raw[0, :2] = [3, 4]
    raw[1, 2:4] = [5, 12]
    normalised = l2_normalise(raw)
    array_path, ids_path = write_embedding_artifacts(tmp_path, ["S-1", "S-2"], normalised)

    assert np.load(array_path, allow_pickle=False).dtype == np.float16
    ids, loaded = load_embedding_artifacts(array_path, ids_path)
    assert ids == ["S-1", "S-2"]
    assert np.allclose(np.linalg.norm(loaded, axis=1), 1.0, atol=2e-3)
    with pytest.raises(FileExistsError):
        write_embedding_artifacts(tmp_path, ids, normalised)

    with pytest.raises(ValueError, match="zero-length"):
        l2_normalise(np.zeros((1, EMBEDDING_DIM), dtype=np.float32))


def test_vehiclex_selection_is_deterministic_and_camera_balanced(tmp_path: Path) -> None:
    names = [
        "00002_c003_9.jpg",
        "00001_c002_4.jpg",
        "00001_c001_8.jpg",
        "00001_c001_2.jpg",
        "00001_c003_1.jpg",
        "00002_c001_3.jpg",
    ]
    paths = [tmp_path / name for name in reversed(names)]
    selected = select_vehiclex_balanced(paths, max_images=4, max_cameras_per_vehicle=2)
    assert [ref.image_id for ref, _ in selected] == [
        "00001_c001_2.jpg",
        "00001_c002_4.jpg",
        "00002_c001_3.jpg",
        "00002_c003_9.jpg",
    ]
    with pytest.raises(ValueError, match="max_images"):
        select_vehiclex_balanced(paths, max_images=0)


def test_cross_camera_cmc_excludes_same_camera_gallery() -> None:
    names = [
        "00001_c001_1.jpg",
        "00001_c002_2.jpg",
        "00002_c001_3.jpg",
        "00002_c002_4.jpg",
        "00003_c003_5.jpg",
    ]
    refs = [parse_vehiclex_filename(name) for name in names]
    raw = np.zeros((5, EMBEDDING_DIM), dtype=np.float32)
    raw[0, :2] = [1.0, 0.02]
    raw[1, :2] = [1.0, 0.01]
    raw[2, :2] = [0.01, 1.0]
    raw[3, :2] = [0.02, 1.0]
    raw[4, :2] = [0.5, 0.5]
    metric = cross_camera_cmc_at_one(l2_normalise(raw), refs)
    assert metric.eligible_queries == 4
    assert metric.correct_queries == 4
    assert metric.value == 1.0


def test_query_gallery_metrics_exclude_same_id_same_camera_and_measure_map() -> None:
    query_refs = [parse_veri776_filename("0001_c001_00000001_0.jpg")]
    gallery_refs = [
        parse_veri776_filename("0001_c001_00000002_0.jpg"),
        parse_veri776_filename("0002_c002_00000003_0.jpg"),
        parse_veri776_filename("0001_c003_00000004_0.jpg"),
        parse_veri776_filename("0001_c004_00000005_0.jpg"),
    ]
    query = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
    query[0, 0] = 1
    gallery = np.zeros((4, EMBEDDING_DIM), dtype=np.float32)
    gallery[:, 1] = 1
    gallery[0, :2] = [1.0, 0.01]  # junk: same identity and same camera
    gallery[1, :2] = [0.9, 0.1]  # rank 1, wrong identity
    gallery[2, :2] = [0.8, 0.2]  # rank 2, relevant
    gallery[3, :2] = [0.7, 0.3]  # rank 3, relevant

    metric = cross_camera_map_cmc_at_one(
        l2_normalise(query), query_refs, l2_normalise(gallery), gallery_refs
    )
    assert metric.eligible_queries == 1
    assert metric.correct_at_one == 0
    assert metric.cmc_at_one == 0.0
    assert metric.mean_average_precision == pytest.approx((1 / 2 + 2 / 3) / 2)

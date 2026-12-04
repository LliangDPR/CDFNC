"""Data-interface and retrieval-metric tests."""

import numpy as np

from dem_simclr.data import load_archive, prepare_archive
from dem_simclr.inference import cross_region_alignment_rate
from dem_simclr.synthetic import make_demo_archive


def test_synthetic_archive_and_alignment(tmp_path) -> None:
    archive_path = make_demo_archive(tmp_path / "demo.npz", samples_per_region=3, size=16)
    archive = load_archive(archive_path)
    assert archive["patches"].shape == (6, 16, 16)
    similarity = np.eye(6, dtype=np.float32)
    similarity[0, 3] = similarity[3, 0] = 0.9
    rate = cross_region_alignment_rate(
        similarity, archive["region_labels"], top_k=1, threshold=0.85
    )
    assert rate == 2 / 6


def test_prepare_numpy_dem(tmp_path) -> None:
    raster = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    input_path = tmp_path / "region_a.npy"
    np.save(input_path, raster)
    output_path = prepare_archive(
        [input_path],
        tmp_path / "patches.npz",
        {
            "patch_size": 32,
            "stride": 32,
            "min_valid_fraction": 1.0,
            "min_elevation_range": 1.0,
            "min_standard_deviation": 0.1,
        },
    )
    archive = load_archive(output_path)
    assert archive["patches"].shape == (4, 32, 32)
    assert set(archive["region_labels"]) == {"region_a"}


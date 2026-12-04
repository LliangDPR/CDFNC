"""Synthetic DEM generation for executable examples and tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _terrain(size: int, region: int, rng: np.random.Generator) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x_grid, y_grid = np.meshgrid(axis, axis)
    angle = rng.uniform(0.0, np.pi)
    rotated_x = np.cos(angle) * x_grid - np.sin(angle) * y_grid
    rotated_y = np.sin(angle) * x_grid + np.cos(angle) * y_grid
    frequency = rng.uniform(2.0, 4.5)
    if region == 0:
        surface = np.sin(frequency * np.pi * rotated_x)
        surface += 0.45 * np.cos(2.0 * np.pi * rotated_y)
    else:
        surface = -np.abs(np.sin(frequency * np.pi * rotated_x))
        surface += 0.35 * np.cos(3.0 * np.pi * rotated_y)
    center_x, center_y = rng.uniform(-0.4, 0.4, size=2)
    bump = np.exp(-((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2) / 0.12)
    surface += rng.uniform(0.4, 0.9) * bump
    surface += rng.normal(0.0, 0.03, size=(size, size))
    return (surface * 300.0 + 1000.0).astype(np.float32)


def make_demo_archive(
    output_path: str | Path,
    samples_per_region: int = 8,
    size: int = 32,
    seed: int = 42,
) -> Path:
    """Create a two-region synthetic patch archive."""
    if samples_per_region < 2:
        raise ValueError("samples_per_region must be at least two")
    if size < 16:
        raise ValueError("size must be at least 16")
    rng = np.random.default_rng(seed)
    patches = []
    labels = []
    for region, label in enumerate(("synthetic_ridges", "synthetic_gullies")):
        for sample in range(samples_per_region):
            patches.append(_terrain(size, region, rng))
            labels.append(label)
    count = len(patches)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        patches=np.stack(patches),
        region_labels=np.asarray(labels, dtype=str),
        locations=np.asarray([(index, 0) for index in range(count)], dtype=np.int64),
        source_names=np.asarray(["synthetic"] * count, dtype=str),
    )
    return output


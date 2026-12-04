"""DEM loading, patch extraction, dataset, and deterministic splitting."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .transforms import DEMAugmentation


def _load_raster(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a DEM and return its values and a valid-cell mask."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path)
        nodata = None
    elif suffix in {".tif", ".tiff"}:
        try:
            import rasterio
        except ImportError as exc:
            raise ImportError(
                "GeoTIFF support requires the optional 'geo' dependencies. "
                "Install the project with: pip install -e '.[geo]'"
            ) from exc
        with rasterio.open(path) as source:
            if source.count != 1:
                raise ValueError(f"Expected one raster band in {path}, found {source.count}")
            array = source.read(1)
            nodata = source.nodata
    else:
        raise ValueError(f"Unsupported DEM format: {path}")

    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"DEM must be two-dimensional: {path} has shape {array.shape}")
    valid = np.isfinite(array)
    if nodata is not None and np.isfinite(nodata):
        valid &= array != np.float32(nodata)
    return array, valid


def discover_inputs(inputs: Sequence[str | Path]) -> list[Path]:
    """Expand input files and non-recursive directories in stable order."""
    discovered: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            for pattern in ("*.tif", "*.tiff", "*.TIF", "*.TIFF", "*.npy"):
                discovered.extend(sorted(path.glob(pattern)))
        elif path.is_file():
            discovered.append(path)
        else:
            raise FileNotFoundError(f"DEM input does not exist: {path}")
    unique = list(dict.fromkeys(path.resolve() for path in discovered))
    if not unique:
        raise ValueError("No supported DEM inputs were found")
    return unique


def extract_patches(
    array: np.ndarray,
    valid_mask: np.ndarray,
    patch_size: int,
    stride: int,
    min_valid_fraction: float,
    min_elevation_range: float,
    min_standard_deviation: float,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Extract and filter square patches from one DEM array."""
    if patch_size <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive")
    if not 0.0 <= min_valid_fraction <= 1.0:
        raise ValueError("min_valid_fraction must be between zero and one")
    height, width = array.shape
    if height < patch_size or width < patch_size:
        return [], []

    patches: list[np.ndarray] = []
    locations: list[tuple[int, int]] = []
    for row in range(0, height - patch_size + 1, stride):
        for col in range(0, width - patch_size + 1, stride):
            block = array[row : row + patch_size, col : col + patch_size]
            block_valid = valid_mask[row : row + patch_size, col : col + patch_size]
            if float(block_valid.mean()) < min_valid_fraction:
                continue
            values = block[block_valid]
            if values.size == 0:
                continue
            if float(np.ptp(values)) < min_elevation_range:
                continue
            if float(np.std(values)) < min_standard_deviation:
                continue
            clean = block.copy()
            clean[~block_valid] = np.median(values)
            patches.append(clean.astype(np.float32, copy=False))
            locations.append((row, col))
    return patches, locations


def prepare_archive(
    inputs: Sequence[str | Path],
    output: str | Path,
    data_config: dict,
) -> Path:
    """Convert DEM files into a portable patch archive."""
    patch_arrays: list[np.ndarray] = []
    labels: list[str] = []
    locations: list[tuple[int, int]] = []
    source_names: list[str] = []

    for source_path in discover_inputs(inputs):
        array, valid = _load_raster(source_path)
        source_patches, source_locations = extract_patches(
            array=array,
            valid_mask=valid,
            patch_size=int(data_config["patch_size"]),
            stride=int(data_config["stride"]),
            min_valid_fraction=float(data_config.get("min_valid_fraction", 0.95)),
            min_elevation_range=float(data_config.get("min_elevation_range", 0.0)),
            min_standard_deviation=float(data_config.get("min_standard_deviation", 0.0)),
        )
        patch_arrays.extend(source_patches)
        locations.extend(source_locations)
        labels.extend([source_path.stem] * len(source_patches))
        source_names.extend([source_path.name] * len(source_patches))

    if not patch_arrays:
        raise ValueError(
            "No patches passed the filters. Check the patch size and filtering thresholds."
        )
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        patches=np.stack(patch_arrays).astype(np.float32),
        region_labels=np.asarray(labels, dtype=str),
        locations=np.asarray(locations, dtype=np.int64),
        source_names=np.asarray(source_names, dtype=str),
    )
    return output_path


def load_archive(path: str | Path) -> dict[str, np.ndarray]:
    """Load and validate a patch archive without allowing pickled objects."""
    with np.load(path, allow_pickle=False) as archive:
        required = {"patches", "region_labels", "locations", "source_names"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Patch archive is missing keys: {sorted(missing)}")
        result = {name: archive[name] for name in required}
    patches = result["patches"]
    count = len(patches)
    if patches.ndim != 3:
        raise ValueError(f"patches must have shape [N, H, W], found {patches.shape}")
    for key in ("region_labels", "locations", "source_names"):
        if len(result[key]) != count:
            raise ValueError(f"{key} has {len(result[key])} rows; expected {count}")
    return result


def normalize_patch(patch: np.ndarray) -> torch.Tensor:
    """Min-max normalize one patch and return a one-channel tensor."""
    patch = np.asarray(patch, dtype=np.float32)
    minimum = float(np.min(patch))
    value_range = float(np.max(patch) - minimum)
    if value_range <= 1e-8:
        normalized = np.zeros_like(patch)
    else:
        normalized = (patch - minimum) / value_range
    return torch.from_numpy(normalized.copy()).unsqueeze(0)


class DEMContrastiveDataset(Dataset):
    """Return two augmented views, an integer region label, and sample index."""

    def __init__(
        self,
        patches: np.ndarray,
        label_ids: np.ndarray,
        indices: np.ndarray,
        augmentation: DEMAugmentation,
    ) -> None:
        self.patches = patches
        self.label_ids = np.asarray(label_ids, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        index = int(self.indices[item])
        patch = normalize_patch(self.patches[index])
        return (
            self.augmentation(patch),
            self.augmentation(patch),
            int(self.label_ids[index]),
            index,
        )


class DEMFeatureDataset(Dataset):
    """Return one deterministic normalized view and its original index."""

    def __init__(self, patches: np.ndarray) -> None:
        self.patches = patches

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return normalize_patch(self.patches[index]), index


def encode_labels(labels: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Encode string region labels in sorted order."""
    names = sorted(str(label) for label in np.unique(labels))
    mapping = {name: index for index, name in enumerate(names)}
    ids = np.asarray([mapping[str(label)] for label in labels], dtype=np.int64)
    return ids, names


def stratified_split(
    label_ids: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic per-region train/validation split."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    for label in np.unique(label_ids):
        indices = np.flatnonzero(label_ids == label)
        rng.shuffle(indices)
        if len(indices) < 2:
            raise ValueError("Each region needs at least two patches for validation")
        validation_count = max(1, int(round(len(indices) * validation_fraction)))
        validation_count = min(validation_count, len(indices) - 1)
        validation_parts.append(indices[:validation_count])
        train_parts.append(indices[validation_count:])
    train = np.concatenate(train_parts)
    validation = np.concatenate(validation_parts)
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


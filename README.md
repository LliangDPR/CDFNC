# DEM-SimCLR

DEM-SimCLR is a reproducible PyTorch implementation of contrastive
representation learning for single-band digital elevation model (DEM) data.
It uses a fine-grained ResNet stem, cross-region false-negative filtering, and
anti-collapse regularization. The repository includes preprocessing, training,
feature extraction, similarity analysis, a synthetic test dataset, and tests.

> Before archiving or submitting this repository, replace the author,
> citation, article, and repository placeholders in `pyproject.toml`,
> `CITATION.cff`, and this README.

## Installation

Python 3.10 or newer is required. A CUDA-capable GPU is recommended for the
full experiment, although the demonstration and tests run on CPU.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[geo,test]"
```

The core requirements are NumPy, PyYAML, PyTorch, torchvision, and tqdm.
Rasterio is only required when preparing GeoTIFF files. The published
experiments should record the exact package versions and hardware used; see
`docs/reproducibility.md`.

## Five-minute synthetic demonstration

The demonstration does not use or disclose research data. It exercises the
same public pipeline with two synthetic terrain regions.

```bash
dem-simclr make-demo --output data/demo.npz --samples-per-region 8 --size 32
dem-simclr train --config configs/demo.yaml --data data/demo.npz --output outputs/demo
dem-simclr extract --config configs/demo.yaml --data data/demo.npz \
  --checkpoint outputs/demo/best.pt --output outputs/demo/features.npz
dem-simclr similarity --features outputs/demo/features.npz \
  --output outputs/demo/similarity.npy
dem-simclr evaluate --data data/demo.npz \
  --similarity outputs/demo/similarity.npy --top-k 5 --threshold 0.0
```

On Windows PowerShell, place each command on one line or replace the Bash line
continuation character with a PowerShell backtick.

## Preparing real DEM data

One or more `.tif`, `.tiff`, or two-dimensional `.npy` files can be converted
to a portable patch archive. A directory is scanned non-recursively.

```bash
dem-simclr prepare --input path/to/region_a.tif path/to/region_b.tif \
  --config configs/default.yaml --output data/patches.npz
```

Each input filename stem becomes its region label. The archive stores
`patches`, `region_labels`, `locations`, and `source_names`. See
`docs/data_format.md` for the exact interface and NoData handling.

## Full experiment

```bash
dem-simclr train --config configs/default.yaml --data data/patches.npz \
  --output outputs/experiment_01
dem-simclr extract --config configs/default.yaml --data data/patches.npz \
  --checkpoint outputs/experiment_01/best.pt \
  --output outputs/experiment_01/features.npz
dem-simclr similarity --features outputs/experiment_01/features.npz \
  --output outputs/experiment_01/similarity.npy
dem-simclr evaluate --data data/patches.npz \
  --similarity outputs/experiment_01/similarity.npy
```

Training creates `best.pt`, `last.pt`, `config.yaml`, `split_indices.npz`, and
`metrics.csv`. The saved split makes the run auditable. Feature archives retain
the labels and locations in input order.

## Tests

```bash
pytest
```

The tests check the model shape, finite loss with and without region labels,
and the end-to-end synthetic data interface.

## Method summary

Two independently augmented views of each locally normalized DEM patch are
encoded by a one-channel ResNet. The projection representations are optimized
with an NT-Xent objective. Highly similar samples from different named regions
can be removed from the negative set, reducing likely cross-region false
negatives. Feature-standard-deviation and off-diagonal covariance penalties
discourage representational collapse. Retrieval uses normalized backbone
features and cosine similarity.

This code intentionally does not infer scientific terrain classes from global
elevation range. Region labels identify data sources only and should be chosen
and reported by the researcher.

## Reproducibility and limitations

- Synthetic data validates execution but does not reproduce scientific claims.
- Reproducing article results requires the article's data or a documented
  substitute and the final trained checkpoint.
- Large all-pairs similarity matrices require quadratic memory.
- Results depend on DEM resolution, projection, preprocessing thresholds, and
  random seed.
- Do not commit private DEM files, credentials, or licensed data.

## Citation

Please cite the accompanying article and the software release. Update
`CITATION.cff` with the final metadata before publication.

## License

This project is released under the MIT License. Confirm that this license is
compatible with all copied or derived code and data before publication.


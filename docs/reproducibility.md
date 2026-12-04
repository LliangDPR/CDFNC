# Reproducibility checklist

Record the following information with every reported experiment:

1. The repository release or commit identifier.
2. The complete YAML configuration.
3. The generated `split_indices.npz` file and random seed.
4. Python, PyTorch, torchvision, NumPy, and rasterio versions.
5. Operating system, CPU, GPU model, GPU memory, and CUDA version.
6. DEM source, license, resolution, coordinate reference system, NoData value,
   geographic extent, and any preprocessing performed before this repository.
7. The number of accepted patches per source and the filtering thresholds.
8. The checkpoint used for feature extraction.

For a release, attach the final configuration, metrics, and checkpoint when
their licenses and repository size limits permit. If research data cannot be
shared, document the access procedure and retain the synthetic demonstration.


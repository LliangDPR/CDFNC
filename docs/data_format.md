# Data format

## Input rasters

`dem-simclr prepare` accepts single-band GeoTIFF files or two-dimensional NumPy
`.npy` arrays. GeoTIFF NoData values and non-finite values are treated as
invalid. NumPy arrays use non-finite values as invalid. Patches that do not meet
the configured valid fraction, elevation range, and standard-deviation
thresholds are skipped.

The command does not resample or reproject rasters. Inputs used in a scientific
comparison should therefore have documented and compatible spatial resolution
and coordinate reference systems.

## Patch archive

The `.npz` archive contains:

- `patches`: float32 array with shape `[N, H, W]`;
- `region_labels`: Unicode array with shape `[N]`;
- `locations`: int64 array with shape `[N, 2]`, storing the top-left row and
  column in the source raster;
- `source_names`: Unicode array with shape `[N]`.

Invalid cells inside retained patches are filled with the median of the valid
cells in that patch. Each patch is min-max normalized independently by the
dataset during training and inference.

## Feature archive

Feature extraction creates an `.npz` archive containing `features`,
`region_labels`, `locations`, and `source_names`. Rows remain aligned with the
input patch archive.


# healpix-resample

[![PyPI](https://img.shields.io/pypi/v/healpix-resample.svg)](https://pypi.org/project/healpix-resample/)
[![Docs](https://github.com/GRID4EARTH/healpix-resample/actions/workflows/main.yml/badge.svg)](https://github.com/GRID4EARTH/healpix-resample/actions/workflows/main.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

**[`healpix-resample`](https://grid4earth.eu/healpix-resample/)** is a lightweight, GPU-friendly Python
package for regridding data from unstructured longitude/latitude samples onto a
[HEALPix](https://healpix.sourceforge.io/) grid — one sparse linear operator, several interpolation
strategies, and a consistent API across all of them.

Under the hood, every resampler builds a sparse [PyTorch](https://pytorch.org/) operator mapping input
samples to a subset of HEALPix cells at a chosen resolution level, so the same forward/inverse operator
can be reused, batched `(B, N)`, and run on CPU or CUDA. The package manages the HEALPix authalic
definition and the Earth ellipsoid using the **WGS84** reference system.

## Resamplers at a glance

| Resampler | Strategy | Good for |
|---|---|---|
| `NearestResampler` | Single nearest sample per cell | Fast, simple, exact point indexing |
| `BilinearResampler` | 4 nearest samples, inverse-distance weights | Smoother than nearest, cheap |
| `GridBilinearResampler` | Bilinear surface through the 4 grid nodes around each cell centre (regular lon/lat grids, 1-D axes) | Exact for linear fields, no neighbour search, fast at the input resolution |
| `LanczosResampler` | Separable Lanczos-3 (or 2) kernel in the pixel coordinates of a regular raster (UTM tile with transform + CRS, or lon/lat grid) | Imagery: keeps fine texture with little smoothing, exact at pixel centres |
| `BicubicResampler` | 16 nearest samples, Keys' cubic convolution kernel | Sharper on fields with curvature, still non-iterative |
| `PSFResampler` | Gaussian PSF kernel + damped least-squares (Conjugate Gradient) | Best reconstruction quality, dense or irregular data |
| `ConservativeResampler` | Direct binning, area-weighted sum | Exact flux/mass conservation |
| `GroupByResampler` | Direct binning, configurable reduction (`mean`, `sum`, `prod`, `amax`, `amin`) | Aggregating many samples per cell |
| `CellPointResampler` | Level-29 "cell-point" encoding | Exact point indexing, no interpolation |
| `ScanResampler` | Piecewise-linear model along the track, damped least squares on the cells it crosses | Along-track data: altimeters, cloud radars and lidars (EarthCARE CPR/ATLID), ship and aircraft tracks; profiles and classes |

`BilinearResampler`, `BicubicResampler`, and `PSFResampler` also support an optional `area=` +
`conservative=True` mode that redistributes each sample's value across its cell footprint instead of
just interpolating, so the global total is preserved exactly — combining smooth interpolation with
`ConservativeResampler`'s exact-conservation guarantee. `PSFResampler` additionally supports
`out_cell_ids=` to restrict output to a specific cell subset, and `resample(..., clip=(lo, hi))` to
impose hard bounds inside the fit (e.g. `clip=(0.0, None)` for a non-negative field), which removes the
negative values and overshoots the PSF deconvolution can produce at sharp edges.
`healpix_resample.subset_for_parent_cell` lets you process one coarse HEALPix region at a time for
datasets too large to load in full.

### Along-track data: `ScanResampler`

The resamplers above treat their input as a 2-D sampling (an image, a swath, scattered points).
Many instruments instead measure **one sample after the other along a line**: a nadir altimeter,
a cloud radar or a lidar (EarthCARE CPR and ATLID, CloudSat, CALIPSO), a ship or an aircraft. On a
line, a 2-D resampler leaves the cells between samples empty and puts values in cells beside the
track. `ScanResampler` models the line itself:

- it returns the HEALPix cells **the track crosses, in the order it crosses them**, one value per
  cell, or one vertical profile per cell for a radar/lidar curtain of shape `(N, L)`;
- between two samples the cells are filled along the track, never across it, and the track is
  split into runs at data gaps (`time=`) so nothing is interpolated across a gap;
- reading the map back at the sample positions (`op.at_samples`) gives the samples again;
- each cell gets a quality bit field (filled from the line, flagged sample left out, large
  residual, end of run) and a fit residual; `resample_categorical` handles classes (cloud masks).

```python
from healpix_resample import ScanResampler

op = ScanResampler(lon, lat, time=t)       # level="auto": cells a quarter to a half of the spacing
res = op.resample(reflectivity)            # (N,) or (N, L) profiles -> (K,) or (L, K)
res.cell_ids, res.cell_data, res.quality   # cells in track order, values, quality bits
```

The solve runs in a compiled Rust extension on CPU (included in the wheels), in PyTorch otherwise,
and on the GPU with `device="cuda"`. See the
[along-track tutorial](docs/tutorials/scan_along_track.md), the
[user guide page](docs/user-guide/regrid_to_healpix_scan.md), and the EarthCARE CPR/ATLID notebook
[`notebooks/scan_earthcare_cpr_atlid.ipynb`](notebooks/scan_earthcare_cpr_atlid.ipynb).

Every resampler handles NaN-valued samples consistently (excluded from the computation rather than
propagated) and accepts both NumPy arrays and PyTorch tensors, returning whichever type you passed in.

## Installation

### From PyPI

```bash
pip install healpix-resample
```

The notebooks also plot with [`healpix-plot`](https://github.com/GRID4EARTH/healpix-plot), which comes with the `notebooks` extra:

```bash
pip install "healpix-resample[notebooks]"
```

### From source (editable, for development)

```bash
git clone https://github.com/GRID4EARTH/healpix-resample.git
cd healpix-resample
pip install -e .
```

Or, using [pixi](https://pixi.sh) (the environment this package is developed and tested in):

```bash
git clone https://github.com/GRID4EARTH/healpix-resample.git
cd healpix-resample
pixi install
```

### Requirements

- Python 3.10+
- PyTorch (CPU or CUDA)
- NumPy
- [`healpix-geo`](https://github.com/healpix-geo/healpix-geo)

### Verifying the installation

```python
import healpix_resample
print(healpix_resample.__file__)
```

## Quickstart

```python
from healpix_resample import BilinearResampler

op = BilinearResampler(lon_deg=lon, lat_deg=lat, level=level, device="cuda")
result = op.resample(values)

healpix_values = result.cell_data   # (K,) or (B, K)
healpix_cells  = result.cell_ids    # (K,) HEALPix cell ids, same order as cell_data
```

Every resampler follows this same `resample(val) -> ResampleResults(cell_data, cell_ids)` pattern; swap
`BilinearResampler` for any of the other classes above to change interpolation strategy without changing
the rest of your code. See the [full documentation](https://grid4earth.eu/healpix-resample/) —
in particular the [real-data resampler tutorial](docs/tutorials/zenodo_resamplers.ipynb), which downloads
one small frozen Zenodo archive and runs every resampler on the same Sentinel-2 scene. The compact
[`4resamplers` tutorial](docs/tutorials/4resamplers.md) remains available as a synthetic API reference.
Together with the user guide, these cover conservative mode, batched inputs, `out_cell_ids`, and
large-scale parent-cell processing.

## Documentation

Full documentation, including a user guide per resampler, tutorials, and the API reference, is available
at **[grid4earth.eu/healpix-resample](https://grid4earth.eu/healpix-resample/)**.

## Development

This project uses [pixi](https://pixi.sh) to manage environments.

```bash
pixi run tests          # run the test suite
pixi run -e docs build-docs   # build the documentation locally (docs/_build)
```

## Target applications

- Earth observation data remapping (e.g. Sentinel products)
- Oceanographic or atmospheric gridding
- Along-track satellite data (altimetry, cloud radar and lidar profiles) on the same grid as
  imagers and models
- Astronomical sky projections
- Large-scale geospatial data harmonization

## License

Apache License 2.0 — see [LICENSE](LICENSE).

## Descriptive API keywords

KNN-based constructors accept `n_neighbors` (`Npt`), `min_weight`
(`threshold`) and `sigma` (`sigma_m`, metres). PSF `resample` accepts
`damping` (`lam`). Historical names, positional arguments and defaults
remain supported. Equal simultaneous values are accepted; conflicting
values raise `ValueError`. Fixed-neighbour algorithms retain their fixed
counts. No geodesic metric or deprecation schedule is introduced.

Constructors also accept `grid=healpix_geo.auto.Grid(...)` or its mapping
configuration, translating a fixed level, nested/ring indexing and sphere
or WGS84 Earth model. Sphere Grids carry their declared radius; the named
sphere in healpix-geo need not equal this package's historical 6371000 m
radius. Specify a Grid with `ellipsoid={"radius": 6371000.0}` to match that
historical radius exactly. Equivalent explicit geometry is accepted and
conflicting explicit geometry is rejected. Zuniq and unnamed non-spherical
ellipsoid configurations are not supported by this convenience interface.

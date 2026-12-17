# `healpix_resample.scan` (`ScanResampler`)

`ScanResampler` converts **along-track** measurements (one sample after the other along a line:
nadir altimeters, cloud radars and lidars, profilers, ship and aircraft tracks) to the HEALPix cells
the track crosses. The other resamplers spread each sample over a two-dimensional neighbourhood;
on a single line that neighbourhood is mostly empty, and a 2-D kernel either smears the signal
across the track or leaves gaps along it. `ScanResampler` models the line itself: the cells it
returns form an unbroken chain along the path, and the map read back at the samples reproduces
them.

## What it does, concretely

Take a cloud radar that gives one reflectivity profile every 500 m under the satellite, and a
level-15 HEALPix grid (~200 m cells). `ScanResampler` gives back:

| | |
|---|---|
| `cell_ids` | the cells the track crosses, in the order it crosses them (several per profile, since the cells are smaller than the spacing) |
| `cell_data` | one value per cell, or one profile per cell `(L, K)` for a curtain of `L` heights |
| `quality`, `residual` | per cell: whether it holds a sample or was filled from the line around it, whether a flagged sample was left out, whether the fit departs from a sample, whether it ends a run |

Between two samples the cells are filled along the line (a piecewise-linear model along the
track), never across it, and nothing is filled across a data gap: the track is split into runs at
time gaps and position jumps. The result can be compared cell by cell with any other product on
the same HEALPix grid (a model, an imager, another satellite), stored with xdggs and viewed in
Gridlook.

On the same samples and level, the 2-D resamplers treat the track as a cloud of points: on a
synthetic 300 m track at level 16, `BilinearResampler` leaves a third of the crossed cells empty
and gives values to cells the track does not cross. The tutorial {doc}`../tutorials/scan_along_track`
shows this with figures, along with curtains, classes and quality flags.

## Example

```python
>>> import numpy as np
>>> from healpix_resample import ScanResampler
>>> # 2000 samples every 300 m along a great circle (45° heading from 10°E, 0.2°N)
>>> R = 6371008.8
>>> d = np.arange(2000) * 300.0 / R
>>> az, lat0, lon0 = np.radians(45.0), np.radians(0.2), np.radians(10.0)
>>> lat = np.arcsin(np.sin(lat0) * np.cos(d) + np.cos(lat0) * np.sin(d) * np.cos(az))
>>> lon = lon0 + np.arctan2(np.sin(az) * np.sin(d) * np.cos(lat0), np.cos(d) - np.sin(lat0) * np.sin(lat))
>>> values = np.sin(d * R / 20e3)
>>> op = ScanResampler(np.degrees(lon), np.degrees(lat), level=16)
>>> res = op.resample(values)
>>> res.cell_data.shape == res.cell_ids.shape == (op.K,)
True
>>> bool(np.max(np.abs(op.at_samples(res.cell_data) - values)) < 1e-6)
True

```

---

## When to use it

| Data | Resampler |
|---|---|
| Swath, image, gridded field (2-D sampling) | `PSFResampler`, `BilinearResampler`, ... |
| One line of samples, profiles along a line | **`ScanResampler`** |
| Classes along a line (cloud mask, target class) | `ScanResampler.resample_categorical` |

The level should give cells **clearly smaller than the sample spacing** (one or two levels finer
than the spacing): the fit then reproduces the samples and fills the cells between them along the
path. `level="auto"` takes one level finer than the coarsest level whose cell is at most the median
spacing (`level_for_spacing(spacing) + 1`): cells of a quarter to a half of the spacing. On a real
EarthCARE frame the coarser level gave the samples back to only ~1e-3 (relative rms), this one to
3e-6–5e-5. With cells larger than the spacing, each cell averages several samples (a damped
least-squares fit) and small-scale signal is lost, as with any coarser grid.

## The model in five steps

1. **Runs.** The track is cut where the label of `runs` changes, where the time step exceeds
   `gap_factor` times the median step (`time=`), and where the position jumps by more than
   `jump_factor` times the median spacing. Nothing is interpolated across a cut. The default
   `gap_factor=2.5` lets one dropped sample through (a step of twice the median, which EarthCARE
   CPR does about once every 14 profiles) and cuts at two in a row.
2. **Path.** Along each run, points are placed every cell/8 of along-track distance between
   consecutive samples (great-circle interpolation), plus the samples themselves.
3. **Nodes and unknowns.** A stretch of path inside one cell is a node, placed at the mean
   along-track abscissa of the stretch. Each distinct cell is one unknown (a cell crossed twice has
   two nodes and one unknown). `cell_ids` lists them in order of first crossing (`order="path"`) or
   by cell id (`order="cell"`).
4. **Forward operator.** A sample at abscissa *a* between the nodes of cells *k₁* and *k₂* (at
   *a₁* ≤ *a* ≤ *a₂*) is modelled as
   *s* = (1 − *t*) *m*₍*k₁*₎ + *t* *m*₍*k₂*₎, with *t* = (*a* − *a₁*)/(*a₂* − *a₁*).
   `op.matrix` is this (N, K) sparse matrix, at most two weights per row.
5. **Fit.** With sample weights *W*, the map is the weighted cell mean *m*ᵣₑ𝒻 plus a correction *x*
   solving (AᵀWA + λ′I) *x* = AᵀW(*s* − A *m*ᵣₑ𝒻) by conjugate gradients; λ′ is `lam` times the
   mean diagonal of AᵀWA. Path cells with no weighted sample are then filled linearly along the
   path between the nearest constrained nodes of the same run, when they are at most
   `jump_factor` × spacing apart; farther cells are NaN.

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `level` | `"auto"` | HEALPix level, or one finer than the coarsest level with cells at most the median spacing |
| `time` | `None` | Sample times, to cut runs at time gaps |
| `runs` | `None` | Explicit run labels |
| `gap_factor`, `jump_factor` | `2.5`, `5.0` | Run cuts (time, distance); `jump_factor` also bounds the corner fill |
| `nest`, `ellipsoid` | `True`, `"WGS84"` | Grid, as for the other resamplers |
| `order` | `"path"` | Order of `cell_ids` |
| `backend` | `"auto"` | `"rust"`, `"torch"` or `"auto"` (see below) |
| `device`, `dtype` | `"cpu"`, `float64` | Where and in which precision the torch solve runs |

`resample(values, lam=0.01, weights=None, robust=None, tol=1e-10, max_iter=2000, noise=None,
quality=True)`:

- `weights`: 0 leaves a sample out (a flagged sample); NaN samples get weight 0.
- `robust="huber"`: iteratively reweighted fit against spikes.
- `noise`: sample noise for the quality bit 4; by default estimated from along-track first
  differences (`noise_from_differences`).

## Profiles

Values of shape `(N, L)` (the L levels of a radar or lidar curtain) are fitted with one operator
and one batched solve, each level with its own weights and stopping; `cell_data` is `(L, K)`. A
level with no data over part of the track is NaN there only.

## Categorical fields

`resample_categorical(labels, weights=None, fill_value=None, max_distance_m=None)` gives each path
cell the class of the nearest valid sample of its run, measured along the track; classes are never
mixed, and the earlier sample wins a tie. The result has `cell_data` (dtype of the labels) and
`distance_m`, the along-track distance to the chosen sample.

## Quality

`resample` returns `quality` (uint8) and `residual` with the shape of `cell_data`:

| bit | constant | meaning |
|---|---|---|
| 1 | `QUALITY_INTERPOLATED` | no used sample in the cell: value from the path around it |
| 2 | `QUALITY_FLAGGED_LEFT_OUT` | a sample of the cell was left out (weight 0 or NaN) |
| 4 | `QUALITY_LARGE_RESIDUAL` | the map departs from a sample of the cell by more than 5 noise |
| 8 | `QUALITY_RUN_EDGE` | first or last cell of a run |
| 16 | `QUALITY_NO_VALUE` | NaN |

`residual` is the rms of map minus samples over the used samples in the cell. The module
`healpix_resample.diagnostics.track` compares input and map along the track (spectra,
log-histogram of differences, Kolmogorov-Smirnov test, a three-panel figure):
`python -m healpix_resample.diagnostics.track --synthetic out.png` draws it for a synthetic track.

## Choosing the backend

| | `backend="rust"` | `backend="torch"`, `device="cpu"` | `device="cuda"` |
|---|---|---|---|
| when | default on CPU when the compiled extension is installed (wheels) | reference; fallback without the extension | many levels (profiles) |
| solve | conjugate gradient preconditioned with the tridiagonal part of the system in path order, levels in parallel (rayon) | batched torch sparse CG | batched torch sparse CG on the GPU |

`backend="auto"` picks Rust on CPU when `healpix_resample._rust` is present, torch otherwise (and
always torch on a GPU). Both CPU backends give the same `cell_ids`, and values that agree to the
solver tolerance (4.5e-12 relative on the benchmark orbit, float64).

`benchmarks/scan_benchmark.py` times them on a synthetic orbit: 125 000 samples every 350 m,
level 15, 4 CPU threads. One level takes about 30 ms with either backend. 200 levels take 1.7 s
with Rust and 9.7 s with torch, without the quality layer (`quality=False`).

## Limits

- One dimension only: the track is a line. A swath (several samples across the track) needs the
  2-D resamplers.
- Cells must be clearly smaller than the sample spacing for the map to keep the along-track signal.
- The path between two samples is a great-circle arc: the samples must be dense enough for that.

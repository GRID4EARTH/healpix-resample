# `healpix_resample.psf` (PSF / multi-point HEALPix regridding)

`healpix_resample.psf` provides **GPU-friendly sparse regridding** from unstructured geographic samples
(**longitude/latitude**) to a **subset of HEALPix pixels** at a target resolution (`nside = 2**level`).

In contrast to a pure nearest-neighbor operator, this class builds a **local, multi-point Gaussian kernel**
around each sample (a “PSF”-like footprint) and can **solve an inverse problem** to estimate a HEALPix field
that best explains the observed samples.

The implementation is designed for **large N** and **batched values** `(B, N)` on **CUDA** using **PyTorch sparse**
operators.

---

## What the class does

Given:
- sample coordinates `(lon, lat)` of shape `(N,)`
- sample values `val` of shape `(N,)` or `(B, N)`
- a HEALPix `level` (thus `nside = 2**level`)
- a neighbourhood size `Npt` (number of nearby HEALPix cells per sample)

The class:

1. **Selects nearby HEALPix cells** for each sample using local neighbourhood search (avoids building an `N × Npix`
   distance matrix).
2. Computes **Gaussian weights** as a function of distance (meters) with scale `sigma_m`.
3. Builds two sparse operators:
   - **`M`** of shape `(N, K)` : maps a HEALPix field on *K kept pixels* to sample points (forward model is via `MT` below)
   - **`MT`** of shape `(K, N)` : maps sample values back to the HEALPix subset (adjoint-like accumulation)

4. Provides:
   - **`resample(val)`**: estimate the HEALPix field (`hval`) from samples by solving a **damped least-squares**
     problem with **Conjugate Gradient (CG)**
   - **`invert(hval)`**: project a HEALPix field back to sample locations

> Note on geodesy: distances are computed in meters and the class supports the **Earth ellipsoid WGS84** and the
> **HEALPix authalic definition** through its geometry helper.

---

## Mathematical view (high level)

Let:
- `y` be the sample values `(B, N)`
- `h` be the unknown HEALPix field `(B, K)` on the kept pixels
- `M` be `(N, K)` and `MT` be `(K, N)`

A reference field is computed by weighted back-projection:
- `x_ref = y @ M`  (shape `(B, K)`)

Then the solver estimates an update `delta` by minimizing a damped normal equation:
- minimize `|| (x_ref + delta) @ MT - y ||^2 + lam * ||delta||^2`

This is solved with CG using matrix-vector products only:
- `A(v) = (v @ MT) @ M + lam * v`

Finally:
- `h = x_ref + delta`

`M` and `MT` are *not* Euclidean transposes of each other (each is normalized against a
different axis of the raw weight matrix -- per-HEALPix-cell for `M`, per-source-sample for
`MT`). They are, however, an exact adjoint pair with respect to a pair of weighted inner
products induced by those same normalizers (`Dx` on the HEALPix side, `Dy` on the source-sample
side). CG's own dot products are evaluated in the `Dx`-weighted metric (`self.cell_weight`)
rather than the Euclidean one, which is what makes CG a theoretically justified solver here
rather than an empirical choice -- see the accompanying paper for the full derivation.

---

## Conservative rebinning: weighting by pixel area

By default, `M`'s per-cell normalization treats every source sample as contributing equally,
regardless of how much physical area it actually represents. On a grid where pixel area varies
appreciably (e.g. a reduced Gaussian grid, where longitude spacing shrinks towards the poles),
this introduces a small but systematic bias: the local average is really an average over
*samples*, not over *area*.

Passing `area` bakes the per-sample pixel area directly into `M`'s construction (raw weights
`g_ik` are multiplied by the sample's area `a_i` before normalizing), making the reconstruction
an area-weighted local average instead -- a **conservative rebinning**. `MT` is unaffected: the
area factor cancels out of its own per-sample normalization algebraically, which matches the
fact that the HEALPix side needs no such weight (HEALPix cells are equal-area / iso-surface by
construction).

```python
op = PSFResampler(lon_deg=lon, lat_deg=lat, level=level, area=area)     # explicit weights
op = PSFResampler(lon_deg=lon, lat_deg=lat, level=level)                # area="auto" (default)
```

- **`area=None` (default) or `area="auto"`**: the per-sample area is estimated automatically
  from the grid geometry, assuming samples share latitude "rings" (regular lat/lon grids,
  reduced Gaussian grids such as ECMWF's N-grids). If no such structure is detected (e.g. a
  grid regular in a different projection such as UTM, or scattered points), silently falls back
  to a uniform weight of `1.0` per sample -- the same as before this option existed.
- **`area=<array>`**: use an explicit per-sample area/weight instead (own units; only ratios
  matter).

Local area-weighting alone does not guarantee *exact* global conservation -- it removes the
local bias, but small residual imbalances can remain (e.g. near the edge of the retained-cell
set). For an exact guarantee, combine it with `resample(..., conservative=True)`:

```python
res = op.resample(val, conservative=True)
```

which applies a minimum-distortion correction (a Lagrange-multiplier solve reusing the same
weighted CG machinery) so that `mean(hval)` exactly matches the true area-weighted mean of
`val` -- equivalent to conserving the area-integrated total, since HEALPix cells are
equal-area. See the accompanying paper (Section "Optional Flux-Conservation Constraint") for
the full derivation, and `docs/tutorials` for a worked example on real ERA5 data.

---

## Bounded fit: `clip`

Solving for a field sharper than the samples' PSF is a deconvolution: across a sharp,
high-contrast edge the solution over- and undershoots, which can give negative values for a
non-negative field (reflectance, concentration, precipitation) and values above the input
maximum. `lam` damps it but does not remove it.

`clip=(lo, hi)` adds hard bounds to the fit:

```python
res = op.resample(val, lam=0.1, clip=(0.0, None))          # non-negative field
res = op.resample(val, lam=0.1, clip=(None, 1.0))          # upper bound only
res = op.resample(val, lam=0.1, clip=("input", "input"))   # within the input range, per batch row
```

Each side is `None` (not constrained), a number, or `"input"` (the min, or max, of the row's
valid samples). The default `clip=None` is the unconstrained fit.

The fit then solves the same weighted least-squares problem under `lo <= h <= hi`:

    minimize || h @ MT - y ||^2_Dy + lam * || h - x_ref ||^2_Dx   subject to   lo <= h <= hi

with an active-set loop around the same weighted CG:

1. a cell at a bound whose gradient points out of the box is **held** at that bound and removed
   from the free unknowns;
2. CG solves for the free cells, with the held cells **still in the forward model** `h @ MT`;
3. cells that step out of the box are clamped and held at the next pass;
4. a held cell whose gradient points back into the box is released (Karush-Kuhn-Tucker
   conditions); the loop stops when nothing changes, or after `max_outer` passes (default 10).

Because a held cell still enters the forward model, the samples it can no longer explain leave a
residual that its free neighbours take up. A cell held at 0 pulls its neighbours down slightly,
instead of being zeroed after the fact; the result is the minimum of the constrained problem,
which clipping the unconstrained result is not.

**Lower and upper bounds are not equivalent.** A lower bound such as 0 is usually physical. An
upper bound is a stronger choice: a bright, sharp feature smoothed by the input PSF is
legitimately reconstructed above the input values. Capping it at the input maximum spreads the
energy the capped cells cannot carry over their neighbours, which widens the feature. Bounding
one side also reduces the ringing on the other side, since the oscillation that follows an
overshoot is no longer driven.

With `conservative=True`, the conservation correction is computed on the free cells only;
free cells it would take out of the box are held at their bound and the correction is computed
again. The output then satisfies both the bounds and the conservation constraint whenever the
target mean is reachable inside the box.

`ResampleResults.n_clipped_low` and `n_clipped_high` give the number of cells held at each bound
(per batch row); they are `None` without `clip`.

---

## Constructor

```python
PSFResampler(
    lon_deg, lat_deg,
    level,
    out_cell_ids=None,
    Npt=9,
    sigma_m=None,
    threshold=0.1,
    area=None,
    fill_missing_out_cells=False,
    nest=True,
    radius=6371000.0,
    ellipsoid="WGS84",
    dtype=torch.float32,
    device="cpu",
    # forwarded to KNeighborsResampler through **kwargs (see "ring_* parameters" below):
    # ring_weight, ring_search_init, ring_search_max, num_threads
    verbose=False,
)
```

### Key parameters

- **`lon_deg, lat_deg`**: sample coordinates in degrees, shape `(N,)`, `float32` or `float64`
  (the geometry is computed in `float64`).
- **`level`**: HEALPix level (`nside = 2**level`).
- **`out_cell_ids`**: restrict the output to a caller-specified subset of `level`-resolution
  cells (e.g. from `subset_for_parent_cell` when processing one coarse region at a time). See
  `fill_missing_out_cells` below for what happens when a requested cell has too little real
  kernel support. If *none* of the requested cells has support (e.g. a chunk at the edge of the
  input whose nearby samples all lie just outside it), the constructor does not raise: it builds
  an operator with `K = 0`, and `resample()` returns `cell_ids` of size 0 and `cell_data` of
  shape `(B, 0)`, with or without `fill_missing_out_cells`. Without `out_cell_ids`, an empty
  result still raises `RuntimeError("No HEALPix cell passed the threshold ...")`.
- **`Npt`**: number of neighbouring HEALPix cells used per sample.
- **`sigma_m`**: Gaussian length scale in meters.
  - If `None`, a default scale based on the HEALPix pixel area is used:
    `sigma = sqrt(4*pi / (12*4**level)) * R`.
- **`threshold`**: global pruning threshold on accumulated raw (area-independent) weights;
  pixels with too little kernel support are discarded. This reduces `K` and keeps the operator
  compact.
- **`area`**: per-sample pixel area/weight of the source grid, for conservative rebinning (see
  above). `None`/`"auto"` (default) estimates it automatically when possible, else falls back
  to uniform.
- **`fill_missing_out_cells`** (default `False`): only relevant with `out_cell_ids`. Some
  requested output cells can end up with too little real kernel support -- an empty or
  near-empty `M` column, typically because `out_cell_ids` force-included a cell the KNN search
  wouldn't have retained on its own (e.g. a river-mouth cell in an ocean model, the original
  motivating case for this fallback). Filling such a cell requires an expensive, unvectorized
  per-cell fallback search.
  - `False` (default): skip that fallback entirely. Weakly-supported requested cells come back
    as `nan` in `resample()`'s output rather than an approximate value -- correct and fast, and
    the recommended default especially when combined with `subset_for_parent_cell` (which can
    force-include many such cells at once).
  - `True`: restore the original approximate-fallback-fill behaviour (a non-NaN but approximate
    value for these cells). Opt into this only if a value is specifically needed instead of a
    gap, and the construction-time cost is acceptable.
- **`nest`**: HEALPix indexing scheme (nested if `True`).
- **`device`, `dtype`**: PyTorch device and dtype for all matrices and computations.
- **`ring_*` parameters**: control the local neighbourhood expansion strategy in the geometry helper.
  `ring_weight` is the neighbourhood used to decide which cells are kept; each sample then looks
  for its `Npt` nearest kept cells in rings growing from `ring_search_init` to `ring_search_max`
  (when `None`, `ring_search_max` is `ring_search_init + 2`, and a value below `ring_search_init`
  is raised to it). A sample that does not find `Npt` cells within `ring_search_max` rings keeps
  the ones it found; this happens when the samples are much sparser than the cells. If no sample
  reaches any kept cell, the constructor raises a `RuntimeError` instead of returning an empty
  operator.
- **`verbose`**: prints CG progress and area-estimation diagnostics.
- **`backend`** (default `"auto"`; forwarded to `KNeighborsResampler`): `"rust"` runs the
  neighbour search (sorts, weight sums of the threshold stage, per-sample search) in the compiled
  extension `healpix_resample._rust`, in parallel over `torch.get_num_threads()` threads; `"torch"`
  keeps the torch code. `"auto"` picks Rust on CPU when the extension is installed (the wheels
  ship it), torch otherwise and always on a GPU. On x86-64 both give the same cells, links,
  distances and maps, bit for bit; on arm64 a cell whose weight sum sits exactly at the
  `threshold` can be kept by one and not the other (last-bit rounding of `exp`). The Conjugate
  Gradient is the same code with both. On a 250 000-sample patch at level 19
  (`benchmarks/psf_benchmark.py`) the operator build is 2.6–2.8× faster and the whole resampling
  1.8–2.0× on 4 threads, 1.5× on 16.

---

## Stored attributes (after initialization)

- **`N`**: number of samples.
- **`K`**: number of kept HEALPix pixels.
- **`cell_ids`**: `(K,)` HEALPix pixel ids retained after thresholding.
- **`hi`**: `(N, Npt)` indices into `cell_ids` for each sample (the chosen neighbours).
- **`d_m`**: `(N, Npt)` distances in meters for each neighbour link.
- **`area`**: `(N,)` per-sample pixel area/weight used to build `M` (see above).
- **`cell_weight`**: `(K,)` the `Dx` weight (raw, area-weighted per-cell accumulated weight)
  CG uses for its inner product.
- **`M`**: sparse CSR `(N, K)` operator.
- **`MT`**: sparse CSR `(K, N)` operator.

---

## Methods

### `resample(val, lam=0.0, max_iter=100, tol=1e-8, x0=None, return_info=False, conservative=False, clip=None, max_outer=10, precision_aware=True)`

Estimate a HEALPix field from samples.

- **Input**:
  - `val`: `(N,)` or `(B, N)`
  - `lam`: damping / Tikhonov regularization
  - `x0`: optional initial guess for `delta` (shape `(B, K)`)
  - `conservative`: apply the exact minimum-distortion flux-conservation correction (see above)
  - `clip`: `None` or `(lo, hi)`, hard bounds imposed inside the fit (see "Bounded fit" above)
  - `max_outer`: maximum number of passes of the bounded fit
  - `precision_aware`: use a dtype-dependent CG tolerance floor; enabled by default (see below)
- **Output**: a `ResampleResults` with `cell_data` (`hval`, shape `(K,)` or `(B, K)`), `cell_ids`,
  CG diagnostics (`cg_residual_norms`, `cg_niters`) and, with `clip`, the number of cells held at
  each bound (`n_clipped_low`, `n_clipped_high`)

### `resample_subset(val, out_cell_ids, **resample_kwargs)`

For tiled PSF processing, construct the operator on local samples **including a
halo**, without constructor `out_cell_ids`. Solve that complete local domain and
select the returned core afterwards:

```python
local_op = PSFResampler(lon[sample_idx], lat[sample_idx], level=level,
                        area=source_area[sample_idx])
result = local_op.resample_subset(values[..., sample_idx], core_ids, lam=1e-3)
```

Reuse original source-area weights rather than re-estimating them on the filtered
grid. Constructor `out_cell_ids` changes the inverse problem by restricting its
unknowns; this method rejects an already restricted operator. Neither this method
nor the example changes any PSF default. All resampling options are forwarded;
initial guesses use the complete local `op.K`, including halo cells.
`invert()` also expects that complete domain; a cropped field cannot be passed
directly to the full operator's inverse projection.

The requested IDs must be a unique one-dimensional integer sequence at the
operator's level/indexing scheme. Their order is preserved. Unsupported IDs have
NaN values and zero optional coverage, without fallback filling. Values retain
the underlying solve's NumPy/Torch type, dtype, device and batch shape.

CG histories and clipping counts describe the **complete local solve**, whose IDs
are `op.cell_ids`; coverage is cropped with the data. A conservation constraint
also applies to the complete solve, not the crop. Independently solved tiles are
not guaranteed exactly equivalent to a global inversion or globally conservative.
See the [parent-cell guide](regrid_to_healpix_parent_cell_subsetting.md) and its
halo-validation example.

### `resample_vector(u, v, **resample_kwargs)` and `resample_vector_subset(u, v, out_cell_ids, ...)`

Tangent vectors given by their eastward and northward components (winds, ocean
currents, sea-ice velocity). Resampling `u` and `v` as two scalars is wrong
wherever the east/north frame turns between a sample and its cell: the error
grows as `sin(lat) * dlon` and has no limit at the poles. `resample_vector`:

1. embeds each sample as the 3-component Cartesian vector
   `c = u * e_east + v * e_north` (each component is a true scalar on the sphere);
2. fits the three components with the scalar fit (same operator, `lam`,
   `jacobi`, `min_valid_weight`, ...), as `3 * B` rows of one call;
3. projects at each cell centre, `u = c . e_east`, `v = c . e_north`, and returns
   the part along the outward normal as `radial`, a diagnostic that is small
   wherever the samples constrain the cell.

On WGS84 the frames use the geodetic latitude at the samples and at the cell
centres. A sample exactly at a pole uses the frame of its own longitude.

A sample where `u` or `v` is NaN is missing for both components, so `u`, `v` and
`radial` are NaN in the same cells. `clip` and `conservative=True` are refused:
bounds on components depend on the frame, and a component integral is not kept
by the projection. `n_speed_above_input` counts, per field, the cells whose speed
exceeds the largest input speed (a count, not a clip). Its margin covers
rounding, not fit error: it can be nonzero near the edges of the sample domain,
where cells are extrapolated, even for a smooth field.

On a polar cap at level 8 (tests/test_psf_vector.py), the error of the vector
fit is about 1e-3 of the speed, the same as the scalar fit of one Cartesian
component; the two-scalar fit of `u` and `v` is wrong by about 0.4 of the speed
near the pole.

Batch-row numbers in `PSFConvergenceWarning` refer to the component rows (`3 b`
to `3 b + 2` for field `b`).

To compare the vector mode with spin-1 spherical-harmonic transforms on a
global field (#152):

```bash
python -m healpix_resample.diagnostics.vector_spin1_check --level 8 --n 320 --lmax 255
```

It reports the error per latitude band and the transfer function per degree,
for the divergent (E) and rotational (B) parts, of the vector mode, of two
scalar fits and of the spin-1 route. The default backend needs the spin-1 ring
transforms of healpix-analyse (healpix-analyse#156); `--backend direct` is an
exact stand-in for small degrees (`--lmax` up to about 16).

#### Optional divergence and curl penalty (#149)

Near a coast or a data gap, the vector fit may add divergence or rotation that
no observation supports. `lam_div` and `lam_curl` (off by default) add
`lam_div |s div|^2 + lam_curl |s curl|^2` to the fit, with `s` the angular size of a
cell, so the weights are dimensionless like `lam`. The whole field is penalised,
not only what the fit adds to the kernel average. Cells whose neighbours are
outside the solved cells, or masked in that field, carry no penalty. Keep
`lam > 0`.

```python
res = op.resample_vector(u, v, lam=0.03, lam_div=10.0, lam_curl=10.0)
```

The matrices come from healpix-analyse's `HealPixDivCurl.sparse_matrix()`
(healpix-analyse#158, not released yet); meanwhile pass your own with
`divcurl=(D, C)`: torch sparse `(K, 2K)` acting on `(u, v)` (all `u`, then all
`v`) at `op.cell_ids`, per radian. On a test cap at level 8 with a masked half,
with healpix-analyse's matrices, a weight of 10 cut the spurious divergence (as
that smoothed operator measures it) by 5.5 times with no change in error, for 9
times more iterations. Grid-scale divergence, below the operator's smoothing,
is hardly penalised.
With a penalty, only `lam`, `max_iter`, `tol` and `min_valid_weight` are
accepted, and `resample_vector_subset` is not available.

### `invert(hval)`

Project HEALPix field(s) back to sample locations.

- **Input**: `hval` `(K,)` or `(B, K)`
- **Output**: reconstructed samples `(N,)` or `(B, N)`

### `get_cell_ids()`

Return the kept HEALPix pixel ids as a NumPy array `(K,)`.

---

## Typical workflow

```python
import torch
from healpix_resample import PSFResampler

op = PSFResampler(
    lon_deg=lon, lat_deg=lat,
    level=level, Npt=9,
    device="cuda", dtype=torch.float32,
    area=area,             # optional; omit for "auto" (see above)
)

# Estimate HEALPix field on the kept pixels, exactly conservative
res = op.resample(val, lam=1e-3, max_iter=200, tol=1e-7, conservative=True)
hval = res.cell_data

# Reconstruct values at the original sample points
val_hat = op.invert(hval)

# Access the HEALPix pixel ids corresponding to hval
cell_ids = op.get_cell_ids()
```

---

## Notes and practical tips

- **Choose `Npt`** according to the desired smoothness / footprint:
  - small `Npt` → more local, less smooth
  - larger `Npt` → smoother but more compute
- **Tune `sigma_m`**:
  - smaller `sigma_m` → sharper PSF, more local influence
  - larger `sigma_m` → smoother field but can blur features
- **Use `lam`** to stabilize inversion when sampling is sparse/irregular:
  - `lam = 0` is pure least squares
  - `lam > 0` damps high-frequency or poorly constrained modes
- **Use `clip`**, not a larger `lam`, to keep the output physical at sharp edges (see
  "Bounded fit" above):
  - `lam` reduces the over- and undershoots but also smooths the whole field; `clip` only acts
    on the cells that leave the box
  - for a non-negative field, `clip=(0.0, None)` is the natural setting; add an upper bound only
    when values above it are known to be impossible
  - check `res.n_clipped_low` / `res.n_clipped_high`: a large count means the fit is strongly
    constrained, and may call for a larger `sigma_m` or `lam`
  - each pass of the bounded fit runs one CG solve, so `clip` costs up to `max_outer` times
    the unconstrained fit
- The operator only returns a **subset** of HEALPix pixels (`cell_ids`), not the full sky map.
  This is intentional for memory/performance on regional problems.

## Diagnosing sparse-input instability (#94)

Defaults remain `lam=0`, `clip=None`, `tol=1e-8`, and `max_iter=100`.
`UnderdeterminedPSFWarning` checks `K > N` without damping, with or without
bounds (bounds hold only the cells that reach them, #153); it does not estimate
conditioning or account for per-row missing data.
Even `K <= N` does not guarantee independent observations.

The exact nonconstant reproducer and a precision/iteration comparison can be run
without downloading data:

```bash
python -m healpix_resample.diagnostics.psf_sparse_stability \
  --dense-reference --output issue-94-report.json
```

The command runs on CPU with one Torch thread and writes versions, float32/64
measurements, explicit damping/bounds/tolerance controls, and an iteration sweep.
The optional dense SVD is a small-problem reference, not a production solver.
On the original Windows CPU run, historical float32 CG first approaches a good
solution and then diverges; float64 and explicitly selected stabilization options
behave differently. Exact amplitudes and iteration counts depend on the backend.

Do not treat more iterations or a smaller tolerance as automatically more accurate.
`cg_residual_norms` is a recursive residual history, and can differ from a fresh
residual evaluated from the returned field. For bounded fits it describes CG
subsolves, not convergence of the complete constrained optimization. The report
also evaluates observation RMSE in float64 using the stored operator. A small
observation residual does not prove a unique or scientifically accurate field;
staying within bounds does not prove a good fit either.

Precision-aware stopping now addresses this reproduced default float32 divergence.
It does not resolve underdetermination or certify scientifically meaningful output.
Issue #94 remains open for review and broader validation.

### Source coarser than the target (#153)

ERA5 comes on the N320 reduced Gaussian grid: 542 080 points about 31 km apart.
HEALPix level 8 has 786 432 cells about 25.5 km wide, so there are about 1.45
cells per sample. With `lam=0` the fit has no unique answer: on an N320-like grid
it did not converge in 100 iterations and returned −20 to 27 for a 0/1 field.

Recommended for such a source:

| Setting | Value |
|---|---|
| `lam` | `0.03` (0.1 also works: fewer iterations, closer to the kernel average) |
| `clip` | the physical bounds of the field, if it has any |
| `conservative` | `True` for fluxes and precipitation |
| `Npt`, `sigma_m`, `threshold` | defaults |
| `tol`, `max_iter` | `1e-6`, `100` for float32 |

Measured on the real code (float32, CPU) for a 0/1 field: `lam=0.03` converged in
35 iterations, with values from −0.82 to 1.88; adding `clip=(0, 1)` kept them in
[0, 1]. In an emulation of the same operator, the damped fit was no more accurate
than the kernel-weighted average for fields sampled at points. Reproduce with:

```bash
python -m healpix_resample.diagnostics.coarse_source --level 8 --output coarse.json
```

The grid of this script approximates N320 (about 1 % more points). The defaults
of `resample` do not change.

#### Bounds without damping (#182)

`clip` does not replace damping. With `lam=0` and more cells than samples, the
bounded fit has no unique solution. Its active-set loop stops at `max_outer`
passes of `max_iter` iterations with `PSFConvergenceWarning`; cells stay pinned
at the bounds, and the values are those of one solver path. Since #182 the
warning says so for a bounded fit that ran with `lam=0`.

On ERA5 at level 8 (2024-09-03, healpix-hk27 report, section 7.4), the smallest
coherence with the source spectrum at `l` 201-400 was:

| Field (bounded) | `lam=0` | `lam=1e-3` | `lam=1e-2` |
|---|---:|---:|---:|
| `hus` at 850 hPa, `clip=(0, None)` | 0.52 | 0.996 | 0.997 |
| `pr`, conservative, `clip` | 0.79 | 0.990 | 0.994 |
| snow water equivalent, conservative, `clip` | 0.42 | 0.945 | 0.968 |

For sea ice (`clip=(0, 1)`), 1 536 cells where a damped fit gives 0.15 to 0.85
were pinned at 0 or 1 with `lam=0`, against none with `lam=1e-2`. A field
without bounds did not depend on `lam`. Use a small damping (`lam` of 1e-3 to
1e-2, or `0.03` as above) whenever `clip` is set on such a source.

A pipeline that redoes a fit with a damping when `PSFConvergenceWarning` is
raised gives damped fields only for the variables whose fit did not converge,
typically the bounded ones. Record the `lam` used per field: two conversions of
the same day can otherwise differ for no reason in the code.

### Precision-aware stopping (PSF default)

```python
result = op.resample(values)  # precision_aware=True
legacy = op.resample(values, precision_aware=False)  # historical stopping
```

`precision_aware=True` is the default. PSF uses
`effective_tol = max(tol, 10 * torch.finfo(op.dtype).eps)` for every CG subsolve,
including bounded fits and conservation corrections. This uses the **operator's
solver dtype**, even if the input has a different dtype. For float32, the floor
is about `1.192e-6`; for float64, about `2.220e-15`.

An explicitly requested `tol` below this floor is raised when the option is
enabled; a request above it is preserved. To honor a tighter requested threshold
without the floor, explicitly pass `precision_aware=False`. The enabled option requires a
finite, nonnegative numeric tolerance. `precision_aware` must be a boolean.
For example, `tol=1e-8` is raised in float32 but unchanged in float64.

The option changes stopping only. It leaves `lam=0`, `clip=None`, output dtype,
and CG updates unchanged. The sparse-input warning still
applies because precision-aware stopping does not make the inverse unique.
The threshold is a practical numerical policy, not an accuracy guarantee or
a condition-number estimate. Real-swath/noise and GPU validation remain outstanding.

Compare the enabled option against historical stopping:

```bash
python -m healpix_resample.diagnostics.psf_sparse_stability \
  --precision-aware --dense-reference --output issue-94-comparison.json
```

The diagnostic calls the public option and records requested/effective
tolerances. The old `--precision-stop-experiment` spelling remains an alias.
The main comparisons retain `lam=0` and `clip=None`, including Jacobi and
conservative variants.

On the recorded CPU float32 run, the plain solve stops after 23 iterations with
observation RMSE about `9e-5`, rather than diverging at 100 iterations. Default
float64 behavior is identical because `1e-8` already exceeds its candidate floor.
The multiplier 10 is experimental, not a universal accuracy guarantee. In
particular, conservative mode can legitimately return larger fields: the dense
constrained reference for this fixture also reaches about 5,217. The report's
`cg_iterations` is the public main-fit count, not a count of the additional
conservation subsolves. This default change was explicitly approved; use
`precision_aware=False` when reproducing historical stopping behavior.


### Batches: each row stops on its own tolerance (#151)

When `resample` fits several rows in one call (levels, times, or the three
components of `resample_vector`), each row stops when its residual is below `tol`
times its own right-hand side. Before, all rows stopped together on the norm of
the whole batch, so a small row next to a large one stopped short of its own
tolerance and raised `PSFConvergenceWarning`. One-row calls are unchanged, bit
for bit; batched results change in their last digits, and `precision_aware=False`
reproduces historical stopping bit for bit for one row only.

### Convergence warnings

Every public PSF call checks numerical convergence, including when
`return_info=False` or `precision_aware=False`. A single aggregate
`PSFConvergenceWarning` identifies failed stages, original zero-based batch row
indices, requested/effective tolerances, iteration budgets, residuals and limits:

```python
from healpix_resample.psf import PSFConvergenceWarning
```

CG diagnostics recompute the residual with one fresh operator product per
subsolve. Acceptance uses the effective relative tolerance plus a scale-dependent
`32 * eps` roundoff allowance from the right-hand side and operator product.
Fits also account for cancellation while forming the right-hand side around the
reference field. Reaching `max_iter` is reported only if that check fails;
convergence on the last allowed iteration is accepted. Failed checks distinguish
iteration exhaustion, zero/negative-curvature breakdown and nonfinite arithmetic.
Sustained deterioration is flagged when all final three recursive residuals are
more than ten times the best recorded residual **and** the fresh check fails.
A transient residual increase alone is normal for CG and does not trigger it.

Bounded fits additionally check feasibility and the projected gradient/KKT
conditions, rather than demanding a zero unconstrained gradient at an active
bound. Exhausting `max_outer` only warns when the final check fails. Conservation
subsolves and the final constraint are checked separately; an auxiliary direction
is not flagged for a row whose correction is already unnecessary within the
roundoff allowance. A failed inner solve can still be reported even if a later
bounded pass succeeds. Zero rows and intentional missing-data output NaNs do not
count as convergence failures.

Diagnostics add operator products and CPU synchronization, especially on GPU.
They do not retry, damp, clip, replace a result, or change solver iterates. Standard
Python warning filters apply. The existing `UnderdeterminedPSFWarning` remains a
separate structural warning. Neither warning detection nor a successful numerical
solve can determine whether a PSF setup or a reconstructed field is physically
valid.

# Changelog

## Unreleased

- PSF: `resample(..., clip=..., conservative="scale")` keeps the area-weighted
  mean of a bounded fit by scaling it towards the bound it moved away from
  (`h' = lo + s (h - lo)`, or towards `hi`), instead of the `H^-1 1` correction
  of `conservative=True`. The field stays in its box, keeps the shape of the
  bounded fit and no solve is added. A row that scaling cannot correct gets the
  `conservative=True` correction. On unresolved positive features (where `clip`
  raises the mean by about 35 %, as for ERA5 `cl` at 50 hPa) the large-scale
  error is 10 to 30 % lower than with `conservative=True`; on resolved
  features the two agree. `conservative=True`
  is unchanged (#185).
- PSF: `PSFConvergenceWarning` of a bounded fit (`clip`) run with `lam=0` now says
  that the fit has no unique solution and that a small damping (`lam` of 1e-3 to
  1e-2) makes it converge. Values are unchanged; no default changes. New tests
  check the undamped bounded fit against f9f141b and 2026.12.1 (which agree), within
  tolerances since it is not unique; on one machine it does not depend on the thread
  count, the neighbour-search backend or the batching. The damped fit is pinned.
  The difference reported in #182 came from a damping retry in the converter of
  the earlier run, not from healpix-resample (#182).

## v2026.12.1 (2026-12-21)

- Added opt-in `regional=True` Clough-Tocher construction with overlapping
  spherical charts, smooth blending and a default two-resolution angular halo.
  Antimeridian/polar neighborhoods use XYZ geometry without duplicated inputs.
  `InsufficientHaloWarning` and per-output diagnostics report missing geometric
  support; uncovered explicitly requested outputs remain NaN. No automatic halo growth or
  default change is introduced (#114, #147).
- Clough-Tocher now solves 2-D barycentric coordinates with signed determinants
  instead of Gram normal equations. This avoids cancellation that produced
  nonfinite or inaccurate weights for representable thin triangles, particularly
  in float32. This does not impose positivity or change `clip=None` (#114, #146).
- PSF: `UnderdeterminedPSFWarning` is now also raised when `clip` is set (with
  `lam=0` and more cells than samples): bounds do not make the fit unique. Values
  are unchanged. New user-guide section and `diagnostics.coarse_source` script for a
  source coarser than the target (ERA5 N320 to level 8: `lam=0.03`) (#153).
- PSF: in a batched fit each row now stops on its own tolerance (#151). A small row
  next to a large one used to stop short of its tolerance and raise
  `PSFConvergenceWarning`. One-row results are unchanged bit for bit; batched results
  change in their last digits.
- PSF: `diagnostics.vector_spin1_check` compares the vector mode with spin-1
  transforms (error per latitude band, transfer and coherence per degree for E and B).
  The default backend needs healpix-analyse#156; a direct-sum stand-in runs without it (#152).
- PSF: optional divergence and curl penalty in `resample_vector` (`lam_div`, `lam_curl`,
  off by default; matrices from healpix-analyse#158 or `divcurl=(D, C)`) (#149).
- PSF: `resample_vector(u, v)` and `resample_vector_subset` resample tangent
  vectors through their three Cartesian components, then project them on the
  east/north frame of each cell (geodetic on WGS84), with a joined NaN mask, the
  `radial` residual and `n_speed_above_input` as diagnostics. `clip` and
  `conservative` are refused. New `VectorResampleResults`. Scalar results unchanged.

## v2026.12.0 and earlier

- New `ScanResampler` for along-track samples (altimeters, profilers, ship
  and float tracks): the map holds only the HEALPix cells crossed by the
  track, each sample is the linear interpolation along the track of the two
  path cells around it, and the cells come from a damped, weighted fit
  (conjugate gradients). `level="auto"` (one level finer than the cell
  matching the spacing), runs cut at time gaps (`gap_factor=2.5`: a single
  dropped sample does not cut) and jumps, zero weights for flagged or NaN
  samples, optional Huber weights (#158).
- `ScanResampler.resample` takes profiles, `values` of shape `(N, L)` with
  weights of the same shape: one operator, one batched conjugate gradient,
  each level stopping on its own tolerance; `cell_data` is `(L, K)`. The
  corner fill now bridges only gaps up to `jump_factor` times the spacing,
  so a long stretch without data (below the surface) stays NaN (#159).
- `ScanResampler.resample_categorical` for class fields along a track: each
  path cell takes the class of the nearest valid sample along the track
  (earlier sample on ties), never a mix of classes; also returns the
  along-track distance to that sample (#160).
- `ResampleResults` gets optional `quality` (uint8 bits) and `residual`
  fields, filled by `ScanResampler.resample`: 1 no used sample in the
  cell, 2 a flagged sample left out, 4 map minus a sample beyond 5 noise
  (noise from along-track first differences unless given), 8 end of a run,
  16 no value. New `healpix_resample.diagnostics.track`: along-track
  spectra, log-histogram of `|map - input|`, KS test and a three-panel
  figure (`python -m healpix_resample.diagnostics.track --synthetic out.png`)
  (#161).
- `ScanResampler(..., device="cuda")` runs the fit on the GPU, corner fill
  included; `resample(..., quality=False)` skips the quality layer. The fill
  operator is cached between calls. `benchmarks/scan_benchmark.py` times a
  synthetic orbit (#164).
- First compiled code: a Rust extension `healpix_resample._rust` (PyO3,
  rayon, built with setuptools-rust, optional). `ScanResampler(...,
  backend="auto" | "rust" | "torch")`: on CPU, `"auto"` uses Rust when the
  extension is installed, a conjugate gradient preconditioned with the
  tridiagonal part of the system in path order, levels in parallel. Wheels
  for Linux, macOS and Windows are built in CI (#162).
- Notebook `notebooks/scan_earthcare_cpr_atlid.ipynb`: EarthCARE CPR and ATLID
  Level 1B curtains on HEALPix with `ScanResampler`, qualification plots
  (histograms, KS test, along-track spectra), Zarr stores read back with
  `xdggs`, Gridlook link. `notebooks/scan_earthcare_dryrun.py` runs it on
  synthetic files; checked on a real frame (orbit 14004B): level one finer
  than `"auto"` and `gap_factor=2.5` (CPR drops about one profile in 14).
  `notebooks/serve_local_zarr.py` serves private stores on localhost so
  Gridlook can show them without publishing them (#165).
- User guide page `Along-track data (ScanResampler)` and API entries (#166).
- `ScanResampler` in the README (table, an along-track section with an
  example) and on the documentation home page; new executed tutorial
  `Along-track data with ScanResampler` (synthetic track: cells crossed
  shown against `BilinearResampler`, along-track plot, quality bits,
  curtain, classes); the user guide page opens with what the resampler
  returns, concretely.
- The neighbour search of the KNN-based resamplers (`PSFResampler` among
  them) runs in the Rust extension on CPU: `backend="auto" | "rust" |
  "torch"` on `KNeighborsResampler` and its subclasses, `"auto"` picking Rust
  when the extension is installed. Same cells, links, distances and maps as
  the torch code, bit for bit on x86-64 (on arm64 a cell sitting exactly at
  the selection threshold can flip, by last-bit rounding). On a 250 000-sample
  patch (`benchmarks/psf_benchmark.py`): operator build 2.6-2.8x faster,
  `PSFResampler` end to end 1.8-2.0x on 4 threads, 1.5x on 16. The Conjugate
  Gradient stays in torch/scipy (#163).
- PSF now defaults to `precision_aware=True`: every PSF CG subsolve uses
  `max(tol, 10 * torch.finfo(operator.dtype).eps)`. Explicitly pass
  `precision_aware=False` to reproduce historical stopping. `lam=0` and
  `clip=None` remain the defaults. Float32 results and iteration counts may change.
- PSF emits one aggregate `PSFConvergenceWarning` per call for failed numerical
  convergence checks, including auxiliary conservation solves and bounded KKT
  checks. Diagnostics add operator products and synchronization but do not alter
  iterates. Numerical convergence does not establish physical validity. See the
  PSF user guide for warning criteria and roundoff allowances.

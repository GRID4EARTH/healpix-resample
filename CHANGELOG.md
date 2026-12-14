# Changelog

## Unreleased

- PSF: `diagnostics.vector_spin1_check` compares the vector mode with spin-1
  transforms (error per latitude band, transfer and coherence per degree for E and B).
  The default backend needs healpix-analyse#156; a direct-sum stand-in runs without it (#152).
- PSF: `resample_vector(u, v)` and `resample_vector_subset` resample tangent
  vectors through their three Cartesian components, then project them on the
  east/north frame of each cell (geodetic on WGS84), with a joined NaN mask, the
  `radial` residual and `n_speed_above_input` as diagnostics. `clip` and
  `conservative` are refused. New `VectorResampleResults`. Scalar results unchanged.
- PSF now defaults to `precision_aware=True`: every PSF CG subsolve uses
  `max(tol, 10 * torch.finfo(operator.dtype).eps)`. Explicitly pass
  `precision_aware=False` to reproduce historical stopping. `lam=0` and
  `clip=None` remain the defaults. Float32 results and iteration counts may change.
- PSF emits one aggregate `PSFConvergenceWarning` per call for failed numerical
  convergence checks, including auxiliary conservation solves and bounded KKT
  checks. Diagnostics add operator products and synchronization but do not alter
  iterates. Numerical convergence does not establish physical validity. See the
  PSF user guide for warning criteria and roundoff allowances.

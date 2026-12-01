# Changelog

## Unreleased

- Added opt-in `regional=True` Clough-Tocher construction with overlapping
  spherical charts, smooth blending and a default two-resolution angular halo.
  Antimeridian/polar neighborhoods use XYZ geometry without duplicated inputs.
  `InsufficientHaloWarning` and per-output diagnostics report missing geometric
  support; uncovered requested outputs remain NaN. No automatic halo growth or
  default change is introduced.
- Clough-Tocher now solves 2-D barycentric coordinates with signed determinants
  instead of Gram normal equations. This avoids cancellation that produced
  nonfinite or inaccurate weights for representable thin triangles, particularly
  in float32. This does not impose positivity or change `clip=None`.
- PSF now defaults to `precision_aware=True`: every PSF CG subsolve uses
  `max(tol, 10 * torch.finfo(operator.dtype).eps)`. Explicitly pass
  `precision_aware=False` to reproduce historical stopping. `lam=0` and
  `clip=None` remain the defaults. Float32 results and iteration counts may change.
- PSF emits one aggregate `PSFConvergenceWarning` per call for failed numerical
  convergence checks, including auxiliary conservation solves and bounded KKT
  checks. Diagnostics add operator products and synchronization but do not alter
  iterates. Numerical convergence does not establish physical validity. See the
  PSF user guide for warning criteria and roundoff allowances.

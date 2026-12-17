# Changelog

## Unreleased

- New `ScanResampler` for along-track samples (altimeters, profilers, ship
  and float tracks): the map holds only the HEALPix cells crossed by the
  track, each sample is the linear interpolation along the track of the two
  path cells around it, and the cells come from a damped, weighted fit
  (conjugate gradients). `level="auto"` (one level finer than the cell
  matching the spacing), runs cut at time gaps (`gap_factor=2.5`: a single
  dropped sample does not cut) and jumps, zero weights for flagged or NaN
  samples, optional Huber weights (#158).
- PSF now defaults to `precision_aware=True`: every PSF CG subsolve uses
  `max(tol, 10 * torch.finfo(operator.dtype).eps)`. Explicitly pass
  `precision_aware=False` to reproduce historical stopping. `lam=0` and
  `clip=None` remain the defaults. Float32 results and iteration counts may change.
- PSF emits one aggregate `PSFConvergenceWarning` per call for failed numerical
  convergence checks, including auxiliary conservation solves and bounded KKT
  checks. Diagnostics add operator products and synchronization but do not alter
  iterates. Numerical convergence does not establish physical validity. See the
  PSF user guide for warning criteria and roundoff allowances.

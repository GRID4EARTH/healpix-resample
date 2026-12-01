# Issue #94: default stopping and convergence warnings

## Scope approved by the user

Enable `precision_aware=True` by default, add numerical convergence warnings,
tests and documentation, and prepare a draft PR. Keep `lam=0`, `clip=None`, and
the explicit historical `precision_aware=False` path. Do not merge or close #94.
Earlier diagnosis/experiment documents describe historical defaults.

## Implementation and review

- All PSF CG stages use the existing dtype-aware tolerance floor by default.
- Read-only diagnostics check fresh residuals with a documented scale-aware
  roundoff allowance, nonfinite arithmetic, failed iteration budgets, breakdown
  and sustained residual deterioration. They also check bounded KKT conditions
  and conservation targets. One warning aggregates original batch row IDs.
- Successful final-iteration solves, normal nonmonotone CG histories, zero rows,
  expected missing-data masks and unused conservation directions do not warn.
- Instrumentation preserves iterates, recursive histories, iteration counts and
  bounded active sets at the same tolerance. Tests compare diagnostics on/off
  bit for bit in both float32 and float64.
- Diagnostics cost an additional operator product per CG subsolve, RHS scale
  products for fits, and CPU synchronization for warning aggregation.

## Recorded CPU evidence

`issue-94-default-convergence-evidence.json` records versions and commands' output
for the exact synthetic reproducer, both dtypes, historical stopping, iteration
sweeps, damping, bounds, Jacobi, conservation and dense SVD controls.

| Policy | float32 iterations | Maximum absolute field | Observation RMSE | Numerical warning |
| --- | ---: | ---: | ---: | --- |
| New default | 23 | 900.634 | 9.02e-5 | None |
| Explicit historical stopping | 100 | 1.727e9 | 313.194 | Breakdown, exhausted budget, sustained growth |

Float64 default and historical stopping agree exactly on this fixture (38
iterations, RMSE 5.30e-7). Underdetermination is still warned about separately.
The recombined float32 field has cancellation error beyond the CG correction's
recursive residual; diagnostics allow RHS formation/recomposition roundoff
rather than claiming an exact residual certificate.

The former default float32 xfail is now an ordinary regression test. Historical
bitwise-reference tests explicitly select `precision_aware=False`. The mixed
batch comparison tests both policies: the new float32 floor can stop a batch
and a single row one iteration apart because CG retains its batch-wide stopping
norm, so that comparison uses a documented epsilon-scaled absolute tolerance.

## Limits and issue status

This is one synthetic CPU scene. GPU and representative real-swath/noise
validation remain outstanding. Stopping and warnings cannot detect every invalid
PSF setup, guarantee a unique inverse, or establish scientific accuracy. No
automatic regularization, clipping, retry or solver replacement is introduced.
Issue #94 intentionally remains open and this PR must remain unmerged pending
human review.

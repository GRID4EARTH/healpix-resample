# Issue #54: preserve the PSF solve domain before cropping output

## Problem and scope

Baseline: main 5e606019091063f2a806e803f075c9184da23e03.
The remaining #54 test fails with a local NaN where the global field is finite
(first observed comparison: about 0.071824). Bicubic and GroupBy failures were
already resolved separately.

A controlled float64, lam=1e-3 probe finds eight artificial local NaNs among
390 shared cells. They persist even when all observations are supplied to each
constructor-restricted tile. Increasing only the input margin is insufficient:
constructor out_cell_ids changes the retained unknowns, neighbor selection,
normalizations and requested-cell support handling. It is not a crop of a
previously built global operator.

Filtering before automatic area estimation also changes the problem. Preserve
the original source-pixel areas, whether externally supplied or calculated once
using the same convention as the reference. This does not claim the automatic
area estimator is scientifically appropriate for every regional dataset.

## Implemented workflow

Build PSFResampler on local samples and their halo **without** constructor
out_cell_ids. Call `resample_subset(values, core_ids, **resample_options)`.
It solves the complete natural local domain and selects the core afterwards.

- Constructor/solver defaults and existing resample behavior are unchanged.
- The old constructor-restricted API retains its semantics; this is a new
  explicit tiled workflow, not a reinterpretation of that API.
- The method rejects already restricted operators, invalid/out-of-level IDs,
  noninteger IDs and duplicates; preserves requested order and result types.
- Unsupported requested IDs have NaN data and zero optional coverage, without
  fallback filling. Existing per-row NaN masks remain intact.
- All solver options are forwarded, including precision-aware stopping, masks,
  initial guesses, bounds, Jacobi, conservation and coverage.
- CG histories and clipping counts retain their full-local-solve scope; coverage
  is cropped with data. Matrices, op.K, op.cell_ids and invert stay full-domain.
  A cropped field cannot be passed directly to full-domain invert.
- Conservation applies to the complete local solve, not the crop. Independently
  cropped tiles are not guaranteed globally conservative.

## Regression evidence and accuracy contract

Before implementation the new full-input regression fails because
resample_subset is absent. After implementation it preserves all 390 shared
global values **exactly** with all observations available, including both
float32/64 and NumPy/Torch output. No unsupported cell is filled.

For genuinely local processing, compare the same 90x90 smooth-field scene,
parent level 4, target level 7, threshold 0.3, source areas preserved,
lam=1e-3 and max_iter=300. Tolerance is 1e-6 in float32 and 1e-10 in float64,
explicitly separating #94 solver conditioning from subsetting behavior.

Recorded Windows CPU results with float64:

| Input margin in fine rings | Shared cells, all finite | Maximum interior difference from global | Maximum boundary difference from global | Maximum known-field error away from scene edges |
|---|---:|---:|---:|---:|
| 1 | 390 | 0.0009220 | 0.0067217 | 0.0000560 |
| 4 | 390 | 0.0005419 | 0.0013151 | 0.0000314 |
| 8 | 390 | 0.00000564 | 0.0000459 | 0.0000320 |

Float32 gives the same qualitative result. The tests require exact supported
coverage, both spatial groups exercised, fixture-specific halo improvement,
maximum global difference below 0.002 at margin 4 and 0.0002 at margin 8, and
known-field error below 0.0001 inside the scene at margins 4/8. These are explicit
fixture budgets, not universal halo recommendations or proofs of monotonic
convergence on other scenes.

The former expected-failure test now uses the corrected workflow, original
areas, float64 and explicit damping. It retains its original rtol=0.01 and
atol=0.01, adds a finite-value assertion, and verifies all 390 shared cells
instead of accepting just one comparison. No exception is swallowed to bypass
a tile. Removing its xfail does not assert that the old constructor-restricted
workflow has become equivalent to the global inverse.

Reproduce the margin measurements with:

```bash
pytest tests/test_psf_subsetting.py -k halo_accuracy -s -q
```

## Validation and review limits

40 new cases cover exact full-input cropping, genuine holes, mixed NaN batches,
coverage, nonzero full-domain clipping counts, initial guesses, bounds, Jacobi,
conservation, precision-aware forwarding, empty/invalid requests, unchanged
operator state, nested/ring IDs and dtype/type/device preservation on CPU.
The subsetting tests pass together: 50 passed. The full suite and locked CI are
checked in the draft PR. No GPU or real-swath validation is claimed.

The English API guide and executable tutorial now demonstrate the same
solve-then-crop workflow and source-area preservation. Keep #54 open for review;
no issue closure or merge is authorized.

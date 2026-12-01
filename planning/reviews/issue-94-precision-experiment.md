# PSF precision-aware stopping: explicit option and comparison

The user authorized the experiment and then an explicit PSF option, disabled by
default. Automatic enablement, changing lam/clip defaults and merging remain
unauthorized. The original default-float32 acceptance failure remains visible.

## Implemented option and scope

`PSFResampler.resample(values, precision_aware=True)` uses
`max(requested_tol, 10 * machine_epsilon(op.dtype))` for all PSF CG subsolves.
The keyword defaults to False. Shared CG and other resamplers are unchanged.
Ordinary calls retain their original results and residual histories. The main
comparison retains `lam=0` and `clip=None`; neither damping nor bounds are
implicit. The diagnostic now calls this public option; its old wrapper and CLI
spelling remain compatible with the original experiment commands.

For float32 the candidate floor is 1.1920928955078125e-6. For float64 it is
2.220446049250313e-15, below the existing default tol=1e-8. An explicit tolerance
above the floor is retained; one below it is deliberately raised only when
`precision_aware=True`. The flag must be a boolean, and the enabled option
requires a finite nonnegative numeric tolerance. No new result/status field is
introduced; the effective tolerance is defined by the documented formula and
reported by the diagnostic command.

Reproduce the recorded Windows CPU comparison:

```bash
python -m healpix_resample.diagnostics.psf_sparse_stability \
  --precision-aware --dense-reference --output issue-94-experiment.json
```

Full measurements and package versions are in
`issue-94-precision-experiment.json`. The original baseline evidence remains in
`issue-94-cpu-evidence.json`. Exact values depend on backend and precision.

## Results on the exact #94 fixture

| Precision and path | Baseline maximum absolute field | Candidate maximum absolute field | Baseline observation RMSE | Candidate observation RMSE | Main-fit iterations, baseline / candidate |
|---|---:|---:|---:|---:|---:|
| float32, plain | 1.727e9 | 900.634 | 313.19 | 0.0000902 | 100 / 23 |
| float32, Jacobi | 6.852e8 | 900.467 | 1.05 | 0.0000984 | 100 / 21 |
| float32, conservative | 1.728e9 | 5217.441 | 313.15 | 0.000102 | 100 / 23 |
| float32, Jacobi + conservative | 6.840e8 | 5223.044 | 1.05 | 0.000111 | 100 / 21 |
| float64, plain | 900.634 | identical | 0.000000530 | identical | 38 / 38 |

All three other float64 paths are also unchanged at the default tolerance.
The iteration sweep remains stable when the candidate's main-fit budget is
raised from 30 through 100 to 300 in the tests. The recorded report also
includes shorter budgets, which are not claimed to have converged.

The conservative result around 5,217 is not the original catastrophic
divergence: an independent constrained SVD reference reaches 5,217.442 and the
same area-weighted mean. The fixture's auto-estimated areas define that target;
this experiment does not validate those area estimates scientifically. Jacobi
can select a different nullspace correction in an undamped, nonunique system,
so equality of the complete field across preconditioners is not assumed.
Conservative mean errors are about 1.4e-4 (plain) and 1.7e-4 (Jacobi) in float32.

Residual histories are recursive quantities. The freshly evaluated normal
residual can differ because of rounding and cancellation. The candidate does
not implement true-residual convergence, breakdown/status reporting, or noise-
based parameter selection. Main-fit iteration counts exclude the extra
conservation solves; no wall-time speedup claim is made.

## Tests and comparison policy

The original experiment added 43 passing cases. The public-option tests now
contain 57 passing cases on the recorded local environment:

- Actual #94 reconstruction versus dense minimum-correction reference in both
  precisions and NumPy/Torch, with no explicit damping or bounds.
- Stability and observation-fit budgets across iteration caps; Jacobi and
  conservation checks against their appropriate contracts.
- Independent KKT checks of the constrained dense reference at lam=0 and lam>0.
- Bitwise equality to an explicitly selected effective tolerance, and unchanged
  ordinary solves before/after enabling the option. Explicit False is also
  identical to omission, including masks, initial guesses, requested cells,
  bounds, conservation and diagnostics. Higher requested tolerances are
  preserved; below-floor requests are tested in both precisions. Invalid flag
  and enabled-tolerance arguments are rejected.
- Zero/small/regular mixed batches, all-NaN and partially missing rows, initial
  guesses, explicit output cells and fill behavior.
- Positive-damping and bounded controls for option interactions; these are
  explicit test settings, not proposed default changes.

The original default-float32 expected failure is intentionally retained. The
enabled option's acceptance tests are ordinary tests, not expected failures.
Green CI does not mean the historical default has been corrected or #94 resolved.

## Approved behavior and remaining limits

The candidate prevents the reproduced float32 divergence on the tested CPU
fixtures. It is not yet a general stability guarantee. GPU and real-swath/noise
validation have not been performed, and the factor 10 has not been justified
as an optimal threshold across all sampling geometries or dtypes.

The explicit policy is now implemented as authorized. It covers every PSF CG
subsolve, including bounded and conservation solves. It leaves lam=0 and
clip=None, historical stopping when omitted/False, and all other resamplers
unchanged. A low recursive residual is not a scientific accuracy certificate.

Automatic enablement would require a separate decision and broader validation.
No solver substitution, new failure contract, automatic damping/clipping,
issue closure or merge is included in this PR.

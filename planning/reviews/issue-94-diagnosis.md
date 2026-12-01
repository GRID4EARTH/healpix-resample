# Issue #94: precision and stopping diagnosis, pending behavior approval

## Scope

Baseline: main `7bbf671dd8bde3f7cba824a24a41286ea74d8280`.
The original diagnosis changed no solver or defaults. The user subsequently
authorized a PSF-only experiment and then the explicit `precision_aware` option,
disabled by default. `lam=0`, `clip=None`, `tol=1e-8`, and `max_iter=100` remain
intact. Issue #94 must remain open. No merge is authorized.

## Reproducible evidence

Run from the repository root:

```bash
python -m healpix_resample.diagnostics.psf_sparse_stability \
  --dense-reference --output issue-94-report.json
```

The checked-in `issue-94-cpu-evidence.json` records a Windows CPU run with
Torch 2.15.0+cpu, NumPy 2.5.5, SciPy 1.18.1 and healpix-geo 0.5.0.
The exact issue geometry has 784 observations and 2,123 output cells. The input
ranges from about -900.101 to 867.326. These are engineering measurements on
one synthetic fixture, not scientific accuracy validation or portable snapshots.

| Configuration | Maximum absolute output | Observation RMSE |
|---|---:|---:|
| float32 defaults | 1.727e9 | 313.19 |
| float32, explicit lam=1e-3 | 900.632 | 0.000789 |
| float32, explicit tol=1e-6 | 900.634 | 0.0000663 |
| float64 defaults | 900.634 | 0.000000530 |
| Float64 SVD on stored float32 operators | 900.634 | below 1e-10 |

The nonzero singular values of the whitened rectangular operator lie between
about 0.154 and 1; its row rank is 784 and its cell-space nullity is 1,339.
Thus the nonzero spectrum is not severely ill-conditioned on this fixture,
although the cell-space inverse is not unique. The reference selects the
minimum-Dx-norm correction to the same reference field when lam=0.

With float32 and tol=1e-8, observation RMSE improves from roughly 0.00324 at
10 iterations to 0.0000226 at 30, then worsens to 313.19 at 100. An explicit
tol=1e-6 stops at iteration 24. Float64 defaults stop at iteration 38.
The existing absolute curvature-denominator guard does not prevent this run
from continuing. Numerical traces are consistent with finite-precision
semiconvergence and subsequent growth in weak/null directions, rather than a
missing geometric coverage check alone. This is not a proof of the complete
roundoff mechanism or a universal tolerance-selection rule.

Input bounds contain the returned values but do not certify convergence or
accuracy: the recorded observation RMSE is about 44.49 for float32 and 170.33
for float64 at the default iteration/pass budgets. The report explicitly avoids
treating the last bounded CG subsolve as a KKT convergence certificate.

## Regression coverage

The new tests contain 40 passing cases and one unresolved default-float32
acceptance case on the recorded local environment:

- Exact #94 geometry; explicit damping and tolerance controls in float32/64,
  including NumPy/Torch output and comparison with independent dense SVD.
- Rank-deficient systems with N >= K, duplicate observation rows, explicit
  damping, masks and Jacobi; compare against independent dense equations.
- Lower-only, upper-only and two-sided bounded toy fits compared with SciPy's
  independent constrained least-squares optimizer.
- Zero, small and regular rows in mixed sparse batches.
- Verify report observation errors against an independent dense projection.

The default-float32 acceptance test asserts finite values, maximum amplitude
below 2,000 and observation RMSE below 0.01 for this fixture. It is an explicit
non-strict xfail because backend differences can make the current solver pass.
It does not require the broken result to retain a huge amplitude. A future
approved fix must remove the xfail and make this an ordinary regression test.
Green CI for this diagnostic PR does not establish that #94 is fixed.

Accuracy tests use explicitly selected solver settings where required. In an
exploratory control, Jacobi with lam=1e-3 did not reach the dense field reference
within the default 100 iterations (about 0.116 maximum field difference in both
precisions). Increasing the budget improves float64 accuracy; float32 remains
roundoff-sensitive. No general claim about default Jacobi accuracy is made.
Existing option-combination, conservation, NaN and well-sampled tests remain
part of the full suite.

## Initial decisions and current approval status

1. **Precision-aware stopping:** evaluation is now authorized, PSF only. Adoption
   is now approved only as the explicit, default-disabled `precision_aware`
   option. Automatic enablement remains unapproved. The initial proposal was an effective tolerance
   floor such as max(requested tol, 10 * machine epsilon), keeping lam=0 and
   clip=None. This changes numerical outputs and how an explicit tolerance is
   honored. The multiplier is a candidate requiring cross-fixture validation,
   not an adopted default. The experiment is implemented in a diagnostic wrapper;
   the public option now provides the same policy; shared CG remains unchanged.
2. **Alternative to a tolerance floor:** evaluate higher-precision solver work
   or a rectangular least-squares method. This changes numerical results,
   performance and possibly device support; it is not implemented here.
3. **Failure contract:** choose warning/status, exception or returned last/best
   iterate on breakdown or exhausted iteration budgets. Do not silently return
   a different iterate or introduce automatic damping/clipping.

The authorized experiment, explicit option and comparisons are described in
[issue-94-precision-experiment.md](issue-94-precision-experiment.md). Before
automatic enablement, revisit its compatibility and scientific limits. The
enabled option raises below-floor requests as documented; it adds no new
convergence/status field. Keep automatic damping and input-range bounds disabled.

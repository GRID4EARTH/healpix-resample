# Review plan for #125: zero-RHS CG residual history

Status: Implemented through merged PR #126. Historical plan follows. Exception already authorized: the #125 fix and tests are prepared in draft PR #126. No merge is authorized.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/125

## Context

The bounded PSF solver crashes when a zero right-hand side is solved for several bands: the CG early return produces a single residual entry that cannot be reshaped to the batch size. The focused fix and tests were explicitly authorized and are already prepared in draft PR #126. This plan does not create a second implementation.

## Human decisions

Approve the narrow history-shape fix and its regression coverage. Decide separately whether to backport it to production/2026-11-13. No solver-policy changes are included.

## Proposed changes

In healpix_resample/psf.py, construct residual_norms in the b_norm == 0 early return with b.new_zeros((1, *rs_old.shape)). Preserve the existing initial iterate and zero iteration count. The 16 parametrized tests are in tests/test_psf_zero_rhs.py.

## Proposed tests and acceptance criteria

Direct CG: unbatched, one-row and four-row zero inputs, float32/float64. Check the zero solution, history shape, dtype, device and zero iterations. Bounded identity problem: one/four bands, with the zero solution either at the lower bound or inside the box. Nonzero four-band control: compare against the analytic box-constrained identity solution. Run the existing PSF, clipping and CG-transpose tests. Establish which cases fail on the parent commit before claiming a demonstrated red/green regression.

## Existing validation evidence

The code commit 5821e807633afee621ffcd9f65e4ed91e3f7d737 passed CI: all 16 new cases passed; the main suite reported 414 passed, 12 skipped, 6 deselected and 2 xfailed. Notebook and documentation checks also passed. Local pytest collection was blocked by a PyTorch DLL import error. The parent-commit red run has not been executed. These results refer to that code commit, not automatically to every later documentation commit. [CI run](https://github.com/GRID4EARTH/healpix-resample/actions/runs/46395033072).

## Proposed implementation prompt

> Finalize issue #125 on fix/125-cg-zero-rhs-history through the existing draft PR #126. Keep the fix limited to the zero-RHS history shape and retain the 16 prepared cases. In a working PyTorch environment, run the regression tests on the parent and patched commits and record the actual failures and successes. Run tests/test_psf.py, tests/test_psf_clip.py and tests/test_psf_cg_transposes.py. Update the PR with the actual results. Propose the production backport separately and perform it only after explicit human approval.

## Common instructions after approval

> Work in GRID4EARTH/healpix-resample. Read repository instructions and refresh the relevant issue, discussions and linked PRs. Use a dedicated branch from the approved base. Implement only the decisions approved by humans. Preserve the API and defaults unless a specific exception has been approved. For unresolved decisions, present options instead of silently choosing a new contract. Add the approved tests, demonstrate a regression failure on the base where applicable, and then demonstrate success with the correction. Run targeted tests and the relevant suite in the repository environment. Do not replace assertions with skips or loosen tolerances to hide a regression. Prepare a draft implementation PR describing behavior, actual validation and limitations. Do not merge or manually close issues.

Test outcomes above are proposed acceptance criteria unless explicitly identified as executed validation. Synthetic cases should be small, deterministic and independent of network downloads.

## Review decision

- [ ] Expected behavior and scope approved
- [ ] Proposed changes approved
- [ ] Tests and acceptance criteria approved
- [ ] Compatibility and dependencies approved
- [ ] Remaining functional decisions resolved

Owner: to be assigned. Decision: approve, amend or defer.

## Completed validation

PR #126 was merged under the user's subsequent authorization. Its CI
pre-fix run demonstrated 10 failures and 6 passes; the patched run passed
all 16 cases. The full locked suite reported 414 passed, 12 skipped,
6 deselected and 2 expected failures. Notebook and documentation checks
passed. No duplicate solver implementation or production backport is added.

Evidence: https://github.com/GRID4EARTH/healpix-resample/actions/runs/46466307334

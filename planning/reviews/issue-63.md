# Review plan for #63: per-cell statistics and counts

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/63

## Context

GroupByResampler lacks variance/standard-deviation reductions and does not expose counts already available from grouping. Dispersion, geometric coverage and statistical uncertainty must be distinguished.

## Human decisions

Proposed default: correction=0. Approve the correction parameter, NaN policy and count shape. The initial proposal preserves NaN propagation and reports geometric counts, explicitly not valid-value counts. Add the optional result field at the end to preserve existing positional fields. Fixed output-cell support remains separate.

## Proposed changes

Add var/std with a stable calculation around the mean and explicit behavior when n<=correction. Expose integer per-cell counts in an optional trailing ResampleResults field. Preserve existing reductions, types, shapes and defaults.

## Proposed tests and acceptance criteria

Compare with NumPy under identical conventions: empty/singleton/multiple-sample cells, constants, large offsets with small dispersion, NaNs, batches, NumPy/Torch inputs and float32/64. Verify integer counts and their approved batch dimensions. Check existing reductions for regressions.

## Proposed implementation prompt

> After the statistical conventions are approved, extend GroupByResampler with stable var/std reductions and the optional trailing count field. Implement the approved correction, empty/singleton and NaN semantics. Validate against NumPy and the proposed numerical and API cases. Coordinate with #54; do not add out_cell_ids support without a separate decision. Document what counts and dispersion do and do not represent.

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

## Implementation update

Implemented var/std with correction=0 by default, a finite nonnegative
correction option, NaN propagation, and NaN whenever n <= correction.
Calculations promote before centering. Added trailing sample_count (K,)
int64 geometric counts, shared by batch rows and including NaN values.
Existing reductions and positional result fields are preserved. Independent
NumPy comparisons cover dtype, batches, singletons, NaNs and large offsets.

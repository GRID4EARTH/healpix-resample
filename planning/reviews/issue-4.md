# Review plan for #4: coverage diagnostics

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/4

## Context

A confidence factor has been requested without a precise mathematical definition. Counts, raw weight sums, valid-weight fractions, effective sample sizes and noise-model uncertainty are different quantities. Start with optional, clearly defined coverage diagnostics rather than a universal 0–1 confidence score.

## Human decisions

Choose the diagnostic, formula, supported resamplers, units and interpretation before implementation. Approve geometric versus per-batch dimensions, missing-data semantics and the optional result field.

## Proposed changes

Reuse #63 counts or PR #120 valid fractions only where their definitions match. Avoid rebuilding neighbors. If effective sample size is selected, use (sum(w))²/sum(w²) and state the weight assumptions. Do not apply it to signed cubic interpolation weights without justification.

## Proposed tests and acceptance criteria

Single observation, uniform/concentrated weights, duplicates, holes and band-dependent NaN masks with manual or dense references. Verify that disabling diagnostics preserves existing values and API behavior.

## Proposed implementation prompt

> After the diagnostic definition is approved, add optional per-cell coverage information using existing grouping or valid-weight calculations where appropriate. Specify formula, units, shapes and hole/NaN behavior. Implement the approved analytic-reference cases and unchanged-disabled-path tests. Do not label coverage as a confidence probability or claim statistical uncertainty without an approved noise model.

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

Implemented optional PSF valid_weight_fraction, using (valid @ M)/(1 @ M)
and zero for zero geometric support. Shapes follow cell_data, including
per-band masks. GroupBy already exposes geometric sample_count separately.
New result fields are keyword-only, preserving derived positional fields.
No universal confidence probability, signed-weight effective sample size or
statistical uncertainty is claimed. Disabled diagnostics preserve the solve
and avoid extra products; neighbours and operators are reused.

# Review plan for #119: cells without enough valid data

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/119

## Context

Output cells whose kernel support contains only NaN samples can be returned near zero. Existing PR #120 adds a valid-weight mask; use that implementation rather than duplicating it. Masking unsupported cells and removing NaNs from the fit are complementary changes (#122 / PR #123).

## Human decisions

Approve min_valid_weight=0.5 as the proposed default, acknowledging the change in returned cells. With a threshold of zero, cells with no valid weight must still be NaN.

## Proposed changes

Compute the valid-weight fraction per batch row with the reference-field operators. Mask insufficiently covered cells after the solve and exclude them from clipping counters. Preserve results for fully valid inputs. Document that this mask alone does not eliminate bias in retained cells.

## Proposed tests and acceptance criteria

NaN blocks, isolated NaNs, all-NaN rows, mixed batches, thresholds 0/0.3/0.5/1, float32/64, explicit out_cell_ids and missing-cell filling. Compare the exact mask against an independent dense calculation. Verify the no-NaN path and clipping counters.

## Proposed implementation prompt

> Resolve issue #119 through existing PR #120 without a second implementation. Apply the approved valid-weight threshold and always mask cells with zero valid weight. Complete the proposed coverage, batch, dtype, output-cell and clipping-counter tests using a dense mask reference. Preserve fully valid results. Explain that masking alone does not correct retained-cell bias and link the follow-up to #122 and PR #123.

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

Reused PR #120's implementation and merged the validated #125 fix.
Kept min_valid_weight=0.5 and the zero-valid-weight NaN rule from the plan.
Replaced healpy-only and historical-exec comparisons with healpix-geo
geometry, same-version threshold comparisons and independent dense shares.
Masking alone leaves retained-cell bias; masked fitting follows separately.

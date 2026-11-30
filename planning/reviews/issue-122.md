# Review plan for #122: bias around missing samples

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/122

## Context

Fitting NaN samples as zeros can bias otherwise retained cells near missing-data regions. Existing PR #123 removes their data-term weight and depends on the coverage mask from PR #120. Do not implement the same fix independently.

## Human decisions

Approve the per-row masked operator, conservation over returned cells, and the documented limits of equivalence to rebuilding geometry without missing samples when lam>0.

## Proposed changes

Give NaN samples zero weight in both the CG operator and right-hand side. Renormalize the reference field by valid coverage. Use the same mask in bounded fitting, conservative correction and Jacobi preconditioning. Preserve the fully valid path.

## Proposed tests and acceptance criteria

Compare against independently assembled dense equations for a rough noisy field and several masks. Check a known smooth field near gaps and edges, batches with different masks, and plain/clip/Jacobi/conservative paths. Do not assume general equality with geometry reconstructed without NaNs at positive damping.

## Proposed implementation prompt

> Resolve #122 through existing PR #123 after the PR #120 base. Remove NaN samples from the data term per row and renormalize the reference field. Propagate the mask through the bounded, conservative and Jacobi paths while preserving fully valid inputs. Validate against dense equations and the proposed smooth-field and mixed-mask cases. Document the approved normalization and regularization differences for lam>0 rather than claiming exact equivalence to a rebuilt resampler.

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

Reused existing PR #123 on the merged support-mask base, preserving #125.
NaN observations have zero data weight per row; reference fields renormalize
by valid share. Bounded fitting, Jacobi and returned-cell conservation use
the same mask. Existing dense-equation tests and no-NaN controls are retained.
The pinned no-NaN reference is fetched explicitly rather than requiring
full clone history; its source is decoded as UTF-8 on every platform.
Positive damping and fixed geometry are not equivalent to rebuilding geometry
without missing observations; coverage-scaled damping is not introduced.

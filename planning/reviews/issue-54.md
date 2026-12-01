# Review plan for #54: subsetting and GroupBy contracts

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/54

## Context

Two strict xfails remain on main: PSF reassembly and GroupBy with out_cell_ids. The bicubic case was already fixed. The current GroupBy test expects out_cell_ids to be ignored; implementing support is a distinct feature to coordinate with #63.

## Human decisions

Choose the GroupBy out_cell_ids contract and the accuracy and margin guaranteed for local PSF solves. Global and independent local inversions are not necessarily equivalent.

## Proposed changes

Address the two failures separately. Fix GroupBy's access to uninitialized xyz_samples under the approved contract. Diagnose PSF margins, operator support, thresholds, orphan cells and boundary conditions. Remove each xfail only after its cause and contract are resolved.

## Proposed tests and acceptance criteria

If the existing GroupBy contract is retained, assert that out_cell_ids has no effect without triggering the attribute error. For PSF, distinguish interior and boundary cells and quantify margin effects. Test the approved accuracy on genuinely covered cells. Do not relax tolerances or assert unjustified global/local equality merely to make the suite pass.

## Proposed implementation prompt

> Resolve the two remaining #54 failures separately. Preserve the approved GroupBy output-cell contract while fixing uninitialized state. Investigate PSF support and boundary effects, fix reproduced orphan-cell or spurious-NaN defects, and test the scientifically justified accuracy contract. Remove xfail markers only when resolved. Keep any new out_cell_ids feature coordinated with #63 and separately approved.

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

Fixed GroupBy access to uninitialized xyz_samples by restricting optional
fallback geometry to KNN mode. GroupBy continues to ignore out_cell_ids.
Removed its xfail and added identifier/value equivalence coverage.
The separate local/global PSF equality test remains an explicit expected
failure: independent inversions need a scientifically justified margin and
accuracy contract, not a relaxed assertion. This PR resolves only the
demonstrated GroupBy defect and does not claim the PSF question is solved.

## PSF solve-then-crop follow-up

The new draft implements `PSFResampler.resample_subset`: build a natural local
PSF solve domain from halo-filtered samples, then select the requested output
cells after solving. Preserve original source-area weights when filtering.
Constructor out_cell_ids still restricts unknowns and is intentionally not
reinterpreted; the new method rejects such an already restricted operator.
No PSF defaults change. See [issue-54-implementation.md](issue-54-implementation.md)
for the regression evidence, tests and numerical contract. The original PSF
xfail is replaced by a stable, area-preserving solve-then-crop test using its
original comparison tolerances and explicit finite-coverage checks. Independent
local solves are not promised to equal a global inversion for arbitrary halos.
Issue closure and merge remain outside this draft's authorization.

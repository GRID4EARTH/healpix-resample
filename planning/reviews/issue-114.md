# Review plan for #114: Clough-Tocher at the prime meridian

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/114

## Context

Negative values were reported near longitude zero in pangeo-fish. The report does not yet establish a longitude-convention bug; a cubic interpolant can also overshoot. Obtain a small representative data extract if synthetic cases do not reproduce the issue.

## Human decisions

Approve the representative reproducer and expected interpolation contract before choosing a fix. Do not introduce global clamping or bilinear substitution without a separate behavior decision.

## Proposed changes

Locate whether the reproduced defect is in candidate cells, projection, triangulation or interpolation. Fix only the demonstrated cause. If no implementation defect is reproduced, report the diagnosis and missing evidence rather than introducing a hypothetical correction.

## Proposed tests and acceptance criteria

Compare identical points represented in [-180,180] and [0,360]. Move a patch across zero and the antimeridian. Match cell identifiers before comparing triangles, masks and values. Test constant and affine fields in the projection plane and a small case from the report when available.

## Proposed implementation prompt

> Build a minimal reproducer for #114 in tests/test_clough_tocher.py using the proposed longitude-invariance, patch-location and analytic-field checks. Diagnose candidate generation, projection and triangle selection before editing the interpolant. Correct only a reproduced defect. Do not add clamping or broad bilinear fallback. If the case remains unconfirmed, provide the diagnostic and required data for human review.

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

## Executed diagnosis

Six deterministic cases passed for equivalent signed/unsigned longitudes
around 0, 180 and 20 degrees, matching identifiers, triangulations, masks
and interpolated values. Constant and affine fields in the projection plane
are reproduced at all three locations. No implementation defect is established
by these cases, so no clamp or bilinear substitution is introduced. The original
field, source coordinates and configuration from the report are still needed
to diagnose the pictured negative values; this PR adds guards, not a claimed fix.

## Follow-up: regular-grid longitude-convention defect reproduced

The original guards jittered the sample grid and did not expose near-tied
Delaunay diagonals. The new structured-grid investigation reproduces different
triangles and materially different values for equivalent signed/unsigned
longitudes. See [issue-114-seam-diagnosis.md](issue-114-seam-diagnosis.md) and
the pinned before/after evidence for the targeted normalization fix. The XYZ
projection already keeps seam edges local; the reproduced defect is numerical
topology sensitivity, not a demonstrated 359-degree edge. The original image's
data-specific cause is still unconfirmed. Keep #114 open; no merge is authorized.

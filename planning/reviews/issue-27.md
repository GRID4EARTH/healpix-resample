# Review plan for #27: backward-compatible API evolution

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/27

## Context

The issue proposes clearer parameter names and a Grid-based input. Inventory current signatures and actual healpix-geo.Grid capabilities first. Historical names, positional calls and defaults must remain supported under this proposal.

## Human decisions

Approve canonical names, aliases and Grid support before implementation. Proposed conflict policy: equivalent simultaneous values are accepted; incompatible values raise ValueError. Approve any deprecation schedule separately.

## Proposed changes

Implement only approved aliases through centralized resolution. Use a sentinel to distinguish an omitted argument from a default value. Translate Grid explicitly into level, ordering and Earth model. Do not advertise a geodesic metric that is not implemented.

## Proposed tests and acceptance criteria

Old and aliased calls return the same identifiers and values. Cover equivalent simultaneous arguments, conflicts, positional calls, spherical/WGS84 Grid inputs and custom radius. Retain historical API tests even when examples use new names.

## Proposed implementation prompt

> Implement only the aliases and Grid support approved for #27. Preserve historical parameters, positional calls and defaults. Resolve aliases centrally with omission sentinels and the approved conflict policy. Add the proposed equivalence, conflict and Earth-model tests. Update examples while retaining legacy-call coverage. Do not deprecate names without an approved schedule or add unimplemented distance metrics.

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

Added centralized optional aliases n_neighbors/Npt, min_weight/threshold,
sigma/sigma_m and damping/lam without changing historical signatures or
defaults. Omission is distinguished from an explicit value using binding
without applying defaults. Equal simultaneous values are accepted; conflicts
raise ValueError. Added fixed-level healpix_geo.auto.Grid/mapping support
for nested/ring and sphere/WGS84, including declared sphere radii.
Legacy positional calls and nearest KD-tree construction remain covered.
No deprecations or unimplemented geodesic metric are introduced.

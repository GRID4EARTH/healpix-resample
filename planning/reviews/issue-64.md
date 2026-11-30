# Review plan for #64: Earth model in conservative remapping

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/64

## Context

OverlapConservativeResampler currently uses spherical geometry while other resamplers commonly use WGS84. Cell identifiers must be interpreted using an explicit, consistent Earth model.

## Human decisions

Approve an optional WGS84 mode while retaining the spherical default. Confirm healpix-geo's authalic latitude convention, exposed area units, normalizations and the authalic radius used for square-metre conversion.

## Proposed changes

Add an explicit Earth-model option. Apply the appropriate authalic latitude transformation to both source geometry and target cells; replace the conversion that currently forces sphere. Do not merely relabel the coordinates. Preserve existing spherical behavior.

## Proposed tests and acceptance criteria

Constant-field preservation, integral conservation, full/partial coverage, high latitudes, equator and antimeridian crossings. Compare WGS84 cells with healpix-geo conversions and areas against an independent reference. Keep existing spherical results within their current tolerances.

## Proposed implementation prompt

> Add the approved optional Earth model to OverlapConservativeResampler, keeping the spherical default. Use a consistent authalic transformation for source and destination geometry and define the approved area units and normalizations. Implement the proposed conservation, coverage, latitude and wraparound tests with independent references. Document the Earth model associated with cell_ids. Treat any change of the default model as a separate migration.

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

Added optional WGS84 authalic geometry with the spherical default unchanged.
Source bounds and target identification use the same Earth model. Areas
remain authalic steradians; area_scale_m2 converts them to square metres,
using authalic_radius=6371007.180918474 m for WGS84. Independent PROJ
equal-area and HEALPix projection references verify the mapping and areas;
global/partial conservation, constants, equator, poles and wraparound are tested.

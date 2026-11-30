# Review plan for #56: reproducible scientific experiments

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/56

## Context

The checklist reports inconsistencies between the paper, PSF settings and notebooks. Reconcile it against current sources rather than repeating resolved work. Obtain the current paper and required data. Published numbers must not be replaced without rerunning affected experiments.

## Human decisions

Approve sigma/FWHM conventions, Earth model, damping and stopping criteria, data sources and the experiments to rerun. Do not alter library defaults just to align the article.

## Proposed changes

Centralize conversions for exp(-2*d²/sigma_m²) and experiment parameters. Use one explicit pipeline for tables and figures. Verify the xarray backend name in the locked environment before changing it. Add a data/version/parameter manifest and identify external-access requirements.

## Proposed tests and acceptance criteria

Check the kernel's half-maximum width and actual parameters passed to resamplers. Execute setup cells from a clean cache and a small reproducible synthetic end-to-end run. Rerun affected tables/figures in the approved environment and report differences before revising the paper.

## Proposed implementation prompt

> Reconcile #56 with the current notebooks and article. After human approval of scientific choices, centralize PSF conversions and experiment settings and make tables and figures reproducible through one pipeline. Verify the backend in the locked environment and add the proposed kernel, parameter and clean-setup checks. Record data identifiers and versions, rerun affected experiments and report changes before updating text. Do not present old results as outputs of the new pipeline or change library defaults for editorial convenience.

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

## Implementation update and remaining scientific work

The current notebooks already use fwhm_to_scale/recommend_npt, a locked
notebook environment, a frozen-data manifest and REPRODUCING.md. Preserved
those delivered pieces. Consolidated the duplicated main/noise notebook
FWHM adapters through psf_geometry.psf_parameters and tested the actual
notebook function definitions against an independent half-maximum reference
and a synthetic end-to-end reconstruction. Notebook JSON is read as UTF-8.
No damping, iteration, Earth-model or library default is changed. Existing
publication outputs are not claimed as rerun. Full paper tables/figures need
the documented frozen archives and an approved scientific experiment scope.

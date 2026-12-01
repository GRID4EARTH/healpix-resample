# Review plan for #94: PSF stability with sparse samples

Status: Human approval required before implementation.

Source: https://github.com/GRID4EARTH/healpix-resample/issues/94

## Context

Undamped PSF fitting can become unstable when the output has more unknowns than the samples constrain. More cells than samples is a risk indicator, not a sufficient diagnosis of divergence or every conditioning problem.

## Human decisions

Preserve the existing lam=0 default and numerical results. Approve the exact trigger and wording of a targeted warning. Any automatic damping strategy or default change requires a separate decision.

## Proposed changes

Document the underdetermined case and add only the approved warning for potentially underdetermined input with lam=0 and no bounds. Do not silently change lam or clamp outputs.

## Proposed tests and acceptance criteria

Use a deterministic reproducer of #94, a well-sampled control, and tests of the precise warning trigger. Exercise stabilization with positive damping and requested bounds. Check finite values and bounds where applicable using meaningful numerical references rather than only snapshotting old output.

## Proposed implementation prompt

> Reproduce #94 and document the conditioning risk. Implement only the approved targeted warning policy while preserving defaults and computed values. Define and test its exact trigger, without claiming comprehensive condition-number detection. Add the well-sampled control and approved damped/bounded cases. Submit any proposed new default or automatic regularization as a separate decision.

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

Added UnderdeterminedPSFWarning for the precise structural trigger K>N,
lam=0 and clip=None. Defaults, values and solver operations are unchanged;
this is not a condition-number or complete rank-deficiency detector. Added
sparse-input warning, dense controls, analytic constant-field damping and
requested-bound tests. No automatic damping or clipping is introduced.

## Follow-up diagnosis (pending behavior decision)

See [issue-94-diagnosis.md](issue-94-diagnosis.md) and its recorded CPU evidence
for the exact reproducer, precision/iteration investigation, independent
references and unresolved float32 acceptance test. This follow-up changes no
defaults. The subsequently authorized explicit `precision_aware=False` PSF
option is documented in issue-94-precision-experiment.md. Automatic enablement
and a new failure policy remain outside scope; #94 is not resolved.

# Issue #114: opt-in overlapping spherical regions

## Approved scope and dependency

The user approved opt-in regional CT, a two-resolution halo, smooth joins,
insufficient-halo reporting, invariance/continuity tests and a draft English PR.
No merge or issue closure is authorized. This implementation is built on PR
#146's thin-triangle barycentric correction. Both PRs remain separately
reviewable; the regional PR targets main so the existing CI runs, and includes
#146 until that dependency is merged or otherwise reconciled.

## API and implementation

`CloughTocherResampler(..., regional=True, region_level=2,
halo_resolutions=2.0)` enables the new construction. Omission or explicit False
keeps the existing single-chart mode and its hemisphere restriction.

- One output angular resolution is `sqrt(pi/3)/2**level`; the default data
  halo is twice that scale, selected by spherical distance without a longitude
  width or cosine-latitude division.
- The fixed chart cover consists of spherical HEALPix centers at region_level.
  Core geodesic disks have radius twice that cover level's equivalent-area
  scale. Input points are selected within core plus halo, with no periodic
  copies. Their canonical coordinates determine local triangulation order.
- Local frames are centered on chart centers, not on a global sample centroid.
  Chart plus halo must remain inside the safe gnomonic hemisphere. Invalid
  widths raise an error instead of being silently reduced.
- Geometry-only radial C1 bumps are multiplied by C1 tapers at every spherical
  halfspace bounding the projected source hull. Their product vanishes with
  zero first derivative before the chart becomes invalid. Normalized blending
  is C1 where total weight is positive and local interpolants are resolved.
- Queries share cached geometry. Changing requested query order/subsets does
  not repartition the field. Duplicate query positions are evaluated once.
- The combined sparse operator maps original sample indices to output cells.
  Missing values propagate through that fixed stencil; charts are not dropped
  independently per batch. Requested IDs are retained and uncovered values
  are NaN. No extrapolation or automatic NaN filling is added.
- Reverse interpolation builds and caches its own spherical cover from covered
  forward cells. It exposes separate inverse diagnostics.

The cover uses CT's existing unit-XYZ longitude/latitude convention, including
for WGS84. Output positions still come from healpix-geo with the chosen Earth
model and ordering. The angular halo is not claimed to be an exact ellipsoidal
geodesic-distance buffer.

## Insufficient support

`InsufficientHaloWarning` summarizes uncovered outputs and covered outputs
without full geometric halo support. `regional_diagnostics` gives per-output
coverage, halo-support flags, contributing-chart counts and nearest-observation
angular distance. Reverse diagnostics are separate.

A halo-support flag uses the effective halo max(halo width, local source
spacing). It requires that at least one chart contributing positive weight has
hull clearance of at least that halo around the query, and a source observation
within it. Charts reaching the query only through their blending margin do not
clear the flag. It is a geometric indicator, not a certificate of sufficient
sampling or scientific accuracy. Covered but flagged queries retain the
best-available interpolant; uncovered explicitly requested queries return
NaN, while uncovered automatic candidates are dropped as in the default mode. No automatic halo
growth occurs. Users can explicitly compare widths 2, 4 and 8.

## Executed validation

34 new tests pass, covering:

- Exact signed/unsigned longitude-convention equivalence across the
  antimeridian and at both poles, including exact-pole label equivalence.
- Value and tangent-derivative continuity across a chart support boundary,
  the antimeridian and each pole, in float32 and float64.
- Smooth spherical analytic-field accuracy, constants, query order/subsets,
  source reordering, NumPy/Torch batches, missing values, sphere/WGS84,
  nested/ring IDs, requested outputs, clipping and inverse-operator caching.
- Insufficient boundary halos, a source hole inside a surrounding hull,
  uncovered requested cells, explicit widths 2/4/8 and partition sensitivity.
- Explicitly disabled mode versus the unchanged legacy call, invalid options,
  duplicate physical pole positions and unsafe projection geometry.

Synthetic controls use 1,802 deterministic spherical points including the
exact poles and the field `0.4 + 0.2*X - 0.3*Y + 0.1*Z**2`. Pointwise accuracy
budgets are 0.003 for representation tests and 0.004 for halo/partition
comparisons, in these field units. They do not assert identical interpolants
when changing chart placement or halo width.

Continuity tests halve geodesic offsets three times and compare one-sided
tangent slopes, rather than only neighboring pixel values. Offsets are
0.001/0.0005/0.00025 radians in float64, ten times those in float32. The slope
gap must decrease, allowing an explicit `32*eps/step` roundoff budget; the
final absolute gap is bounded by 0.002 plus that allowance. This distinguishes
a fixed seam from a smooth finite-difference truncation error at the tested
scales. It is not a universal bound on every dataset or NaN boundary.

Full suite: **965 passed, 17 skipped, 6 deselected**. Existing local CT, PSF and
other resampler tests pass. No tests were removed, skipped or loosened.

## Real-input check and reproduction

`issue-114-regional-real-evidence.json` records a replay of four hourly fields
from the public Pangeo-FISH #277 tide inputs recovered in #146:

- 42,240 source samples; all 43,008 requested cells covered.
- 37,403 cells pass the geometric halo indicator; 5,605 are flagged. This
  count predates the corrected halo definition (witness chart plus
  source-spacing-aware halo) and has not been re-run; it overstates flagging.
- 16 queried charts, 916,461 combined sparse coefficients.
- Finite values on all covered outputs in the four tested rows.
- About 14 seconds for construction plus four rows on the recorded single-thread
  CPU run. This is a measurement, not a cross-platform performance guarantee.
- Negative cubic overshoot remains (minimum about -0.00697); no positivity or
  scientific improvement is claimed from the chart construction alone.

To reproduce, use the public downloads and pinned Pangeo-FISH source documented
in `issue-114-pangeo-reproduction.md`, then generate a local cache:

```bash
PYTHONPATH=. python planning/reviews/reproduce_issue_114_pangeo.py \
  --pangeo-tide-source /path/to/pangeo-fish/pangeo_fish/tide.py \
  --data-dir /path/to/public-inputs --output local-report.json \
  --save-inputs /path/to/local-inputs.npz
PYTHONPATH=. python planning/reviews/reproduce_issue_114_regional.py \
  --input-npz /path/to/local-inputs.npz --output regional-report.json
```

The cache is optional and contains third-party arrays; it is not committed.
The replay adds no package dependency. The existing source-reconstruction
script's optional analysis dependencies remain separate from library runtime.

## Limits for review

Global construction may cost substantially more memory/time than one local
chart. Only CPU execution was measured here; GPU performance is unvalidated.
Continuity applies to finite, covered regions before optional clipping, not
across missing-data or unsupported-domain boundaries. Duplicate physical inputs
are rejected, not averaged. Local hulls can bridge land and data holes.
Constants are preserved up to roundoff, but there is no single-plane affine,
conservation or positivity guarantee for the blended field. Legacy geometry
attributes do not represent a multi-chart operator and are absent in this mode.

This feature does not establish that the exact original #114 screenshot is
fully explained or resolved. Keep #114 open and do not merge this draft.

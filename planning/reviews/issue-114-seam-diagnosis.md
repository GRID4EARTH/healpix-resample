# Issue #114: longitude invariance and seam-triangle diagnosis

## Reproduced defect

Baseline: main eda53d7e99f5918a4dd782867207772bbcacba3d.
The existing six guards use jittered samples. On those samples, small
representation differences do not change Delaunay topology. Regular grids
expose a different behavior: equivalent longitude conventions produce slightly
different projected points, different near-tied diagonals and different cubic
weights and output values.

The current implementation already converts coordinates to XYZ and projects
them onto a local gnomonic plane. The seam triangles are physically local;
the investigation does not find a triangle spanning a 359-degree edge. The
reproduced mechanism is trigonometric argument-reduction roundoff amplified
by nearly ambiguous triangulation, not direct planar triangulation of raw
longitude degrees.

## Before/after measurements

`issue-114-seam-evidence.json` compares the pinned baseline module with the
normalized working source on identical 12x12 fixtures (coastal cases remove a
synthetic corner), float64 interpolation, sphere geometry and one CPU thread.
Values are generated once with seed 14 in [0.01, 1] and reused unchanged for
the signed and unsigned constructions. Source coordinates are float64.

| Center / latitude / pattern | Triangle-set symmetric difference before | Maximum projection difference before (m) | Maximum output difference before | After normalization |
|---|---:|---:|---:|---|
| 0 / 0 / regular | 48 | 5.00e-9 | 0.260397 | all three differences zero |
| 0 / 50.5 / regular | 8 | 3.19e-9 | 0.000459 | all three differences zero |
| 0 / 50.5 / jittered | 0 | 3.81e-9 | 4.28e-13 | all three differences zero |
| 0 / 50.5 / coastal | 0 | 3.30e-9 | 7.52e-13 | all three differences zero |
| 180 / 50.5 / regular | 28 | 1.01e-9 | 0.000764 | all three differences zero |
| 20 / 50.5 / regular control | 0 | 0 | 0 | unchanged |

Retained cell IDs match in these baseline cases; this separates the observed
triangulation/weight failure from a candidate-cell mismatch. Baseline topology
counts and amplitudes depend on backend/version and are not regression
snapshots. The new assertions test the required equivalence, not a particular
old failure amplitude or arbitrary Delaunay diagonal.

Before implementation the new geometry test fails with different triangles.
The independent forward-value test also fails, with about 0.2604 maximum
difference in the first float32 case. After implementation both are ordinary
passing tests, without relaxing tolerances or expected-failure markers.

## Targeted correction

Normalize `lon_np` with `np.remainder(lon_np, 360.0)` before tangent-frame
construction, projection and candidate lookup. Use a single representation
for equivalent coordinates throughout geometry construction. Do not shift
the tangent origin, round the coordinates, introduce jitter or change the
Clough-Tocher/gradient formulas. Input arrays are not modified.

This can change results for signed longitudes on near-tied regular grids:
they now follow the same construction as the canonical unsigned representation.
The public API, defaults, clipping behavior, hemisphere guard and regional
scope remain unchanged. No global spherical interpolator is introduced.

## Regression coverage

122 new cases cover:

- Regular, jittered and synthetic coastline-like sample sets around zero,
  the antimeridian and a 20-degree control; both sphere/WGS84 and float32/64
  interpolation (coordinates remain float64).
- Equal triangle vertex sets, projected coordinates, retained IDs, query
  coordinates and sparse interpolation weights for equivalent conventions.
- Identical NumPy/Torch batch output and NaN masks, including partially and
  wholly missing rows, plus reverse-operator values and validity masks.
- Explicit seam triangles: local projected edge lengths agree with independent
  great-circle distances to the small-patch distortion budget (rtol=1e-4),
  with positive projected area and no world-spanning edges.
- Exact 0/360 and -180/180 aliases, nested/ring IDs, requested-cell subsets,
  NumPy/Torch coordinate arrays and no mutation of input coordinates.
- Continued rejection of globally distributed samples whose local tangent
  frame is undefined.

Run the new tests and existing Clough-Tocher controls with:

```bash
pytest tests/test_clough_tocher_seam.py tests/test_clough_tocher_longitudes.py \
  tests/test_clough_tocher_clip.py tests/test_clough_tocher.py -q
```

The prior constant/affine, edge-continuity, SciPy-reference, inversion and
optional-clipping controls remain in the suite. Full-suite and locked CI
results are reported in the draft PR.

## Limits and issue status

This fixes a reproduced longitude-convention invariance defect. The original
Pangeo-FISH scene, source precision, mask, version and configuration are still
needed to attribute its pictured negative strip to this mechanism. Ordinary
cubic overshoot can remain even when geometry is correct. Canonicalization
cannot recover coordinate precision lost before construction, and does not
guarantee invariance under arbitrary perturbations of nearly cocircular points.

Keep #114 open for human review and original-scene confirmation. No merge or
issue closure is authorized by this draft.

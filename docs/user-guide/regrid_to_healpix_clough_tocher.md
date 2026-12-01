# `healpix_resample.clough_tocher` (Delaunay / Clough-Tocher C1 cubic regridding)

`healpix_resample.clough_tocher.CloughTocherResampler` maps unstructured `(lon_deg, lat_deg, val)` samples
onto a HEALPix grid using a **Delaunay triangulation of the input samples, with a Clough-Tocher C1 cubic
Bezier macro-element fitted per triangle** — the same construction behind
`scipy.interpolate.griddata(method='cubic')`. Unlike `BicubicResampler`, this is a genuine bivariate
interpolant (exact at the input sample points), not a radial kernel sum.

> Note on geodesy: the package manages the **HEALPix authalic definition** and the Earth ellipsoid with
> **WGS84** through its geometry helper (`healpix_geo`).

---

## Why this exists

Comparing `BicubicResampler` against `scipy.interpolate.griddata(method='cubic')` on the same smooth,
curved synthetic field shows `griddata` produces visibly fewer small-scale artifacts. The likely cause:
`BicubicResampler`'s `Npt=16` nearest-neighbour search is **discrete** — which cells belong to a given
sample's neighbourhood can flip between one output cell and its immediate neighbour, causing small jumps
even though the weight formula itself is continuous for a *fixed* neighbour set. A Delaunay/Clough-Tocher
construction doesn't have this failure mode: adjacent triangles share two vertices, and the macro-element
is built, by construction, to be C1 continuous (value *and* gradient) across shared edges.

## What "Clough-Tocher" means here

1. **Local gnomonic (central) projection.** Delaunay triangulation and Clough-Tocher patches are inherently
   planar constructions, so samples are projected from `(lon_deg, lat_deg)` to a local tangent plane about
   the centroid of the sample set. Gnomonic projection is used specifically because it maps great-circle
   geodesics to straight lines, so triangle edges in the projected plane correspond to true geodesics on
   the sphere. **This distorts for large angular extents** — this resampler is intended for
   **regional/local** input extents (a single patch, not a global dataset in one construction call);
   `__init__` raises if any sample falls outside the projection's well-behaved hemisphere around the
   centroid. See `docs/user-guide/regrid_to_healpix_parent_cell_subsetting.md` for processing a large/global
   dataset one local patch at a time.
2. **Delaunay triangulation** (`scipy.spatial.Delaunay`, CPU/NumPy — the one unavoidable non-torch step;
   no mature GPU-native Delaunay library exists) of the projected samples.
3. **Gradient estimation**: a local least-squares plane fit at each triangulation vertex, using that
   vertex's direct Delaunay 1-ring neighbours. Precomputed as two sparse `(N, N)` matrices `Gx`, `Gy`
   (geometry only). This is **not** claimed to be bit-identical to
   `scipy.interpolate.CloughTocher2DInterpolator`, which uses a different (Nielson-style) gradient
   estimator — it's *a* correct, standard Clough-Tocher construction, not a scipy clone.
4. **Output validity = inside the convex hull.** Like `scipy.interpolate.griddata`, this resampler does
   not extrapolate: a HEALPix cell is only kept in `cell_ids` if its projected center falls inside the
   Delaunay triangulation.
5. **Per-triangle Clough-Tocher macro-element**: each triangle is split into 3 micro-triangles by
   connecting its vertices to the centroid; each micro-triangle carries a cubic Bezier patch built from
   corner values/gradients and a construction that guarantees C1 continuity across the internal split
   edges and across each triangle's shared edges with its neighbours.

Everything except the Delaunay triangulation itself is precompiled into one sparse `(N, K)` matrix `M`, so
`resample(val)` is a single batched sparse matmul (`hval = y @ M`), matching every other resampler in this
package.

---

## Longitude conventions and the zero meridian

Source longitudes are normalized internally to `[0, 360)` **before both** the
XYZ/gnomonic projection and HEALPix candidate lookup. Input arrays are not
modified. This is a common numerical representation, not a recentering of the
map: the tangent frame still comes from the sample set's mean XYZ direction.

Without normalization, `-epsilon` and `360-epsilon` can produce slightly
different Cartesian coordinates through trigonometric argument reduction.
On regular grids with near-tied Delaunay diagonals, nanometre-scale projection
changes can select different triangles and materially change the cubic field.
Irregular, jittered test grids may not expose this. The regression suite therefore
includes regular grids, synthetic coastline-like subsets, both longitude
conventions and exact `0/360` and `-180/180` aliases.

The recorded 12x12 equatorial regular-grid fixture has an unsigned/signed output
difference of about `0.2604` before normalization for positive input values in
`[0.01, 1]`. It has identical geometry, triangles, weights and output after the
fix. Tests also inspect triangles crossing zero: they have local edges and
positive projected area, rather than a spurious 359-degree edge.

The exact baseline topology depends on floating-point behavior and Qhull version.
The invariant is that identical normalized coordinates use the same construction;
no random jitter, coordinate rounding or arbitrary diagonal choice is introduced.
Keep source coordinates in adequate precision: normalization cannot restore bits
already lost by converting wrapped coordinates to float32.

This remains a regional/local interpolator. Normalization does not remove the
gnomonic hemisphere restriction or implement a global spherical triangulation.
It also does not enforce positivity: ordinary cubic overshoot can remain, and
optional `clip` bounds retain their existing meaning. Reproducing the original
#114 scene still requires its exact data and configuration.

Reproduce the geometry and forward/reverse invariance checks with:

```bash
pytest tests/test_clough_tocher_seam.py tests/test_clough_tocher_longitudes.py -q
```

## Class hierarchy and construction

`CloughTocherResampler` does **not** subclass `KNeighborsResampler` — that base class's KNN/Gaussian-
threshold geometry model (`Npt`, `sigma_m`, `threshold`) doesn't apply to a triangulation-based
construction.

```python
from healpix_resample import CloughTocherResampler

op = CloughTocherResampler(
    lon_deg=lon,       # (N,) sample longitudes, degrees -- regional/local extent
    lat_deg=lat,       # (N,) sample latitudes, degrees
    level=level,       # HEALPix level, nside = 2**level
    device="cuda",
    dtype=torch.float64,
    nest=True,
)
```

### Key parameters

- **`lon_deg, lat_deg`**: unstructured sample coordinates in degrees, shape `(N,)`. Must span a
  regional/local extent (see above).
- **`level`**: HEALPix level (`nside = 2**level`).
- **`nest`, `ellipsoid`**: same meaning as every other resampler.
- **`device`, `dtype`**: PyTorch placement and numerical type for `Gx`, `Gy`, `M`.
- **`out_cell_ids`**: optional caller-supplied subset of output cell ids, intersected with the
  convex-hull criterion.
- **`candidate_ring_expand`**: how many fine-`level` HEALPix rings around the sample footprint to
  consider as *candidate* output cells before filtering to "inside the convex hull" — doesn't affect
  correctness (over-generous candidates are simply dropped by the hull test), only whether the hull is
  fully covered.

---

## Stored attributes

- **`N`, `K`, `cell_ids`**: as in every other resampler.
- **`points2d`**: `(N, 2)` NumPy array — samples projected to the local gnomonic tangent plane.
- **`tri`**: the underlying `scipy.spatial.Delaunay` triangulation.
- **`Gx`, `Gy`**: sparse `(N, N)` torch tensors — `grad_x = Gx @ f`, `grad_y = Gy @ f` for any
  sample-space field `f`.
- **`M`**: sparse CSR `(N, K)` torch tensor — `hval = y @ M`.

---

## Methods

### `resample(val, *, clip=None)`

Sample space → HEALPix cell space: `hval = val @ self.M`. Accepts `val` of shape `(N,)` or `(B, N)`,
`np.ndarray` or `torch.Tensor`; returns the same type/batch shape, wrapped in
`ResampleResults(cell_data, cell_ids)`.

Optional output clipping uses the same bound syntax as `PSFResampler`:

```python
result = op.resample(values, clip=(0.0, None))     # minimum only
result = op.resample(values, clip=(None, 1.0))     # maximum only
result = op.resample(values, clip=(0.0, 1.0))      # both bounds
result = op.resample(values, clip=("input", "input"))  # input range per batch row
```

Each bound can be a number, `None` (unbounded), or `"input"` (the row's
non-NaN input minimum or maximum). Reversed bounds, NaN bounds and invalid
bound specifications raise `ValueError`. A row containing only NaNs stays
NaN, including when input-derived bounds are requested.

Clipping is applied **after interpolation**. It preserves the output cell
identifiers, shape, dtype, device and NaN mask. It is not the constrained
least-squares fit used by PSF. Clipping can change totals and the interpolant's
smoothness at a bound; it does not establish a conservation guarantee.
With `clip=None`, interpolation is unchanged.

`result.n_clipped_low` and `result.n_clipped_high` count the output values
strictly below or above their bound before clipping. NaNs and values already
on a bound are not counted. Counts are scalars for a 1-D input and `(B,)` for
a batch, with the same NumPy/Torch type and device as the result. Both fields
are `None` when clipping is disabled. `clip=(None, None)` is an explicit no-op
with zero counts. The cached interpolation and inverse operators are unchanged;
`invert()` continues to use its original interpolation behavior.

### `invert(hval)`

HEALPix cell space → sample space: `val_hat = hval @ self.MT`. `MT` is a second, independent
Delaunay/Clough-Tocher operator built the other way round: the `K` retained HEALPix cell centers are
triangulated (in the same gnomonic plane as the forward operator) and the C1 cubic interpolant is
evaluated at the `N` input sample positions. It has the same properties as the forward direction:

- exact for an affine field, C1 across triangle edges;
- **no extrapolation**: samples outside the convex hull of the retained cell centers are returned as
  `NaN` (`self.invert_valid` is the `(N,)` boolean mask of the samples that do get a value). Because
  cells are only retained *inside* the hull of the samples, the outermost ring of samples is normally
  in that case;
- `MT` is neither the transpose nor the inverse of `M`: `invert(resample(val))` reproduces `val` up to
  interpolation error.

`MT` needs its own triangulation, so it is built lazily on the first `invert()` call (or first access
to `MT` / `invert_valid`) and cached; a forward-only use never pays for it. Accepts `(K,)` or `(B, K)`,
`np.ndarray` or `torch.Tensor`.

This is the operator behind `method="clough_tocher"` of
[HEALPix → UTM](healpix_to_utm.md).

---

## Notes and practical tips

- For a regional plot crossing zero, an axis in `[0, 360)` can compress the
  region into two apparent bands at opposite ends. Plot the same locations in
  a continuous regional interval, such as `[-180, 180)` for the English Channel
  or `[179, 181]` near the antimeridian. For example, -181 and 179 degrees name
  the same location; changing the plotting convention requires no duplicated
  source data. This display choice does not make interpolation global.
- Barycentric coordinates use direct signed 2-D determinants to avoid the
  loss of area caused by Gram normal equations on thin triangles. This improves
  numerical stability, including explicit float32 operation; it does not
  guarantee accuracy for degenerate triangles or prevent ordinary cubic
  overshoot. For nonnegative variables, opt in to `clip=(0, None)` when that
  bound is appropriate. Keep signed variables unbounded unless their own
  physical meaning supplies a bound.
- No benefit over `BicubicResampler`/`BilinearResampler` on a perfectly affine field — all interpolate a
  plane exactly; the advantage shows up on fields with genuine curvature.
- Cells outside the sample convex hull are silently excluded from `cell_ids`, not given a garbage
  extrapolated value.
- For a large/global dataset, use `subset_for_parent_cell` (see
  `docs/user-guide/regrid_to_healpix_parent_cell_subsetting.md`) to process one regional patch at a time —
  this resampler is not designed to be constructed once over a global dataset.

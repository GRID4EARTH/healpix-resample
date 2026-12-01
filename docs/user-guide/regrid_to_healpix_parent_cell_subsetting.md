# Processing one parent cell at a time (`subset_for_parent_cell`)

`KNeighborsResampler.__init__` computes a `healpix_geo` indexing pass and a KNN neighbourhood search
over **every** input sample up front, and `comp_matrix()` materializes sparse `(N, K)`/`(K, N)`
operators sized to that same `N`. For a global dataset, that doesn't fit in memory (and isn't
necessary) if you only want results for one region at a time.

`healpix_resample.subset_for_parent_cell` restricts both sides of the problem to one coarse HEALPix
"parent cell": the *output* cells (an exact, cheap lookup) and the *input* samples actually relevant
to them (the expensive part, and the actual point of this helper).

---

## Why `out_cell_ids` alone doesn't solve this

Every KNN-mode resampler already accepts an `out_cell_ids=` kwarg to restrict its *output*. But that
restriction is applied only *after* the expensive part -- indexing and the neighbourhood search still
run over the full, unfiltered input array. `subset_for_parent_cell` adds the missing piece: filtering
the *input* down to a local subset before a resampler is ever constructed, so `N` in the constructor
call is the local sample count, not the global one.

## PSF usage: solve with a halo, then crop

```python
from healpix_resample import PSFResampler, subset_for_parent_cell
from healpix_resample.base import estimate_pixel_area
import numpy as np

level_parent = 16   # 256 fine cells per parent at level 20
level = 20

# Prefer known source-pixel areas. To reproduce automatic global weighting,
# estimate once before filtering, rather than estimating again on every tile.
source_area = estimate_pixel_area(lon, lat)
if source_area is None:
    source_area = np.ones(len(lon))

sample_idx, out_ids = subset_for_parent_cell(
    lon, lat,
    parent_cell_id=parent_id,
    level_parent=level_parent,
    level=level,
    margin_rings=4,  # example only: validate for the actual kernel and data
)

op = PSFResampler(lon_deg=lon[sample_idx], lat_deg=lat[sample_idx],
                  level=level, area=source_area[sample_idx])
result = op.resample_subset(val[..., sample_idx], out_ids, lam=1e-3)
# Use result.cell_ids for the requested region; op.cell_ids includes the halo.
```

Loop this over every parent cell at `level_parent` to process a full global dataset in bounded-memory
chunks. Reassembling results from multiple parent cells into one global map is not something this
function does for you -- it only makes *one* parent cell's computation tractable.

For PSF, constructor `out_cell_ids` restricts the **unknowns of the solve** as well as
the output, changing neighbors and operator normalizations. Supplying every input
sample does not undo this. Instead, construct without that argument and use
`resample_subset` to select the output **after** the local solve. The method rejects
an operator already restricted by constructor `out_cell_ids`.

Requested IDs are returned in their given order. IDs absent from the local solve
have NaN data and zero optional coverage, with no nearest-value filling. Genuine
data holes stay NaN. Skip tiles with no input observations before constructing an
operator; otherwise the natural PSF constructor's support/error behavior is unchanged.
The explicit damping above is a stable example, not a change to any PSF default.

CG histories, iteration counts and clipping counters describe the full local
solve, including its halo (`op.cell_ids`). Coverage is cropped with the data.
`x0` must likewise use the full local `op.K`. **Conservation applies to the full
solve domain, not to the cropped core**, and independently solved tiles are not
guaranteed globally conservative or exactly equivalent to a global inversion.
Validate both coverage and reconstruction error before choosing a halo.

## What it returns

Deliberately **not** a filtered copy of `val` -- see "Why this returns an index" below.

- `sample_idx`: an integer index into the sample axis -- samples whose fine `level` cell is
  inside the parent or its `margin_rings` buffer (see below). Index
  `lon`/`lat` and any value array yourself: `lon[sample_idx]`, `val[..., sample_idx]` (the last-axis
  indexing works whether `val` is `(N,)` or batched `(B, N)`).
- `out_cell_ids`: the `level`-resolution cells contained in `parent_cell_id`
  (`healpix_geo.*.zoom_to`). For PSF pass these to `resample_subset`; other KNN-mode
  resamplers can use constructor `out_cell_ids`.

## Why this returns an index rather than filtered arrays

`subset_for_parent_cell` doesn't take a `val` and doesn't hand back `lon_sub`/`lat_sub`/`val_sub`. A
single `(lon, lat)` grid is very commonly shared by several different value arrays -- multiple
variables, a time series over the same station network -- and which samples are relevant to
`parent_cell_id` only depends on `lon`/`lat`, never on `val`. Returning a plain index lets you compute
it once per grid and reuse it across every co-located array:

```python
sample_idx, out_ids = subset_for_parent_cell(lon, lat, parent_cell_id=parent_id, level_parent=6, level=20)

lon_sub, lat_sub = lon[sample_idx], lat[sample_idx]
temperature_sub = temperature[..., sample_idx]
pressure_sub = pressure[..., sample_idx]
```

instead of recomputing the same geometric membership test once per variable.

## Choosing the input halo

A sample can sit just outside `parent_cell_id`'s boundary, in a sibling `level_parent` cell, while
still being close enough in the fine-`level` kernel sense (`sigma_m`/`threshold`) to legitimately
contribute to a fine cell near the parent's edge. Filtering input strictly to "same parent cell id"
would silently starve edge cells of legitimate neighbours -- a subtle bug that only shows up as
slightly-degraded results near parent-cell boundaries, not as an error.

`margin_rings` (default `1`) is measured in **fine-`level`** HEALPix rings, not `level_parent`
rings: a sample is kept if its own `level` cell is within `margin_rings` rings of *any* fine cell
inside `parent_cell_id` (i.e. of `out_cell_ids`, expanded via `healpix_geo.*.kth_neighbourhood` at
`level`). This matters because a fine cell is typically vastly smaller than a parent cell --
buffering by whole neighbouring *parent-level* cells instead (one ring already means "pull in every
neighbouring parent cell in full") would keep a hugely disproportionate number of irrelevant samples
relative to the resampler's actual kernel reach at `level`. Cover the actual neighbor/kernel
reach, which depends on sigma, thresholds and search settings. A wider kernel or lower support
threshold can require more rings. For PSF inversion, this covers direct support but does not
establish equality with a global inversion. Compare interior and boundary errors while increasing
the margin. One ring is a default for the geometric helper, not a universal PSF accuracy promise.

## A separate, smaller caveat: `out_cell_ids` gap-filling fallbacks are local, not global

Even with a correctly-sized margin, don't expect a per-parent-cell reassembly to match a global run
to floating-point exactness on *every* cell. `NearestResampler` can end up with cells inside
`out_cell_ids` that the KNN ring search
doesn't reach on its own; both patch these in via a fallback that searches for the nearest/best
sample *within whatever sample set that resampler instance was constructed from*. Constructed from a
margin-filtered local subset, that fallback can pick a different (still reasonable, but not
necessarily identical) answer than the same fallback would running against the full global dataset.
This is a distinct, smaller effect from the margin discussed above -- it doesn't grow if you widen
`margin_rings` further once the margin already comfortably covers the kernel's real reach -- so treat
a handful of cells disagreeing at parent-cell boundaries as expected background noise from this
fallback interaction, not evidence the margin itself is wrong. The tutorial
(`docs/tutorials/5parent_cell_subsetting.md`) reports the mismatch rate directly so you can see this
in practice.

This nearest-neighbor caveat does not justify artificial PSF NaNs or establish a
PSF error budget. The PSF solve-then-crop path uses no fallback; its inverse boundary
effects must be tested separately.

## Parent cells with no supported output cell

The empty-result example below describes the constructor-restricted path. For
PSF `resample_subset`, unsupported requested cells are retained with NaN values
and zero optional coverage instead. Do not combine the two APIs: the latter
requires a natural local solve domain.

At the edge of the input, a parent cell can have samples in its margin but none close enough to
any of its own fine cells: no requested cell passes `threshold`. This is a legitimate outcome, not
an error. The KNN-based resamplers (`BilinearResampler`, `BicubicResampler`, `PSFResampler`) are
then built with `K = 0` and return an empty result (`cell_ids` of size 0, `cell_data` of shape
`(B, 0)`), so the loop over parent cells carries on and that parent cell keeps your fill value:

```python
op = PSFResampler(lon_deg=lon[sample_idx], lat_deg=lat[sample_idx], level=level, out_cell_ids=out_ids)
result = op.resample(val[..., sample_idx])
if op.K == 0:
    continue   # nothing to write for this parent cell
```

`NearestResampler` behaves differently: its `out_cell_ids` fallback fills every requested cell
with its nearest sample, however far away that sample is. Pass `max_distance_m` (e.g. a few input
pixel sizes) to leave out the cells whose nearest sample is farther than that, so that the parts of
a parent cell outside the input keep your fill value, as with the other resamplers.

## Resamplers that use `group_by=True`

`ConservativeResampler`, `GroupByResampler`, and `CellPointResampler` derive their cells purely from
the samples actually present in the (already margin-filtered) input -- they have no KNN neighbourhood
search and no `out_cell_ids` intersection logic to hook into:

- `ConservativeResampler` raises `NotImplementedError` if you pass `out_cell_ids` at all.
- `GroupByResampler`/`CellPointResampler` silently store but never use it (no error, no effect).

For these classes, use only `sample_idx` from `subset_for_parent_cell` to slice `lon`/`lat`/`val`
yourself, and do **not** pass its `out_cell_ids` to their constructors -- the set of cells they produce
is simply whatever the filtered input actually hits.

```python
from healpix_resample import ConservativeResampler, subset_for_parent_cell

sample_idx, _out_ids_unused = subset_for_parent_cell(
    lon, lat, parent_cell_id=parent_id, level_parent=6, level=20,
)
op = ConservativeResampler(
    lon_deg=lon[sample_idx], lat_deg=lat[sample_idx], level=20, area=area[sample_idx]
)
result = op.resample(val[..., sample_idx])
```

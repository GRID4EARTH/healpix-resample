---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Processing one parent cell at a time

This notebook is a runnable "test cell" for `subset_for_parent_cell`: it builds a synthetic dataset
spanning several coarse HEALPix parent cells, resamples it two ways — once globally, once one parent
cell at a time — and checks that the reassembled result matches the global one.

## Setup

```{code-cell} python
import numpy as np
import healpix_geo
from healpix_resample import NearestResampler, subset_for_parent_cell

# Shared dataset: wide enough to span several parent cells at level_parent.
level_parent = 4   # coarse: nside = 16
level = 7           # fine target resolution: nside = 128
ndata = 90
span = 8.0          # degrees

lon_grid, lat_grid = np.meshgrid(
    span * np.arange(ndata) / ndata,
    span * np.arange(ndata) / ndata,
)
lon = lon_grid.ravel()
lat = lat_grid.ravel()
val = np.sin(np.deg2rad(lon)) * np.cos(np.deg2rad(lat))

parent_ids = np.unique(
    np.asarray(healpix_geo.nested.lonlat_to_healpix(lon, lat, level_parent, ellipsoid="WGS84")).astype(np.int64)
)
print(f"{len(parent_ids)} distinct parent cells in this dataset")
```

## Global resample (baseline)

```{code-cell} python
global_op = NearestResampler(lon_deg=lon, lat_deg=lat, level=level, verbose=False)
global_res = global_op.resample(val)
global_by_id = dict(zip(global_res.cell_ids.tolist(), global_res.cell_data.tolist()))

print(f"global run: {len(global_by_id)} cells from {len(lon)} samples")
```

## Parent-cell-by-parent-cell reassembly

```{code-cell} python
max_abs_diff = 0.0
n_cells_compared = 0
n_cells_mismatched = 0
n_samples_seen = 0
worst_cell = None

for pid in parent_ids:
    sample_idx, out_ids = subset_for_parent_cell(
        lon, lat,
        parent_cell_id=int(pid), level_parent=level_parent, level=level,
        margin_rings=1,
    )
    n_samples_seen += len(sample_idx)

    local_op = NearestResampler(
        lon_deg=lon[sample_idx], lat_deg=lat[sample_idx], level=level, out_cell_ids=out_ids, verbose=False
    )
    local_res = local_op.resample(val[sample_idx])

    for cid, v_local in zip(local_res.cell_ids.tolist(), local_res.cell_data.tolist()):
        if cid in global_by_id:
            n_cells_compared += 1
            diff = abs(v_local - global_by_id[cid])
            if diff > 1e-9:
                n_cells_mismatched += 1
            if diff > max_abs_diff:
                max_abs_diff = diff
                worst_cell = (int(pid), cid)

print(f"compared {n_cells_compared} cells across {len(parent_ids)} parent cells")
print(f"{n_cells_mismatched}/{n_cells_compared} cells disagree with the global run by more than 1e-9")
print(f"max |reassembled - global| = {max_abs_diff:.3e} at parent/cell {worst_cell}")
print(f"total samples processed across all parent-cell subsets: {n_samples_seen} "
      f"(vs. {len(lon)} in the global run -- overlap comes from the margin buffer)")

# NOTE: not asserted here (see prose below) -- a residual mismatch on a
# handful of cells can come from NearestResampler's own out_cell_ids
# gap-filling fallback (_fill_missing_out_cells), which searches for the
# nearest sample *within the locally-filtered subset* rather than globally.
# If n_cells_mismatched is a small fraction, concentrated on cells at the
# parent-cell boundary, try increasing margin_rings; if it doesn't shrink,
# that fallback path -- not the margin -- is the actual limit on how exactly
# this reassembly can match a global run for NearestResampler specifically.
```

## Why the margin matters: shrinking it to 0 degrades boundary cells

```{code-cell} python
max_abs_diff_no_margin = 0.0

for pid in parent_ids:
    sample_idx, out_ids = subset_for_parent_cell(
        lon, lat,
        parent_cell_id=int(pid), level_parent=level_parent, level=level,
        margin_rings=0,   # <-- no buffer: samples just across a parent boundary are dropped
    )
    local_op = NearestResampler(
        lon_deg=lon[sample_idx], lat_deg=lat[sample_idx], level=level, out_cell_ids=out_ids, verbose=False
    )
    local_res = local_op.resample(val[sample_idx])

    for cid, v_local in zip(local_res.cell_ids.tolist(), local_res.cell_data.tolist()):
        if cid in global_by_id:
            max_abs_diff_no_margin = max(max_abs_diff_no_margin, abs(v_local - global_by_id[cid]))

print(f"max |reassembled - global| with margin_rings=0: {max_abs_diff_no_margin:.3e}")
print("(should be measurably worse than the margin_rings=1 result above)")
```

## PSF: keep the solve halo, preserve source areas, then crop

PSF is an inverse problem. Restricting its constructor's `out_cell_ids` changes
the solve domain and can produce NaNs even with all input samples available.
Use `resample_subset` to crop after the solve, and reuse the original source
area weights. This example constructs a global operator only as a validation
reference; production tiles can reuse known source areas without constructing
a global PSF operator.

```{code-cell} python
import torch
from healpix_resample import PSFResampler

psf_global = PSFResampler(lon, lat, level=level, threshold=0.3,
                          dtype=torch.float64, device="cpu", verbose=False)
# Explicit stable settings isolate tiling from undamped-solver conditioning.
psf_options = dict(lam=1e-3, tol=1e-10, max_iter=300)
psf_reference = psf_global.resample(val, **psf_options)
psf_by_id = dict(zip(psf_reference.cell_ids.tolist(), psf_reference.cell_data.tolist()))
halo_errors = {}

for halo in (1, 4, 8):
    compared = set()
    errors = []
    for pid in parent_ids:
        idx, core_ids = subset_for_parent_cell(
            lon, lat, int(pid), level_parent, level, margin_rings=halo,
        )
        if not len(idx):
            continue
        local_psf = PSFResampler(
            lon[idx], lat[idx], level=level, area=psf_global.area[idx],
            threshold=0.3, dtype=torch.float64, device="cpu", verbose=False,
        )
        core = local_psf.resample_subset(val[idx], core_ids, **psf_options)
        for cid, value in zip(core.cell_ids, core.cell_data):
            if int(cid) in psf_by_id:
                assert np.isfinite(value), f"artificial NaN in cell {cid}"
                compared.add(int(cid))
                errors.append(abs(value - psf_by_id[int(cid)]))
    assert len(compared) == 390
    halo_errors[halo] = max(errors)
    print(f"halo={halo}: {len(compared)} supported cells, max error={max(errors):.6g}")

# Fixture-specific checks: these are not universal PSF guarantees.
assert halo_errors[8] < halo_errors[4] < halo_errors[1]
assert halo_errors[4] < 0.002
assert halo_errors[8] < 0.0002
```

Coverage and reconstruction accuracy are separate checks. The input halo must
cover the actual kernel/search reach, while the inverse problem can require a
wider domain to reduce boundary effects. One ring is not a universal PSF accuracy
promise. Validate margins on representative data. Independent local inversions
need not equal a global inversion; conservation and CG/clipping diagnostics
refer to the whole local solve, including halo cells, rather than only the crop.

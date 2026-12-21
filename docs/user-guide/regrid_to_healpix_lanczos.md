# `healpix_resample.lanczos` (Lanczos regridding of a regular raster)

`healpix_resample.LanczosResampler` maps a **regular raster** onto HEALPix cells with a separable
**Lanczos-a kernel** (`a = 3` by default, `a = 2` allowed). The source is a tile in a projected CRS (a
Sentinel-2 or Landsat UTM tile, given by its affine transform and CRS), a
{class}`~healpix_resample.UTMGrid`, or a regular lon/lat grid. Each HEALPix cell centre is located in
the raster's own pixel coordinates (with `pyproj` for a projected CRS) and takes the value of the
kernel there.

---

## When to choose Lanczos

- **Imagery with texture near the pixel scale** (optical reflectances, SAR backscatter, any
  high-resolution tile): Lanczos keeps fine texture with little smoothing. Bilinear interpolation
  multiplies a wave of period 4 pixels by 0.71 to 1 depending on where the cell centre falls between
  pixels (0.81 on average); Lanczos-3 keeps it between 1.00 and 1.02. The bilinear damping depends on the
  sub-pixel phase, so it changes from one cell to the next and from one UTM zone to the other: it
  imprints a pattern on the HEALPix map that is not in the scene.
- **Inputs for machine-learning models.** In a study comparing foundation-model embeddings of
  Sentinel-2 scenes sampled onto UTM-aligned and HEALPix patches, sampling the 10 m UTM tiles with a
  Lanczos-3 kernel instead of bilinear removed the bilinear phase artefact and gave the most
  consistent embeddings across UTM zones: cross-zone retrieval of a one-stage true-north patch went
  from 82–99 % (bilinear) to 97.7–100 % (Lanczos-3).
- **Not** for categorical data (use {class}`~healpix_resample.CategoricalResampler`), nor to go to
  cells much larger than the pixels: like bilinear, it takes the value at the cell centre, so a
  coarse level aliases. Use a conservative resampler, or Lanczos at a fine level followed by block
  means, there.
- Fields that are smooth at the pixel scale (wavelengths of tens of pixels) gain nothing: both kernels
  are then accurate to a few thousandths of the amplitude, and
  {class}`~healpix_resample.GridBilinearResampler` (lon/lat grids) is cheaper.

## The kernel

```text
L(t) = sinc(t) sinc(t / a)   for |t| < a,   0 otherwise
value = sum_{k, l} wy_k wx_l f[row_k, col_l]
```

over the `2a x 2a` pixels around the cell centre (36 for `a = 3`, 16 for `a = 2`). Each 1-D weight
vector is normalised to sum to one, so:

- the value is **exact at pixel centres** (`L(0) = 1`, `L(n) = 0` at the other integers);
- a **constant** field is reproduced exactly;
- a **linear** field is reproduced to at most 2 % (`a = 3`; 3.2 % for `a = 2`) of its change over one
  pixel. The normalised Lanczos weights have a small first moment; this is the usual Lanczos
  behaviour, not a bug, and it is negligible next to the texture Lanczos preserves.

The kernel is signed: next to a sharp edge (a coastline in a reflectance band, a cloud edge) the result
overshoots by up to about 12 % of the step (9 % for `a = 2`). Use `clip`, e.g. `clip=(0.0, None)` for reflectances or
`clip=("input", "input")` to stay within the input range.

All the weights are computed once, in the constructor, into a sparse `(N, K)` matrix `M` with `(2a)^2`
entries per cell, so `resample()` is one sparse matmul, batched over bands and on CPU or GPU.

## Building the operator

### From a rasterio dataset (Sentinel-2 tile)

```python
import rasterio
import torch
from healpix_resample import LanczosResampler

with rasterio.open("T31TCJ_20240704T104629_B04_10m.jp2") as src:
    img = src.read(1).astype("float32")              # (H, W)
    op = LanczosResampler(
        level=19,                    # cells of ~12 m for 10 m pixels
        transform=src.transform,     # affine.Affine, pixel-corner convention
        shape=img.shape,
        crs=src.crs.to_epsg(),       # EPSG:32631
        a=3,
        dtype=torch.float32,
    )

res = op.resample(img)               # res.cell_ids, res.cell_data (K,)
```

`transform` can also be given as its 6 coefficients `(a, b, c, d, e, f)` in rasterio order
(`x = a col + b row + c`, `y = d col + e row + f`, at the pixel corner). Rotated rasters are
supported. Several bands of the same grid are resampled together: `op.resample(bands)` with `bands`
of shape `(B, H, W)` (or `(B, N)`) returns `cell_data` of shape `(B, K)`.

### Other geometries

```python
# a UTMGrid (regular pixel-centre axes x, y and a CRS)
op = LanczosResampler.from_utm_grid(grid, level=19)

# a regular lon/lat grid: its 1-D axes (no CRS, pyproj not needed)
op = LanczosResampler(lon_axis, lat_axis, level=15)        # values (lat.size, lon.size)

# per-pixel lon/lat (H, W) of a raster that is regular in `crs`
op = LanczosResampler(lon2d, lat2d, level=19, crs=32631)
```

With per-pixel coordinates, the affine transform of the raster in `crs` (in lon/lat when `crs` is
None) is fitted and checked: if the pixels are not regular in that CRS to a thousandth of a pixel the
constructor raises, asking for the right CRS or the transform.

The values are always the raster as stored: row 0 first (the first row of the transform, or the first
latitude of the axis given), `(H, W)` or flattened in C order.

## Missing pixels and raster edges

`renormalize` chooses what happens when the `2a x 2a` footprint of a cell is incomplete: a NaN pixel,
or pixels beyond the edge of the raster.

| `renormalize` | footprint touches a NaN or leaves the raster | default output cells |
|---|---|---|
| `False` (default) | the cell is NaN; the other cells use the full kernel, so their values do not depend on the mask | the cells whose footprint lies inside the raster |
| `True` | the weights are renormalised over the valid pixels; the cell is NaN only when they sum to less than `min_weight` (default 0.5) | the cells whose centre lies inside the raster |

The strict default leaves a rim of NaN of about `a` pixels around masked areas (clouds, nodata) and
removes `a` pixels at the raster edges; the overlap between neighbouring tiles (about 10 km for Sentinel-2)
covers the edges when the tiles are mosaicked. `renormalize=True` fills them, with a less accurate kernel there.
`min_weight=1.0` keeps only the cells whose missing pixels all have zero weight.

The output cells can be imposed with `out_cell_ids`; requested cells that the kernel cannot fill are
NaN. `op.complete` tells which cells have a complete footprint, and `op.pixel_coords` gives the
fractional `(col, row)` of every cell centre in the raster.

## Parameters

- **`lon_deg, lat_deg`**: 1-D axes of a lon/lat grid, or 2-D per-pixel coordinates (degrees, WGS84).
- **`level`**: HEALPix level of the output; meant for cells not larger than the pixels.
- **`crs`, `transform`, `shape`**: the raster in a projected CRS (`pyproj`, from the `utm` extra).
- **`a`**: Lanczos order, 3 (default) or 2.
- **`out_cell_ids`, `nest`, `ellipsoid`**: as for the other resamplers. The latitudes of the cell
  centres are converted to `crs` as WGS84 geodetic latitudes.
- **`renormalize`, `min_weight`**: see above.
- **`device`, `dtype`, `verbose`**: as for the other resamplers.

`resample(values, clip=None)` returns a {class}`~healpix_resample.base.ResampleResults` with
`cell_ids` and `cell_data`, plus `n_clipped_low` / `n_clipped_high` when `clip` is set.

## Limits

- Regular rasters only. Scattered samples go to the other resamplers (Clough-Tocher, PSF).
- A lon/lat grid that wraps around the globe is not treated as periodic: cells within `a` pixels of
  the seam are incomplete.
- The operator holds `(2a)^2` entries per cell: a whole Sentinel-2 tile at level 19 (about 10^8
  cells) does not fit in memory at once; build one operator per chunk of cells with `out_cell_ids`
  (see the parent-cell subsetting page).

# Issue #114: replay of Pangeo-FISH PR #277

## Sources and scope

- [Original report and plot](https://github.com/GRID4EARTH/healpix-resample/issues/114).
- [Pangeo-FISH PR #277](https://github.com/pangeo-fish/pangeo-fish/pull/277),
  pinned at `611bcfab0b4596d8f7b35c9c17148d58607bed43`.
- The complete demo selects public tag A19124, longitude [-7, 5], latitude
  [47, 55], sphere geometry and level 11. Its tide path uses a public TPXO9
  NetCDF file, so reconstructing this part does not require Copernicus access.
- The exact `regrid_dataset_hpresample` workaround quoted in #114 is present:
  CT on ocean samples, bilinear gap fallback, negative replacement and zeroing.
  This investigation measures CT **before** those negative-value workarounds.

This is a reconstructed run using the pinned helper functions and public files,
not the reporter's frozen failing store or exact historical package environment.
The original plot's isolated point near longitude 144 degrees and its exact
amplitude have not been reproduced. Keep #114 open.

## What the apparent meridian bands mean

The original screenshot plots output longitudes on a 0-to-360-degree axis.
The regional domain [-7, 5] therefore occupies [353, 360) and [0, 5], compressed
into two thin bands at opposite ends of that axis. Replotting the **same values**
in [-180, 180) reveals negative coastal values distributed across the region;
the wrapped appearance does not establish a triangle discontinuity at zero.

The reconstructed raw float32 daily output, restricted with the wrapper's 0.5
ocean-mask threshold, has 571 cells with a negative daily minimum (570 below
-1e-8), out of 35,534 aligned ocean cells. Their longitudes span approximately
-6.955 to 4.949 degrees. Only 15 of those materially negative cells lie within
0.15 degrees of zero, among 714 ocean cells in that interval. The most negative
daily ocean value is approximately -3.675e-5. These are measurements of the
baseline replay; they are not a claim that the original screenshot is identical.

Signed/unsigned input longitudes give exactly identical IDs, raw values and NaN
masks on the reconstructed geometry after #144. Its 208 triangles crossing zero
have a maximum geodesic edge of about 701 km, not a 359-degree world-spanning
edge. Some triangles bridge large masked land gaps; hull membership does not
make an ocean-domain triangulation respect coastlines.

Longitude wrapping is a display convention. For example, -181 and 179 degrees
are the same location; no source duplication is needed. A regional plot near
the antimeridian can use a continuous interval such as [179, 181]. None of this
turns a local planar interpolator into a global spherical interpolator. CT
already uses XYZ followed by a regional gnomonic projection, not raw-longitude
Delaunay triangles; its existing hemisphere restrictions remain in force.

## A separate numerical defect reproduced on these inputs

The barycentric helper used Gram normal equations:
`det = dot(v0,v0)*dot(v1,v1) - dot(v0,v1)**2`. This squares the conditioning and
can cancel a representable thin triangle's area to zero. The tiny denominator
floor then permits enormous/nonfinite interpolation weights.

Use the direct signed 2-D determinant and Cramer's rule instead. Preserve the
denominator's orientation when applying the existing tiny floor. This changes
neither triangulation, projection, gradient estimation, defaults nor clipping.
It also applies to the reverse operator, which shares the helper. Exactly
degenerate or unresolved triangles still have no accuracy guarantee.

On 259 reconstructed hourly fields (70 tide hours), 42,240 ocean input samples
and 43,008 retained raw CT cells, using the baseline float64 operator as a
precision control:

| Explicit float32 solve | Baseline | Direct determinant |
| --- | ---: | ---: |
| Nonfinite output values | 15,281 | 0 |
| Maximum absolute difference from baseline float64 | 5.215e-3 | 1.935e-6 |
| RMSE against baseline float64 over finite comparisons | 4.065e-6 | 1.546e-9 |

The baseline error summaries omit nonfinite comparisons; their count is reported
separately. Float64 is a precision control, not a scientific ground truth.
**CT defaults to float64**, so the explicit float32 defect must not be presented
as the proven cause of the original report. Negative outputs also occur in
float64: cubic interpolation is not positivity-preserving. Explicit
`clip=(0, None)` eliminates finite negative values when the variable requires
nonnegativity, but must not be applied indiscriminately to signed temperature
differences. The default remains `clip=None`.

## Regression and validation

Eight deterministic, data-independent tests recover known barycentric weights
and an independent affine-field value on exactly representable thin triangles.
They cover float32/64, both windings, and interior/exterior queries. All eight
fail on main `9f97b294861ee72567461c4144912c687b136e69` before the correction.
After correction, all eight and the existing CT suite pass: 199 tests, including
continuity, affine exactness, reverse interpolation, longitude invariance and
optional clipping. Full-suite and CI results belong in the PR.

The real-data replay also checks exact longitude-convention invariance and
that explicit clipping equals `maximum(raw, 0)`, preserving missing values.
No raw third-party data or copied model arrays are committed.

## Reproduce

In a checkout of this PR, install optional analysis dependencies `xarray pandas
h5netcdf h5py tqdm`. Use the usual package runtime environment with one Torch
thread. Check out Pangeo-FISH at the pinned commit above and download these
public files into a separate working directory:

| Local filename | URL | SHA-256 |
| --- | --- | --- |
| `tide.nc` | https://data-taos.ifremer.fr/demo/database/Subset_NS_EC_forTMD30_21_2_2025.nc | `b6e0e21ee340050c60f1e735346b7684eff2545a589f25689c278f08295bcd76` |
| `dst.csv` | https://data-taos.ifremer.fr/demo/tag/tag/A19124/dst.csv | `526e63cda0d503c83627f989642a30c88061fefcd872563936bbc4ad9ab0c2c6` |
| `tagging_events.csv` | https://data-taos.ifremer.fr/demo/tag/tag/A19124/tagging_events.csv | `e2ec4b3a084b72e4e0b721e6ecdad1d92706b9a46f1a5e7903b983ca3c17eaae` |

```bash
PYTHONPATH=. python planning/reviews/reproduce_issue_114_pangeo.py \
  --pangeo-tide-source /path/to/pangeo-fish/pangeo_fish/tide.py \
  --data-dir /path/to/public-inputs --output tide-report.json
```

The script loads only the named numerical helpers from that source. Review and
pin the supplied source before execution. It records input hashes and replays
both dtypes without clipping or negative replacement. To compare with baseline,
copy the script outside the checkout and run it against the baseline package.
The committed JSON contains the corrected run's measurements.

This draft fixes the reproduced numerical defect; it does not claim to remove
ordinary cubic overshoot or fully explain every feature of the original image.
Do not merge or close #114 as part of this investigation.

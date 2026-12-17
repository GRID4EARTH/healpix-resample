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

# Along-track data with `ScanResampler`

Many instruments do not image a surface: they measure **one sample after the other along a line**.
A nadir altimeter gives one sea-surface height every few hundred metres under the satellite; a
cloud radar or a lidar (EarthCARE CPR and ATLID, CloudSat, CALIPSO) gives one vertical profile every
few hundred metres; a ship, a buoy or an aircraft gives one value per position along its route.

To compare such a track with a gridded product (a model, an image, another satellite) on a HEALPix
grid, the track itself has to be put on the grid. `ScanResampler` does exactly that:

- **input**: the samples in the order they were taken (longitude, latitude, value, optionally the
  time of each sample, and for profiles one value per height level);
- **output**: the HEALPix cells the track crosses, **in the order the track crosses them**, one value
  (or one profile) per cell, plus a quality flag and a fit residual for each cell;
- **guarantee**: reading the map back at the sample positions returns the samples, and the cells
  between two samples are filled along the line, not around it.

This tutorial builds a synthetic track, shows what `ScanResampler` returns, and why the 2-D
resamplers are the wrong tool for a line. The {doc}`user guide page <../user-guide/regrid_to_healpix_scan>`
gives the model and all the parameters.

## A synthetic track

400 samples every 300 m along a great circle near the equator (a 120 km track), carrying a smooth
signal plus a step (think of a cloud between 60 and 75 km), with a little noise. Like a real
instrument, the record is imperfect: one sample is dropped, six consecutive samples are lost (a data
gap), and one sample has no value.

```{code-cell} python
import contextlib
import io
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from healpix_geo import nested
from healpix_resample import ScanResampler, BilinearResampler

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")

R = 6371008.8  # mean Earth radius (m), only to build the synthetic track


def great_circle(n, step_m, lon0=10.0, lat0=0.2, heading=30.0):
    """n points every step_m metres from (lon0, lat0) along a great circle."""
    d = np.arange(n) * step_m / R
    az, la0, lo0 = np.radians(heading), np.radians(lat0), np.radians(lon0)
    lat = np.arcsin(np.sin(la0) * np.cos(d) + np.cos(la0) * np.sin(d) * np.cos(az))
    lon = lo0 + np.arctan2(np.sin(az) * np.sin(d) * np.cos(la0),
                           np.cos(d) - np.sin(la0) * np.sin(lat))
    return np.degrees(lon), np.degrees(lat), d * R


n, step = 400, 300.0
lon_all, lat_all, s_all = great_circle(n, step)          # s: along-track distance (m)
rng = np.random.default_rng(0)
truth = (np.sin(2 * np.pi * s_all / 15e3) + 0.5 * np.sin(2 * np.pi * s_all / 4e3)
         + 1.5 * ((s_all > 60e3) & (s_all < 75e3)))
time_all = np.arange(n) * 0.04                            # one sample every 0.04 s

keep = np.ones(n, dtype=bool)
keep[150] = False         # one dropped sample
keep[300:306] = False     # a gap of six samples
lon, lat, s, t = lon_all[keep], lat_all[keep], s_all[keep], time_all[keep]
values = truth[keep] + 0.05 * rng.standard_normal(keep.sum())
values[50] = np.nan       # a sample without value
print(f"{values.size} samples, spacing {step:.0f} m")
```

## Resampling the track

The only required inputs are the positions. `level="auto"` (the default) picks cells a quarter to a
half of the sample spacing, here level 16 (~100 m cells for 300 m spacing), so that the map keeps
all the along-track signal. `time=` lets the resampler cut the track where samples are missing: one
dropped sample is bridged, a longer gap starts a new **run**, and nothing is interpolated across it.

```{code-cell} python
op = ScanResampler(lon, lat, time=t)
res = op.resample(values)

print(f"level {op.level}, {op.K} cells crossed, {op.n_runs} runs")
print("cell_ids  :", res.cell_ids[:5], "...")           # in the order the track crosses them
print("cell_data :", np.round(res.cell_data[:5], 3), "...")

back = op.at_samples(res.cell_data)                     # the map read back at the samples
ok = np.isfinite(values)
print(f"max |map at samples - samples| = {np.max(np.abs(back[ok] - values[ok])):.1e}")
```

There are about four cells per sample: most cells contain no sample at all and get their value
from the line between the two samples around them. The map read back at the samples gives the
samples again.

## What the cells look like

Zoom on 4 km of track. On the left, the cells returned by `ScanResampler`, coloured by their value,
with the samples on top: an unbroken chain of cells following the line. On the right, the same
samples and the same level with `BilinearResampler`, which treats them as a 2-D cloud of points:
only the cells next to a sample get a value, a third of the cells the track crosses stay empty,
and some cells the track does not cross get one (counted below).

```{code-cell} python
with contextlib.redirect_stdout(io.StringIO()):   # keep the build log of the 2-D operator quiet
    ref = BilinearResampler(lon_deg=lon[ok], lat_deg=lat[ok], level=op.level)
    res2 = ref.resample(values[ok])
cells2, data2 = np.asarray(res2.cell_ids), np.asarray(res2.cell_data)

on_path = np.isin(op.cell_ids, cells2).sum()
off_path = np.setdiff1d(cells2, op.cell_ids).size
print(f"BilinearResampler: {op.K - on_path} of the {op.K} track cells missing, "
      f"{off_path} cells off the track")


def draw(ax, cells, data, title):
    vlon, vlat = nested.vertices(cells, op.level, ellipsoid="WGS84")
    pc = PolyCollection(np.stack([vlon, vlat], axis=-1), array=data, cmap="viridis",
                        edgecolor="0.3", linewidth=0.3)
    pc.set_clim(-1.5, 3.0)
    ax.add_collection(pc)
    sel = (s > 20e3) & (s < 24e3)
    ax.scatter(lon[sel], lat[sel], c=values[sel], cmap="viridis", vmin=-1.5, vmax=3.0,
               edgecolor="k", s=40, zorder=3)
    ax.set_xlim(lon[sel].min() - 0.004, lon[sel].max() + 0.004)
    ax.set_ylim(lat[sel].min() - 0.004, lat[sel].max() + 0.004)
    ax.set_aspect(1 / np.cos(np.radians(lat[sel].mean())))
    ax.set_title(title)
    ax.set_xlabel("longitude (°)")
    return pc


fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
pc = draw(axes[0], op.cell_ids, res.cell_data, "ScanResampler")
draw(axes[1], cells2, data2, "BilinearResampler (2-D)")
axes[0].set_ylabel("latitude (°)")
fig.colorbar(pc, ax=axes, shrink=0.8, label="value")
plt.show()
```

## Along the track

The same result as a function of the distance along the track. Each cell is placed at the
along-track position of its centre. The cells follow the samples, including the sharp edges of the
step; the dropped sample at 45 km is bridged, and the 2.1 km gap at 90 km separates two runs:
nothing is invented inside it.

```{code-cell} python
# along-track position of each cell centre: nearest point of a densely sampled track
dlon, dlat, ds = great_circle(13000, 10.0)
clon, clat = nested.healpix_to_lonlat(op.cell_ids, op.level, ellipsoid="WGS84")
dx = (clon[:, None] - dlon[None, ::10]) * np.cos(np.radians(clat[:, None]))
cpos = ds[::10][np.argmin(dx**2 + (clat[:, None] - dlat[None, ::10]) ** 2, axis=1)]

fig, ax = plt.subplots(figsize=(10, 3.5))
o = np.argsort(cpos)
ax.plot(s_all / 1e3, truth, color="0.6", lw=1, label="truth")
ax.plot(cpos[o] / 1e3, res.cell_data[o], ".", ms=3, color="C1", label="cells (ScanResampler)")
ax.plot(s / 1e3, values, "o", ms=3, mfc="none", color="C0", label="samples")
ax.axvspan(s_all[299] / 1e3, s_all[306] / 1e3, color="C3", alpha=0.15, label="gap: new run")
ax.set_xlabel("distance along track (km)")
ax.set_ylabel("value")
ax.legend(ncols=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
plt.show()
```

## Quality of each cell

Each cell carries a bit field telling where its value comes from, and the rms residual of the fit
over the samples it contains:

```{code-cell} python
from healpix_resample.scan import (QUALITY_INTERPOLATED, QUALITY_FLAGGED_LEFT_OUT,
                                   QUALITY_LARGE_RESIDUAL, QUALITY_RUN_EDGE, QUALITY_NO_VALUE)

for name, bit in [("value from the line around it (no sample inside)", QUALITY_INTERPOLATED),
                  ("contains a sample left out (NaN or weight 0)", QUALITY_FLAGGED_LEFT_OUT),
                  ("departs from a sample by more than 5 noise", QUALITY_LARGE_RESIDUAL),
                  ("first or last cell of a run", QUALITY_RUN_EDGE),
                  ("no value (NaN)", QUALITY_NO_VALUE)]:
    print(f"{np.count_nonzero(res.quality & bit):5d} cells: {name}")
```

## Profiles: a radar or lidar curtain

A cloud radar gives a whole vertical profile at each position. Pass values of shape `(N, L)`: the
`L` levels are fitted with the same operator in one batched solve, and `cell_data` has shape
`(L, K)`, a curtain on the HEALPix cells crossed by the track. A level with no data over part of
the track (here, below the surface) is NaN there only.

```{code-cell} python
z = np.linspace(0, 15, 60)                                    # height (km), 60 levels
ground = 0.5 + 0.4 * np.sin(2 * np.pi * s / 40e3)             # terrain height (km)
cloud = np.exp(-((z[None, :] - (6 + 2 * np.sin(2 * np.pi * s[:, None] / 30e3))) / 1.2) ** 2)
cloud *= ((s[:, None] > 30e3) & (s[:, None] < 95e3))
curtain = 10 * np.log10(cloud + 1e-3) + rng.normal(0, 0.5, cloud.shape)   # "dBZ"
curtain[z[None, :] < ground[:, None]] = np.nan                # below the surface: no data

prof = op.resample(curtain)
print("input", curtain.shape, "-> cell_data", prof.cell_data.shape)

fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
kw = dict(shading="auto", vmin=-30, vmax=1, cmap="magma")
axes[0].pcolormesh(s / 1e3, z, curtain.T, **kw)
axes[0].set_title(f"input: {curtain.shape[0]} profiles")
m = axes[1].pcolormesh(cpos[o] / 1e3, z, prof.cell_data[:, o], **kw)
axes[1].set_title(f"ScanResampler: {op.K} HEALPix cells")
for a in axes:
    a.set_ylabel("height (km)")
axes[1].set_xlabel("distance along track (km)")
fig.colorbar(m, ax=axes, label="dBZ")
plt.show()
```

## Classes along the track

A cloud mask or a target classification must not be averaged: `resample_categorical` gives each
cell the class of the nearest valid sample of its run, measured along the track, and the distance
to that sample.

```{code-cell} python
labels = np.where((s > 60e3) & (s < 75e3), 2, np.where(values > 0.5, 1, 0))
cat = op.resample_categorical(labels)
print("classes:", np.unique(cat.cell_data), " max distance to the chosen sample:",
      f"{np.nanmax(cat.distance_m):.0f} m")
```

## Real data: EarthCARE CPR and ATLID

The notebook `notebooks/scan_earthcare_cpr_atlid.ipynb` of the repository runs `ScanResampler` on
one EarthCARE orbit frame (CPR cloud radar and ATLID lidar, level 1B, from ESA MAAP; the data are
not redistributed, the notebook explains how to fetch them). With the defaults, the CPR frame
(one profile every ~500 m) goes to level 15 and the ATLID frame (~290 m) to level 16, each as one
run; the map read back at the samples departs from them by 3e-6 to 5e-5 of their standard
deviation. The notebook writes the result as an xdggs-compatible Zarr store that Gridlook can
display.

## Going further

- The {doc}`user guide page <../user-guide/regrid_to_healpix_scan>`: the model, the parameters
  (`runs=`, `gap_factor`, `jump_factor`, `weights=`, `robust="huber"`), the Rust and GPU backends.
- `python -m healpix_resample.diagnostics.track --synthetic out.png`: spectra and histograms of the
  difference between the samples and the map along the track.

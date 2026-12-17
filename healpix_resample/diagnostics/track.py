"""Along-track diagnostics of a conversion to HEALPix.

Compare the input samples of a track with the map read back at the same
samples (``ScanResampler.at_samples``):

- :func:`along_track_spectrum`: power spectrum along the track, averaged over
  runs and binned in log wavenumber;
- :func:`track_spectra`: the spectra of the input, of the map and of their
  difference;
- :func:`difference_histogram`: log-spaced histogram of ``|map - input|``;
- :func:`ks_test`: two-sample Kolmogorov-Smirnov test of the two value
  distributions;
- :func:`track_figure`: the three panels with matplotlib (optional
  dependency).

``python -m healpix_resample.diagnostics.track --synthetic out.png`` draws
the figure for a synthetic track.
"""

from __future__ import annotations

import argparse
from typing import Optional

import numpy as np

__all__ = [
    "along_track_spectrum",
    "track_spectra",
    "difference_histogram",
    "ks_test",
    "track_figure",
]


def _runs(n, run_id, abscissa_m):
    """Index arrays of the runs: consecutive samples with the same run id."""
    if run_id is None:
        run_id = np.zeros(n, dtype=np.int64)
    run_id = np.asarray(run_id)
    valid = run_id >= 0
    if abscissa_m is not None:
        valid &= np.isfinite(abscissa_m)
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(run_id[idx]) != 0) + 1
    return np.split(idx, cut)


def along_track_spectrum(
    values,
    abscissa_m=None,
    run_id=None,
    ok=None,
    spacing_m: Optional[float] = None,
    min_run: int = 64,
    n_bins: int = 30,
    interpolate_flagged: bool = True,
):
    """Power spectrum of a track, averaged over runs, in log-wavenumber bins.

    Each run longer than ``min_run`` samples is resampled on its median
    spacing, linearly detrended, windowed (Hann) and Fourier transformed.
    Samples not ``ok`` (flagged, NaN) are interpolated along the track first
    (``interpolate_flagged``) or the run is cut there.

    Parameters
    ----------
    values : (N,) array
    abscissa_m : (N,) array, optional
        Along-track distance; default the sample index times ``spacing_m``
        (1 m if not given).
    run_id : (N,) int array, optional
        Run of each sample (-1: unusable), as ``ScanResampler.run_id``.
    ok : (N,) bool array, optional
        Usable samples; default the finite ones.

    Returns
    -------
    k : (n,) array
        Bin centres, cycles per metre.
    psd : (n,) array
        Mean power spectral density in each bin (value² · m), NaN in
        empty bins.
    """
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    ok = np.isfinite(v) if ok is None else (np.asarray(ok, bool) & np.isfinite(v))
    if abscissa_m is None:
        abscissa_m = np.arange(n) * (1.0 if spacing_m is None else float(spacing_m))
    x = np.asarray(abscissa_m, dtype=np.float64)
    ks, ps = [], []
    for r in _runs(n, run_id, x):
        pieces = [r[ok[r]]] if interpolate_flagged else np.split(r, np.flatnonzero(~ok[r]))
        for p in pieces:
            p = p[ok[p]]
            if p.size < min_run:
                continue
            xp = x[p]
            order = np.argsort(xp)
            xp, vp = xp[order], v[p][order]
            dx = spacing_m if spacing_m is not None else float(np.median(np.diff(xp)))
            if not dx > 0:
                continue
            m = int((xp[-1] - xp[0]) / dx) + 1
            if m < min_run:
                continue
            grid = xp[0] + np.arange(m) * dx
            y = np.interp(grid, xp, vp)
            t = np.arange(m)
            y = y - np.polyval(np.polyfit(t, y, 1), t)
            win = np.hanning(m)
            f = np.fft.rfft(y * win)
            psd = (np.abs(f) ** 2) * dx / np.sum(win**2)
            psd[1:-1] *= 2.0
            k = np.fft.rfftfreq(m, dx)
            ks.append(k[1:])
            ps.append(psd[1:])
    if not ks:
        return np.array([]), np.array([])
    kall, pall = np.concatenate(ks), np.concatenate(ps)
    edges = np.geomspace(kall.min(), kall.max() * (1 + 1e-12), n_bins + 1)
    b = np.clip(np.searchsorted(edges, kall, side="right") - 1, 0, n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins)
    tot = np.bincount(b, weights=pall, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        psd = tot / cnt
    k = np.sqrt(edges[:-1] * edges[1:])
    return k, psd


def track_spectra(values, map_at_samples, abscissa_m=None, run_id=None, ok=None, **kwargs):
    """Spectra of the input (flagged samples interpolated, and raw), of the
    map read back at the samples, and of their difference.

    Returns a dict of ``k`` and the four spectra ``input``, ``input_raw``,
    ``map``, ``difference``, on the same bins.
    """
    v = np.asarray(values, dtype=np.float64)
    mp = np.asarray(map_at_samples, dtype=np.float64)
    ok = np.isfinite(v) if ok is None else (np.asarray(ok, bool) & np.isfinite(v))
    ok_map = ok & np.isfinite(mp)
    common = dict(abscissa_m=abscissa_m, run_id=run_id, **kwargs)
    k, s_in = along_track_spectrum(v, ok=ok_map, **common)
    _, s_raw = along_track_spectrum(np.where(np.isfinite(v), v, 0.0), ok=np.isfinite(v) & ok_map, interpolate_flagged=False, **common)
    _, s_map = along_track_spectrum(mp, ok=ok_map, **common)
    _, s_diff = along_track_spectrum(mp - v, ok=ok_map, **common)
    n = k.size
    pad = lambda s: s if s.size == n else np.full(n, np.nan)  # noqa: E731
    return {"k": k, "input": s_in, "input_raw": pad(s_raw), "map": pad(s_map), "difference": pad(s_diff)}


def difference_histogram(values, map_at_samples, ok=None, bins: int = 60, floor: Optional[float] = None):
    """Histogram of ``|map - input|`` in log-spaced bins.

    Returns ``edges`` (bins + 1,), ``counts`` (bins,) and the number of exact
    zeros (or values below ``floor``), which a log axis cannot show.
    """
    v = np.asarray(values, dtype=np.float64)
    mp = np.asarray(map_at_samples, dtype=np.float64)
    ok = np.isfinite(v) if ok is None else (np.asarray(ok, bool) & np.isfinite(v))
    ok &= np.isfinite(mp)
    d = np.abs(mp[ok] - v[ok])
    if floor is None:
        scale = np.nanmax(np.abs(v[ok])) if ok.any() else 1.0
        floor = max(scale, 1e-300) * 1e-16
    small = int(np.sum(d < floor))
    d = d[d >= floor]
    if d.size == 0:
        edges = np.geomspace(floor, floor * 10, bins + 1)
        return edges, np.zeros(bins, dtype=np.int64), small
    lo, hi = d.min(), d.max()
    if hi <= lo:
        hi = lo * 10
    edges = np.geomspace(lo, hi * (1 + 1e-12), bins + 1)
    counts, _ = np.histogram(d, edges)
    return edges, counts, small


def ks_test(values, map_at_samples, ok=None):
    """Two-sample Kolmogorov-Smirnov test of input and map values.

    Returns ``scipy.stats.ks_2samp``'s result (``statistic``, ``pvalue``).
    """
    from scipy.stats import ks_2samp

    v = np.asarray(values, dtype=np.float64)
    mp = np.asarray(map_at_samples, dtype=np.float64)
    ok = np.isfinite(v) if ok is None else (np.asarray(ok, bool) & np.isfinite(v))
    ok &= np.isfinite(mp)
    return ks_2samp(v[ok], mp[ok])


def track_figure(values, map_at_samples, abscissa_m=None, run_id=None, ok=None, title=None, path=None):
    """Three panels: value histograms, log-histogram of differences, spectra.

    Needs matplotlib. Saves to ``path`` when given; returns the figure.
    """
    import matplotlib

    if path is not None:
        matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    v = np.asarray(values, dtype=np.float64)
    mp = np.asarray(map_at_samples, dtype=np.float64)
    okv = np.isfinite(v) if ok is None else (np.asarray(ok, bool) & np.isfinite(v))
    okv &= np.isfinite(mp)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    lo, hi = np.nanmin(v[okv]), np.nanmax(v[okv])
    bins = np.linspace(lo, hi, 61) if hi > lo else 60
    ax[0].hist(v[okv], bins=bins, histtype="step", label="input", color="C0")
    ax[0].hist(mp[okv], bins=bins, histtype="step", label="map at samples", color="C1", linestyle="--")
    ks = ks_test(v, mp, okv)
    ax[0].set_title(f"values (KS {ks.statistic:.3g}, p {ks.pvalue:.2g})")
    ax[0].set_xlabel("value")
    ax[0].set_ylabel("samples")
    ax[0].legend()

    edges, counts, small = difference_histogram(v, mp, okv)
    ax[1].stairs(counts, edges, color="C2")
    ax[1].set_xscale("log")
    ax[1].set_title(f"|map - input| ({small} below 1e-16 x max)")
    ax[1].set_xlabel("|map - input|")
    ax[1].set_ylabel("samples")

    sp = track_spectra(v, mp, abscissa_m, run_id, okv)
    k = sp["k"]
    if k.size:
        for key, style in (("input", "-"), ("input_raw", ":"), ("map", "--"), ("difference", "-")):
            y = sp[key]
            good = np.isfinite(y) & (y > 0)
            if good.any():
                ax[2].loglog(k[good], y[good], style, label=key.replace("_", " "))
    ax[2].set_title("along-track spectra")
    ax[2].set_xlabel("wavenumber (cycles / m)")
    ax[2].set_ylabel("PSD (value² m)")
    ax[2].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=110)
    return fig


def synthetic_case(n: int = 4000, spacing_m: float = 300.0, level: int = 16):
    """A smooth signal on a great circle, converted with ScanResampler.

    Returns ``values``, ``map_at_samples``, ``abscissa_m``, ``run_id``.
    """
    from healpix_resample.scan import EARTH_RADIUS_M, ScanResampler

    d = np.arange(n) * spacing_m / EARTH_RADIUS_M
    az, la0, lo0 = np.radians(45.0), np.radians(0.2), np.radians(10.0)
    lat = np.arcsin(np.sin(la0) * np.cos(d) + np.cos(la0) * np.sin(d) * np.cos(az))
    lon = lo0 + np.arctan2(np.sin(az) * np.sin(d) * np.cos(la0), np.cos(d) - np.sin(la0) * np.sin(lat))
    a = np.arange(n) * spacing_m
    values = np.sin(2 * np.pi * a / 20e3) + 0.5 * np.sin(2 * np.pi * a / 7e3)
    op = ScanResampler(np.degrees(lon), np.degrees(lat), level=level)
    res = op.resample(values)
    return values, op.at_samples(res.cell_data), op.abscissa_m, op.run_id


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m healpix_resample.diagnostics.track", description=__doc__.split("\n\n")[0])
    p.add_argument("--synthetic", metavar="OUT.png", required=True, help="draw the figure of a synthetic track")
    args = p.parse_args(argv)
    v, mp, x, run = synthetic_case()
    sp = track_spectra(v, mp, x, run)
    good = np.isfinite(sp["input"]) & np.isfinite(sp["difference"]) & (sp["input"] > 0)
    ratio = float(np.nanmax(sp["difference"][good] / sp["input"][good])) if good.any() else float("nan")
    track_figure(v, mp, x, run, title="synthetic track, level 16, 300 m spacing", path=args.synthetic)
    print(f"wrote {args.synthetic}; max (map - input) / input spectrum ratio: {ratio:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

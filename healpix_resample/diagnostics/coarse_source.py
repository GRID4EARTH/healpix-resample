"""PSF fit when the source is coarser than the target (#153).

Run with ``python -m healpix_resample.diagnostics.coarse_source``.

Builds a reduced Gaussian grid like ERA5's N320 (Gauss-Legendre latitudes,
ring lengths about proportional to the cosine of the latitude, so about
1 % more points than ECMWF's 542 080) and fits it to a HEALPix level with
several damping values. Writes, for each test field and setting, the
iterations, the error at the cell centres against the analytic field, and the
output range. Not run in CI: about one minute on a CPU at level 8.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import healpix_geo
import numpy as np
import torch

from healpix_resample import PSFResampler
from healpix_resample.psf import PSFConvergenceWarning, UnderdeterminedPSFWarning


def reduced_gaussian_grid(n: int = 320):
    """Longitudes and latitudes (degrees) of a reduced Gaussian grid with
    ``2 n`` rings and ``4 n`` points on the rings next to the equator. The
    ring lengths are approximations (products of 2, 3 and 5 near
    ``4 n cos(lat)``), not ECMWF's table."""
    def smooth(m: int) -> int:
        while True:
            k = m
            for p in (2, 3, 5):
                while k % p == 0:
                    k //= p
            if k == 1:
                return m
            m += 1

    x, _ = np.polynomial.legendre.leggauss(2 * n)
    lats = np.degrees(np.arcsin(x))[::-1]
    lons, lat_all = [], []
    for lat in lats:
        m = min(4 * n, max(18, smooth(int(np.ceil(4 * n * np.cos(np.radians(lat)) * 1.045)))))
        lons.append(np.arange(m) * 360.0 / m)
        lat_all.append(np.full(m, lat))
    return np.concatenate(lons), np.concatenate(lat_all)


def _xyz(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def test_fields(seed: int = 0):
    """Sums of six random spherical waves of degree 60 and 400 (rms 1), and
    a 0/1 field of three caps of 20 degrees (like an ice edge)."""
    def waves(degree):
        rng = np.random.default_rng(seed)
        axes = rng.normal(size=(6, 3))
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        phases = rng.uniform(0, 2 * np.pi, 6)
        return lambda X: sum(np.cos(degree * np.arccos(np.clip(X @ a, -1, 1)) + p)
                             for a, p in zip(axes, phases)) / np.sqrt(3)

    caps = np.array([[1, 0, 0], [0, .6, .8], [-.5, -.5, .707]])
    caps /= np.linalg.norm(caps, axis=1)[:, None]
    step = lambda X: (np.max(X @ caps.T, axis=1) > np.cos(np.radians(20))).astype(float)
    return {"degree_60": waves(60), "degree_400": waves(400), "step": step}


def run(level: int = 8, n: int = 320, lams=(0.0, 0.03, 0.1), max_iter: int = 100, tol: float = 1e-6):
    lon, lat = reduced_gaussian_grid(n)
    t0 = time.perf_counter()
    op = PSFResampler(lon, lat, level=level, verbose=False)
    build_s = time.perf_counter() - t0
    clon, clat = healpix_geo.nested.healpix_to_lonlat(
        np.asarray(op.cell_ids).astype(np.uint64), level, ellipsoid=op.ellipsoid)
    xs, xc = _xyz(lon, lat), _xyz(np.asarray(clon), np.asarray(clat))
    rows = []
    for name, field in test_fields().items():
        values, truth = field(xs).astype(np.float32), field(xc)
        settings = [(lam, None) for lam in lams]
        if name == "step":
            settings.append((0.03, (0.0, 1.0)))
        for lam, clip in settings:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t0 = time.perf_counter()
                res = op.resample(values, lam=lam, clip=clip, tol=tol, max_iter=max_iter)
                seconds = time.perf_counter() - t0
            err = np.asarray(res.cell_data, dtype=np.float64) - truth
            rows.append({
                "field": name, "lam": lam, "clip": clip, "iterations": int(res.cg_niters),
                "seconds": round(seconds, 2),
                "rms_error": float(np.sqrt(np.mean(err**2))), "max_error": float(np.abs(err).max()),
                "min": float(np.min(res.cell_data)), "max": float(np.max(res.cell_data)),
                "underdetermined_warning": any(issubclass(w.category, UnderdeterminedPSFWarning) for w in caught),
                "convergence_warning": any(issubclass(w.category, PSFConvergenceWarning) for w in caught),
            })
    return {"samples": int(op.N), "cells": int(op.K), "level": level, "build_seconds": round(build_s, 1),
            "torch": torch.__version__, "results": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", type=int, default=8)
    parser.add_argument("--n", type=int, default=320, help="Gaussian grid number (N320: 320)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = run(level=args.level, n=args.n)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

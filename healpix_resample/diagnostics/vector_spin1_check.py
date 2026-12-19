"""Check the PSF vector mode against spin-1 spherical-harmonic transforms (#152).

Run with ``python -m healpix_resample.diagnostics.vector_spin1_check``.

A wind field is built from random spherical-harmonic coefficients of its
divergent (E) and rotational (B) parts. It is computed exactly on a source
grid (an N320-like reduced Gaussian grid) and at the HEALPix cell centres.
The source values are resampled to the cells with:

- ``vector``: :meth:`PSFResampler.resample_vector` (#148);
- ``two_scalars``: :meth:`PSFResampler.resample` on ``u`` and ``v`` apart;
- ``spin1``: spin-1 analysis on the source grid, synthesis at the cells
  (when the backend can analyse the source grid).

For each method it reports the error against the exact field (overall and
per latitude band) and, from a spin-1 analysis of the result at the cells,
the transfer function and the coherence per degree, for E and B apart.

Backends
--------
``ring_sht``
    healpix-analyse's ``RingSHT`` with the spin-1 methods proposed in
    healpix-analyse#156 (``map2alm_spin(u, v)``, ``alm2map_spin(almE,
    almB)``, east/north components, coefficients in the m-major layout of
    ``HEALPixSHT``). Not available until that issue is implemented:
    :func:`require_ring_spin1` raises ``ImportError`` with that message.
``direct``
    A direct-sum stand-in for small degrees (``lmax`` up to about 16),
    exact by construction, for tests and for checking this script: the E
    and B coefficients are those of the velocity potential and the stream
    function, ``V = ∇χ + k × ∇ψ`` on the unit sphere
    (``u = ∂λχ/cosφ − ∂φψ``, ``v = ∂φχ + ∂λψ/cosφ``), as ``RingSHT``. ``RingSHT`` returns ``sqrt(l(l+1))`` times these coefficients
    (checked: same field to 4e-10 at degree 8); only ratios are reported,
    so the two agree.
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

#: latitude bands (degrees) of the error report
BANDS = (-90, -60, -30, 0, 30, 60, 90)


# ── grids ────────────────────────────────────────────────────────────────────

def reduced_gaussian_grid(n: int = 320):
    """Longitudes and latitudes (degrees) of a reduced Gaussian grid with
    ``2 n`` rings and ``4 n`` points next to the equator; ring lengths are
    products of 2, 3 and 5 near ``4 n cos(lat)``, not ECMWF's table."""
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


def alm_layout(lmax: int):
    """Degree and order of each coefficient, m-major (as ``HEALPixSHT``):
    for m = 0..lmax, l = m..lmax."""
    ls = [l for m in range(lmax + 1) for l in range(m, lmax + 1)]
    ms = [m for m in range(lmax + 1) for _ in range(m, lmax + 1)]
    return np.asarray(ls), np.asarray(ms)


def random_alm(lmax: int, seed: int = 0, slope: float = -3.0):
    """Random complex coefficients of E and B with power ``l**slope``
    (``l >= 1``; m = 0 coefficients are real)."""
    ls, ms = alm_layout(lmax)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(2):
        amp = np.where(ls > 0, np.maximum(ls, 1.0) ** (slope / 2), 0.0)
        a = (rng.normal(size=ls.size) + 1j * rng.normal(size=ls.size)) * amp / np.sqrt(2)
        a[ms == 0] = rng.normal(size=int((ms == 0).sum())) * amp[ms == 0]
        out.append(a)
    return out[0], out[1]


# ── backends ─────────────────────────────────────────────────────────────────

def require_ring_spin1():
    """healpix-analyse's ``RingSHT`` with spin-1 methods, or ImportError."""
    try:
        from healpix_analyse import RingSHT
    except ImportError as exc:
        raise ImportError(
            "the ring_sht backend needs healpix-analyse with RingSHT "
            "and its spin-1 transforms (healpix-analyse PR #160)") from exc
    if not (hasattr(RingSHT, "map2alm_spin") and hasattr(RingSHT, "alm2map_spin")):
        raise ImportError(
            "the installed healpix-analyse has no RingSHT.map2alm_spin / "
            "alm2map_spin (spin-1 transforms on ring grids, healpix-analyse PR #160)")
    return RingSHT


def _numpy(a):
    return a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)


class RingSHTGrid:
    """Spin-1 transforms at given points through ``RingSHT`` (the API
    proposed in healpix-analyse#156)."""

    def __init__(self, lon, lat, lmax: int, n_iter: int = 10):
        RingSHT = require_ring_spin1()
        self.lmax = int(lmax)
        self.n_iter = int(n_iter)   # analysis iterations: n_iter=0 is approximate off the HEALPix grid
        self.sht = RingSHT.from_latlon(np.asarray(lat), np.asarray(lon), self.lmax)

    def synthesis(self, almE, almB):
        u, v = self.sht.alm2map_spin(torch.as_tensor(almE), torch.as_tensor(almB))
        return _numpy(u), _numpy(v)

    def analysis(self, u, v):
        E, B = self.sht.map2alm_spin(torch.as_tensor(u), torch.as_tensor(v), n_iter=self.n_iter)
        return _numpy(E), _numpy(B)


class DirectSpin1Grid:
    """Exact direct-sum stand-in for small ``lmax`` (see the module notes).
    Analysis is a least-squares fit of the coefficients, exact for a
    band-limited field when the points are numerous enough."""

    def __init__(self, lon, lat, lmax: int):
        from scipy.special import sph_harm_y

        self.lmax = int(lmax)
        ls, ms = alm_layout(self.lmax)
        lam = np.radians(np.asarray(lon, dtype=np.float64))[:, None]
        phi = np.radians(np.asarray(lat, dtype=np.float64))[:, None]
        theta = np.pi / 2 - phi
        h = 1e-6
        Y = sph_harm_y(ls[None], ms[None], theta, lam)
        dY_dphi = (sph_harm_y(ls[None], ms[None], theta - h, lam)
                   - sph_harm_y(ls[None], ms[None], theta + h, lam)) / (2 * h)
        dY_dlam = 1j * ms[None] * Y
        weight = np.where(ms == 0, 1.0, 2.0)[None]          # real field: 2 Re for m > 0
        cos = np.cos(phi)
        # u, v = Re(U_E @ E + U_B @ B), Re(V_E @ E + V_B @ B)
        self._U = (weight * dY_dlam / cos, -weight * dY_dphi)
        self._V = (weight * dY_dphi, weight * dY_dlam / cos)
        self._m0 = ms == 0

    def synthesis(self, almE, almB):
        u = np.real(self._U[0] @ almE + self._U[1] @ almB)
        v = np.real(self._V[0] @ almE + self._V[1] @ almB)
        return u, v

    def _real_design(self):
        cols = []
        for k in range(2):
            Uc, Vc = self._U[k], self._V[k]
            # Re(X a) = Re(X) Re(a) - Im(X) Im(a); Im(a) = 0 for m = 0
            cols.append(np.vstack([np.real(Uc), np.real(Vc)]))
            cols.append(-np.vstack([np.imag(Uc), np.imag(Vc)])[:, ~self._m0])
        return np.hstack(cols)

    def analysis(self, u, v):
        A = self._real_design()
        coef, *_ = np.linalg.lstsq(A, np.concatenate([u, v]), rcond=None)
        n, nm = self._m0.size, int((~self._m0).sum())
        out, i = [], 0
        for _ in range(2):
            re = coef[i:i + n]; i += n
            im = np.zeros(n); im[~self._m0] = coef[i:i + nm]; i += nm
            out.append(re + 1j * im)
        return out[0], out[1]


BACKENDS = {"ring_sht": RingSHTGrid, "direct": DirectSpin1Grid}


# ── metrics ──────────────────────────────────────────────────────────────────

def _per_degree(out, true, lmax):
    """Transfer function and coherence per degree. The coefficients are those
    of real fields, stored for m >= 0 only: the power of degree l is
    ``|a_l0|**2 + 2 * sum_{m>0} |a_lm|**2`` (and the same for the cross power)."""
    ls, ms = alm_layout(lmax)
    w = np.where(ms == 0, 1.0, 2.0)
    cross = np.bincount(ls, w * np.real(out * np.conj(true)), minlength=lmax + 1)
    p_true = np.bincount(ls, w * np.abs(true) ** 2, minlength=lmax + 1)
    p_out = np.bincount(ls, w * np.abs(out) ** 2, minlength=lmax + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        transfer = cross / p_true
        coherence = cross / np.sqrt(p_true * p_out)
    return transfer, coherence


def compare(op: PSFResampler, src, dst, cell_lat, lmax: int, *, lam: float = 0.03,
            seed: int = 0, slope: float = -3.0, max_iter: int = 200, tol: float = 1e-6,
            spin1_route: bool = True):
    """Errors, transfer functions and coherences of the methods (module
    docstring) for one random field. ``src`` and ``dst`` are backend grids on
    the operator's samples and cells (in ``op.cell_ids`` order)."""
    almE, almB = random_alm(lmax, seed=seed, slope=slope)
    us, vs = src.synthesis(almE, almB)
    ut, vt = dst.synthesis(almE, almB)
    Et, Bt = dst.analysis(ut, vt)
    speed = float(np.sqrt(np.mean(ut**2 + vt**2)))

    methods = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = op.resample_vector(us, vs, lam=lam, max_iter=max_iter, tol=tol)
        methods["vector"] = (np.asarray(r.u, dtype=np.float64), np.asarray(r.v, dtype=np.float64))
        su = op.resample(us, lam=lam, max_iter=max_iter, tol=tol).cell_data
        sv = op.resample(vs, lam=lam, max_iter=max_iter, tol=tol).cell_data
        methods["two_scalars"] = (np.asarray(su, dtype=np.float64), np.asarray(sv, dtype=np.float64))
    if spin1_route:
        E1, B1 = src.analysis(us, vs)
        methods["spin1"] = dst.synthesis(E1, B1)

    report = {"lmax": lmax, "lam": lam, "seed": seed, "rms_speed": speed, "methods": {}}
    for name, (u, v) in methods.items():
        err = np.hypot(u - ut, v - vt)
        bands = {}
        for lo, hi in zip(BANDS[:-1], BANDS[1:]):
            sel = (cell_lat >= lo) & (cell_lat < hi)
            bands[f"{lo}..{hi}"] = float(np.sqrt(np.mean(err[sel] ** 2)) / speed) if sel.any() else None
        Eo, Bo = dst.analysis(u, v)
        tE, cE = _per_degree(Eo, Et, lmax)
        tB, cB = _per_degree(Bo, Bt, lmax)
        report["methods"][name] = {
            "rms_error": float(np.sqrt(np.mean(err**2)) / speed),
            "max_error": float(err.max() / speed),
            "rms_error_by_band": bands,
            "transfer_E": tE.tolist(), "transfer_B": tB.tolist(),
            "coherence_E": cE.tolist(), "coherence_B": cB.tolist(),
        }
    return report


def build(level: int, n: int, lmax: int, backend: str = "ring_sht", ellipsoid: str = "WGS84"):
    """The operator and the two backend grids: source on a reduced Gaussian
    grid ``N<n>``, target at the cell centres of ``level``."""
    lon, lat = reduced_gaussian_grid(n)
    op = PSFResampler(lon, lat, level=level, ellipsoid=ellipsoid, dtype=torch.float64, verbose=False)
    clon, clat = healpix_geo.nested.healpix_to_lonlat(
        np.asarray(op.cell_ids).astype(np.uint64), level, ellipsoid=ellipsoid)
    clon, clat = np.asarray(clon), np.asarray(clat)
    grid = BACKENDS[backend]
    return op, grid(lon, lat, lmax), grid(clon, clat, lmax), clat


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", type=int, default=8)
    parser.add_argument("--n", type=int, default=320, help="Gaussian grid number (N320: 320)")
    parser.add_argument("--lmax", type=int, default=255)
    parser.add_argument("--lam", type=float, default=0.03)
    parser.add_argument("--backend", choices=sorted(BACKENDS), default="ring_sht")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    t0 = time.perf_counter()
    op, src, dst, clat = build(args.level, args.n, args.lmax, args.backend)
    report = compare(op, src, dst, clat, args.lmax, lam=args.lam, seed=args.seed)
    report.update(level=args.level, n=args.n, backend=args.backend,
                  seconds=round(time.perf_counter() - t0, 1), torch=torch.__version__)
    text = json.dumps(report, indent=1)
    if args.output:
        args.output.write_text(text)
    summary = {k: {"rms_error": v["rms_error"], "rms_error_by_band": v["rms_error_by_band"]}
               for k, v in report["methods"].items()}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

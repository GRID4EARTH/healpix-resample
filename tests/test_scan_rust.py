"""Rust backend of ScanResampler (#162): same results as the torch reference."""

import os
import time

import numpy as np
import pytest
import torch

from healpix_resample import ScanResampler, scan
from test_scan import curtain, great_circle, smooth

if os.environ.get("HEALPIX_RESAMPLE_REQUIRE_RUST"):
    import healpix_resample._rust  # noqa: F401  (a wheel must ship it)

rust = pytest.mark.skipif(scan._rust is None, reason="Rust extension not built")


def test_backend_names():
    lon, lat, _ = great_circle(50, 300.0)
    assert ScanResampler(lon, lat, level=16, backend="torch").backend == "torch"
    auto = ScanResampler(lon, lat, level=16).backend
    assert auto == ("rust" if scan._rust is not None else "torch")
    with pytest.raises(ValueError):
        ScanResampler(lon, lat, level=16, backend="fortran")


@pytest.mark.skipif(scan._rust is not None, reason="the extension is built")
def test_rust_backend_without_extension_raises():
    lon, lat, _ = great_circle(50, 300.0)
    with pytest.raises(ImportError):
        ScanResampler(lon, lat, level=16, backend="rust")


@rust
@pytest.mark.parametrize("weights", [False, True])
@pytest.mark.parametrize("robust", [None, "huber"])
def test_rust_equals_torch_float64(weights, robust):
    lon, lat, a = great_circle(3000, 300.0)
    vals = smooth(a)
    vals[1500] += 20.0
    w = None
    if weights:
        w = np.ones_like(vals)
        w[700:760] = 0.0
        w[100] = 0.0
    kw = dict(level=13 if robust else 16)
    # both solvers run to round-off (different preconditioners: at the
    # default tol they would differ by up to the conditioning times tol)
    t = ScanResampler(lon, lat, backend="torch", **kw).resample(vals, weights=w, robust=robust, tol=1e-14)
    op = ScanResampler(lon, lat, backend="rust", **kw)
    r = op.resample(vals, weights=w, robust=robust, tol=1e-14)
    np.testing.assert_array_equal(op.cell_ids, ScanResampler(lon, lat, backend="torch", **kw).cell_ids)
    np.testing.assert_array_equal(np.isnan(t.cell_data), np.isnan(r.cell_data))
    ok = np.isfinite(t.cell_data)
    assert np.max(np.abs(t.cell_data[ok] - r.cell_data[ok])) <= 1e-10 * np.max(np.abs(t.cell_data[ok]))
    np.testing.assert_array_equal(t.quality, r.quality)


@rust
def test_rust_profiles_equal_torch():
    lon, lat, _, vals = curtain(1500, 40)
    w = np.ones_like(vals)
    w[300:400, 5] = 0.0
    t = ScanResampler(lon, lat, level=16, backend="torch").resample(vals, weights=w, tol=1e-14)
    r = ScanResampler(lon, lat, level=16, backend="rust").resample(vals, weights=w, tol=1e-14)
    ok = np.isfinite(t.cell_data)
    np.testing.assert_array_equal(ok, np.isfinite(r.cell_data))
    assert np.max(np.abs(t.cell_data[ok] - r.cell_data[ok])) <= 1e-10 * np.max(np.abs(t.cell_data[ok]))
    # the tridiagonal preconditioner needs far fewer iterations
    assert np.all(r.cg_niters <= t.cg_niters)


@rust
def test_rust_float32_and_torch_io():
    lon, lat, a = great_circle(2000, 300.0)
    vals = torch.as_tensor(smooth(a), dtype=torch.float32)
    t = ScanResampler(lon, lat, level=16, backend="torch", dtype=torch.float32).resample(vals)
    r = ScanResampler(lon, lat, level=16, backend="rust", dtype=torch.float32).resample(vals)
    assert isinstance(r.cell_data, torch.Tensor) and r.cell_data.dtype == torch.float32
    # float32: both stop at 10 eps(float32) of relative residual
    torch.testing.assert_close(r.cell_data, t.cell_data, rtol=0, atol=1e-4 * float(t.cell_data.abs().max()))


@rust
def test_rust_is_faster_on_an_orbit():
    """Loose guard for CI; the 10x figure comes from benchmarks/scan_benchmark.py."""
    lon, lat, a = _orbit(125_000, 350.0)
    # 64 levels: one level of a real orbit converges in a few iterations with
    # either solver; the Rust gain is in the batch (levels in parallel)
    vals = np.sin(2 * np.pi * a / 50e3)[:, None] * np.linspace(1.0, 2.0, 64)[None, :]

    def best(op):
        op.resample(vals, quality=False)
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            op.resample(vals, quality=False)
            ts.append(time.perf_counter() - t0)
        return min(ts)

    t_torch = best(ScanResampler(lon, lat, level=15, backend="torch"))
    t_rust = best(ScanResampler(lon, lat, level=15, backend="rust"))
    print(f"\nsolve, 125 000 samples x 64 levels: torch {t_torch:.3f} s, rust {t_rust:.3f} s")
    # Shared CI runners are small and noisy (1.4x seen on a pixi CI job): there,
    # only require Rust to be faster; locally, at least 2x.
    factor = 1.0 if os.environ.get("CI") == "true" else 2.0
    assert t_rust < t_torch / factor


def _orbit(n, spacing_m):
    """Ground track of a circular orbit (Earth's rotation included), as in
    benchmarks/scan_benchmark.py."""
    from healpix_resample.scan import EARTH_RADIUS_M

    d = np.arange(n) * spacing_m / EARTH_RADIUS_M
    az, la0, lo0 = np.radians(80.0), np.radians(-60.0), np.radians(10.0)
    lat = np.arcsin(np.sin(la0) * np.cos(d) + np.cos(la0) * np.sin(d) * np.cos(az))
    lon = lo0 + np.arctan2(np.sin(az) * np.sin(d) * np.cos(la0), np.cos(d) - np.sin(la0) * np.sin(lat))
    a = np.arange(n) * spacing_m
    lon = lon - 2 * np.pi * (a / 7000.0) / 86164.0
    return np.degrees(lon), np.degrees(lat), a

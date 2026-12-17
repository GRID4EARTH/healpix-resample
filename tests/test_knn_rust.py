"""Rust kernels of the neighbour search (#163): the same cells, links,
distances and ties as the torch code, bit for bit on x86-64, and the same PSF maps."""

import platform

import numpy as np
import pytest
import torch

import healpix_resample as hr
from healpix_resample import _backend
from healpix_resample.knn import healpix_weighted_nearest

rust = pytest.mark.skipif(_backend._rust is None, reason="Rust extension not built")
R = 6371000.0


def patch(n=120, step_m=10.0, lat0=45.0, lon0=5.0, angle_deg=8.0):
    """n x n samples every step_m metres, rotated (like a UTM grid)."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    th = np.radians(angle_deg)
    x = (j * np.cos(th) - i * np.sin(th)) * step_m
    y = (j * np.sin(th) + i * np.cos(th)) * step_m
    lat = lat0 + np.degrees(y / R)
    lon = lon0 + np.degrees(x / (R * np.cos(np.radians(lat))))
    val = np.sin(x / 300.0) * np.cos(y / 170.0)
    return lon.ravel(), lat.ravel(), val.ravel()


def search(lon, lat, backend, **kw):
    kw = {"level": 19, "Npt": 9, "return_ties": True, "ring_search_max": 5, **kw}
    return healpix_weighted_nearest(torch.as_tensor(lon), torch.as_tensor(lat), backend=backend, **kw)


# Bit-for-bit equality is checked on x86-64, where the Rust kernels and torch do
# the same floating-point operations. Elsewhere (macOS arm64 in CI) torch's
# vectorised exp and fused multiply-adds round differently in the last bit, so
# a cell whose weight sum sits exactly at the threshold can flip: there, only a
# tiny fraction of kept cells may differ, and the links are compared only when
# the kept cells agree.
STRICT = platform.machine().lower() in ("x86_64", "amd64")


def assert_same_search(a, b):
    (ca, ia, da, ta), (cb, ib, db, tb) = a, b
    if not STRICT and not torch.equal(ca, cb):
        sa, sb = set(ca.tolist()), set(cb.tolist())
        assert len(sa ^ sb) <= max(2, 1e-3 * len(sa)), (len(sa), len(sa ^ sb))
        return
    assert torch.equal(ca, cb)
    assert torch.equal(ia, ib)
    assert torch.equal(da, db)
    for x, y in zip(ta, tb):
        assert torch.equal(x, y)


def test_backend_resolution():
    lon, lat, _ = patch(20)
    op = hr.PSFResampler(lon, lat, 19, backend="torch")
    assert op.backend == "torch"
    op = hr.PSFResampler(lon, lat, 19)
    assert op.backend == ("rust" if _backend._rust is not None else "torch")
    with pytest.raises(ValueError):
        hr.PSFResampler(lon, lat, 19, backend="fortran")


@pytest.mark.skipif(_backend._rust is not None, reason="the extension is built")
def test_rust_without_extension_raises():
    lon, lat, _ = patch(20)
    with pytest.raises(ImportError):
        hr.PSFResampler(lon, lat, 19, backend="rust")


@rust
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"nest": False},
        {"Npt": 16, "ring_search_max": 6},
        {"Npt": 4, "threshold": 0.3},
        {"level": 21},  # cells much smaller than the spacing: partial rows (#74)
        {"level": 15},  # cells much larger than the spacing
    ],
    ids=["default", "ring", "npt16", "npt4", "sparse-samples", "dense-samples"],
)
def test_search_is_identical(kw):
    lon, lat, _ = patch(80)
    assert_same_search(search(lon, lat, "torch", **kw), search(lon, lat, "rust", **kw))


@rust
def test_search_with_out_cell_ids_is_identical():
    lon, lat, _ = patch(80)
    cells = search(lon, lat, "torch")[0].numpy()
    out = cells[::3]
    assert_same_search(search(lon, lat, "torch", out_cell_ids=out), search(lon, lat, "rust", out_cell_ids=out))


@rust
def test_search_ties_are_identical():
    """The level-18 ring with ties (see test_knn_ties.py)."""
    k = np.arange(int(45.6528 * 3600), int(45.6568 * 3600) + 1)
    j = np.arange(int(6.850 * 3600), int(6.860 * 3600) + 1)
    lat2, lon2 = np.meshgrid(k / 3600.0, j / 3600.0, indexing="ij")
    kw = {"level": 18, "Npt": 4, "threshold": 0.05, "ring_weight": 2}
    a = search(lon2.ravel(), lat2.ravel(), "torch", **kw)
    assert a[3][0].numel() > 0, "the grid must have ties"
    assert_same_search(a, search(lon2.ravel(), lat2.ravel(), "rust", **kw))


@rust
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_psf_maps_are_identical(dtype):
    lon, lat, val = patch(100)
    ops = {b: hr.PSFResampler(lon, lat, 19, backend=b, dtype=dtype) for b in ("torch", "rust")}
    t, r = ops["torch"], ops["rust"]
    assert torch.equal(t.cell_ids, r.cell_ids)
    assert torch.equal(t.hi, r.hi) and torch.equal(t.d_m, r.d_m)
    out_t = np.asarray(t.resample(val).cell_data)
    out_r = np.asarray(r.resample(val).cell_data)
    np.testing.assert_array_equal(out_t, out_r)


@rust
def test_neighbour_links_reuse():
    lon, lat, val = patch(60)
    a = hr.PSFResampler(lon, lat, 19, backend="rust")
    b = hr.PSFResampler(lon, lat, 19, backend="rust", neighbours=a.neighbours)
    assert torch.equal(a.d_m, b.d_m)
    np.testing.assert_array_equal(np.asarray(a.resample(val).cell_data), np.asarray(b.resample(val).cell_data))


@rust
def test_unique_inverse_matches_numpy():
    rng = np.random.default_rng(3)
    for v in (
        rng.integers(0, 1000, 50_000).astype(np.uint64),  # bitmap path
        (rng.integers(0, 1000, 50_000).astype(np.uint64) << np.uint64(40)),  # wide range: sort
        rng.integers(0, 2**62, 1000).astype(np.uint64),  # few repeats: pair sort
        np.zeros(0, dtype=np.uint64),
    ):
        u, inv = _backend._rust.unique_inverse(v, threads=2)
        u0, inv0 = np.unique(v, return_inverse=True)
        np.testing.assert_array_equal(u, u0)
        np.testing.assert_array_equal(inv, inv0)

"""Tests of LanczosResampler (separable Lanczos-a interpolation of a regular
raster at HEALPix cell centres)."""
from __future__ import annotations

import healpix_geo
import numpy as np
import pytest
import torch

from healpix_resample import GridBilinearResampler, LanczosResampler
from healpix_resample.lanczos import lanczos_kernel

pyproj = pytest.importorskip("pyproj")

EPSG = 32631                     # UTM zone 31N
LEVEL = 19                       # cells of about 12 m
RES = 20.0                       # 20 m pixels
H = W = 64
TRANSFORM = (RES, 0.0, 500000.0, 0.0, -RES, 4800000.0)


@pytest.fixture(scope="module")
def utm():
    return LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG, device="cpu")


def _col_row():
    return np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))


def _bilinear(img, col, row):
    """Bilinear value of img (H, W) at fractional (col, row), pixel centres at integers."""
    c0 = np.clip(np.floor(col).astype(int), 0, img.shape[1] - 2)
    r0 = np.clip(np.floor(row).astype(int), 0, img.shape[0] - 2)
    t, s = col - c0, row - r0
    return ((1 - s) * ((1 - t) * img[r0, c0] + t * img[r0, c0 + 1])
            + s * ((1 - t) * img[r0 + 1, c0] + t * img[r0 + 1, c0 + 1]))


def _footprint_hits(r, pixel_row, pixel_col):
    col, row = r.pixel_coords.T
    c0, r0 = np.floor(col), np.floor(row)
    return ((c0 - r.a + 1 <= pixel_col) & (pixel_col <= c0 + r.a)
            & (r0 - r.a + 1 <= pixel_row) & (pixel_row <= r0 + r.a))


# --------------------------------------------------------------------- kernel
def test_kernel_values():
    t = np.arange(-4, 5, dtype=np.float64)
    for a in (2, 3):
        k = lanczos_kernel(t, a)
        np.testing.assert_allclose(k, (t == 0).astype(float), rtol=0, atol=1e-15)
        tt = torch.linspace(-4, 4, 81, dtype=torch.float64)
        np.testing.assert_allclose(lanczos_kernel(tt, a).numpy(), lanczos_kernel(tt.numpy(), a), atol=1e-15)
        assert np.all(lanczos_kernel(np.array([a, a + 0.5, -a, -a - 1.5]), a) == 0)


# --------------------------------------------------------------------- exactness
@pytest.mark.parametrize("a", [2, 3])
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-8), (torch.float32, 1e-5)])
def test_exact_at_pixel_centres(a, dtype, tol):
    """A raster built so that one of its pixel centres is a cell centre returns
    that pixel's value there, whatever its neighbours."""
    rng = np.random.default_rng(1)
    fwd = pyproj.Transformer.from_crs(4326, EPSG, always_xy=True)
    lon0, lat0 = 3.0, 43.3
    cells = np.asarray(healpix_geo.nested.lonlat_to_healpix(
        lon0 + rng.uniform(-0.01, 0.01, 5), lat0 + rng.uniform(-0.01, 0.01, 5), LEVEL, ellipsoid="WGS84"))
    clon, clat = healpix_geo.nested.healpix_to_lonlat(cells, LEVEL, ellipsoid="WGS84")
    for cell, x, y in zip(cells, *fwd.transform(clon, clat)):
        i0, j0 = 7, 9                       # the pixel (row, col) that sits on the cell centre
        transform = (RES, 0.0, x - (j0 + 0.5) * RES, 0.0, -RES, y + (i0 + 0.5) * RES)
        r = LanczosResampler(level=LEVEL, transform=transform, shape=(20, 20), crs=EPSG, a=a,
                             out_cell_ids=[cell], device="cpu", dtype=dtype)
        np.testing.assert_allclose(r.pixel_coords[0], [j0, i0], atol=1e-6)
        img = rng.normal(size=(20, 20))
        out = r.resample(img)
        assert out.cell_data.dtype == (np.float64 if dtype == torch.float64 else np.float32)
        np.testing.assert_allclose(out.cell_data, [img[i0, j0]], atol=tol, rtol=0)


# --------------------------------------------------------------------- polynomials
def test_constant_field(utm):
    out = utm.resample(np.full((H, W), 3.5))
    assert np.isfinite(out.cell_data).all()
    np.testing.assert_allclose(out.cell_data, 3.5, rtol=0, atol=1e-12)


@pytest.mark.parametrize("a,bound", [(3, 0.0200), (2, 0.0318)])
def test_linear_field(a, bound):
    """Normalised Lanczos reproduces a linear field to a small fraction of the
    pixel-to-pixel change: at most `bound` (the largest first moment of the
    normalised weights) times the gradient, per axis."""
    r = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG, a=a, device="cpu")
    C, R = _col_row()
    gx, gy = 0.3, -0.7
    out = r.resample(gx * C + gy * R + 5.0)
    col, row = r.pixel_coords.T
    err = np.abs(out.cell_data - (gx * col + gy * row + 5.0))
    assert err.max() <= bound * (abs(gx) + abs(gy)) + 1e-9
    assert err.mean() < 0.5 * bound * (abs(gx) + abs(gy))


# --------------------------------------------------------------------- comparison with bilinear
def test_close_to_bilinear_on_smooth_field(utm):
    C, R = _col_row()
    k = 2 * np.pi / 40.0                    # 40-pixel wavelength
    img = np.sin(k * C + 0.4) * np.cos(0.7 * k * R)
    col, row = utm.pixel_coords.T
    truth = np.sin(k * col + 0.4) * np.cos(0.7 * k * row)
    lz = utm.resample(img).cell_data
    bl = _bilinear(img, col, row)
    # on a field this smooth both are accurate: bilinear's curvature error and
    # Lanczos' first-moment error (2 % of the change per pixel) are both ~3e-3
    assert np.abs(lz - bl).max() < 5e-3
    assert np.abs(lz - truth).max() < 5e-3


@pytest.mark.parametrize("period", [4.0, 6.0])
def test_band_limited_sinusoid_amplitude(utm, period):
    """A wave of a few pixels keeps its amplitude with Lanczos-3; bilinear
    damps it."""
    C, R = _col_row()
    k = 2 * np.pi / period
    img = np.sin(k * C + 0.3)
    col, row = utm.pixel_coords.T
    phase = k * col + 0.3
    basis = np.stack([np.sin(phase), np.cos(phase)], axis=1)

    def amplitude(v):
        coef, *_ = np.linalg.lstsq(basis, v, rcond=None)
        return float(np.hypot(*coef))

    a_lz = amplitude(utm.resample(img).cell_data)
    a_bl = amplitude(_bilinear(img, col, row))
    assert abs(a_lz - 1.0) < 0.02
    assert abs(a_lz - 1.0) < 0.3 * abs(a_bl - 1.0)
    rms_lz = np.sqrt(np.mean((utm.resample(img).cell_data - np.sin(phase)) ** 2))
    rms_bl = np.sqrt(np.mean((_bilinear(img, col, row) - np.sin(phase)) ** 2))
    assert rms_lz < 0.3 * rms_bl


# --------------------------------------------------------------------- NaN and edges
def test_nan_propagates_to_the_footprint(utm):
    rng = np.random.default_rng(2)
    img = rng.normal(size=(H, W))
    ref = utm.resample(img).cell_data
    img[30, 41] = np.nan
    out = utm.resample(img).cell_data
    hit = _footprint_hits(utm, 30, 41)
    assert hit.sum() > 10
    assert np.isnan(out[hit]).all()
    np.testing.assert_array_equal(out[~hit], ref[~hit])


def test_renormalize_fills_around_nan_and_edges():
    r = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG,
                         renormalize=True, device="cpu")
    strict = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG, device="cpu")
    # more cells than the strict default: those near the edges
    assert r.K > strict.K
    assert set(strict.get_cell_ids()) <= set(r.get_cell_ids())
    img = np.full((H, W), 2.0)
    img[30, 41] = np.nan
    out = r.resample(img).cell_data
    finite = np.isfinite(out)
    assert finite.mean() > 0.99
    np.testing.assert_allclose(out[finite], 2.0, atol=1e-12)
    # a complete cell away from the NaN gets the full-kernel value
    C, R = _col_row()
    lin = 0.1 * C + 0.05 * R
    a = r.resample(lin)
    b = strict.resample(lin)
    common = np.isin(a.cell_ids, b.cell_ids)
    np.testing.assert_allclose(a.cell_data[common], b.cell_data, atol=1e-12)
    # min_weight=1 keeps only cells with no missing tap weight
    r1 = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG,
                          renormalize=True, min_weight=1.0, device="cpu")
    out1 = r1.resample(np.ones((H, W))).cell_data
    assert np.isnan(out1).sum() > np.isnan(r.resample(np.ones((H, W))).cell_data).sum()


def test_cells_outside_or_on_the_edge_are_nan(utm):
    """Explicit out_cell_ids: cells whose footprint leaves the raster are NaN
    by default."""
    col, row = utm.pixel_coords.T
    inner = utm.get_cell_ids()[:5]
    far = np.asarray(healpix_geo.nested.lonlat_to_healpix(np.array([10.0]), np.array([10.0]), LEVEL,
                                                          ellipsoid="WGS84")).astype(np.int64)
    ren = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG,
                           renormalize=True, device="cpu")
    rc = ren.pixel_coords[:, 0]
    edge = ren.get_cell_ids()[rc < 1.0][:5]
    ids = np.concatenate([inner, far, edge])
    r = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG,
                         out_cell_ids=ids, device="cpu")
    np.testing.assert_array_equal(r.get_cell_ids(), ids)
    out = r.resample(np.ones((H, W))).cell_data
    assert np.isfinite(out[:5]).all()
    assert np.isnan(out[5:]).all()
    assert not r.complete[5:].any()


def test_default_cells_are_all_complete_cells(utm):
    """The default output is every cell whose footprint lies in the raster."""
    fwd = pyproj.Transformer.from_crs(EPSG, 4326, always_xy=True)
    lon, lat = fwd.transform(500000.0 + RES * W / 2, 4800000.0 - RES * H / 2)
    coarse = 12
    c = np.asarray(healpix_geo.nested.lonlat_to_healpix(np.array([lon]), np.array([lat]), coarse,
                                                        ellipsoid="WGS84"))
    c = np.asarray(healpix_geo.nested.kth_neighbourhood(c, coarse, ring=2)).ravel()
    ids = np.asarray(healpix_geo.nested.zoom_to(c[c >= 0].astype(np.uint64), coarse, LEVEL)).ravel()
    probe = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG,
                             out_cell_ids=np.unique(ids).astype(np.int64), device="cpu")
    expected = probe.get_cell_ids()[probe.complete.numpy()]
    np.testing.assert_array_equal(utm.get_cell_ids(), np.sort(expected))
    assert utm.complete.all()


# --------------------------------------------------------------------- API
def test_shapes_batches_and_torch(utm):
    rng = np.random.default_rng(3)
    imgs = rng.normal(size=(3, H, W))
    full = utm.resample(imgs)
    assert full.cell_data.shape == (3, utm.K)
    np.testing.assert_array_equal(utm.resample(imgs.reshape(3, -1)).cell_data, full.cell_data)
    one = utm.resample(imgs[1])
    assert one.cell_data.shape == (utm.K,)
    np.testing.assert_allclose(one.cell_data, full.cell_data[1], atol=1e-13)
    np.testing.assert_array_equal(utm.resample(imgs[1].ravel()).cell_data, one.cell_data)
    t = utm.resample(torch.as_tensor(imgs))
    assert isinstance(t.cell_data, torch.Tensor) and isinstance(t.cell_ids, torch.Tensor)
    np.testing.assert_allclose(t.cell_data.numpy(), full.cell_data, atol=1e-13)
    with pytest.raises(ValueError):
        utm.resample(np.zeros(H * W + 1))


def test_float32_matches_float64(utm):
    r32 = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG,
                           dtype=torch.float32, device="cpu")
    img = np.random.default_rng(4).normal(size=(H, W))
    o32 = r32.resample(img.astype(np.float32)).cell_data
    assert o32.dtype == np.float32
    np.testing.assert_allclose(o32, utm.resample(img).cell_data, atol=1e-5)


def test_clip_removes_overshoot(utm):
    C, _ = _col_row()
    step = (C >= 32).astype(float)
    out = utm.resample(step)
    assert out.n_clipped_low is None
    assert out.cell_data.max() > 1.0 + 1e-3 and out.cell_data.min() < -1e-3   # Gibbs overshoot
    clipped = utm.resample(step, clip=("input", "input"))
    assert clipped.cell_data.min() >= 0.0 and clipped.cell_data.max() <= 1.0
    assert clipped.n_clipped_low > 0 and clipped.n_clipped_high > 0


def test_ring_indexing(utm):
    r = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG, nest=False, device="cpu")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(utm.get_cell_ids().astype(np.uint64), LEVEL, ellipsoid="WGS84")
    ring = np.asarray(healpix_geo.ring.lonlat_to_healpix(lon, lat, LEVEL, ellipsoid="WGS84")).astype(np.int64)
    np.testing.assert_array_equal(r.get_cell_ids(), np.sort(ring))
    img = np.random.default_rng(5).normal(size=(H, W))
    a, b = utm.resample(img), r.resample(img)
    order = np.argsort(ring)
    np.testing.assert_allclose(b.cell_data, a.cell_data[order], atol=1e-13)


def test_equivalent_geometries(utm):
    """transform, UTMGrid and per-pixel lon/lat give the same operator."""
    from healpix_resample import UTMGrid

    grid = UTMGrid(crs=EPSG, x=500000.0 + RES * (np.arange(W) + 0.5),
                   y=4800000.0 - RES * (np.arange(H) + 0.5))
    lon, lat = grid.lonlat()
    img = np.random.default_rng(6).normal(size=(H, W))
    ref = utm.resample(img)
    for r in (LanczosResampler.from_utm_grid(grid, LEVEL, device="cpu"),
              LanczosResampler(lon, lat, LEVEL, crs=EPSG, device="cpu")):
        np.testing.assert_array_equal(r.get_cell_ids(), ref.cell_ids)
        np.testing.assert_allclose(r.pixel_coords, utm.pixel_coords, atol=1e-6)
        np.testing.assert_allclose(r.resample(img).cell_data, ref.cell_data, atol=1e-6)
    # a UTM raster is not regular in lon/lat
    with pytest.raises(ValueError, match="not a regular grid"):
        LanczosResampler(lon, lat, LEVEL, device="cpu")


def test_lonlat_axes_close_to_grid_bilinear():
    """1-D lon/lat axes (no CRS): on a smooth field, close to GridBilinearResampler."""
    lon = np.arange(6.70, 6.90, 0.002)
    lat = np.arange(45.70, 45.90, 0.002)[::-1]            # north-up
    level = 15
    LON, LAT = np.meshgrid(lon, lat)
    img = np.sin(np.radians(LON) * 900) * np.cos(np.radians(LAT) * 700)
    r = LanczosResampler(lon, lat, level, device="cpu")
    out = r.resample(img)
    gb = GridBilinearResampler(lon, lat, level, out_cell_ids=out.cell_ids).resample(img.ravel())
    clon, clat = healpix_geo.nested.healpix_to_lonlat(out.cell_ids.astype(np.uint64), level, ellipsoid="WGS84")
    truth = np.sin(np.radians(clon) * 900) * np.cos(np.radians(clat) * 700)
    assert np.abs(out.cell_data - gb.cell_data).max() < 1e-3
    assert np.abs(out.cell_data - truth).max() < 1e-3


def test_bad_arguments():
    with pytest.raises(ValueError):
        LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG, a=0)
    with pytest.raises(ValueError):
        LanczosResampler(level=LEVEL, transform=TRANSFORM, crs=EPSG)          # no shape
    with pytest.raises(ValueError):
        LanczosResampler(level=LEVEL)                                          # no geometry
    with pytest.raises(ValueError):
        LanczosResampler(np.array([0.0, 1.0, 3.0]), np.array([0.0, 1.0]), LEVEL)   # irregular axis


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_matches_cpu(utm):
    r = LanczosResampler(level=LEVEL, transform=TRANSFORM, shape=(H, W), crs=EPSG, device="cuda")
    img = np.random.default_rng(7).normal(size=(2, H, W))
    img[0, 10, 10] = np.nan
    np.testing.assert_allclose(r.resample(img).cell_data, utm.resample(img).cell_data, atol=1e-12)
    t = r.resample(torch.as_tensor(img, device="cuda"))
    assert t.cell_data.device.type == "cuda"

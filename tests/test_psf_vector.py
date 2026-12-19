"""
tests/test_psf_vector.py

`PSFResampler.resample_vector`: tangent vectors resampled through their
three Cartesian components (true scalars), then projected on the east/north
frame of each cell.

The fields are defined in 3D and are exact tangent fields of the embedding
the operator uses (unit vectors from lon and geodetic lat), so the truth at a
cell centre is known in closed form. The domain is a polar cap: the case where
resampling the two components as two scalars fails, because the east/north
frame turns by the longitude difference between a sample and its cell.

CPU-only, following `tests/test_psf.py`.
"""
from __future__ import annotations

import healpix_geo.nested as hgn
import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler
from healpix_resample.base import VectorResampleResults

LEVEL = 8
LAT0 = 84.0          # edge of the cap
DLAT = 0.1           # ring spacing and longitudinal spacing (degrees of arc)


def _cap_grid():
    """Rings every 0.1 deg from 84 N to the pole, about 0.1 deg of arc
    between the points of a ring, plus one sample at the pole."""
    lons, lats = [], []
    for lat in np.arange(LAT0, 90.0 - 1e-9, DLAT):
        n = max(6, int(round(360.0 * np.cos(np.radians(lat)) / DLAT)))
        lons.append(np.arange(n) * 360.0 / n + 0.37 * lat)
        lats.append(np.full(n, lat))
    lons.append(np.array([0.0]))
    lats.append(np.array([90.0]))
    return np.concatenate(lons) % 360.0, np.concatenate(lats)


def _frames(lon_deg, lat_deg):
    lo, la = np.radians(lon_deg), np.radians(lat_deg)
    east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], -1)
    north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
    normal = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    return east, north, normal


def _to_en(vec, lon_deg, lat_deg):
    east, north, _ = _frames(lon_deg, lat_deg)
    return (vec * east).sum(-1), (vec * north).sum(-1)


def _rotation(xyz, omega):
    """Solid rotation about the axis ``omega``: ``omega x x``."""
    return np.cross(omega, xyz)


def _potentials(xyz, seed):
    """``grad psi + n x grad chi`` for random quadratic potentials in 3D,
    projected on the tangent plane: a field with divergence and curl."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=3), rng.normal(size=3)
    A, Bm = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    A, Bm = A + A.T, Bm + Bm.T
    n = xyz
    g_psi = a + xyz @ A
    g_chi = b + xyz @ Bm
    tan = lambda g: g - (g * n).sum(-1, keepdims=True) * n
    return tan(g_psi) + np.cross(n, tan(g_chi))


@pytest.fixture(scope="module")
def grid():
    lon, lat = _cap_grid()
    _, _, xyz = _frames(lon, lat)
    return lon, lat, xyz


@pytest.fixture(scope="module")
def op(grid):
    lon, lat, _ = grid
    return PSFResampler(lon, lat, level=LEVEL, Npt=9, threshold=0.1, dtype=torch.float64)


@pytest.fixture(scope="module")
def cells(op):
    ids = np.asarray(op.cell_ids)
    clon, clat = hgn.healpix_to_lonlat(ids.astype("uint64"), LEVEL, "WGS84")
    clon, clat = np.asarray(clon), np.asarray(clat)
    _, _, cxyz = _frames(clon, clat)
    inner = clat > LAT0 + 1.0         # away from the edge of the cap
    return clon, clat, cxyz, inner


def _field(kind, xyz):
    if kind == "rotation":
        return _rotation(xyz, np.array([0.3, -0.2, 1.0]) * 7.27e-5 * 6.371e6)
    return _potentials(xyz, seed=3)


@pytest.mark.parametrize("kind", ["rotation", "potentials"])
def test_vector_fit_matches_the_tangent_field_across_the_pole(op, grid, cells, kind):
    """The error of the vector fit is that of the scalar fit of one
    Cartesian component (the discretisation of the PSF fit itself), not
    the frame-rotation error of two scalar fits."""
    lon, lat, xyz = grid
    clon, clat, cxyz, inner = cells
    vec, cvec = _field(kind, xyz), _field(kind, cxyz)
    u, v = _to_en(vec, lon, lat)
    tu, tv = _to_en(cvec, clon, clat)
    scale = np.sqrt(np.mean(tu**2 + tv**2))
    kw = dict(lam=1e-2, tol=1e-9, max_iter=300)

    res = op.resample_vector(u, v, **kw)
    assert isinstance(res, VectorResampleResults)
    err = np.hypot(res.u - tu, res.v - tv)[inner]
    # measured: about 1.3e-3 (rotation) and 8e-4 (potentials) of the speed
    assert err.max() < 3e-3 * scale
    assert np.abs(res.radial[inner]).max() < 1e-3 * scale

    # reference: the scalar fit of the largest Cartesian component
    comp = int(np.argmax(np.abs(vec).max(axis=0)))
    ex = op.resample(vec[:, comp], **kw).cell_data - cvec[:, comp]
    assert err.max() < 3 * np.abs(ex[inner]).max()

    # the east/north components resampled as two scalars: the frame
    # rotation error (measured: about 0.44 of the speed)
    su = op.resample(u, **kw).cell_data
    sv = op.resample(v, **kw).cell_data
    err_scalar = np.hypot(su - tu, sv - tv)[inner]
    assert err_scalar.max() > 100 * err.max()


def test_vector_fit_is_linear(op, grid):
    lon, lat, xyz = grid
    u1, v1 = _to_en(_field("rotation", xyz), lon, lat)
    u2, v2 = _to_en(_field("potentials", xyz), lon, lat)
    kw = dict(lam=1e-2, tol=1e-9, max_iter=400)
    a = op.resample_vector(u1, v1, **kw)
    b = op.resample_vector(u2, v2, **kw)
    c = op.resample_vector(2 * u1 - 3 * u2, 2 * v1 - 3 * v2, **kw)
    scale = np.abs(c.u).max()
    np.testing.assert_allclose(c.u, 2 * a.u - 3 * b.u, atol=1e-6 * scale)
    np.testing.assert_allclose(c.v, 2 * a.v - 3 * b.v, atol=1e-6 * scale)


def test_masked_coast_joined_mask_and_no_leak(op, grid, cells):
    lon, lat, xyz = grid
    clon, clat, cxyz, inner = cells
    u, v = _to_en(_field("rotation", xyz), lon, lat)
    land = (lon > 30) & (lon < 120) & (lat < 88)

    both = op.resample_vector(np.where(land, np.nan, u), np.where(land, np.nan, v), lam=1e-3, tol=1e-6, max_iter=300)
    # NaN in one component only is missing for both
    one = op.resample_vector(np.where(land, np.nan, u), v, lam=1e-3, tol=1e-6, max_iter=300)
    np.testing.assert_array_equal(np.isnan(one.u), np.isnan(both.u))
    np.testing.assert_allclose(one.u, both.u, equal_nan=True)
    np.testing.assert_allclose(one.v, both.v, equal_nan=True)

    # the same cells are masked in every output
    for a in (both.v, both.radial):
        np.testing.assert_array_equal(np.isnan(a), np.isnan(both.u))
    # cells over land are masked, cells far from it are kept and correct
    land_cells = (clon > 40) & (clon < 110) & (clat < 87.5) & (clat > LAT0 + 0.5)
    assert np.isnan(both.u[land_cells]).all()
    far = inner & ((clon > 170) & (clon < 330))
    assert np.isfinite(both.u[far]).all()
    full = op.resample_vector(u, v, lam=1e-3, tol=1e-6, max_iter=300)
    scale = np.sqrt(np.nanmean(full.u**2 + full.v**2))
    assert np.abs(both.u[far] - full.u[far]).max() < 1e-2 * scale
    assert np.abs(both.v[far] - full.v[far]).max() < 1e-2 * scale


def test_batch_shapes_types_and_diagnostics(op, grid):
    lon, lat, xyz = grid
    u, v = _to_en(_field("rotation", xyz), lon, lat)
    U, V = np.stack([u, 2 * u, np.full_like(u, np.nan)]), np.stack([v, 2 * v, v])
    res = op.resample_vector(U, V, lam=1e-2, tol=1e-6, max_iter=300, return_coverage=True)
    assert res.u.shape == res.v.shape == res.radial.shape == (3, op.K)
    assert res.valid_weight_fraction.shape == (3, op.K)
    assert res.n_speed_above_input.shape == (3,)
    assert np.isnan(res.u[2]).all()
    single = op.resample_vector(u, v, lam=1e-2, tol=1e-6, max_iter=300)
    assert single.u.shape == (op.K,) and single.n_speed_above_input.shape == ()
    np.testing.assert_allclose(res.u[0], single.u, atol=1e-6 * np.abs(single.u).max())
    np.testing.assert_allclose(res.u[1], 2 * single.u, atol=1e-6 * np.abs(single.u).max())

    tres = op.resample_vector(torch.as_tensor(u), torch.as_tensor(v), lam=1e-2, tol=1e-6, max_iter=300)
    assert isinstance(tres.u, torch.Tensor) and isinstance(tres.cell_ids, torch.Tensor)


@pytest.mark.filterwarnings("ignore::healpix_resample.psf.PSFConvergenceWarning")
def test_speed_overshoot_is_counted(op, grid):
    lon, lat, _ = grid
    # a jet: a sharp band of eastward wind, which the unregularised fit overshoots
    u = np.where(np.abs(lat - 87.0) < 0.3, 10.0, 0.0)
    v = np.zeros_like(u)
    res = op.resample_vector(u, v, lam=0.0, max_iter=200)
    assert int(res.n_speed_above_input) > 0
    calm = op.resample_vector(np.zeros_like(u), v, lam=0.0)
    assert int(calm.n_speed_above_input) == 0


def test_subset_returns_requested_cells(op, grid):
    lon, lat, xyz = grid
    u, v = _to_en(_field("rotation", xyz), lon, lat)
    full = op.resample_vector(u, v, lam=1e-2, tol=1e-6, max_iter=300)
    ids = np.asarray(op.cell_ids)[[5, 0, 17]]
    sub = op.resample_vector_subset(u, v, np.r_[ids, 0], lam=1e-2, tol=1e-6, max_iter=300)
    np.testing.assert_array_equal(sub.cell_ids, np.r_[ids, 0])
    np.testing.assert_allclose(sub.u[:3], full.u[[5, 0, 17]])
    assert np.isnan(sub.u[3]) and np.isnan(sub.radial[3])


@pytest.mark.parametrize("kwargs", [dict(clip=(0.0, None)), dict(conservative=True)])
def test_unsupported_options_are_refused(op, grid, kwargs):
    lon, _, _ = grid
    z = np.zeros_like(lon)
    with pytest.raises(ValueError):
        op.resample_vector(z, z, **kwargs)


def test_shape_mismatch_is_refused(op, grid):
    lon, _, _ = grid
    with pytest.raises(ValueError):
        op.resample_vector(np.zeros_like(lon), np.zeros(lon.size - 1))

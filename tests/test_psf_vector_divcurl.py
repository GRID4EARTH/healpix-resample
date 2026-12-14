"""
tests/test_psf_vector_divcurl.py

The optional divergence / curl penalty of `PSFResampler.resample_vector`
(#149). The matrices are meant to come from healpix-analyse
(`HealPixDivCurl.sparse_matrix()`, healpix-analyse#158, not written yet);
these tests use a stand-in built here: at each cell, a least-squares
gradient of the 3D vector over its eight neighbours, projected on the cell's
east/north frame (a covariant derivative, per radian).

CPU-only, on the polar cap of `tests/test_psf_vector.py`.
"""
from __future__ import annotations

import healpix_geo.nested as hgn
import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler

LEVEL = 8


def _cap_grid(lat0=84.0, dlat=0.1):
    lons, lats = [], []
    for lat in np.arange(lat0, 90.0 - 1e-9, dlat):
        n = max(6, int(round(360.0 * np.cos(np.radians(lat)) / dlat)))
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


def _en(vec, lon, lat):
    e, n, _ = _frames(lon, lat)
    return (vec * e).sum(-1), (vec * n).sum(-1)


def stand_in_divcurl(cell_ids, level):
    """(D, C), torch sparse (K, 2K) on (u, v), all u then all v, per radian."""
    ids = np.asarray(cell_ids).astype(np.uint64)
    K = ids.size
    lon, lat = hgn.healpix_to_lonlat(ids, level)
    lon, lat = np.asarray(lon), np.asarray(lat)
    e, n, x = _frames(lon, lat)
    pos = {int(c): i for i, c in enumerate(ids)}
    nb = np.asarray(hgn.neighbours(ids, level))
    rows, cols, dv, cv = [], [], [], []
    for k in range(K):
        js = [pos[int(c)] for c in nb[k] if c >= 0 and int(c) in pos]
        if len(js) < 3:
            continue
        d = x[js] - x[k]
        X = np.stack([d @ e[k], d @ n[k]], 1)
        G = np.linalg.pinv(X)                                   # (2, n)
        g0, g1 = G
        for j, a, b in zip(js, g0, g1):
            # u_j, v_j
            rows += [k, k]; cols += [j, K + j]
            dv += [a * (e[k] @ e[j]) + b * (n[k] @ e[j]), a * (e[k] @ n[j]) + b * (n[k] @ n[j])]
            cv += [a * (n[k] @ e[j]) - b * (e[k] @ e[j]), a * (n[k] @ n[j]) - b * (e[k] @ n[j])]
        rows += [k, k]; cols += [k, K + k]
        dv += [-g0.sum(), -g1.sum()]
        cv += [g1.sum(), -g0.sum()]
    idx = torch.tensor([rows, cols])
    mk = lambda v: torch.sparse_coo_tensor(idx, torch.tensor(v, dtype=torch.float64), (K, 2 * K)).coalesce()
    return mk(dv), mk(cv)


@pytest.fixture(scope="module")
def setup():
    lon, lat = _cap_grid()
    op = PSFResampler(lon, lat, level=LEVEL, ellipsoid="sphere", dtype=torch.float64, verbose=False)
    D, C = stand_in_divcurl(op.cell_ids.numpy(), LEVEL)
    clon, clat = hgn.healpix_to_lonlat(op.cell_ids.numpy().astype(np.uint64), LEVEL)
    return op, (D, C), (lon, lat), (np.asarray(clon), np.asarray(clat))


def _interior(op):
    _, _, _, interior = op._divcurl_penalty(1.0, 1.0, (torch.zeros(op.K, 2 * op.K).to_sparse(),) * 2)
    return interior.numpy()


def _apply(m, u, v):
    return (m @ torch.as_tensor(np.concatenate([u, v]))[:, None])[:, 0].numpy()


def test_stand_in_is_a_divergence_and_a_curl(setup):
    """Solid rotation about the pole axis: no divergence, curl 2 sin(lat)."""
    op, (D, C), _, (clon, clat) = setup
    _, _, xc = _frames(clon, clat)
    u, v = _en(np.cross([0.0, 0.0, 1.0], xc), clon, clat)
    inner = _interior(op)
    div, curl = _apply(D, u, v)[inner], _apply(C, u, v)[inner]
    assert np.abs(div).max() < 1e-3
    np.testing.assert_allclose(curl, 2 * np.sin(np.radians(clat[inner])), rtol=1e-3)


def test_off_by_default(setup):
    op, dc, (lon, lat), _ = setup
    _, _, xs = _frames(lon, lat)
    u, v = _en(np.cross([0.3, -0.2, 1.0], xs), lon, lat)
    a = op.resample_vector(u, v, lam=0.03)
    b = op.resample_vector(u, v, lam=0.03, lam_div=0.0, lam_curl=0.0)
    np.testing.assert_array_equal(a.u, b.u)
    np.testing.assert_array_equal(a.v, b.v)
    with pytest.raises(ValueError, match="only with lam_div"):
        op.resample_vector(u, v, lam=0.03, divcurl=dc)


def _coast(lon, lat):
    """Samples with lon in [0, 150) are land (NaN)."""
    return (lon % 360) < 150


@pytest.mark.parametrize("which", ["div", "curl"])
def test_penalty_reduces_what_it_penalises_near_a_coast(setup, which):
    op, dc, (lon, lat), (clon, clat) = setup
    _, _, xs = _frames(lon, lat)
    _, _, xc = _frames(clon, clat)
    rng = np.random.default_rng(3)
    if which == "div":     # rotational field: true divergence 0
        f = lambda x: np.cross(rng_axis, x)
    else:                  # potential flow: gradient of a linear potential, true curl 0
        f = lambda x: rng_axis - (x @ rng_axis)[:, None] * x
    rng_axis = rng.normal(size=3)
    us, vs = _en(f(xs), lon, lat)
    land = _coast(lon, lat)
    us, vs = np.where(land, np.nan, us), np.where(land, np.nan, vs)
    ut, vt = _en(f(xc), clon, clat)
    D, C = dc
    M = D if which == "div" else C
    # measured (rms of the penalised quantity at cells with a valid stencil,
    # relative error): weight 0: 0.0150, 3.0e-4 (50 iterations); 1: 0.0128;
    # 10: 0.0055, 3.0e-4 (452 iterations); 100: 0.0011 (1220 iterations)
    kw = {"lam_div" if which == "div" else "lam_curl": 10.0}
    base = op.resample_vector(us, vs, lam=0.03, min_valid_weight=0.5, max_iter=1000)
    pen = op.resample_vector(us, vs, lam=0.03, min_valid_weight=0.5, divcurl=dc, max_iter=1000, **kw)
    # cells whose whole stencil is valid in both results
    bad = (~np.isfinite(base.u) | ~np.isfinite(pen.u)).astype(float)
    touches_bad = _apply(M.abs() if hasattr(M, "abs") else M, bad, bad) != 0
    ok = _interior(op) & ~touches_bad
    assert ok.sum() > 100
    fill = lambda a: np.where(np.isfinite(a), a, 0.0)
    q_base = np.abs(_apply(M, fill(base.u), fill(base.v))[ok])
    q_pen = np.abs(_apply(M, fill(pen.u), fill(pen.v))[ok])
    assert np.sqrt(np.mean(q_pen**2)) < 0.5 * np.sqrt(np.mean(q_base**2))
    err = lambda r: np.sqrt(np.nanmean((r.u - ut) ** 2 + (r.v - vt) ** 2))
    speed = np.sqrt(np.mean(ut**2 + vt**2))
    assert err(pen) < 1.1 * err(base)
    assert np.array_equal(np.isnan(pen.u), np.isnan(base.u))


def test_penalised_fit_is_linear(setup):
    op, dc, (lon, lat), _ = setup
    _, _, xs = _frames(lon, lat)
    rng = np.random.default_rng(5)
    a = _en(np.cross(rng.normal(size=3), xs), lon, lat)
    b = _en(rng.normal(size=3) - (xs @ rng.normal(size=3))[:, None] * xs, lon, lat)
    kw = dict(lam=0.03, lam_div=0.5, lam_curl=0.2, divcurl=dc, tol=1e-10, max_iter=2000)
    ra, rb = op.resample_vector(*a, **kw), op.resample_vector(*b, **kw)
    rab = op.resample_vector(a[0] + 2 * b[0], a[1] + 2 * b[1], **kw)
    np.testing.assert_allclose(rab.u, ra.u + 2 * rb.u, atol=1e-7)
    np.testing.assert_allclose(rab.v, ra.v + 2 * rb.v, atol=1e-7)


def test_penalty_operator_is_self_adjoint_in_the_cell_weights(setup):
    """The penalised normal operator must be self-adjoint in the Dx inner
    product for the Conjugate Gradient: <a, A b>_Dx == <A a, b>_Dx."""
    op, dc, _, _ = setup
    Q, Q_t, qw, _ = op._divcurl_penalty(0.7, 0.3, dc)
    np.testing.assert_allclose(Q.to_dense().T.numpy(), Q_t.to_dense().numpy())
    K = op.K
    frames = op._cell_frames(op.cell_ids)[:2].numpy()
    P = np.zeros((2 * K, 3 * K))
    for c in range(3):
        P[:K, c * K:(c + 1) * K] = np.diag(frames[0, c])
        P[K:, c * K:(c + 1) * K] = np.diag(frames[1, c])
    Qd = Q.to_dense().numpy()
    w3 = np.tile(op.cell_weight.numpy(), 3)
    A = (P.T @ Qd.T @ np.diag(qw.numpy()) @ Qd @ P) / w3[:, None]     # Dx^-1 P^T Q^T W Q P
    S = np.diag(w3) @ A
    np.testing.assert_allclose(S, S.T, atol=1e-10 * np.abs(S).max())


def test_batch_matches_single_fields(setup):
    op, dc, (lon, lat), _ = setup
    _, _, xs = _frames(lon, lat)
    a = _en(np.cross([0.1, 0.4, 1.0], xs), lon, lat)
    b = _en(np.cross([-0.5, 0.2, 0.3], xs), lon, lat)
    kw = dict(lam=0.03, lam_div=1.0, divcurl=dc, tol=1e-9, max_iter=2000)
    both = op.resample_vector(np.stack([a[0], b[0]]), np.stack([a[1], b[1]]), **kw)
    one = op.resample_vector(*b, **kw)
    np.testing.assert_allclose(both.u[1], one.u, atol=1e-6)


def test_refusals(setup):
    op, dc, (lon, lat), _ = setup
    u = v = np.zeros(op.N)
    with pytest.raises(ValueError, match=">= 0"):
        op.resample_vector(u, v, lam_div=-1.0, divcurl=dc)
    with pytest.raises(ValueError, match="accepts only"):
        op.resample_vector(u, v, lam_div=1.0, divcurl=dc, jacobi=True)
    with pytest.raises(NotImplementedError):
        op.resample_vector_subset(u, v, op.cell_ids[:10], lam_div=1.0, divcurl=dc)
    with pytest.raises(ValueError, match="shape"):
        op.resample_vector(u, v, lam_div=1.0, divcurl=(dc[0], dc[1].to_dense()[:5].to_sparse()))


def test_default_matrices_need_healpix_analyse_158(setup):
    op, _, _, _ = setup
    try:
        from healpix_analyse import HealPixDivCurl
    except ImportError:
        HealPixDivCurl = None
    if HealPixDivCurl is not None and hasattr(HealPixDivCurl, "sparse_matrix"):
        pytest.skip("healpix-analyse has HealPixDivCurl.sparse_matrix(): covered elsewhere")
    u = v = np.zeros(op.N)
    with pytest.raises(ImportError, match="healpix-analyse"):
        op.resample_vector(u, v, lam=0.03, lam_div=1.0)


def _real_divcurl_or_skip():
    try:
        from healpix_analyse import HealPixDivCurl
    except ImportError:
        pytest.skip("healpix-analyse is not installed")
    if not hasattr(HealPixDivCurl, "sparse_matrix"):
        pytest.skip("healpix-analyse has no HealPixDivCurl.sparse_matrix() (healpix-analyse#158)")


@pytest.mark.parametrize("field", ["rotation", "gradient"])
def test_real_matrices_agree_with_the_stand_in(setup, field):
    """Column order (all u, then all v), east/north signs and units (per
    radian) of healpix-analyse's matrices, on fields with known divergence
    and curl. Measured with healpix-analyse#161: 95 % of the cells within
    3e-4 of the exact value; up to 6 % at the four cells next to the pole."""
    _real_divcurl_or_skip()
    from healpix_resample.psf import _healpix_analyse_divcurl

    op, _, _, (clon, clat) = setup
    D, C = _healpix_analyse_divcurl(op, op.cell_ids)
    assert tuple(D.shape) == (op.K, 2 * op.K)
    _, _, xc = _frames(clon, clat)
    s = np.sin(np.radians(clat))
    if field == "rotation":     # div 0, curl 2 sin(lat)
        vec, div, curl = np.cross([0.0, 0.0, 1.0], xc), 0 * s, 2 * s
    else:                       # gradient of z: div -2 sin(lat), curl 0
        vec, div, curl = np.array([0.0, 0.0, 1.0]) - xc[:, 2:] * xc, -2 * s, 0 * s
    u, v = _en(vec, clon, clat)
    ids = op.cell_ids.numpy().astype(np.uint64)
    nb2 = np.asarray(hgn.kth_neighbourhood(ids, LEVEL, 2))
    inner = np.all((nb2 < 0) | np.isin(nb2, ids.astype(np.int64)), axis=1)
    err = np.hypot(_apply(D, u, v) - div, _apply(C, u, v) - curl)[inner] / 2
    assert np.percentile(err, 95) < 1e-3
    assert err.max() < 0.1


def test_real_matrices_in_the_fit(setup):
    """lam_div with the default matrices (divcurl=None) near a coast.
    Measured with healpix-analyse#161, divergence as the real operator sees
    it: 0.0071 without penalty, 0.0013 at weight 10 (447 iterations), same
    error. The narrower stand-in stencil sees almost no change (0.0150 to
    0.0139): the smoothed operator does not penalise grid-scale divergence."""
    _real_divcurl_or_skip()
    from healpix_resample.psf import _healpix_analyse_divcurl
    op, dc, (lon, lat), (clon, clat) = setup
    _, _, xs = _frames(lon, lat)
    _, _, xc = _frames(clon, clat)
    axis = np.random.default_rng(3).normal(size=3)
    us, vs = _en(np.cross(axis, xs), lon, lat)
    land = _coast(lon, lat)
    us, vs = np.where(land, np.nan, us), np.where(land, np.nan, vs)
    ut, vt = _en(np.cross(axis, xc), clon, clat)
    kw = dict(lam=0.03, min_valid_weight=0.5, max_iter=1000)
    base = op.resample_vector(us, vs, **kw)
    pen = op.resample_vector(us, vs, lam_div=10.0, **kw)
    D = _healpix_analyse_divcurl(op, op.cell_ids)[0]
    bad = (~np.isfinite(base.u)).astype(float)
    ok = _interior(op) & (_apply(D.abs(), bad, bad) == 0)
    fill = lambda a: np.where(np.isfinite(a), a, 0.0)
    q = lambda r: np.sqrt(np.mean(_apply(D, fill(r.u), fill(r.v))[ok] ** 2))
    assert q(pen) < 0.3 * q(base)
    err = lambda r: np.sqrt(np.nanmean((r.u - ut) ** 2 + (r.v - vt) ** 2))
    assert err(pen) < 1.1 * err(base)

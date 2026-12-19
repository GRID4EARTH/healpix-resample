"""
tests/test_psf_batch_stopping.py

Each row of a batched PSF fit stops on its own tolerance (#151). Before, the
Conjugate Gradient stopped when the largest row residual fell below
``tol * |b|`` with ``|b|`` the norm of *all* rows, so a small row next to a
large one stopped short of its own tolerance and failed the per-row
convergence check (``PSFConvergenceWarning``).

CPU-only, following `tests/test_psf.py`.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler
from healpix_resample.psf import PSFConvergenceWarning, conjugate_gradient


@pytest.fixture(scope="module")
def op():
    lon, lat = np.meshgrid(np.linspace(0, 0.3, 60), np.linspace(0, 0.3, 60))
    return PSFResampler(lon.ravel(), lat.ravel(), level=12, Npt=9, threshold=0.1,
                        dtype=torch.float64, verbose=False)


@pytest.fixture(scope="module")
def fields(op):
    rng = np.random.default_rng(0)
    return rng.normal(size=(2, op.N))


def _quiet(op, val, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = op.resample(val, **kw)
    return res, [w for w in caught if issubclass(w.category, PSFConvergenceWarning)]


def _former_cg(A, b, weight, tol, max_iter):
    """The Conjugate Gradient before #151 (shared stopping test), for one
    row: the reference for 'unchanged bit for bit'."""
    wdot = lambda u, v: (u * v) @ weight
    x = torch.zeros_like(b)
    r = b - A(x)
    p = r.clone()
    rs_old = wdot(r, r)
    b_norm = torch.sqrt(torch.sum(wdot(b, b)))
    n = 0
    for k in range(max_iter):
        Ap = A(p)
        denom = wdot(p, Ap)
        alpha = torch.where(denom != 0, rs_old / torch.where(denom != 0, denom, 1.0), 0.0)
        x.addcmul_(alpha.reshape(-1, 1), p)
        r.addcmul_(alpha.reshape(-1, 1), Ap, value=-1.0)
        rs_new = wdot(r, r)
        n = k + 1
        if torch.max(torch.sqrt(rs_new)) <= tol * b_norm:
            break
        beta = torch.where(rs_old != 0, rs_new / torch.where(rs_old != 0, rs_old, 1.0), 0.0)
        p.mul_(beta.reshape(-1, 1)).add_(r)
        rs_old = rs_new
    return x, n


def test_single_row_is_unchanged_bit_for_bit(op, fields):
    M_t, MT_t = op._cg_transposes()
    from healpix_resample.psf import _rmatmul
    A = lambda v: _rmatmul(_rmatmul(v, None, MT_t), None, M_t) + 1e-2 * v
    b = _rmatmul(torch.as_tensor(fields[:1], dtype=torch.float64), None, M_t)
    x_new, info = conjugate_gradient(A, b, max_iter=500, tol=1e-6, verbose=False, weight=op.cell_weight)
    x_old, n_old = _former_cg(A, b, op.cell_weight, 1e-6, 500)
    assert int(info["niters"]) == n_old
    assert torch.equal(x_new, x_old)


def test_small_row_next_to_a_large_row_meets_its_own_tolerance(op, fields):
    a, b = fields
    kw = dict(lam=1e-2, tol=1e-6, max_iter=500)
    alone, w_alone = _quiet(op, a, **kw)
    batch, w_batch = _quiet(op, np.stack([a, 1000 * b]), **kw)
    assert not w_alone and not w_batch
    ref = op.resample(a, lam=1e-2, tol=1e-12, max_iter=3000).cell_data
    scale = np.abs(ref).max()
    err_alone = np.abs(alone.cell_data - ref).max() / scale
    err_batch = np.abs(batch.cell_data[0] - ref).max() / scale
    assert err_batch <= 1.2 * err_alone + 1e-9


def test_rows_of_equal_size_no_warning(op, fields):
    _, w = _quiet(op, np.stack([fields[0], fields[1], -fields[0]]), lam=1e-2, tol=1e-6, max_iter=500)
    assert not w


def test_zero_row_next_to_a_nonzero_row(op, fields):
    a = fields[0]
    ref = op.resample(np.zeros_like(a), lam=1e-2).cell_data
    res, w = _quiet(op, np.stack([np.zeros_like(a), a]), lam=1e-2, tol=1e-6, max_iter=500)
    assert not w
    np.testing.assert_array_equal(res.cell_data[0], ref)


@pytest.mark.parametrize("kw", [dict(clip=("input", "input")), dict(conservative=True),
                                dict(clip=("input", "input"), conservative=True)])
def test_bounded_and_conservative_batches(op, fields, kw):
    a, b = fields
    val = np.stack([a + 5.0, 1000 * (b + 5.0)])
    res, w = _quiet(op, val, lam=1e-2, tol=1e-6, max_iter=500, **kw)
    assert not w
    assert np.isfinite(res.cell_data).all()


def test_converged_rows_do_not_move():
    """conjugate_gradient on a diagonal operator: a row whose residual is
    already below its tolerance after one step keeps its value while a
    slower row goes on."""
    d = torch.tensor([1.0, 2.0, 3.0, 50.0], dtype=torch.float64)
    A = lambda v: v * d
    b = torch.stack([torch.ones(4, dtype=torch.float64) * torch.tensor([1., 0, 0, 0], dtype=torch.float64),
                     torch.ones(4, dtype=torch.float64)])
    x, info = conjugate_gradient(A, b, max_iter=50, tol=1e-10, verbose=False)
    np.testing.assert_allclose(x[0].numpy(), [1.0, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(x[1].numpy(), (1.0 / d).numpy(), rtol=1e-9)


@pytest.mark.parametrize("batch", [1, 2])
def test_zero_row_with_a_warm_start_goes_to_zero(batch):
    # a zero right-hand side has the solution 0, whatever x0 is
    from healpix_resample.psf import conjugate_gradient

    d = torch.tensor([1.0, 2.0, 3.0, 50.0], dtype=torch.float64)
    b = torch.stack([torch.zeros(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64)])[:batch]
    x, _ = conjugate_gradient(
        lambda v: v * d, b, x0=torch.ones_like(b), max_iter=50, tol=1e-10, verbose=False
    )
    np.testing.assert_allclose(x[0].numpy(), 0.0, atol=1e-12)
    if batch == 2:
        np.testing.assert_allclose(x[1].numpy(), (1.0 / d).numpy(), rtol=1e-10)

"""
tests/test_psf_bounded_undamped.py

Bounded PSF fit without damping (``clip`` with ``lam=0``) on a source coarser
than the cells (#182).

With more cells than samples and no damping, the bounded least-squares
problem has no unique solution. The active-set loop of
``bounded_least_squares_cg`` then stops at its limits, with
``PSFConvergenceWarning``. The values it returns are those of one solver path.

#182 compared an ERA5 sea-ice conversion made with commit f9f141b and one made
with release 2026.12.1. The trial's converter (healpix-convert b069176) redid
every fit raising ``PSFConvergenceWarning`` with ``lam=0.03``; the re-run
(healpix-convert cce412b, ``lam=0``) did not, so it kept the ``lam=0`` fit. At
``lam=0.03`` the release reproduces the trial's store to float32 precision.
The solver path itself did not change: f9f141b and 2026.12.1 give the same
bounded fit, bit for bit, on the case below. These tests check that path
within tolerances (the cells left at a bound depend on the platform's
rounding), so a later change to it shows up here, and pin the damped fit. They also check that the path does not
depend on the thread count, the neighbour-search backend or the batching,
and that a small damping makes the fit converge.

CPU-only, following ``tests/test_psf.py``.
"""
from __future__ import annotations

import platform
import warnings

import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler, _backend
from healpix_resample._convergence import PSFConvergenceWarning

LEVEL = 8
CLIP = (0.0, 1.0)

# Bit-for-bit checks on x86-64 only, as in tests/test_knn_rust.py: elsewhere
# torch's vectorised kernels may round differently in the last bit, and an
# undamped bounded fit can amplify that.
STRICT = platform.machine().lower() in ("x86_64", "amd64")


def ice_edge():
    """A sharp 0/1 field (sea-ice-like edge) on a regular 0.5 degree lon/lat
    grid at 60-75 N: 1200 samples for 2250 level-8 cells."""
    d = 0.5
    lon, lat = np.meshgrid(np.arange(0.0, 20.0, d), np.arange(60.0 + d / 2, 75.0, d))
    lon, lat = lon.ravel(), lat.ravel()
    edge = 67.0 + 3.0 * np.sin(np.deg2rad(18 * lon))
    return lon, lat, (lat > edge).astype(np.float64)


@pytest.fixture(scope="module")
def case():
    return ice_edge()


@pytest.fixture(scope="module")
def op(case):
    lon, lat, _ = case
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # no Rust extension
        return PSFResampler(lon, lat, LEVEL, dtype=torch.float64)


def fit(op, val, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = op.resample(val, clip=CLIP, **kw)
    return res, caught


def convergence_warnings(caught):
    return [w for w in caught if issubclass(w.category, PSFConvergenceWarning)]


def assert_same(a, b, atol):
    if STRICT:
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)


# ─────────────────────────────────────────────────────────────────────────────
# The case is the one of #182: underdetermined, undamped, bounded
# ─────────────────────────────────────────────────────────────────────────────

def test_case_is_underdetermined(op):
    assert op.K > op.N


def test_undamped_bounded_fit_does_not_converge(op, case):
    res, caught = fit(op, case[2], lam=0.0)
    assert convergence_warnings(caught), "lam=0 with clip was expected to stop at its limits"


def test_undamped_bounded_fit_stays_near_its_reference(op, case):
    """The values of f9f141b and of release 2026.12.1, which agree bit for
    bit on one machine (Windows, x86-64). The fit has no unique solution, so
    the cells left exactly at a bound depend on rounding, hence on the
    platform and the BLAS (1 041 instead of 1 044 at 1 on Linux CI): only
    tolerances here. A change beyond them is a change of the solver path of
    the undamped bounded fit: if it is intended, say so in the changelog and
    update these numbers."""
    h = np.asarray(fit(op, case[2], lam=0.0)[0].cell_data)
    assert np.all((h >= CLIP[0]) & (h <= CLIP[1]))
    n_low, n_high = int((h <= 0).sum()), int((h >= 1).sum())
    assert abs(n_low - 1183) <= 25 and abs(n_high - 1044) <= 25
    assert h.sum() == pytest.approx(1055.95419968867, rel=1e-3)


def test_damped_bounded_fit_is_pinned(op, case):
    """With lam=1e-2 the bounded fit has a unique solution and converges: its
    sum and norm agree to 1e-8 between float32 and float64, so they are
    pinned tightly. The cells left exactly at a bound still depend on
    rounding (1 002 at 1 in float64, 989 in float32) and are not pinned."""
    res, caught = fit(op, case[2], lam=1e-2)
    assert not convergence_warnings(caught)
    h = np.asarray(res.cell_data)
    assert h.sum() == pytest.approx(1052.37059299, rel=1e-6)
    assert np.sqrt(np.sum(h * h)) == pytest.approx(32.3774679689, rel=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# Reproducible: same call, new operator, threads, backend, batch
# ─────────────────────────────────────────────────────────────────────────────

def test_repeated_call_and_new_operator_give_the_same_fit(op, case):
    lon, lat, val = case
    a = np.asarray(fit(op, val, lam=0.0)[0].cell_data)
    b = np.asarray(fit(op, val, lam=0.0)[0].cell_data)
    np.testing.assert_array_equal(a, b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        op2 = PSFResampler(lon, lat, LEVEL, dtype=torch.float64)
    c = np.asarray(fit(op2, val, lam=0.0)[0].cell_data)
    np.testing.assert_array_equal(a, c)


def test_thread_count_does_not_change_the_fit(op, case):
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        a = np.asarray(fit(op, case[2], lam=0.0)[0].cell_data)
        torch.set_num_threads(4)
        b = np.asarray(fit(op, case[2], lam=0.0)[0].cell_data)
    finally:
        torch.set_num_threads(before)
    assert_same(a, b, atol=1e-6)


@pytest.mark.skipif(_backend._rust is None, reason="Rust extension not built")
def test_rust_and_torch_neighbour_search_give_the_same_fit(case):
    lon, lat, val = case
    out = []
    for backend in ("torch", "rust"):
        op = PSFResampler(lon, lat, LEVEL, dtype=torch.float64, backend=backend)
        res = fit(op, val, lam=0.0)[0]
        out.append((np.asarray(res.cell_ids), np.asarray(res.cell_data)))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    assert_same(out[0][1], out[1][1], atol=1e-6)


def test_batch_row_matches_the_one_row_fit(op, case):
    """Each batch row stops on its own tolerance (#151): the fit of a row
    does not depend on the rows next to it, up to the solver tolerance."""
    val = case[2]
    one = np.asarray(fit(op, val, lam=0.0)[0].cell_data)
    rows = np.stack([val, 0.5 * val, np.zeros_like(val)])
    batch = np.asarray(fit(op, rows, lam=0.0)[0].cell_data)
    np.testing.assert_allclose(batch[0], one, rtol=0, atol=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# A small damping makes it converge; the warning says so
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("lam", [1e-2])
def test_damped_bounded_fit_converges(op, case, lam):
    damped, caught = fit(op, case[2], lam=lam)
    assert not convergence_warnings(caught)
    undamped = fit(op, case[2], lam=0.0)[0]
    assert int(damped.cg_niters) < int(undamped.cg_niters)
    h = np.asarray(damped.cell_data)
    assert np.all((h >= CLIP[0]) & (h <= CLIP[1]))


def test_warning_of_undamped_bounded_fit_suggests_damping(op, case):
    caught = convergence_warnings(fit(op, case[2], lam=0.0)[1])
    message = str(caught[0].message)
    assert "ran with lam=0 and more cells than samples" in message
    assert "no unique solution" in message


def test_no_damping_hint_when_damped(op, case):
    """A damped bounded fit stopped early still warns, without the hint."""
    caught = convergence_warnings(fit(op, case[2], lam=1e-2, max_iter=3)[1])
    assert caught
    assert "ran with lam=0" not in str(caught[0].message)

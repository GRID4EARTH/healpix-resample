"""
tests/test_psf_vector_spin1.py

The PSF vector mode (#148) against spin-1 spherical-harmonic transforms (#152),
with `healpix_resample.diagnostics.vector_spin1_check`.

The direct-sum stand-in runs everywhere: small degrees, exact by construction.
The `RingSHT` backend needs the spin-1 ring transforms of healpix-analyse PR #160
and is skipped until they are installed.

CPU-only.
"""
from __future__ import annotations

import numpy as np
import pytest

from healpix_resample.diagnostics.vector_spin1_check import (
    DirectSpin1Grid, _per_degree, alm_layout, build, compare, random_alm, reduced_gaussian_grid,
    require_ring_spin1,
)

LMAX = 8


@pytest.fixture(scope="module")
def report():
    op, src, dst, clat = build(level=4, n=24, lmax=LMAX, backend="direct")
    return compare(op, src, dst, clat, LMAX, lam=0.03)


def test_stand_in_is_exact():
    lon, lat = reduced_gaussian_grid(16)
    grid = DirectSpin1Grid(lon, lat, LMAX)
    E, B = random_alm(LMAX, seed=1)
    E2, B2 = grid.analysis(*grid.synthesis(E, B))
    np.testing.assert_allclose(E2[1:], E[1:], atol=1e-12)   # l = 0 carries no vector
    np.testing.assert_allclose(B2[1:], B[1:], atol=1e-12)


def test_per_degree_weights_m0_once_and_m_positive_twice():
    """Degree 3 with a zonal part (a_30 = 1, power 1) and a non-zonal part
    (a_31 = 1/sqrt(2), power 2 |a_31|**2 = 1). Doubling the zonal part and
    dropping the other gives a cross power of 2 for a true power of 2."""
    ls, ms = alm_layout(LMAX)
    true = np.zeros(ls.size, dtype=complex)
    true[(ls == 3) & (ms == 0)] = 1.0
    true[(ls == 3) & (ms == 1)] = 1 / np.sqrt(2)
    out = np.where(ms == 0, 2 * true, 0)
    transfer, coherence = _per_degree(out, true, LMAX)
    assert transfer[3] == pytest.approx(1.0)
    assert coherence[3] == pytest.approx(1 / np.sqrt(2))


def test_vector_mode_treats_divergent_and_rotational_parts_alike(report):
    m = report["methods"]["vector"]
    tE, tB = np.asarray(m["transfer_E"][1:]), np.asarray(m["transfer_B"][1:])
    # measured: equal to 1e-3, within 3.4 % of 1 up to l = 8
    assert np.abs(tE - tB).max() < 5e-3
    assert np.abs(tE - 1).max() < 0.05 and np.abs(tB - 1).max() < 0.05
    assert min(m["coherence_E"][1:]) > 0.999 and min(m["coherence_B"][1:]) > 0.999


def test_vector_mode_beats_two_scalars_near_the_poles(report):
    vec = report["methods"]["vector"]["rms_error_by_band"]
    two = report["methods"]["two_scalars"]["rms_error_by_band"]
    # measured: 0.023 against 0.068 (south), 0.024 against 0.087 (north)
    for band in ("-90..-60", "60..90"):
        assert vec[band] < 0.5 * two[band]
    for band in ("-30..0", "0..30"):     # no frame error near the equator
        assert vec[band] < 1.5 * two[band]


def test_ring_sht_backend_when_available():
    try:
        require_ring_spin1()
    except ImportError as exc:
        pytest.skip(str(exc))
    op, src, dst, clat = build(level=4, n=24, lmax=LMAX, backend="ring_sht")
    rep = compare(op, src, dst, clat, LMAX, lam=0.03)
    # measured with healpix-analyse#160: spin-1 route 7e-15; vector mode
    # |tE - tB| 4.6e-4, error near the poles 0.008 against 0.05 for two scalars
    assert rep["methods"]["spin1"]["rms_error"] < 1e-10
    m = rep["methods"]["vector"]
    assert np.abs(np.asarray(m["transfer_E"][1:]) - np.asarray(m["transfer_B"][1:])).max() < 5e-3
    two = rep["methods"]["two_scalars"]["rms_error_by_band"]
    for band in ("-90..-60", "60..90"):
        assert m["rms_error_by_band"][band] < 0.5 * two[band]


def test_ring_sht_matches_the_stand_in():
    """Same field from both backends: RingSHT coefficients are sqrt(l(l+1))
    times the stand-in's (east/north and sign conventions agree)."""
    try:
        require_ring_spin1()
    except ImportError as exc:
        pytest.skip(str(exc))
    from healpix_resample.diagnostics.vector_spin1_check import RingSHTGrid, alm_layout
    lon, lat = reduced_gaussian_grid(16)
    E, B = random_alm(LMAX, seed=2)
    ls, _ = alm_layout(LMAX)
    f = np.sqrt(ls * (ls + 1.0))
    ud, vd = DirectSpin1Grid(lon, lat, LMAX).synthesis(E, B)
    ur, vr = RingSHTGrid(lon, lat, LMAX).synthesis(E * f, B * f)
    np.testing.assert_allclose(ur, ud, atol=1e-8)
    np.testing.assert_allclose(vr, vd, atol=1e-8)


def test_missing_ring_spin1_is_reported():
    try:
        require_ring_spin1()
    except ImportError as exc:
        assert "healpix-analyse" in str(exc)
    else:
        pytest.skip("RingSHT spin-1 methods are installed")

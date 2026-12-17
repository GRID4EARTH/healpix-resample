"""Tests of ScanResampler (issue #158)."""

import healpix_geo
import numpy as np
import pytest
import torch
from scipy.signal import welch

from healpix_resample import ScanResampler, level_for_spacing
from healpix_resample.psf_geometry import cell_size_m
from healpix_resample.scan import EARTH_RADIUS_M


def great_circle(n, spacing_m, lon0=10.0, lat0=0.2, az_deg=45.0):
    """``n`` points every ``spacing_m`` along a great circle (and their abscissa)."""
    d = np.arange(n) * spacing_m / EARTH_RADIUS_M
    az, la0, lo0 = np.radians(az_deg), np.radians(lat0), np.radians(lon0)
    lat = np.arcsin(np.sin(la0) * np.cos(d) + np.cos(la0) * np.sin(d) * np.cos(az))
    lon = lo0 + np.arctan2(
        np.sin(az) * np.sin(d) * np.cos(la0), np.cos(d) - np.sin(la0) * np.sin(lat)
    )
    return np.degrees(lon), np.degrees(lat), np.arange(n) * spacing_m


def smooth(a):
    return np.sin(2 * np.pi * a / 20e3) + 0.5 * np.sin(2 * np.pi * a / 7e3)


# 1. the path: every crossed cell, in a chain without gap, none beside the track
def test_diagonal_track_cells_form_a_chain():
    level = 18  # about 25 m cells; samples every 60 m leave cells without sample
    lon, lat, a = great_circle(400, 60.0)
    op = ScanResampler(lon, lat, level=level)
    # dense reference trace of the same line, every 1 m
    rlon, rlat, _ = great_circle(int(a[-1]) + 1, 1.0)
    ref = np.asarray(healpix_geo.nested.lonlat_to_healpix(rlon, rlat, level, ellipsoid="WGS84"))
    path = set(op.cell_ids.tolist())
    assert path <= set(ref.tolist()), "a path cell is not crossed by the track"
    # cells of the reference the path misses are only clipped corners
    missed = ~np.isin(ref, op.cell_ids)
    assert missed.mean() < 0.01
    # consecutive path cells touch each other (edge or corner)
    neigh = np.asarray(healpix_geo.nested.kth_neighbourhood(op.cell_ids, level, 1))
    for i in range(op.K - 1):
        assert op.cell_ids[i + 1] in neigh[i]
    # every path cell gets a value, including those without a sample, and a
    # linear signal stays within the range of the samples
    res = op.resample(a.copy())
    assert np.isfinite(res.cell_data).all()
    assert (~op.supported).any(), "the test needs cells that frame no sample"
    assert res.cell_data.min() >= a.min() - 1e-9 and res.cell_data.max() <= a.max() + 1e-9


# 2. the map gives the samples back when the cells are smaller than the spacing
def test_smooth_signal_is_reproduced():
    lon, lat, a = great_circle(2000, 300.0)
    s = smooth(a)
    op = ScanResampler(lon, lat, level=16)  # about 100 m cells
    back = op.at_samples(op.resample(s).cell_data)
    assert np.sqrt(np.mean((back - s) ** 2)) < 1e-6 * s.std()


# 3. a flagged sample is left out, and its cell is filled from its neighbours
def test_flagged_sample_is_left_out():
    lon, lat, a = great_circle(800, 300.0)
    s = smooth(a)
    bad = 400
    spiked = s.copy()
    spiked[bad] = 1e3
    w = np.ones_like(s)
    w[bad] = 0.0
    op = ScanResampler(lon, lat, level=16)
    flagged = op.resample(spiked, weights=w)
    keep = np.arange(s.size) != bad
    op2 = ScanResampler(lon[keep], lat[keep], level=16)
    dropped = op2.resample(s[keep])
    assert np.array_equal(np.sort(op.cell_ids), np.sort(op2.cell_ids))
    order = np.argsort(op.cell_ids)
    order2 = np.argsort(op2.cell_ids)
    np.testing.assert_allclose(
        flagged.cell_data[order], dropped.cell_data[order2], rtol=0, atol=1e-9 * s.std()
    )
    cell = healpix_geo.nested.lonlat_to_healpix(lon[bad : bad + 1], lat[bad : bad + 1], 16, ellipsoid="WGS84")[0]
    value = flagged.cell_data[op.cell_ids == cell][0]
    lo, hi = min(s[bad - 1], s[bad + 1]), max(s[bad - 1], s[bad + 1])
    assert lo - 1e-9 <= value <= hi + 1e-9


# 4. the along-track spectrum of the map equals the input spectrum
def test_spectrum_is_kept():
    rng = np.random.default_rng(158)
    n = 8192
    lon, lat, a = great_circle(n, 300.0, lat0=-30.0, az_deg=20.0)
    s = np.cumsum(rng.standard_normal(n)) * 0.05 + rng.standard_normal(n)  # red + white
    op = ScanResampler(lon, lat, level=16)
    back = op.at_samples(op.resample(s).cell_data)
    _, p_in = welch(s, nperseg=512)
    _, p_map = welch(back, nperseg=512)
    assert np.max(np.abs(p_map[1:] / p_in[1:] - 1)) < 0.01


# 5. level="auto": one level finer than the coarsest level whose cell is at most the spacing
@pytest.mark.parametrize("spacing", [300.0, 6400.0, 50.0])
def test_auto_level(spacing):
    lon, lat, _ = great_circle(200, spacing)
    op = ScanResampler(lon, lat)
    assert op.level == level_for_spacing(op.spacing_m) + 1
    assert cell_size_m(op.level - 1) <= op.spacing_m < cell_size_m(op.level - 2)
    assert abs(op.spacing_m - spacing) < 1e-6 * spacing


# --- runs, NaN, torch, robust weights
def test_a_single_dropped_sample_does_not_cut_the_run():
    # EarthCARE CPR drops about one profile in 14: a step of twice the median
    lon, lat, _ = great_circle(300, 300.0)
    t = np.arange(300) * 0.05
    keep = np.ones(300, dtype=bool)
    keep[100] = False  # one sample missing: dt = 2 x median, same run
    keep[[200, 201]] = False  # two in a row: dt = 3 x median, new run
    op = ScanResampler(lon[keep], lat[keep], level=16, time=t[keep], jump_factor=10.0)
    assert op.n_runs == 2
    assert ScanResampler(lon[keep], lat[keep], level=16, time=t[keep], gap_factor=1.5, jump_factor=10.0).n_runs == 3


def test_runs_are_cut_at_gaps_and_jumps():
    lon, lat, a = great_circle(300, 300.0)
    t = np.arange(300) * 0.05
    t[100:] += 10.0  # a time gap
    lon2 = lon.copy()
    lon2[200:] += 1.0  # a jump of about 110 km
    op = ScanResampler(lon2, lat, level=16, time=t)
    assert op.n_runs == 3
    assert np.array_equal(np.unique(op.run_id), [0, 1, 2])
    assert op.abscissa_m[100] == 0.0 and op.abscissa_m[200] == 0.0
    op_lab = ScanResampler(lon, lat, level=16, runs=np.repeat([0, 1], 150))
    assert op_lab.n_runs == 2
    # a run never takes values from another run: the samples are given back
    s = smooth(a)
    back = op.at_samples(op.resample(s).cell_data)
    assert np.sqrt(np.mean((back - s) ** 2)) < 1e-6 * s.std()


def test_nan_samples_and_positions_get_no_weight():
    lon, lat, a = great_circle(500, 300.0)
    s = smooth(a)
    s_nan = s.copy()
    s_nan[250] = np.nan
    w = np.ones_like(s)
    w[250] = 0.0
    op = ScanResampler(lon, lat, level=16)
    np.testing.assert_allclose(
        op.resample(s_nan).cell_data, op.resample(s, weights=w).cell_data, atol=1e-12
    )
    lon_nan = lon.copy()
    lon_nan[10] = np.nan
    op_nan = ScanResampler(lon_nan, lat, level=16)
    assert op_nan.run_id[10] == -1
    assert op_nan.matrix[10].nnz == 0
    assert np.isfinite(op_nan.resample(s).cell_data).all()


def test_torch_in_torch_out():
    lon, lat, a = great_circle(300, 300.0)
    s = smooth(a)
    op = ScanResampler(lon, lat, level=16)
    res_t = op.resample(torch.as_tensor(s))
    assert isinstance(res_t.cell_data, torch.Tensor)
    np.testing.assert_allclose(res_t.cell_data.numpy(), op.resample(s).cell_data, atol=1e-12)


def test_huber_weights_reduce_an_unflagged_spike():
    lon, lat, a = great_circle(600, 300.0)
    s = smooth(a)
    rng = np.random.default_rng(1)
    noisy = s + 0.01 * rng.standard_normal(s.size)
    noisy[300] += 20.0
    # cells larger than the spacing (about 800 m for 300 m): several samples
    # per cell, so the fit is overdetermined and the weights matter
    op = ScanResampler(lon, lat, level=13)
    plain = op.resample(noisy)
    robust = op.resample(noisy, robust="huber")
    cells = np.unique(op.matrix[295:306].nonzero()[1])
    truth = op.resample(s).cell_data[cells]
    err_plain = np.abs(plain.cell_data[cells] - truth).max()
    err_robust = np.abs(robust.cell_data[cells] - truth).max()
    assert err_robust < 0.5 * err_plain


def test_cell_order():
    lon, lat, _ = great_circle(300, 300.0)
    by_cell = ScanResampler(lon, lat, level=16, order="cell")
    assert np.all(np.diff(by_cell.cell_ids) > 0)
    by_path = ScanResampler(lon, lat, level=16)
    assert np.array_equal(np.sort(by_path.cell_ids), by_cell.cell_ids)

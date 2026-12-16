"""Quality bits, residual and along-track diagnostics of ScanResampler (#161)."""

import subprocess
import sys

import healpix_geo
import numpy as np
import pytest

from healpix_resample import ScanResampler
from healpix_resample.diagnostics import track
from healpix_resample.scan import (
    QUALITY_FLAGGED_LEFT_OUT,
    QUALITY_INTERPOLATED,
    QUALITY_LARGE_RESIDUAL,
    QUALITY_NO_VALUE,
    QUALITY_RUN_EDGE,
    noise_from_differences,
)
from test_scan import great_circle, smooth

LEVEL = 13  # about 780 m cells, 2-3 samples per cell at 300 m


def synthetic():
    """Two runs (a jump between them), a long stretch without data, two
    flagged samples and one spike."""
    n = 600
    lon, lat, a = great_circle(n + 20, 300.0)
    keep = np.r_[0:300, 320 : n + 20]  # 6 km jump: two runs
    lon, lat, a = lon[keep], lat[keep], a[keep]
    rng = np.random.default_rng(161)
    vals = smooth(a) + 0.05 * rng.standard_normal(n)
    w = np.ones(n)
    flagged = np.array([80, 210])
    w[flagged] = 0.0
    vals[flagged] = 50.0  # would be visible if used
    w[400:440] = 0.0  # 12 km without data: no value there
    spike = 500
    vals[spike] += 20.0
    return lon, lat, a, vals, w, flagged, spike


def cells_of(lon, lat):
    return np.asarray(healpix_geo.nested.lonlat_to_healpix(lon, lat, LEVEL, ellipsoid="WGS84"))


def bit_cells(res, op, bit):
    return set(op.cell_ids[(res.quality & bit) > 0].tolist())


@pytest.fixture(scope="module")
def case():
    lon, lat, a, vals, w, flagged, spike = synthetic()
    op = ScanResampler(lon, lat, level=LEVEL)
    res = op.resample(vals, weights=w, robust="huber")
    return lon, lat, vals, w, flagged, spike, op, res


def test_quality_shape_and_dtype(case):
    *_, op, res = case
    assert res.quality.shape == (op.K,) and res.quality.dtype == np.uint8
    assert res.residual.shape == (op.K,)


def test_flagged_bit_on_the_flagged_cells_only(case):
    lon, lat, vals, w, flagged, spike, op, res = case
    assert bit_cells(res, op, QUALITY_FLAGGED_LEFT_OUT) == set(cells_of(lon[w == 0], lat[w == 0]).tolist())
    # the flagged value (50) did not leak into the map
    assert np.nanmax(res.cell_data) < 5


def test_interpolated_bit_on_cells_without_used_sample(case):
    lon, lat, vals, w, flagged, spike, op, res = case
    used = set(cells_of(lon[w > 0], lat[w > 0]).tolist())
    expected = {c for c, v in zip(op.cell_ids.tolist(), res.cell_data) if c not in used and np.isfinite(v)}
    assert bit_cells(res, op, QUALITY_INTERPOLATED) == expected
    assert expected  # corner cells and the ends of the stretch without data


def test_no_value_bit_is_nan(case):
    *_, op, res = case
    assert ((res.quality & QUALITY_NO_VALUE) > 0).tolist() == np.isnan(res.cell_data).tolist()
    assert np.isnan(res.cell_data).sum() > 0  # the 12 km stretch


def test_run_edge_bit_on_first_and_last_cells_of_each_run(case):
    lon, lat, vals, w, flagged, spike, op, res = case
    assert op.n_runs == 2
    ends = [0, 299, 300, len(lon) - 1]
    assert bit_cells(res, op, QUALITY_RUN_EDGE) == set(cells_of(lon[ends], lat[ends]).tolist())


def test_large_residual_bit_on_the_spike_cell_only(case):
    lon, lat, vals, w, flagged, spike, op, res = case
    assert bit_cells(res, op, QUALITY_LARGE_RESIDUAL) == set(cells_of(lon[[spike]], lat[[spike]]).tolist())


def test_residual_is_rms_of_used_samples_in_cell(case):
    lon, lat, vals, w, flagged, spike, op, res = case
    pred = op.at_samples(res.cell_data)
    sc = cells_of(lon, lat)
    for k in np.flatnonzero(np.isfinite(res.residual))[:50]:
        sel = (sc == op.cell_ids[k]) & (w > 0)
        np.testing.assert_allclose(res.residual[k], np.sqrt(np.mean((pred[sel] - vals[sel]) ** 2)), rtol=1e-9)
    no_used = ~np.isin(op.cell_ids, sc[w > 0])
    assert np.isnan(res.residual[no_used]).all()


def test_noise_from_differences():
    rng = np.random.default_rng(0)
    x = 0.3 * rng.standard_normal(20000)
    assert noise_from_differences(x) == pytest.approx(0.3, rel=0.03)
    prof = np.stack([x, 2 * x], axis=1)
    np.testing.assert_allclose(noise_from_differences(prof), [0.3, 0.6], rtol=0.03)


def test_quality_for_profiles(case):
    lon, lat, vals, w, flagged, spike, op, res = case
    both = op.resample(np.stack([vals, vals], axis=1), weights=w, robust="huber")
    assert both.quality.shape == (2, op.K)
    np.testing.assert_array_equal(both.quality[0], res.quality)
    np.testing.assert_array_equal(both.quality[1], res.quality)


# --- diagnostics
def test_spectrum_of_a_sine_peaks_at_its_wavenumber():
    a = np.arange(8192) * 300.0
    k, psd = track.along_track_spectrum(np.sin(2 * np.pi * a / 30e3), abscissa_m=a)
    assert abs(np.log(k[np.nanargmax(psd)] / (1 / 30e3))) < 0.3


def test_smooth_case_difference_spectrum_far_below_input():
    v, mp, x, run = track.synthetic_case()
    sp = track.track_spectra(v, mp, x, run)
    good = np.isfinite(sp["input"]) & (sp["input"] > 0) & np.isfinite(sp["difference"])
    assert good.sum() > 10
    assert np.all(sp["difference"][good] <= 1e-6 * sp["input"][good])


def test_difference_histogram_and_ks():
    rng = np.random.default_rng(1)
    v = rng.standard_normal(5000)
    mp = v + 1e-3 * rng.standard_normal(5000)
    edges, counts, small = track.difference_histogram(v, mp)
    assert counts.sum() + small == 5000 and edges.size == counts.size + 1
    assert track.ks_test(v, mp).pvalue > 0.5


def test_figure_cli(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "out.png"
    r = subprocess.run(
        [sys.executable, "-m", "healpix_resample.diagnostics.track", "--synthetic", str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert out.stat().st_size > 10_000
    fig = track.track_figure(*track.synthetic_case())
    assert len(fig.axes) == 3

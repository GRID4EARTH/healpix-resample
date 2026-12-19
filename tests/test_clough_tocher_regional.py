"""Spherical chart coverage, representation invariance and actual field seams."""
import warnings

import healpix_geo
import numpy as np
import pytest
import torch

from healpix_resample import CloughTocherResampler
from healpix_resample._regional_ct import RegionalCT, xyz
from healpix_resample.clough_tocher import InsufficientHaloWarning


def globe(n=1800):
    k = np.arange(n)
    # Binary-fraction longitudes preserve the same floating-point geometry
    # under the exact signed/unsigned convention transformation.
    lon = (k * 137.5078125 + 180) % 360 - 180
    lat = np.degrees(np.arcsin(1 - 2 * (k + .5) / n))
    return np.r_[lon, 32., -75.], np.r_[lat, 90., -90.]


def field(lon, lat):
    p = xyz(np.asarray(lon), np.asarray(lat))
    return .4 + .2 * p[:, 0] - .3 * p[:, 1] + .1 * p[:, 2] ** 2


@pytest.fixture(scope="module")
def samples():
    return globe()


@pytest.fixture(scope="module")
def model(samples):
    return RegionalCT(*samples, level=4, region_level=2, halo_resolutions=2,
                      radius=6371000., dtype=torch.float64, device=torch.device("cpu"),
                      grad_det_floor_rel=1e-9)


@pytest.fixture(scope="module")
def model32(samples):
    return RegionalCT(*samples, level=4, region_level=2, halo_resolutions=2,
                      radius=6371000., dtype=torch.float32, device=torch.device("cpu"),
                      grad_det_floor_rel=1e-9)


def evaluate(model, values, lon, lat):
    matrix, diagnostics = model.matrix(lon, lat)
    result = torch.as_tensor(values, dtype=model.dtype) @ matrix
    result[..., ~torch.as_tensor(diagnostics["covered"])] = torch.nan
    return result.numpy(), diagnostics


@pytest.mark.parametrize("latitude", [0., 40., 85., -85., 90., -90.])
def test_longitude_aliases_antimeridian_and_poles(model, samples, latitude):
    lon = np.array([-181., -180., -179., -.125, 0., .125, 179., 180., 181.])
    lat = np.full(lon.size, latitude)
    a, da = evaluate(model, field(*samples), lon, lat)
    b, db = evaluate(model, field(*samples), lon % 360, lat)
    assert da["covered"].all()
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(da["halo_supported"], db["halo_supported"])
    np.testing.assert_allclose(a, field(lon, lat), atol=3e-3, rtol=0)
    if abs(latitude) == 90:
        np.testing.assert_array_equal(a, np.full_like(a, a[0]))


@pytest.mark.parametrize("which", ["chart", "antimeridian", "north", "south"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_values_and_tangent_derivatives_are_continuous(model, model32, samples, which, dtype):
    model = model32 if dtype == torch.float32 else model
    if which == "chart":
        center = model.centers[73]
        direction = np.cross([0., 0., 1.], center)
        direction /= np.linalg.norm(direction)
        offset = model.core  # This chart enters/exits exactly here.
    else:
        center = {"antimeridian": [-1., 0., 0.], "north": [0., 0., 1.],
                  "south": [0., 0., -1.]}[which]
        center = np.asarray(center)
        direction = np.array([0., 1., 0.])
        offset = 0.
    steps = np.array([1e-3, 5e-4, 2.5e-4]) * (10 if dtype == torch.float32 else 1)
    errors = []
    for step in steps:
        t = offset + np.array([-step, 0., step])
        q = np.cos(t[:, None]) * center + np.sin(t[:, None]) * direction
        lon = np.degrees(np.arctan2(q[:, 1], q[:, 0]))
        lat = np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])))
        values, diagnostics = evaluate(model, field(*samples), lon, lat)
        assert diagnostics["covered"].all() and np.isfinite(values).all()
        left, right = (values[1] - values[0]) / step, (values[2] - values[1]) / step
        errors.append(abs(right - left))
        assert abs(values[2] - values[0]) < step * 2
    # A finite jump would grow like 1/step; C1 one-sided slopes converge.
    roundoff = 32 * torch.finfo(dtype).eps / steps[-1]
    assert errors[-1] < .002 + roundoff
    assert errors[-1] <= .65 * errors[0] + roundoff


@pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
@pytest.mark.parametrize("nest", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_public_types_constants_batches_and_requested_cells(samples, ellipsoid, nest, dtype):
    hp = healpix_geo.nested if nest else healpix_geo.ring
    ids = hp.lonlat_to_healpix(np.array([-180., 179., 0., 60.]),
                               np.array([40., -40., 88., -88.]), 4, ellipsoid=ellipsoid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InsufficientHaloWarning)
        op = CloughTocherResampler(*samples, level=4, regional=True, out_cell_ids=ids,
                                   dtype=dtype, nest=nest, ellipsoid=ellipsoid, verbose=False)
    values = np.stack([np.ones(op.N), field(*samples), np.full(op.N, np.nan)])
    result = op.resample(values)
    tensor = op.resample(torch.as_tensor(values))
    np.testing.assert_array_equal(result.cell_ids, np.unique(ids))
    np.testing.assert_allclose(result.cell_data[0], 1, atol=3e-6)
    assert np.isnan(result.cell_data[2]).all()
    np.testing.assert_allclose(result.cell_data, tensor.cell_data.numpy(), equal_nan=True)
    assert op.regional_diagnostics["halo_resolutions"] == 2
    clipped = op.resample(-np.ones(op.N), clip=(0., None))
    np.testing.assert_array_equal(clipped.cell_data, 0.)


def test_insufficient_halo_reports_and_preserves_uncovered_requested_cell():
    lon, lat = np.meshgrid(np.linspace(-2, 2, 11), np.linspace(43, 47, 11))
    ids = healpix_geo.nested.lonlat_to_healpix(np.array([0., 100.]), np.array([45., -40.]), 6)
    with pytest.warns(InsufficientHaloWarning, match="No automatic halo expansion"):
        op = CloughTocherResampler(lon.ravel(), lat.ravel(), level=6, regional=True,
                                   out_cell_ids=ids, ellipsoid="sphere", verbose=False)
    diagnostics = op.regional_diagnostics
    assert not diagnostics["covered"].all()
    assert not diagnostics["halo_supported"].all()
    result = op.resample(np.ones(op.N)).cell_data
    assert np.isnan(result[~diagnostics["covered"]]).all()
    np.testing.assert_allclose(result[diagnostics["covered"]], 1., atol=1e-12)
    assert diagnostics["halo_resolutions"] == 2
    assert diagnostics["halo_angle_rad"] == pytest.approx(2 * np.sqrt(np.pi / 3) / 64)


def test_halo_and_partition_sensitivity_have_explicit_accuracy_budgets(samples):
    lon = np.array([-180., -100., 0., 70., 179., 0., 160.])
    lat = np.array([30., -20., 45., -45., -30., 90., -90.])
    outputs = []
    for region_level, halo in [(2, 2), (2, 4), (2, 8), (1, 2)]:
        model = RegionalCT(*samples, level=4, region_level=region_level, halo_resolutions=halo,
                           radius=6371000., dtype=torch.float64, device=torch.device("cpu"),
                           grad_det_floor_rel=1e-9)
        values, diagnostics = evaluate(model, field(*samples), lon, lat)
        assert diagnostics["covered"].all()
        np.testing.assert_allclose(values, field(lon, lat), atol=4e-3, rtol=0)
        outputs.append(values)
    np.testing.assert_allclose(outputs, np.broadcast_to(outputs[0], (4, len(lon))), atol=4e-3, rtol=0)


def test_query_order_subset_and_missing_values_do_not_repartition(model, samples):
    lon, lat = np.array([-179., 0., 70.]), np.array([30., 90., -60.])
    values = np.stack([field(*samples), np.ones(len(samples[0]))])
    values[1, -2] = np.nan  # The exact North Pole observation.
    full, _ = evaluate(model, values, lon, lat)
    assert np.isnan(full[1, 1])
    np.testing.assert_allclose(full[1, [0, 2]], 1., atol=1e-12)
    for selection in ([2, 0, 1], [1]):
        part, _ = evaluate(model, values, lon[selection], lat[selection])
        np.testing.assert_allclose(part, full[:, selection], rtol=0, atol=2e-15, equal_nan=True)


def test_source_order_does_not_change_chart_topology_or_values(model, samples):
    order = np.random.default_rng(114).permutation(len(samples[0]))
    alternative_lon = samples[0].copy()
    alternative_lon[-2:] = [181., -181.]  # Longitude labels of the exact poles.
    reordered = RegionalCT(alternative_lon[order], samples[1][order], level=4,
                           region_level=2, halo_resolutions=2, radius=6371000.,
                           dtype=torch.float64, device=torch.device("cpu"), grad_det_floor_rel=1e-9)
    lon, lat = np.array([-180., 0., 70.]), np.array([45., 90., -60.])
    original, _ = evaluate(model, field(*samples), lon, lat)
    actual, _ = evaluate(reordered, field(*samples)[order], lon, lat)
    np.testing.assert_allclose(actual, original, atol=2e-15, rtol=0)


def test_inverse_uses_its_own_spherical_cover_and_caches_operator(samples):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InsufficientHaloWarning)
        op = CloughTocherResampler(*samples, level=3, regional=True,
                                   out_cell_ids=np.arange(12 * 4**3), verbose=False)
        result = op.invert(np.ones(op.K))
        matrix = op.MT
        repeated = op.invert(torch.ones((2, op.K)))
    assert op.invert_valid.all()
    np.testing.assert_allclose(result, 1, atol=1e-12)
    np.testing.assert_allclose(repeated.numpy(), 1, atol=1e-12)
    assert op.MT is matrix
    assert op.regional_inverse_diagnostics["covered"].all()


def test_halo_support_is_geometric_and_does_not_claim_to_fill_holes(samples):
    lon, lat = samples
    # Remove observations around the query while leaving a surrounding hull.
    keep = (np.abs(lon) > 15) | (np.abs(lat) > 15)
    model = RegionalCT(lon[keep], lat[keep], level=6, region_level=2, halo_resolutions=2,
                       radius=6371000., dtype=torch.float64, device=torch.device("cpu"),
                       grad_det_floor_rel=1e-9)
    result, diagnostics = evaluate(model, np.ones(keep.sum()), [0.], [0.])
    assert diagnostics["covered"][0]
    assert not diagnostics["halo_supported"][0]
    assert diagnostics["nearest_sample_angle_rad"][0] > diagnostics["halo_angle_rad"]
    np.testing.assert_allclose(result, 1., atol=1e-12)


# Produced by the default (single-chart) mode at commit d84bd45, before the
# regional code path existed; the default mode must keep reproducing it.
LEGACY_IDS = [716457, 716458, 716459, 716460, 716461, 716462, 716463, 716472, 716473,
              716474, 716475, 716476, 716477, 716478, 716479, 716520, 3530069, 3530070,
              3530071, 3530076, 3530077, 3530078, 3530079, 3530100, 3530101, 3530102,
              3530103, 3530108, 3530109, 3530110, 3530111, 3530196]
LEGACY_VALUES = [
    0.573957997908908, 0.234316774780814, 0.291249664296101, 0.721851056006533,
    0.82617626086779, 0.333868705247536, 0.355398406383323, 0.881769829309294,
    0.886509111835341, 0.354558297470842, 0.338061391498523, 0.837572592445812,
    0.740456669179956, 0.29960269554832, 0.243530863029116, 0.598113557009019,
    -0.234005374798244, -0.573957997908823, -0.29257503508742, -0.721851056006465,
    -0.333150201873649, -0.826176260867679, -0.355209606162679, -0.881769829309136,
    -0.354714417625422, -0.886509111835193, -0.337863995989156, -0.837572592445834,
    -0.298959814541281, -0.740456669179901, -0.243800961380035, -0.598098901001453]


@pytest.mark.parametrize("options", [{}, {"regional": False}])
def test_default_and_disabled_modes_match_stored_legacy_output(options):
    lon, lat = np.meshgrid(np.linspace(-.2, .2, 10), np.linspace(49.8, 50.2, 10))
    lon, lat = lon.ravel(), lat.ravel()
    values = np.sin(7 * lon) * np.cos(5 * (lat - 50)) + .3 * lon * (lat - 50)
    result = CloughTocherResampler(lon, lat, level=10, verbose=False, **options).resample(values)
    np.testing.assert_array_equal(np.asarray(result.cell_ids), LEGACY_IDS)
    np.testing.assert_allclose(np.asarray(result.cell_data), LEGACY_VALUES, rtol=0, atol=1e-12)


def grid():
    lon, lat = np.meshgrid(np.arange(-30., 30.5, 1.), np.arange(20., 60.5, 1.))
    return lon.ravel(), lat.ravel()


def cells_in_box(level, lon_range, lat_range):
    lon, lat = np.meshgrid(np.linspace(*lon_range, 400), np.linspace(*lat_range, 400))
    ids = np.unique(healpix_geo.nested.lonlat_to_healpix(lon.ravel(), lat.ravel(), level,
                                                         ellipsoid="sphere"))
    clon, clat = healpix_geo.nested.healpix_to_lonlat(ids, level, ellipsoid="sphere")
    clon = (np.asarray(clon) + 180) % 360 - 180
    inside = ((clon > lon_range[0]) & (clon < lon_range[1])
              & (np.asarray(clat) > lat_range[0]) & (np.asarray(clat) < lat_range[1]))
    return ids[inside]


def test_well_supported_global_data_are_flagged_as_supported(samples):
    with warnings.catch_warnings():
        warnings.simplefilter("error", InsufficientHaloWarning)
        op = CloughTocherResampler(*samples, level=4, regional=True, out_cell_ids=np.arange(12 * 4**4),
                                   ellipsoid="sphere", verbose=False)
    assert op.regional_diagnostics["covered"].all()
    assert op.regional_diagnostics["halo_supported"].all()


# Level 8 upsamples the 1-degree grid: its output halo (0.46 degree) is
# smaller than the source spacing, so source spacing must set the halo.
@pytest.mark.parametrize("level, lon_range, lat_range", [
    (6, (-20., 20.), (30., 50.)), (8, (-4., 4.), (38., 42.))])
def test_interior_of_complete_regional_grid_is_supported(level, lon_range, lat_range):
    ids = cells_in_box(level, lon_range, lat_range)
    with warnings.catch_warnings():
        warnings.simplefilter("error", InsufficientHaloWarning)
        op = CloughTocherResampler(*grid(), level=level, regional=True, out_cell_ids=ids,
                                   ellipsoid="sphere", verbose=False)
    assert op.K == len(ids)
    assert op.regional_diagnostics["halo_supported"].all()
    # The data boundary itself must still be reported.
    edge = cells_in_box(level, (-29.9, 29.9), (20.05, 20.6))
    with pytest.warns(InsufficientHaloWarning):
        op = CloughTocherResampler(*grid(), level=level, regional=True, out_cell_ids=edge,
                                   ellipsoid="sphere", verbose=False)
    assert not op.regional_diagnostics["halo_supported"].any()


@pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
def test_automatic_candidates_follow_default_coverage(ellipsoid):
    lon, lat = np.meshgrid(np.linspace(-6, 4, 41), np.linspace(48, 52, 21))
    lon, lat = lon.ravel(), lat.ravel()
    default = CloughTocherResampler(lon, lat, level=8, ellipsoid=ellipsoid, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InsufficientHaloWarning)
        op = CloughTocherResampler(lon, lat, level=8, regional=True, ellipsoid=ellipsoid, verbose=False)
    np.testing.assert_array_equal(op.cell_ids.numpy(), default.cell_ids.numpy())
    assert op.regional_diagnostics["covered"].all()
    values = np.cos(np.radians(lat)) * np.sin(np.radians(3 * lon))
    assert np.isfinite(op.resample(values).cell_data).all()
    for key in ("covered", "halo_supported", "patch_count", "nearest_sample_angle_rad"):
        assert len(op.regional_diagnostics[key]) == op.K


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_values_and_derivatives_are_continuous_across_hull_taper(dtype):
    lon, lat = grid()
    model = RegionalCT(lon, lat, level=6, region_level=2, halo_resolutions=2,
                       radius=6371000., dtype=dtype, device=torch.device("cpu"),
                       grad_det_floor_rel=1e-9)
    values = field(lon, lat)
    # The data-boundary hull edge between (0, 20N) and (1, 20N). Its source
    # hull taper reaches one at an inward distance of exactly one halo.
    a, b = xyz(np.array([0., 1.]), np.array([20., 20.]))
    center = (a + b) / np.linalg.norm(a + b)
    direction = np.cross(a, b)
    direction /= np.linalg.norm(direction)
    if direction[2] < 0:
        direction = -direction
    steps = np.array([1e-3, 5e-4, 2.5e-4]) * model.halo * (10 if dtype == torch.float32 else 1)
    errors = []
    for step in steps:
        t = model.halo + np.array([-step, 0., step])
        q = np.cos(t[:, None]) * center + np.sin(t[:, None]) * direction
        qlon = np.degrees(np.arctan2(q[:, 1], q[:, 0]))
        qlat = np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])))
        result, diagnostics = evaluate(model, values, qlon, qlat)
        assert diagnostics["covered"].all() and np.isfinite(result).all()
        left, right = (result[1] - result[0]) / step, (result[2] - result[1]) / step
        errors.append(abs(right - left))
        assert abs(result[2] - result[0]) < step * 2
    roundoff = 32 * torch.finfo(dtype).eps / steps[-1]
    assert errors[-1] < .002 + roundoff
    assert errors[-1] <= .65 * errors[0] + roundoff


@pytest.mark.parametrize("options", [{"regional": 1}, {"region_level": 0},
                                     {"halo_resolutions": 0}, {"halo_resolutions": np.inf}])
def test_invalid_regional_options_are_rejected(options):
    with pytest.raises(ValueError):
        CloughTocherResampler([0., 1., 0.], [0., 0., 1.], level=4,
                              **({"regional": True} | options), verbose=False)


def test_duplicate_pole_positions_and_unsafe_hemisphere_are_rejected():
    with pytest.raises(ValueError, match="unique physical"):
        CloughTocherResampler([0., 180., 0.], [90., 90., 80.], level=4, regional=True)
    with pytest.raises(ValueError, match="hemisphere"):
        CloughTocherResampler([0., 1., 0.], [0., 0., 1.], level=0, regional=True)

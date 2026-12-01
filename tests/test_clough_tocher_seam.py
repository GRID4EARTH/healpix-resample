"""#114: inspect seam triangles and preserve longitude-convention invariance.

Regular grids deliberately retain near-tied Delaunay diagonals; adding jitter
alone hides the roundoff-driven topology changes seen before normalization.
"""
import numpy as np
import pytest
import torch

from healpix_resample import CloughTocherResampler


def _patch(center, latitude, pattern):
    offsets, lat = np.meshgrid(np.linspace(-.2, .2, 12), np.linspace(latitude - .2, latitude + .2, 12))
    offsets, lat = offsets.ravel(), lat.ravel()
    if pattern == "jittered":
        rng = np.random.default_rng(114)
        offsets += rng.uniform(-1e-5, 1e-5, offsets.size)
        lat += rng.uniform(-1e-5, 1e-5, lat.size)
    if pattern == "coastal":
        # A synthetic missing-land corner, not the original issue's dataset.
        keep = ~((offsets < -.04) & (lat > latitude + .04))
        offsets, lat = offsets[keep], lat[keep]
    lon = center + offsets
    signed = np.where(lon >= 180., lon - 360., lon)
    unsigned = np.where(signed < 0., signed + 360., signed)
    return signed, unsigned, lat


CASES = [(center, latitude, pattern, ellipsoid, dtype)
         for center, latitude in ((0., 0.), (0., 50.5), (180., 50.5), (20., 50.5))
         for pattern in ("regular", "jittered", "coastal")
         for ellipsoid in ("sphere", "WGS84")
         for dtype in (torch.float32, torch.float64)]


@pytest.fixture(scope="module", params=CASES,
                ids=lambda c: f"lon{c[0]}-lat{c[1]}-{c[2]}-{c[3]}-{c[4]}")
def pair(request):
    center, latitude, pattern, ellipsoid, dtype = request.param
    signed, unsigned, lat = _patch(center, latitude, pattern)
    kw = dict(lat_deg=lat, level=10, ellipsoid=ellipsoid, dtype=dtype, device="cpu", verbose=False)
    return (CloughTocherResampler(signed, **kw), CloughTocherResampler(unsigned, **kw))


def _triangles(op):
    rows = np.sort(op.tri.simplices, axis=1)
    return rows[np.lexsort(rows.T[::-1])]


def test_equivalent_longitudes_preserve_triangles_projection_and_weights(pair):
    signed, unsigned = pair
    np.testing.assert_array_equal(_triangles(signed), _triangles(unsigned))
    np.testing.assert_array_equal(signed.points2d, unsigned.points2d)
    np.testing.assert_array_equal(signed.cell_ids, unsigned.cell_ids)
    np.testing.assert_array_equal(signed.cell_points2d, unsigned.cell_points2d)
    np.testing.assert_array_equal(signed.M.to_dense(), unsigned.M.to_dense())
    assert np.isfinite(signed.M.to_dense().numpy()).all()


def test_equivalent_longitudes_preserve_batch_masks_values_and_reverse_operator(pair):
    signed, unsigned = pair
    dtype = np.float32 if signed.dtype == torch.float32 else np.float64
    values = np.random.default_rng(14).uniform(.01, 1., signed.N).astype(dtype)
    missing = values.copy()
    missing[signed.N // 2] = np.nan
    batch = np.stack([values, missing, np.full_like(values, np.nan)])
    for source in (batch, torch.as_tensor(batch)):
        first = signed.resample(source)
        second = unsigned.resample(source)
        np.testing.assert_array_equal(first.cell_ids, second.cell_ids)
        np.testing.assert_array_equal(first.cell_data, second.cell_data)
        assert np.isfinite(np.asarray(first.cell_data)[0]).all()
        assert np.isnan(np.asarray(first.cell_data)[2]).all()
        assert isinstance(first.cell_data, torch.Tensor) == isinstance(source, torch.Tensor)
        np.testing.assert_array_equal(signed.invert(first.cell_data), unsigned.invert(second.cell_data))
        np.testing.assert_array_equal(signed.invert_valid, unsigned.invert_valid)


@pytest.mark.parametrize("latitude", [0., 50.5])
@pytest.mark.parametrize("pattern", ["regular", "coastal"])
@pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
def test_triangles_crossing_zero_are_local_and_nondegenerate(latitude, pattern, ellipsoid):
    signed, unsigned, lat = _patch(0., latitude, pattern)
    for longitude in (signed, unsigned):
        op = CloughTocherResampler(longitude, lat, level=10, ellipsoid=ellipsoid,
                                   dtype=torch.float64, device="cpu", verbose=False)
        simplices = op.tri.simplices
        wraps = np.ptp(unsigned[simplices], axis=1) > 180.
        assert wraps.any(), "fixture must exercise triangles joining both sides of zero"
        triangles = op.points2d[simplices[wraps]]
        a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        assert (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0).all()
        for u, v in ((0, 1), (1, 2), (2, 0)):
            i, j = simplices[wraps, u], simplices[wraps, v]
            dlat = np.radians(lat[j] - lat[i])
            dlon = np.radians(unsigned[j] - unsigned[i])
            h = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat[i])) * np.cos(np.radians(lat[j])) * np.sin(dlon / 2) ** 2
            geodesic = 2 * op.radius * np.arcsin(np.sqrt(np.clip(h, 0., 1.)))
            projected = np.linalg.norm(op.points2d[j] - op.points2d[i], axis=-1)
            # At this sub-degree extent, gnomonic distortion is below 1e-4.
            np.testing.assert_allclose(projected, geodesic, rtol=1e-4, atol=1e-6)
            assert projected.max() < 100_000  # local edges, not a 359-degree span


@pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
@pytest.mark.parametrize("nest", [False, True])
@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("center", [0., 180.])
def test_meridian_aliases_with_requested_cells_do_not_mutate_coordinates(ellipsoid, nest, tensor, center):
    lon, lat = np.meshgrid(center + np.linspace(-.2, .2, 13), np.linspace(50.3, 50.7, 13))
    lon, lat = lon.ravel(), lat.ravel()
    lon = np.where(lon >= 180., lon - 360., lon)
    unsigned = np.remainder(lon, 360.)
    alias = 360. if center == 0. else -180.
    aliases = np.where(unsigned == center, alias, unsigned)
    assert (aliases == alias).any()
    kw = dict(level=10, ellipsoid=ellipsoid, nest=nest, device="cpu", dtype=torch.float64, verbose=False)
    full = CloughTocherResampler(lon, lat, **kw)
    requested = full.cell_ids[::2]
    signed_lon = torch.as_tensor(lon.copy()) if tensor else lon.copy()
    unsigned_lon = torch.as_tensor(aliases.copy()) if tensor else aliases.copy()
    before_signed, before_unsigned = np.asarray(signed_lon).copy(), np.asarray(unsigned_lon).copy()
    first = CloughTocherResampler(signed_lon, lat, out_cell_ids=requested, **kw)
    second = CloughTocherResampler(unsigned_lon, lat, out_cell_ids=requested, **kw)
    np.testing.assert_array_equal(signed_lon, before_signed)
    np.testing.assert_array_equal(unsigned_lon, before_unsigned)
    np.testing.assert_array_equal(_triangles(first), _triangles(second))
    np.testing.assert_array_equal(first.points2d, second.points2d)
    np.testing.assert_array_equal(first.cell_ids, second.cell_ids)
    np.testing.assert_array_equal(first.M.to_dense(), second.M.to_dense())


@pytest.mark.parametrize("unsigned", [False, True])
def test_normalization_does_not_make_global_gnomonic_projection_valid(unsigned):
    lon = np.array([-135., -45., 45., 135.])
    if unsigned:
        lon = np.remainder(lon, 360.)
    with pytest.raises(ValueError, match="centroid|hemisphere"):
        CloughTocherResampler(lon, np.zeros(4), level=3, device="cpu", verbose=False)

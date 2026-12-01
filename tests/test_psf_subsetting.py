"""PSF tiling solves its halo before selecting the requested output cells."""
import numpy as np
import pytest
import torch
import healpix_geo

from healpix_resample import PSFResampler, subset_for_parent_cell


@pytest.fixture(scope="module", params=[torch.float32, torch.float64])
def scene(request):
    lon, lat = np.meshgrid(8 * np.arange(90) / 90, 8 * np.arange(90) / 90)
    lon, lat = lon.ravel(), lat.ravel()
    values = np.sin(np.radians(lon)) * np.cos(np.radians(lat))
    values = values.astype("float32" if request.param == torch.float32 else "float64")
    op = PSFResampler(lon, lat, level=7, threshold=.3, dtype=request.param,
                      device="cpu", verbose=False)
    return lon, lat, values, op


@pytest.mark.parametrize("tensor", [False, True])
def test_full_input_crop_preserves_global_support_and_values(scene, tensor):
    lon, lat, values, op = scene
    source = torch.as_tensor(values) if tensor else values
    full = op.resample(source, lam=.001)
    parents = np.unique(healpix_geo.nested.lonlat_to_healpix(lon, lat, 4, ellipsoid="WGS84"))
    compared = 0
    for pid in parents:
        _, ids = subset_for_parent_cell(lon, lat, int(pid), 4, 7)
        result = op.resample_subset(source, ids, lam=.001)
        full_ids = np.asarray(full.cell_ids)
        positions = {int(cid): i for i, cid in enumerate(full_ids)}
        for j, cid in enumerate(ids):
            if int(cid) in positions:
                expected = full.cell_data[..., positions[int(cid)]]
                np.testing.assert_array_equal(result.cell_data[..., j], expected)
                assert np.isfinite(np.asarray(result.cell_data[..., j]))
                compared += 1
            else:
                assert np.isnan(np.asarray(result.cell_data[..., j]))
        np.testing.assert_array_equal(result.cell_ids, ids)
    assert compared == 390
    assert isinstance(result.cell_data, torch.Tensor) == tensor


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("path", [{}, {"jacobi": True}, {"conservative": True},
                                     {"clip": (0., .1), "jacobi": True, "conservative": True}])
def test_crop_keeps_missing_values_coverage_and_full_solve_diagnostics(scene, tensor, path):
    _, _, values, op = scene
    missing = values.copy()
    missing[::3] = np.nan
    batch = np.stack([values, missing, np.full_like(values, np.nan)])
    source = torch.as_tensor(batch) if tensor else batch
    indices = np.array([3, 0, op.K - 1])
    requested = np.r_[op.cell_ids.numpy()[indices], 0].astype("int64")
    assert 0 not in op.cell_ids
    options = dict(lam=.1, return_coverage=True, max_iter=300, precision_aware=True,
                   x0=torch.full((3, op.K), .01, dtype=op.dtype), **path)
    full = op.resample(source, **options)
    result = op.resample_subset(source, requested, **options)
    np.testing.assert_array_equal(np.asarray(result.cell_data)[..., :3], np.asarray(full.cell_data)[..., indices])
    np.testing.assert_array_equal(np.asarray(result.valid_weight_fraction)[..., :3],
                                  np.asarray(full.valid_weight_fraction)[..., indices])
    assert np.isnan(np.asarray(result.cell_data)[..., -1]).all()
    assert (np.asarray(result.valid_weight_fraction)[..., -1] == 0).all()
    assert np.isnan(np.asarray(result.cell_data)[2]).all()
    assert result.cell_data.shape == (3, 4)
    assert result.cell_data.dtype == full.cell_data.dtype
    for name in ("cg_niters", "cg_residual_norms", "n_clipped_low", "n_clipped_high"):
        np.testing.assert_array_equal(getattr(result, name), getattr(full, name))
    if path.get("clip"):
        assert np.asarray(result.n_clipped_high).max() > 0
    if tensor:
        assert result.cell_data.device == full.cell_data.device
        assert result.cell_ids.device == full.cell_ids.device


def test_empty_request_and_original_operator_are_preserved(scene):
    _, _, values, op = scene
    ids_before = op.cell_ids.clone()
    baseline = op.resample(values, lam=.001)
    result = op.resample_subset(values, [], lam=.001)
    assert result.cell_data.shape == (0,) and result.cell_ids.shape == (0,)
    np.testing.assert_array_equal(op.cell_ids, ids_before)
    np.testing.assert_array_equal(op.resample(values, lam=.001).cell_data, baseline.cell_data)


@pytest.mark.parametrize("ids", [[-1], [12 * 4 ** 7], [1.5], [True], [[1]], [1, 1]])
def test_invalid_output_ids_rejected(scene, ids):
    _, _, values, op = scene
    with pytest.raises(ValueError, match="out_cell_ids"):
        op.resample_subset(values, ids)


def test_constructor_restriction_is_rejected_for_halo_crop(scene):
    lon, lat, values, op = scene
    restricted = PSFResampler(lon, lat, level=7, out_cell_ids=op.cell_ids[:20], verbose=False)
    with pytest.raises(ValueError, match="without.*out_cell_ids"):
        restricted.resample_subset(values, op.cell_ids[:10])


def test_halo_accuracy_separates_tile_boundaries_from_interior(scene):
    """Fixture-specific halo convergence, not a universal local/global identity."""
    lon, lat, values, op = scene
    options = dict(lam=.001, tol=1e-6 if op.dtype == torch.float32 else 1e-10, max_iter=300)
    global_result = op.resample(values, **options)
    by_id = dict(zip(global_result.cell_ids.tolist(), global_result.cell_data.tolist()))
    parents = np.unique(healpix_geo.nested.lonlat_to_healpix(lon, lat, 4, ellipsoid="WGS84"))
    max_errors = {}
    for margin in (1, 4, 8):
        errors = {"interior": [], "boundary": [], "known_field": []}
        shared = set()
        for parent in parents:
            sample_idx, ids = subset_for_parent_cell(lon, lat, int(parent), 4, 7, margin_rings=margin)
            local = PSFResampler(lon[sample_idx], lat[sample_idx], level=7, threshold=.3,
                                 area=op.area[sample_idx], dtype=op.dtype, device="cpu", verbose=False)
            result = local.resample_subset(values[sample_idx], ids, **options)
            neighbors = np.asarray(healpix_geo.nested.kth_neighbourhood(ids.astype("uint64"), 7, 1))
            boundary = ~np.isin(neighbors, ids).all(axis=-1)
            x, y = healpix_geo.nested.healpix_to_lonlat(ids.astype("uint64"), 7, ellipsoid="WGS84")
            truth = np.sin(np.radians(x)) * np.cos(np.radians(y))
            in_scene = (x > 1) & (x < 6.9) & (y > 1) & (y < 6.9)
            for j, cid in enumerate(ids):
                if int(cid) not in by_id:
                    continue
                actual = result.cell_data[j]
                assert np.isfinite(actual), f"artificial NaN at margin={margin}, cell={cid}"
                shared.add(int(cid))
                errors["boundary" if boundary[j] else "interior"].append(abs(actual - by_id[int(cid)]))
                if in_scene[j]:
                    errors["known_field"].append(abs(actual - truth[j]))
        assert len(shared) == 390
        assert errors["interior"] and errors["boundary"] and errors["known_field"]
        max_errors[margin] = max(max(errors["interior"]), max(errors["boundary"]))
        # Inspect with pytest -s: both spatial groups are reported explicitly.
        print({"dtype": str(op.dtype), "margin": margin, "shared_cells": len(shared),
               **{name + "_max_error": float(max(err)) for name, err in errors.items()}})
        if margin >= 4:
            assert max(errors["known_field"]) < .0001
    assert max_errors[8] < max_errors[4] < max_errors[1]
    assert max_errors[4] < .002
    assert max_errors[8] < .0002


def test_ring_ordering_and_tensor_ids_with_numpy_values(scene):
    lon, lat, values, op = scene
    ring_op = PSFResampler(lon, lat, level=7, threshold=.3, nest=False,
                           dtype=op.dtype, device="cpu", verbose=False)
    full = ring_op.resample(values, lam=.001)
    positions = [ring_op.K - 1, 0, 3]
    ids = ring_op.cell_ids[positions].to(torch.int32)
    result = ring_op.resample_subset(values, ids, lam=.001)
    np.testing.assert_array_equal(result.cell_data, full.cell_data[positions])
    np.testing.assert_array_equal(result.cell_ids, ids.numpy())
    assert isinstance(result.cell_ids, np.ndarray)

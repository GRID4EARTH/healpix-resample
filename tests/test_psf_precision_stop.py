"""Default PSF precision-aware stopping with an explicit legacy escape hatch."""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler
from healpix_resample.diagnostics.psf_sparse_stability import (
    dense_reference, experimental_precision_resample, issue_94_samples,
    precision_stop_tolerance,
)
from healpix_resample.psf import UnderdeterminedPSFWarning


@pytest.fixture(scope="module", params=[torch.float32, torch.float64])
def sparse_case(request):
    lon, lat, values = issue_94_samples()
    op = PSFResampler(lon, lat, level=18, dtype=request.param, device="cpu", verbose=False)
    values = values.astype("float32" if request.param == torch.float32 else "float64")
    return op, values


@pytest.mark.parametrize("tensor", [False, True])
def test_experiment_matches_dense_reference_without_damping_or_bounds(sparse_case, tensor):
    op, values = sparse_case
    source = torch.as_tensor(values) if tensor else values
    expected, _ = dense_reference(op, values)
    with pytest.warns(UnderdeterminedPSFWarning):
        result = op.resample(source, precision_aware=True)
    actual = np.asarray(result.cell_data)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=.01)
    prediction = actual.astype("float64") @ op.MT.to_dense().double().numpy()
    assert np.sqrt(np.mean((prediction - values) ** 2)) < .01
    assert np.isfinite(actual).all() and np.abs(actual).max() < 2000
    assert isinstance(result.cell_data, torch.Tensor) == tensor
    assert result.cell_data.dtype == source.dtype
    assert result.n_clipped_low is None and result.n_clipped_high is None
    np.testing.assert_array_equal(result.cell_ids, op.cell_ids)


@pytest.mark.parametrize("tol", [1e-16, 1e-8, 1e-4])
def test_opt_in_matches_explicit_tolerance_and_does_not_change_subsequent_calls(sparse_case, tol):
    op, values = sparse_case
    effective = max(tol, 10 * torch.finfo(op.dtype).eps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnderdeterminedPSFWarning)
        baseline = op.resample(values, tol=tol, precision_aware=False)
        disabled = op.resample(values, tol=tol, precision_aware=False)
        experiment = op.resample(values, tol=tol, precision_aware=True)
        explicit = op.resample(values, tol=effective, precision_aware=False)
        repeated = op.resample(values, tol=tol, precision_aware=False)
        default = op.resample(values, tol=tol)
    for name in ("cell_data", "cell_ids", "cg_residual_norms", "cg_niters"):
        np.testing.assert_array_equal(getattr(experiment, name), getattr(explicit, name))
        np.testing.assert_array_equal(getattr(experiment, name), getattr(default, name))
        np.testing.assert_array_equal(getattr(baseline, name), getattr(repeated, name))
        np.testing.assert_array_equal(getattr(baseline, name), getattr(disabled, name))
        if tol >= effective:
            np.testing.assert_array_equal(getattr(experiment, name), getattr(baseline, name))


@pytest.mark.parametrize("max_iter", [30, 100, 300])
def test_opt_in_stays_stable_as_iteration_budget_increases(sparse_case, max_iter):
    op, values = sparse_case
    with pytest.warns(UnderdeterminedPSFWarning):
        result = op.resample(values, max_iter=max_iter, precision_aware=True)
    actual = np.asarray(result.cell_data, dtype="float64")
    prediction = actual @ op.MT.to_dense().double().numpy()
    assert np.abs(actual).max() < 2000
    assert np.sqrt(np.mean((prediction - values) ** 2)) < .01
    if op.dtype == torch.float32:
        assert int(result.cg_niters) < 30


def test_conservation_uses_its_own_dense_constrained_reference(sparse_case):
    op, values = sparse_case
    expected, _ = dense_reference(op, values, conservative=True)
    with pytest.warns(UnderdeterminedPSFWarning):
        result = op.resample(values, conservative=True, precision_aware=True)
    actual = np.asarray(result.cell_data, dtype="float64")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=.05)
    areas = op.area.double().numpy()
    target_mean = np.sum(values * areas) / np.sum(areas)
    np.testing.assert_allclose(actual.mean(), target_mean, rtol=0, atol=.002)
    # The independent constrained solution also exceeds 5,000 on this fixture;
    # the unconstrained amplitude budget would incorrectly reject conservation.
    assert np.abs(expected).max() > 5000


@pytest.mark.parametrize("conservative", [False, True])
def test_undamped_jacobi_experiment_fits_observations(sparse_case, conservative):
    op, values = sparse_case
    with pytest.warns(UnderdeterminedPSFWarning):
        result = op.resample(values, jacobi=True, conservative=conservative, precision_aware=True)
    actual = np.asarray(result.cell_data, dtype="float64")
    prediction = actual @ op.MT.to_dense().double().numpy()
    assert np.isfinite(actual).all()
    assert np.sqrt(np.mean((prediction - values) ** 2)) < .01
    if conservative:
        areas = op.area.double().numpy()
        target_mean = np.sum(values * areas) / np.sum(areas)
        np.testing.assert_allclose(actual.mean(), target_mean, rtol=0, atol=.002)


def test_zero_and_small_rhs_rows_in_experimental_batch(sparse_case):
    op, values = sparse_case
    batch = np.stack([np.zeros_like(values), values * 1e-8, values])
    with pytest.warns(UnderdeterminedPSFWarning):
        result = op.resample(batch, precision_aware=True)
    np.testing.assert_array_equal(result.cell_data[0], 0.)
    assert np.isfinite(result.cell_data).all()
    # Check each nonzero row relative to its own signal scale, rather than
    # allowing the large row to hide a failure in the small row.
    for row, scale in ((1, 1e-8), (2, 1.)):
        prediction = (np.asarray(result.cell_data[row], dtype="float64") / scale
                      @ op.MT.to_dense().double().numpy())
        assert np.sqrt(np.mean((prediction - values) ** 2)) < .01


@pytest.mark.parametrize("lam", [0., .1])
def test_conservation_reference_matches_independent_kkt_system(lam):
    raw = np.array([[1., 2., 0.], [1., 2., 0.], [0., 1., 3.], [0., 1., 3.]])
    dx, dy = raw.sum(0), raw.sum(1)
    m, mt = raw / dx, raw.T / dy
    areas = np.array([1., 2., 3., 4.])
    op = SimpleNamespace(M=torch.tensor(m), MT=torch.tensor(mt), cell_weight=torch.tensor(dx),
                         area=torch.tensor(areas), K=3)
    y = np.array([.2, .2, 1., 1.])
    reference = y @ m
    hessian = (mt * dy) @ mt.T + lam * np.diag(dx)
    rhs = (y - reference @ mt) * dy @ mt.T
    constraint = np.sum(y * areas) / np.sum(areas) * 3 - reference.sum()
    kkt = np.block([[hessian, np.ones((3, 1))], [np.ones((1, 3)), np.zeros((1, 1))]])
    delta = np.linalg.solve(kkt, np.r_[rhs, constraint])[:3]
    actual, _ = dense_reference(op, y, lam=lam, conservative=True)
    np.testing.assert_allclose(actual, reference + delta, rtol=0, atol=1e-12)


@pytest.mark.parametrize("bad", [-1., np.nan, np.inf, True, "1e-8"])
def test_experiment_rejects_invalid_tolerance(sparse_case, bad):
    op, values = sparse_case
    with pytest.raises(ValueError, match="tolerance"):
        op.resample(values, tol=bad, precision_aware=True)


def test_experiment_is_restricted_to_psf():
    with pytest.raises(TypeError, match="restricted to PSF"):
        experimental_precision_resample(object(), np.ones(3))


def test_floor_uses_solver_precision_not_input_precision(sparse_case):
    op, _ = sparse_case
    expected = max(1e-8, 10 * torch.finfo(op.dtype).eps)
    assert precision_stop_tolerance(op, 1e-8) == expected


@pytest.mark.parametrize("bad", [None, 0, 1, "auto", np.bool_(True)])
def test_precision_aware_requires_a_boolean(sparse_case, bad):
    op, values = sparse_case
    with pytest.raises(ValueError, match="precision_aware must be a boolean"):
        op.resample(values, precision_aware=bad)


@pytest.mark.parametrize("path", [
    {}, {"jacobi": True}, {"conservative": True},
    {"clip": ("input", "input"), "jacobi": True, "conservative": True},
])
def test_experimental_paths_with_masks_initial_guess_and_explicit_cells(sparse_case, path):
    dtype = sparse_case[0].dtype
    lon, lat = np.meshgrid(np.linspace(3, 3.1, 15), np.linspace(45, 45.1, 15))
    kwargs = dict(lon_deg=lon.ravel(), lat_deg=lat.ravel(), level=13, sigma_m=1200,
                  Npt=14, threshold=.1, dtype=dtype, device="cpu", verbose=False)
    base = PSFResampler(**kwargs)
    op = PSFResampler(**kwargs, out_cell_ids=base.cell_ids, fill_missing_out_cells=True)
    field = 300 + 2 * np.sin(lon.ravel() * 100) + np.cos(lat.ravel() * 30)
    batch = np.stack([field, field, np.full_like(field, np.nan)])
    batch[1, lon.ravel() > 3.05] = np.nan
    source = torch.as_tensor(batch, dtype=dtype)
    x0 = torch.full((3, op.K), .05, dtype=dtype)
    # Positive damping is a control for option interactions, not a new default.
    actual = op.resample(source, x0=x0, lam=.1, max_iter=500, precision_aware=True, **path)
    effective = max(1e-8, 10 * torch.finfo(dtype).eps)
    reference = op.resample(source, x0=x0, lam=.1, max_iter=500, tol=effective, **path)
    baseline = op.resample(source, x0=x0, lam=.1, max_iter=500, precision_aware=True, **path)
    disabled = op.resample(source, x0=x0, lam=.1, max_iter=500, precision_aware=False, **path)
    for name in ("cell_data", "cell_ids", "cg_residual_norms", "cg_niters",
                 "n_clipped_low", "n_clipped_high"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(reference, name))
        np.testing.assert_array_equal(getattr(baseline, name), getattr(actual, name))
    # False retains the historical requested tolerance, rather than the floor.
    legacy = op.resample(source, x0=x0, lam=.1, max_iter=500, tol=1e-8, precision_aware=False, **path)
    np.testing.assert_array_equal(disabled.cell_data, legacy.cell_data)
    np.testing.assert_array_equal(np.isnan(actual.cell_data), np.isnan(reference.cell_data))
    np.testing.assert_allclose(actual.cell_data, reference.cell_data, rtol=2e-5, atol=.002, equal_nan=True)
    assert torch.isnan(actual.cell_data[2]).all()
    for row in (0, 1):
        live = torch.isfinite(actual.cell_data[row])
        assert live.any()
        if path.get("clip"):
            assert actual.cell_data[row, live].min() >= torch.nan_to_num(source[row], nan=np.inf).min()
            assert actual.cell_data[row, live].max() <= torch.nan_to_num(source[row], nan=-np.inf).max()
        if path.get("conservative"):
            valid = np.isfinite(batch[row])
            areas = op.area.double().numpy()
            target_mean = np.sum(batch[row, valid] * areas[valid]) / np.sum(areas[valid])
            np.testing.assert_allclose(actual.cell_data[row, live].mean(), target_mean, rtol=2e-5)

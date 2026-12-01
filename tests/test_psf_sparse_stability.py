"""#94: accuracy references and an explicit, unresolved float32 regression.

No assertion requires the old failure to retain any particular huge amplitude.
The non-strict xfail is backend dependent and must be revisited with the fix.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler
from healpix_resample.diagnostics.psf_sparse_stability import (
    dense_reference, issue_94_samples, measure_case,
)
from healpix_resample.psf import (
    UnderdeterminedPSFWarning, bounded_least_squares_cg, least_squares_cg,
)


@pytest.fixture(scope="module", params=[torch.float32, torch.float64])
def sparse_case(request):
    lon, lat, values = issue_94_samples()
    op = PSFResampler(lon, lat, level=18, nest=True, ellipsoid="WGS84",
                      device="cpu", dtype=request.param, verbose=False)
    values = values.astype("float32" if request.param == torch.float32 else "float64")
    return op, values


@pytest.fixture(scope="module")
def damped_reference(sparse_case):
    op, values = sparse_case
    solution, spectrum = dense_reference(op, values, lam=1e-3)
    assert spectrum["rank"] == op.N
    assert spectrum["nullity"] == op.K - op.N > 0
    return solution


def test_exact_issue_94_geometry(sparse_case):
    op, values = sparse_case
    assert op.N == 784 and op.K == 2123
    assert -901 < values.min() < -899
    assert 866 < values.max() < 868


@pytest.mark.parametrize("tensor", [False, True])
def test_explicit_damping_matches_dense_weighted_reference(
        sparse_case, damped_reference, tensor):
    op, values = sparse_case
    source = torch.as_tensor(values) if tensor else values
    result = op.resample(source, lam=1e-3, max_iter=300,
                         tol=1e-6 if op.dtype == torch.float32 else 1e-10)
    actual = np.asarray(result.cell_data)
    tolerance = 1e-2 if op.dtype == torch.float32 else 1e-5
    np.testing.assert_allclose(actual, damped_reference, rtol=0, atol=tolerance)
    assert np.isfinite(actual).all() and np.abs(actual).max() < 2000
    prediction = actual.astype("float64") @ op.MT.to_dense().double().numpy()
    assert np.sqrt(np.mean((prediction - values) ** 2)) < .01
    assert isinstance(result.cell_data, torch.Tensor) == tensor
    assert result.cell_data.dtype == source.dtype
    np.testing.assert_array_equal(result.cell_ids, op.cell_ids)


def test_explicit_tolerance_is_an_undamped_stability_control(sparse_case):
    op, values = sparse_case
    expected, _ = dense_reference(op, values)
    with pytest.warns(UnderdeterminedPSFWarning):
        result = op.resample(values, tol=1e-6)
    # This is a user-selected option, not an implicit tolerance floor.
    np.testing.assert_allclose(result.cell_data, expected, rtol=0, atol=.01)


@pytest.mark.xfail(
    strict=False,
    reason="#94: default float32 CG may diverge after semiconvergence; behavior change awaits approval",
)
def test_default_float32_reconstruction_is_stable():
    lon, lat, values = issue_94_samples()
    op = PSFResampler(lon, lat, level=18, nest=True, ellipsoid="WGS84",
                      device="cpu", dtype=torch.float32, verbose=False)
    with pytest.warns(UnderdeterminedPSFWarning):
        result = op.resample(values)
    output = np.asarray(result.cell_data, dtype="float64")
    assert np.isfinite(output).all()
    # A safety/fit budget for this fixture, not a general no-overshoot rule.
    assert np.abs(output).max() < 2000
    prediction = output @ op.MT.to_dense().double().numpy()
    assert np.sqrt(np.mean((prediction - values) ** 2)) < .01


def test_default_float64_matches_minimum_correction_reference():
    lon, lat, values = issue_94_samples()
    op = PSFResampler(lon, lat, level=18, nest=True, ellipsoid="WGS84",
                      device="cpu", dtype=torch.float64, verbose=False)
    expected, _ = dense_reference(op, values)
    with pytest.warns(UnderdeterminedPSFWarning):
        result = op.resample(values)
    # Default relative stopping tolerance does not imply 1e-8 absolute error.
    np.testing.assert_allclose(result.cell_data, expected, rtol=0, atol=1e-4)


def _toy(dtype):
    # Four observations but only two independent rows: N >= K is no rank test.
    raw = torch.tensor([[1., 2., 0.], [1., 2., 0.], [0., 1., 3.], [0., 1., 3.]], dtype=dtype)
    dx, dy = raw.sum(0), raw.sum(1)
    return SimpleNamespace(M=raw / dx, MT=raw.T / dy, cell_weight=dx, K=3, N=4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("lam", [1e-3, .1])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("jacobi", [False, True])
def test_rank_deficient_damped_system_against_independent_dense_equations(dtype, lam, masked, jacobi):
    op = _toy(dtype)
    y = torch.tensor([[.2, .2, 1., 1.]], dtype=dtype)
    x_ref = y @ op.M
    mask = torch.tensor([[1., 0., 1., 1.]], dtype=dtype) if masked else torch.ones_like(y)
    diagonal = ((op.MT * mask[0]) @ op.M).diagonal() + lam
    actual, _ = least_squares_cg(
        op.M, op.MT, y, x_ref, torch.zeros_like(x_ref), damp=lam,
        tol=1e-6 if dtype == torch.float32 else 1e-12, max_iter=30,
        mask=mask, weight=op.cell_weight, verbose=False,
        preconditioner=1 / diagonal if jacobi else None,
    )
    m, mt = op.M.double().numpy(), op.MT.double().numpy()
    valid = mask.double().numpy()[0]
    matrix = (mt * valid) @ m + lam * np.eye(op.K)
    rhs = ((y.double().numpy() - x_ref.double().numpy() @ mt) * valid) @ m
    expected = np.linalg.solve(matrix.T, rhs.T).T
    np.testing.assert_allclose(actual.numpy(), expected, rtol=0, atol=2e-5)


def test_dense_svd_reference_matches_augmented_least_squares():
    op = _toy(torch.float64)
    values = np.array([.2, .2, 1., 1.])
    m, mt, dx = op.M.numpy(), op.MT.numpy(), op.cell_weight.numpy()
    dy = (m * dx).sum(1)
    design = np.sqrt(dy)[:, None] * mt.T
    target = np.sqrt(dy) * (values - values @ m @ mt)
    for lam in (0., .1):
        augmented = np.vstack([design, np.diag(np.sqrt(lam * dx))])
        rhs = np.r_[target, np.zeros(op.K)]
        delta = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
        actual, spectrum = dense_reference(op, values, lam)
        # Undamped minimum correction uses Dx, so compare predictions there;
        # positive damping gives a unique field and can be compared directly.
        np.testing.assert_allclose(actual @ mt, (values @ m + delta) @ mt, atol=1e-12)
        if lam:
            np.testing.assert_allclose(actual, values @ m + delta, atol=1e-12)
        assert spectrum["rank"] == 2 and spectrum["nullity"] == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("bounds", [(0., np.inf), (-np.inf, .7), (0., .7)])
def test_rank_deficient_bounded_fit_matches_independent_optimizer(dtype, bounds):
    from scipy.optimize import lsq_linear

    op = _toy(dtype)
    y = torch.tensor([[-.2, -.2, 1., 1.]], dtype=dtype)
    reference = y @ op.M
    lower, upper = (torch.full_like(reference, b) for b in bounds)
    delta, _ = bounded_least_squares_cg(
        op.M, op.MT, y, reference, torch.zeros_like(reference), lower - reference,
        upper - reference, damp=.1, weight=op.cell_weight, max_iter=100,
        tol=1e-6 if dtype == torch.float32 else 1e-12, verbose=False,
    )
    m, mt, dx = op.M.double().numpy(), op.MT.double().numpy(), op.cell_weight.double().numpy()
    dy = (m * dx).sum(1)
    design = np.vstack([np.sqrt(dy)[:, None] * mt.T, np.diag(np.sqrt(.1 * dx))])
    target = np.r_[np.sqrt(dy) * (y.double().numpy() - reference.double().numpy() @ mt)[0],
                   np.zeros(op.K)]
    solved = lsq_linear(design, target, bounds=(
        (lower - reference).double().numpy()[0], (upper - reference).double().numpy()[0]),
        tol=1e-12)
    assert solved.success
    np.testing.assert_allclose(delta.numpy()[0], solved.x, rtol=0, atol=2e-5)


@pytest.mark.parametrize("scale", [0., 1e-8, 1.])
def test_sparse_damped_mixed_batch_preserves_zero_small_and_regular_rows(sparse_case, scale):
    op, values = sparse_case
    batch = np.stack([values * scale, np.zeros_like(values), values])
    result = op.resample(batch, lam=1e-3)
    isolated = op.resample(values * scale, lam=1e-3)
    np.testing.assert_allclose(result.cell_data[0], isolated.cell_data, rtol=0, atol=.01)
    np.testing.assert_array_equal(result.cell_data[1], 0.)
    assert np.isfinite(result.cell_data).all()


def test_report_measures_public_solve_without_modifying_it(sparse_case):
    op, values = sparse_case
    measured = measure_case(op, values, "explicit damping", lam=1e-3)
    public = op.resample(values, lam=1e-3)
    assert measured["max_abs_output"] == float(np.abs(public.cell_data).max())
    assert measured["finite_outputs"] == op.K
    assert not measured["underdetermined_warning"]
    assert measured["observation_rmse"] < .01
    prediction = np.asarray(public.cell_data, dtype="float64") @ op.MT.to_dense().double().numpy()
    expected_rmse = np.sqrt(np.mean((prediction - values) ** 2))
    assert measured["observation_rmse"] == pytest.approx(expected_rmse, abs=1e-12)
    assert np.isfinite(measured["relative_true_normal_residual"])
    assert measured["relative_true_normal_residual"] >= 0

"""Numerical warning contracts, including successful constrained/zero solves."""
import warnings

import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler
from healpix_resample._convergence import PSFConvergenceMonitor, cg_convergence
from healpix_resample.diagnostics.psf_sparse_stability import issue_94_samples
from healpix_resample.psf import PSFConvergenceWarning, conjugate_gradient, bounded_least_squares_cg


def _warn(info, stage="fit", rows=None, tol=1e-10, max_iter=10):
    monitor = PSFConvergenceMonitor(tol, tol, max_iter, 10)
    monitor.add(info, stage, torch.tensor([0]) if rows is None else rows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PSFConvergenceWarning)
        monitor.warn()
    return [w for w in caught if isinstance(w.message, PSFConvergenceWarning)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["budget", "breakdown", "nonfinite"])
def test_failed_cg_reports_cause_without_changing_iterates(dtype, kind):
    diagonal = torch.tensor([1., 4., 9.], dtype=dtype)
    b = torch.ones((1, 3), dtype=dtype)
    if kind == "breakdown":
        diagonal.zero_()
    elif kind == "nonfinite":
        diagonal[1] = torch.inf
    mv = lambda x: x * diagonal
    expected, old = conjugate_gradient(mv, b, max_iter=1, tol=1e-10, verbose=False)
    actual, info = conjugate_gradient(mv, b, max_iter=1, tol=1e-10, verbose=False, diagnostics=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(info["residual_norms"], old["residual_norms"], rtol=0, atol=0, equal_nan=True)
    assert int(info["niters"]) == int(old["niters"])
    captured = _warn(info, max_iter=1)
    assert len(captured) == 1
    reason = "iteration_limit" if kind == "budget" else kind
    assert reason in str(captured[0].message)


def test_batch_warning_attributes_only_failed_original_rows():
    b = torch.tensor([[0., 0., 0.], [1., 1., 1.], [1., 0., 0.]], dtype=torch.float64)
    diagonal = torch.tensor([1., 4., 9.], dtype=torch.float64)
    _, info = conjugate_gradient(lambda x: x * diagonal, b, max_iter=1, tol=1e-10,
                                 verbose=False, diagnostics=True)
    captured = _warn(info, rows=torch.tensor([0, 2, 4]), max_iter=1)
    assert len(captured) == 1
    assert "rows=[2]" in str(captured[0].message)
    assert "rows=[0" not in str(captured[0].message)
    assert "rows=[4" not in str(captured[0].message)


def test_convergence_on_last_iteration_is_not_budget_failure():
    b = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
    _, info = conjugate_gradient(lambda x: x * torch.tensor([1., 4., 9.]), b,
                                 max_iter=1, tol=1e-10, verbose=False, diagnostics=True)
    assert int(info["niters"]) == 1
    assert not _warn(info, max_iter=1)


def test_successful_nonmonotone_history_does_not_warn():
    diagonal = torch.tensor([1., 100., 10000.], dtype=torch.float64)
    b = torch.ones((1, 3), dtype=torch.float64)
    actual, info = conjugate_gradient(lambda x: x * diagonal, b, max_iter=10,
                                      tol=1e-10, verbose=False, diagnostics=True)
    history = info["residual_norms"]
    assert bool((history[1:] > history[:-1]).any())
    torch.testing.assert_close(actual, b / diagonal)
    assert not _warn(info)


def test_sustained_deterioration_requires_a_failed_fresh_residual():
    b = torch.ones((1, 3), dtype=torch.float64)
    history = torch.tensor([[1.], [.01], [.3], [.4], [.5]], dtype=torch.float64)
    for correct in (False, True):
        x = b.clone() if correct else torch.zeros_like(b)
        stats = cg_convergence(lambda v: v, b, x, history, None, 1e-10, 4, 4,
                               "iteration_limit", torch.tensor([False]))
        captured = _warn({"convergence": stats}, max_iter=4)
        if correct:
            assert not captured
        else:
            assert "residual_growth" in str(captured[0].message)


@pytest.mark.parametrize("outer", [1, 10])
def test_bounded_outer_convergence_is_separate_from_inner_cg(outer):
    m = torch.tensor([[1., .5], [.5, 1.]], dtype=torch.float64)
    y = torch.tensor([[2., 1.2]], dtype=torch.float64)
    zero = torch.zeros_like(y)
    solution, info = bounded_least_squares_cg(m, m, y, zero, zero, zero,
                                            torch.ones_like(y), max_outer=outer,
                                            tol=1e-12, verbose=False, diagnostics=True)
    captured = _warn(info, stage="bounded_fit")
    if outer == 1:
        assert any("outer_iteration_limit" in str(w.message) for w in captured)
    else:
        assert not captured
        torch.testing.assert_close(solution, torch.tensor([[1., .96]], dtype=torch.float64))


def test_bounded_optimum_with_nonzero_unconstrained_gradient_does_not_warn():
    m = torch.eye(3, dtype=torch.float64)
    y = torch.tensor([[-1., .3, 2.]], dtype=torch.float64)
    zero = torch.zeros_like(y)
    solution, info = bounded_least_squares_cg(m, m, y, zero, zero, zero,
                                            torch.ones_like(y), max_outer=1,
                                            tol=1e-12, verbose=False, diagnostics=True)
    assert torch.linalg.norm(y - solution) > 1
    assert not _warn(info, stage="bounded_fit")


@pytest.fixture(scope="module")
def op():
    lon, lat = np.meshgrid(np.linspace(0., .2, 12), np.linspace(50.3, 50.5, 12))
    return PSFResampler(lon.ravel(), lat.ravel(), level=10, verbose=False, dtype=torch.float64)


@pytest.mark.parametrize("path", [{}, {"clip": (0., 1.)}, {"conservative": True},
                                     {"clip": (0., 1.), "conservative": True, "jacobi": True}])
def test_zero_and_all_missing_rows_do_not_warn(op, path):
    batch = np.stack([np.zeros(op.N), np.full(op.N, np.nan)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PSFConvergenceWarning)
        result = op.resample(batch, **path)
    assert not any(isinstance(w.message, PSFConvergenceWarning) for w in caught)
    np.testing.assert_array_equal(result.cell_data[0], 0.)
    assert np.isnan(result.cell_data[1]).all()


def test_infeasible_conservation_warns_once_and_identifies_stage(op):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PSFConvergenceWarning)
        result = op.resample(np.ones(op.N), lam=.1, clip=(0., 0.), conservative=True)
    failures = [w for w in caught if isinstance(w.message, PSFConvergenceWarning)]
    assert len(failures) == 1
    assert "conservation.constraint" in str(failures[0].message)
    assert "constraint_not_satisfied" in str(failures[0].message)
    np.testing.assert_array_equal(result.cell_data, 0.)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_default_issue94_matches_enabled_policy_without_convergence_warning(dtype):
    lon, lat, values = issue_94_samples()
    op = PSFResampler(lon, lat, level=18, dtype=dtype, device="cpu", verbose=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PSFConvergenceWarning)
        result = op.resample(values)
    assert not any(isinstance(w.message, PSFConvergenceWarning) for w in caught)
    assert np.isfinite(result.cell_data).all() and np.abs(result.cell_data).max() < 2000
    enabled = op.resample(values, precision_aware=True)
    np.testing.assert_array_equal(result.cell_data, enabled.cell_data)


def test_public_warning_contains_original_row_and_budgets(op):
    values = np.random.default_rng(94).normal(size=(3, op.N))
    values[0] = np.nan
    values[2] = 0.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PSFConvergenceWarning)
        op.resample(values, lam=.1, max_iter=1)
    failures = [w for w in caught if isinstance(w.message, PSFConvergenceWarning)]
    assert len(failures) == 1
    text = str(failures[0].message)
    assert "fit:" in text and "rows=[1]" in text
    assert "max_iter=1" in text and "requested_tol=" in text and "effective_tol=" in text


@pytest.mark.parametrize("bounded", [False, True])
def test_auxiliary_conservation_failure_is_reported_without_flagging_zero_rows(op, bounded):
    values = np.random.default_rng(94).normal(size=(3, op.N))
    values[0] = np.nan
    values[2] = 0.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PSFConvergenceWarning)
        op.resample(values, lam=.1, max_iter=1, conservative=True,
                    **({"clip": (-3., 3.)} if bounded else {}))
    failures = [w for w in caught if isinstance(w.message, PSFConvergenceWarning)]
    assert len(failures) == 1
    text = str(failures[0].message)
    assert ("bounded_conservation:" if bounded else "conservation:") in text
    assert "rows=[1]" in text
    assert "rows=[2]" not in text and "rows=[1, 2]" not in text


@pytest.mark.parametrize("path", [{}, {"jacobi": True}, {"clip": (0., 1.)},
                                     {"conservative": True},
                                     {"conservative": True, "max_iter": 1},
                                     {"conservative": True, "jacobi": True, "clip": (0., 1.)}])
def test_constant_field_and_unneeded_correction_do_not_warn(op, path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PSFConvergenceWarning)
        result = op.resample(np.full(op.N, .3), **path)
    assert not any(isinstance(w.message, PSFConvergenceWarning) for w in caught)
    np.testing.assert_allclose(result.cell_data, .3, atol=1e-12)


def test_nonfinite_arithmetic_is_distinct_from_expected_nan_masks(op):
    values = np.ones(op.N)
    values[0] = np.inf
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PSFConvergenceWarning)
        op.resample(values)
    failures = [w for w in caught if isinstance(w.message, PSFConvergenceWarning)]
    assert len(failures) == 1 and "nonfinite" in str(failures[0].message)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bounded_diagnostics_leave_solution_history_and_active_set_unchanged(dtype):
    m = torch.tensor([[1., .5], [.5, 1.]], dtype=dtype)
    y = torch.tensor([[2., 1.2]], dtype=dtype)
    zero = torch.zeros_like(y)
    kwargs = dict(max_outer=10, tol=1e-6 if dtype == torch.float32 else 1e-12, verbose=False)
    old, old_info = bounded_least_squares_cg(m, m, y, zero, zero, zero, torch.ones_like(y), **kwargs)
    new, info = bounded_least_squares_cg(m, m, y, zero, zero, zero, torch.ones_like(y), diagnostics=True, **kwargs)
    torch.testing.assert_close(old, new, rtol=0, atol=0)
    for name in ("residual_norms", "niters", "at_lower", "at_upper"):
        torch.testing.assert_close(old_info[name], info[name], rtol=0, atol=0)
    assert old_info["n_outer"] == info["n_outer"]

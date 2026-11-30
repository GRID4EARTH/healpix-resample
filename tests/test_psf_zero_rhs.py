"""Regression tests for zero-right-hand-side CG histories (#125)."""
from __future__ import annotations

import pytest
import torch

from healpix_resample.psf import bounded_least_squares_cg, conjugate_gradient


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(3,), (1, 3), (4, 3)])
def test_cg_zero_rhs_keeps_history_batch_shape(dtype, shape):
    b = torch.zeros(shape, dtype=dtype, device="cpu")
    x0 = torch.zeros_like(b)

    solution, info = conjugate_gradient(lambda x: x, b, x0=x0, verbose=False)

    torch.testing.assert_close(solution, x0, rtol=0, atol=0)
    history = info["residual_norms"]
    assert history.shape == (1, *shape[:-1])
    assert history.dtype == b.dtype
    assert history.device == b.device
    assert torch.count_nonzero(history).item() == 0
    assert info["niters"].item() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("lower_bound", [0.0, -1.0])
def test_bounded_zero_rhs_keeps_one_residual_per_band(dtype, batch_size, lower_bound):
    # Cover both an active lower bound and a zero solution inside the box.
    M = torch.eye(3, dtype=dtype, device="cpu").to_sparse_csr()
    zero = torch.zeros((batch_size, 3), dtype=dtype, device="cpu")

    solution, info = bounded_least_squares_cg(
        M, M, y=zero, x_ref=zero, x0=zero,
        lower=torch.full_like(zero, lower_bound), upper=torch.ones_like(zero),
        verbose=False,
    )

    torch.testing.assert_close(solution, zero, rtol=0, atol=0)
    history = info["residual_norms"]
    assert history.shape == (1, batch_size)
    assert history.dtype == zero.dtype
    assert history.device == zero.device
    assert torch.count_nonzero(history).item() == 0
    assert info["niters"].item() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bounded_nonzero_rhs_matches_identity_box_solution(dtype):
    # A nonzero control exercises the normal history and active-set paths.
    M = torch.eye(3, dtype=dtype, device="cpu").to_sparse_csr()
    y = torch.tensor([[-0.5, 0.25, 1.5]], dtype=dtype, device="cpu").repeat(4, 1)
    zero = torch.zeros_like(y)

    solution, info = bounded_least_squares_cg(
        M, M, y=y, x_ref=zero, x0=zero,
        lower=zero, upper=torch.ones_like(zero), verbose=False,
    )

    torch.testing.assert_close(solution, y.clamp(0, 1))
    assert info["residual_norms"].ndim == 2
    assert info["residual_norms"].shape[1] == 4
    assert torch.isfinite(info["residual_norms"]).all()
    assert info["niters"].item() > 0

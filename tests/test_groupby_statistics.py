"""Group dispersion and geometric counts against independent NumPy reductions."""
import warnings

import numpy as np
import pytest
import torch

from healpix_resample import GroupByResampler
from healpix_resample.base import ResampleResults


@pytest.mark.parametrize("reduction", ["var", "std"])
@pytest.mark.parametrize("correction", [0, 1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("tensor", [False, True])
def test_dispersion_and_counts_match_numpy(reduction, correction, dtype, tensor):
    lon = np.array([10, 10, 10, 30, 30, 50], dtype=float)
    lat = np.full(6, 45.)
    base = 1e6 if dtype == torch.float32 else 1e12
    values = np.array([[base, base+.25, base+.5, 2, 4, 7],
                       [1, 1, 1, np.nan, 3, 9]], dtype=str(dtype).split(".")[-1])
    op = GroupByResampler(reduce=reduction, correction=correction,
                          lon_deg=lon, lat_deg=lat, level=6, dtype=dtype,
                          device="cpu", verbose=False)
    result = op.resample(torch.as_tensor(values) if tensor else values)
    actual = np.asarray(result.cell_data)
    groups = op.hi.cpu().numpy()
    expected = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for group in range(op.K):
            selected = values[:, groups == group].astype("float64")
            # Explicit contract: undefined dispersion is NaN for n <= correction
            # (NumPy can return inf when dividing a nonzero sum by zero).
            expected.append(np.full(selected.shape[0], np.nan) if selected.shape[1] <= correction
                            else getattr(np, reduction)(selected, axis=1, ddof=correction))
    np.testing.assert_allclose(actual, np.stack(expected, axis=1), rtol=2e-7, equal_nan=True)
    np.testing.assert_array_equal(np.asarray(result.sample_count), np.bincount(groups))
    assert np.asarray(result.sample_count).dtype == np.int64
    assert np.asarray(result.sample_count).shape == (op.K,)
    assert isinstance(result.cell_data, torch.Tensor) == tensor
    one = op.resample(torch.as_tensor(values[0]) if tensor else values[0])
    assert one.cell_data.shape == (op.K,)
    np.testing.assert_array_equal(np.asarray(one.sample_count), np.asarray(result.sample_count))


@pytest.mark.parametrize("reduction", ["sum", "prod", "mean", "amax", "amin"])
def test_existing_reductions_and_result_positional_fields(reduction):
    op = GroupByResampler(reduce=reduction, lon_deg=[10.,10.], lat_deg=[45.,45.],
                          level=6, device="cpu", verbose=False)
    values = np.array([2., 4.])
    expected = {"sum":6., "prod":8., "mean":3., "amax":4., "amin":2.}[reduction]
    result = op.resample(values)
    np.testing.assert_array_equal(result.cell_data, [expected])
    np.testing.assert_array_equal(result.sample_count, [2])
    legacy = ResampleResults(values, values, None, None, None, None)
    assert legacy.sample_count is None


@pytest.mark.parametrize("correction", [-1, True, np.nan, np.inf, "1"])
def test_invalid_correction(correction):
    with pytest.raises(ValueError, match="correction"):
        GroupByResampler(lon_deg=[0.], lat_deg=[0.], level=2, correction=correction)


def test_categorical_result_positional_compatibility():
    from healpix_resample import CategoricalResampleResults
    values=np.array([1.])
    result=CategoricalResampleResults(values,values,None,None,None,None,values,values)
    assert result.classes is values and result.scores is values
    assert result.sample_count is None

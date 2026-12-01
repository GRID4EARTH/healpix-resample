"""Optional Clough-Tocher output clipping, with the PSF bound conventions."""
import numpy as np
import pytest
import torch

from healpix_resample import CloughTocherResampler


def _coordinates():
    rng = np.random.default_rng(114)
    lon, lat = np.meshgrid(np.linspace(-.2, .2, 12), np.linspace(50.3, 50.7, 12))
    return (lon.ravel() + rng.uniform(-1e-5, 1e-5, lon.size),
            lat.ravel() + rng.uniform(-1e-5, 1e-5, lat.size))


@pytest.fixture(scope="module", params=[torch.float32, torch.float64])
def op(request):
    lon, lat = _coordinates()
    return CloughTocherResampler(lon, lat, level=10, dtype=request.param,
                                 device="cpu", verbose=False)


def _values(op):
    return np.random.default_rng(14).integers(0, 2, op.N).astype(
        "float32" if op.dtype == torch.float32 else "float64")


def test_positive_input_overshoot_can_be_bounded(op):
    values = _values(op)
    raw = op.resample(values)
    assert values.min() == 0 and values.max() == 1
    assert raw.cell_data.min() < 0 and raw.cell_data.max() > 1
    result = op.resample(values, clip=(0., 1.))
    np.testing.assert_array_equal(result.cell_data, np.clip(raw.cell_data, 0., 1.))
    assert int(result.n_clipped_low) > 0 and int(result.n_clipped_high) > 0


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("bounds", [(0., None), (None, 1.), (.2, .8), (.5, .5), (None, None)])
def test_optional_sides_match_numpy_and_count_only_changes(op, tensor, bounds):
    values = _values(op)
    source = torch.as_tensor(values) if tensor else values
    raw = op.resample(source)
    result = op.resample(source, clip=bounds)
    original = np.asarray(raw.cell_data)
    np.testing.assert_array_equal(np.asarray(result.cell_data), np.clip(original, *bounds))
    np.testing.assert_array_equal(np.asarray(result.cell_ids), np.asarray(raw.cell_ids))
    low, high = bounds
    assert int(result.n_clipped_low) == (0 if low is None else np.count_nonzero(original < low))
    assert int(result.n_clipped_high) == (0 if high is None else np.count_nonzero(original > high))
    assert isinstance(result.cell_data, torch.Tensor) == tensor
    assert isinstance(result.n_clipped_low, torch.Tensor) == tensor
    assert result.cell_data.dtype == raw.cell_data.dtype
    assert result.n_clipped_low.shape == ()
    if tensor:
        assert result.cell_data.device == raw.cell_data.device
        assert result.n_clipped_low.device == raw.cell_data.device


@pytest.mark.parametrize("tensor", [False, True])
def test_input_bounds_are_per_row_and_preserve_missing_values(op, tensor):
    values = _values(op)
    missing = values.copy()
    missing[::7] = np.nan
    batch = np.stack([values, values + 3., np.full_like(values, np.nan), missing])
    source = torch.as_tensor(batch) if tensor else batch
    raw = np.asarray(op.resample(source).cell_data)
    result = op.resample(source, clip=("input", "input"))
    actual = np.asarray(result.cell_data)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(raw))
    assert np.isnan(actual[2]).all()
    assert result.n_clipped_low.shape == (4,)
    for row in (0, 1, 3):
        low, high = np.nanmin(batch[row]), np.nanmax(batch[row])
        np.testing.assert_array_equal(actual[row], np.clip(raw[row], low, high))
        assert int(result.n_clipped_low[row]) == np.count_nonzero(raw[row] < low)
        assert int(result.n_clipped_high[row]) == np.count_nonzero(raw[row] > high)
    assert int(result.n_clipped_low[2]) == int(result.n_clipped_high[2]) == 0


def test_default_and_explicit_none_preserve_interpolation(op):
    values = _values(op)
    expected = (torch.as_tensor(values) @ op.M).numpy()
    for result in (op.resample(values), op.resample(values, clip=None)):
        np.testing.assert_array_equal(result.cell_data, expected)
        assert result.n_clipped_low is None and result.n_clipped_high is None


@pytest.mark.parametrize("bounds", [True, 1., "input", (0.,), (0., 1., 2.),
                                     (1., 0.), (np.nan, None), (None, np.nan),
                                     ("invalid", None), (None, "invalid"), (2., "input")])
def test_invalid_bounds_raise(op, bounds):
    with pytest.raises(ValueError, match="clip"):
        op.resample(_values(op), clip=bounds)

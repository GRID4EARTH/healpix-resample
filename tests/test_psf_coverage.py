"""Coverage is a valid-weight fraction, never a statistical confidence score."""
import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler, CategoricalResampleResults


@pytest.mark.parametrize("tensor", [False,True])
@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
def test_duplicate_samples_manual_half_coverage_and_disabled_equivalence(tensor,dtype):
    op=PSFResampler([10.,10.,10.1,10.1],[45.,45.,45.,45.],12,
                    device="cpu",dtype=dtype,verbose=False)
    values=np.array([[1.,1.,2.,2.],[1.,np.nan,2.,np.nan],
                     [np.nan,np.nan,np.nan,np.nan],[1.,np.nan,np.nan,np.nan]])
    source=torch.as_tensor(values) if tensor else values
    enabled=op.resample(source,lam=.1,return_coverage=True)
    disabled=op.resample(source,lam=.1)
    assert disabled.valid_weight_fraction is None
    np.testing.assert_array_equal(np.asarray(enabled.cell_data),np.asarray(disabled.cell_data))
    np.testing.assert_array_equal(np.asarray(enabled.cg_niters),np.asarray(disabled.cg_niters))
    coverage=np.asarray(enabled.valid_weight_fraction)
    assert coverage.shape==enabled.cell_data.shape
    matrix=op.M.to_dense().double().cpu().numpy()
    denominator=np.ones(4)@matrix
    expected=np.divide(np.isfinite(values).astype(float)@matrix,denominator,
                        out=np.zeros_like(coverage,dtype=float),where=denominator>0)
    np.testing.assert_allclose(coverage,expected,rtol=5*np.finfo(coverage.dtype).eps,atol=0)
    assert np.all(denominator>0)
    np.testing.assert_array_equal(coverage[0],np.ones(op.K))
    # Independent sparse reductions can differ by one ULP in float64.
    np.testing.assert_array_max_ulp(coverage[1],np.full(op.K,.5,dtype=coverage.dtype),maxulp=2)
    np.testing.assert_array_equal(coverage[2],np.zeros(op.K))
    assert isinstance(enabled.valid_weight_fraction,torch.Tensor)==tensor
    single=op.resample(source[1],lam=.1,return_coverage=True)
    assert single.valid_weight_fraction.shape==(op.K,)


def test_new_diagnostic_field_preserves_derived_positional_arguments():
    values=np.array([1.])
    result=CategoricalResampleResults(values,values,None,None,None,None,values,values)
    assert result.classes is values and result.scores is values
    assert result.valid_weight_fraction is None


def test_invalid_coverage_option():
    op=PSFResampler([10.],[45.],10,verbose=False)
    with pytest.raises(ValueError,match="return_coverage"):
        op.resample(np.ones(1),return_coverage="yes")

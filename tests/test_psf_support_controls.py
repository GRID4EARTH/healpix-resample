"""Same-version coverage controls execute without optional healpy or git history."""
import numpy as np
import pytest

from healpix_resample import PSFResampler


@pytest.mark.parametrize("lam", [0., .1])
@pytest.mark.parametrize("clip", [None, (0., None), ("input", "input")])
def test_support_threshold_changes_masks_without_changing_retained_fit(lam, clip):
    lon,lat=np.meshgrid(np.linspace(0,.2,20),np.linspace(45,45.2,20))
    op=PSFResampler(lon.ravel(),lat.ravel(),level=12,threshold=.1,
                    device="cpu",verbose=False)
    values=(.3+.1*np.sin(lon.ravel()*30)).astype("float32")
    values[lon.ravel()>.1]=np.nan
    kwargs=dict(lam=lam,clip=clip,max_iter=300,tol=1e-7)
    zero=op.resample(values,min_valid_weight=0.,**kwargs)
    half=op.resample(values,min_valid_weight=.5,**kwargs)
    keep=np.isfinite(half.cell_data)
    assert keep.any() and (~keep).any()
    np.testing.assert_array_equal(half.cell_data[keep],zero.cell_data[keep])
    assert int(half.cg_niters)==int(zero.cg_niters)
    matrix=op.M.to_dense().double().numpy()
    share=np.isfinite(values).astype(float)@matrix/(np.ones(values.size)@matrix)
    expected=(share<=0)|(share<.5-100*np.finfo("float32").eps)
    np.testing.assert_array_equal(np.isnan(half.cell_data),expected)

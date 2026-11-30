"""Masked fits with initial guesses, explicit output cells, batches and devices."""
import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler


PATHS=[{}, {"clip":("input","input")}, {"jacobi":True},
       {"conservative":True}, {"clip":("input","input"),"jacobi":True,"conservative":True}]


@pytest.mark.parametrize("path",PATHS)
@pytest.mark.parametrize("device,dtype",[
    ("cpu",torch.float32),("cpu",torch.float64),
    pytest.param("cuda",torch.float32,marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA hardware unavailable")),
])
def test_initial_guess_explicit_output_fill_and_mixed_masks(device,dtype,path):
    lon,lat=np.meshgrid(np.linspace(3,3.1,15),np.linspace(45,45.1,15))
    kwargs=dict(lon_deg=lon.ravel(),lat_deg=lat.ravel(),level=13,sigma_m=1200,
                 Npt=14,threshold=.1,dtype=dtype,device=device,verbose=False)
    base=PSFResampler(**kwargs)
    op=PSFResampler(**kwargs,out_cell_ids=base.cell_ids,fill_missing_out_cells=True)
    field=300+2*np.sin(lon.ravel()*100)+np.cos(lat.ravel()*30)
    values=np.stack([field,field,field,np.full_like(field,np.nan)])
    values[1,lon.ravel()>3.05]=np.nan
    values[2,::5]=np.nan
    source=torch.as_tensor(values,dtype=dtype,device=device)
    initial=torch.full((4,op.K),.05,dtype=dtype,device=device)
    tol=1e-7 if dtype==torch.float32 else 1e-12
    result=op.resample(source,x0=initial,lam=.1,tol=tol,max_iter=500,**path)
    actual=result.cell_data.cpu().numpy()
    assert actual.shape==(4,op.K) and np.isnan(actual[3]).all()
    rtol=2e-5 if dtype==torch.float32 else 2e-9
    for row in range(3):
        isolated=op.resample(source[row],x0=initial[row:row+1],lam=.1,tol=tol,max_iter=500,**path)
        reference=isolated.cell_data.cpu().numpy()
        np.testing.assert_array_equal(np.isnan(actual[row]),np.isnan(reference))
        np.testing.assert_allclose(actual[row],reference,rtol=rtol,atol=0,equal_nan=True)
        finite=np.isfinite(actual[row])
        assert finite.any()
        if path.get("clip"):
            assert actual[row,finite].min()>=np.nanmin(source[row].cpu().numpy())
            assert actual[row,finite].max()<=np.nanmax(source[row].cpu().numpy())
        if path.get("conservative"):
            valid=np.isfinite(values[row])
            areas=op.area.cpu().numpy()
            expected=np.sum(values[row,valid]*areas[valid])/np.sum(areas[valid])
            np.testing.assert_allclose(actual[row,finite].mean(),expected,rtol=rtol)
    if path.get("clip"):
        assert result.n_clipped_low[3].item()==0 and result.n_clipped_high[3].item()==0


def test_filled_operator_preserves_weighted_adjointness():
    lon,lat=np.meshgrid(np.linspace(3,3.1,15),np.linspace(45,45.1,15))
    kwargs=dict(lon_deg=lon.ravel(),lat_deg=lat.ravel(),level=13,sigma_m=1200,
                Npt=14,threshold=.1,dtype=torch.float64,device="cpu",verbose=False)
    base=PSFResampler(**kwargs)
    op=PSFResampler(**kwargs,out_cell_ids=base.cell_ids,fill_missing_out_cells=True)
    matrix=op.M.to_dense().numpy()
    backward=op.MT.to_dense().numpy()
    weighted=(backward@matrix)*op.cell_weight.numpy()[None,:]
    # Self-adjointness of the normal operator is required by weighted CG.
    np.testing.assert_allclose(weighted,weighted.T,rtol=1e-13,atol=1e-10)
    np.testing.assert_allclose(matrix.sum(axis=0),1.,rtol=1e-14)
    np.testing.assert_allclose(backward.sum(axis=0),1.,rtol=1e-14)

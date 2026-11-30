"""Equivalent longitude conventions and analytic fields around map meridians."""
import numpy as np
import pytest
import torch

from healpix_resample import CloughTocherResampler


def _patch(center):
    lon,lat=np.meshgrid(np.linspace(-.2,.2,10)+center,np.linspace(50.3,50.7,10))
    rng=np.random.default_rng(114)
    return lon.ravel()+rng.uniform(-1e-5,1e-5,lon.size),lat.ravel()+rng.uniform(-1e-5,1e-5,lat.size)


@pytest.mark.parametrize("center", [0.,180.,20.])
def test_longitude_conventions_preserve_cells_triangles_and_values(center):
    lon,lat=_patch(center)
    kwargs=dict(lat_deg=lat,level=10,device="cpu",dtype=torch.float64,verbose=False)
    signed=(lon+180)%360-180
    unsigned=lon%360
    a=CloughTocherResampler(lon_deg=signed,**kwargs)
    b=CloughTocherResampler(lon_deg=unsigned,**kwargs)
    np.testing.assert_array_equal(a.cell_ids,b.cell_ids)
    triangles=lambda op:sorted(map(tuple,np.sort(op.tri.simplices,axis=1)))
    assert triangles(a)==triangles(b)
    values=2+np.sin(np.radians(lon))*np.cos(np.radians(lat))
    av=a.resample(values).cell_data
    bv=b.resample(values).cell_data
    np.testing.assert_array_equal(np.isfinite(av),np.isfinite(bv))
    np.testing.assert_allclose(av,bv,rtol=1e-9,atol=1e-9)


@pytest.mark.parametrize("center", [0.,180.,20.])
def test_constant_and_affine_projection_fields(center):
    lon,lat=_patch(center)
    op=CloughTocherResampler(lon_deg=lon,lat_deg=lat,level=10,
                            device="cpu",dtype=torch.float64,verbose=False)
    constant=op.resample(np.full(lon.size,3.)).cell_data
    np.testing.assert_allclose(constant,3.,rtol=0,atol=1e-10)
    values=3+1e-4*op.points2d[:,0]-2e-4*op.points2d[:,1]
    expected=3+1e-4*op.cell_points2d[:,0]-2e-4*op.cell_points2d[:,1]
    np.testing.assert_allclose(op.resample(values).cell_data,expected,rtol=1e-10,atol=1e-10)

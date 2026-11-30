import numpy as np
import pytest
import torch
from healpix_geo.auto import Grid

from healpix_resample import PSFResampler, NearestResampler, KNeighborsResampler


def _samples():
    lon,lat=np.meshgrid(np.linspace(10,10.2,10),np.linspace(45,45.2,10))
    return lon.ravel(),lat.ravel()


@pytest.mark.parametrize("ellipsoid", ["sphere","WGS84"])
@pytest.mark.parametrize("nest", [False,True])
def test_psf_aliases_and_grid_preserve_historical_calls(ellipsoid,nest):
    lon,lat=_samples()
    kwargs=dict(device="cpu",dtype=torch.float64,verbose=False)
    grid=Grid(10,"nested" if nest else "ring",ellipsoid)
    radius=grid.ellipsoid.get("radius",6371000.)
    historical=PSFResampler(lon,lat,10,Npt=5,threshold=.2,sigma_m=7000,radius=radius,
                            ellipsoid=ellipsoid,nest=nest,**kwargs)
    aliased=PSFResampler(lon,lat,grid=grid,n_neighbors=5,min_weight=.2,sigma=7000,**kwargs)
    values=1+np.sin(lon)
    a=historical.resample(values,lam=.1)
    b=aliased.resample(values,damping=.1)
    np.testing.assert_array_equal(a.cell_ids,b.cell_ids)
    np.testing.assert_array_equal(a.cell_data,b.cell_data)
    np.testing.assert_array_equal(a.cg_niters,b.cg_niters)


def test_equivalent_values_and_conflicts_include_positional_arguments():
    lon,lat=_samples()
    kw=dict(verbose=False,device="cpu")
    PSFResampler(lon,lat,10,grid=Grid(10,ellipsoid="WGS84"),Npt=5,n_neighbors=5,**kw)
    with pytest.raises(ValueError,match="Conflicting.*level"):
        PSFResampler(lon,lat,9,grid=Grid(10),**kw)
    with pytest.raises(ValueError,match="Conflicting.*Npt"):
        PSFResampler(lon,lat,10,Npt=4,n_neighbors=5,**kw)
    with pytest.raises(ValueError,match="Conflicting.*ellipsoid"):
        PSFResampler(lon,lat,10,ellipsoid="WGS84",grid=Grid(10,ellipsoid="sphere"),**kw)
    op=PSFResampler(lon,lat,10,**kw)
    op.resample(np.ones(lon.size),lam=.1,damping=.1)
    with pytest.raises(ValueError,match="Conflicting.*lam"):
        op.resample(np.ones(lon.size),lam=0.,damping=.1)


def test_knn_positional_calls_and_custom_radius():
    lon,lat=_samples()
    kw=dict(verbose=False,device="cpu")
    historical=KNeighborsResampler(lon,lat,4,10,ellipsoid="sphere",radius=6400000,**kw)
    grid=Grid(10,ellipsoid={"radius":6400000})
    aliased=KNeighborsResampler(lon,lat,n_neighbors=4,grid=grid,**kw)
    np.testing.assert_array_equal(historical.cell_ids,aliased.cell_ids)
    assert aliased.radius==6400000
    with pytest.raises(ValueError,match="Conflicting.*radius"):
        KNeighborsResampler(lon,lat,n_neighbors=4,grid=grid,radius=6300000,**kw)


def test_nearest_aliases_and_kdtree_path():
    lon,lat=_samples()
    kw=dict(level=10,verbose=False,device="cpu")
    historical=NearestResampler(lon,lat,Npt=5,**kw)
    aliased=NearestResampler(lon,lat,n_neighbors=5,**kw)
    np.testing.assert_array_equal(historical.cell_ids,aliased.cell_ids)
    tree=NearestResampler(lon,lat,n_neighbors=5,grid=Grid(10,ellipsoid="WGS84"),
                          out_cell_ids=historical.cell_ids,search="kdtree",verbose=False)
    assert tree.level==10 and tree.Npt==5


def test_grid_configuration_and_unsupported_scheme():
    lon,lat=_samples()
    op=PSFResampler(lon,lat,grid={"level":10,"ellipsoid":"sphere"})
    assert op.ellipsoid=="sphere"
    with pytest.raises(ValueError,match="nested or ring"):
        PSFResampler(lon,lat,grid=Grid(10,indexing_scheme="zuniq"))

import warnings

import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler
from healpix_resample.psf import UnderdeterminedPSFWarning


def _op(level):
    lon,lat=np.meshgrid(np.linspace(0,.1,8),np.linspace(70,70.1,8))
    return PSFResampler(lon.ravel(),lat.ravel(),level=level,threshold=.1,
                        device="cpu",dtype=torch.float64,verbose=False)


def test_structural_sparse_warning_and_explicit_stabilization():
    op=_op(14)
    assert op.K>op.N
    constant=np.full(op.N,.3)
    with pytest.warns(UnderdeterminedPSFWarning,match="more output cells"):
        op.resample(constant,max_iter=30)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",UnderdeterminedPSFWarning)
        result=op.resample(constant,lam=.1,max_iter=100,tol=1e-8)
        assert not any(isinstance(w.message,UnderdeterminedPSFWarning) for w in caught)
    np.testing.assert_allclose(result.cell_data,.3,rtol=1e-6)
    values=np.linspace(.1,.5,op.N)
    # bounds do not make the fit unique: the warning stays (#153)
    with pytest.warns(UnderdeterminedPSFWarning,match="do not make the fit"):
        bounded=op.resample(values,clip=("input","input"),max_iter=100).cell_data
    assert np.isfinite(bounded).all()
    assert np.min(bounded)>=np.min(values) and np.max(bounded)<=np.max(values)


def test_more_samples_than_cells_does_not_trigger_count_warning():
    op=_op(9)
    assert op.K<=op.N
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",UnderdeterminedPSFWarning)
        result=op.resample(np.full(op.N,.3)).cell_data
    assert not any(isinstance(w.message,UnderdeterminedPSFWarning) for w in caught)
    np.testing.assert_allclose(result,.3,rtol=1e-6)


def test_damping_with_bounds_has_no_count_warning():
    op=_op(14)
    values=np.linspace(.1,.5,op.N)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",UnderdeterminedPSFWarning)
        bounded=op.resample(values,lam=.03,clip=("input","input"),max_iter=100).cell_data
    assert not any(isinstance(w.message,UnderdeterminedPSFWarning) for w in caught)
    assert np.min(bounded)>=np.min(values) and np.max(bounded)<=np.max(values)


def test_warning_does_not_change_the_values():
    op=_op(14)
    values=np.linspace(.1,.5,op.N)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a=op.resample(values,clip=("input","input"),max_iter=50).cell_data
    with warnings.catch_warnings():
        warnings.simplefilter("error",UnderdeterminedPSFWarning)
        with pytest.raises(UnderdeterminedPSFWarning):
            op.resample(values,clip=("input","input"),max_iter=50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b=op.resample(values,clip=("input","input"),max_iter=50).cell_data
    np.testing.assert_array_equal(a,b)


def test_coarse_source_step_damping_and_bounds():
    """Samples about 1.46 times fewer than the cells (the ratio of ERA5 N320
    to level 8) and a 0/1 disc: damping converges sooner and overshoots less
    than lam=0, and bounds keep the result in [0, 1]."""
    side=30
    lon,lat=np.meshgrid(np.arange(side)*.18,40+np.arange(side)*.135)
    lon,lat=lon.ravel(),lat.ravel()
    op=PSFResampler(lon,lat,level=9,threshold=.1,device="cpu",dtype=torch.float64,verbose=False)
    assert 1.3<op.K/op.N<1.6
    disc=((lon-2.6)**2+((lat-42)/.766)**2<1.2**2).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        free=op.resample(disc,tol=1e-6,max_iter=100)
        damped=op.resample(disc,lam=.03,tol=1e-6,max_iter=100)
        bounded=op.resample(disc,lam=.03,clip=(0.,1.),tol=1e-6,max_iter=100)
    assert int(damped.cg_niters)<int(free.cg_niters)
    assert np.ptp(damped.cell_data)<np.ptp(free.cell_data)
    assert np.min(bounded.cell_data)>=0. and np.max(bounded.cell_data)<=1.


def test_coarse_source_diagnostic_runs_on_a_small_grid():
    from healpix_resample.diagnostics.coarse_source import run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report=run(level=4,n=24,lams=(0.03,),max_iter=50)
    assert report["cells"]==12*4**4
    assert {r["field"] for r in report["results"]}=={"degree_60","degree_400","step"}
    bounded=[r for r in report["results"] if r["clip"] is not None]
    assert bounded and bounded[0]["min"]>=0. and bounded[0]["max"]<=1.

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
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",UnderdeterminedPSFWarning)
        bounded=op.resample(values,clip=("input","input"),max_iter=100).cell_data
        assert not any(isinstance(w.message,UnderdeterminedPSFWarning) for w in caught)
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

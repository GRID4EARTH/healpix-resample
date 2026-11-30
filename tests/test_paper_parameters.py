"""Execute the paper notebooks' actual FWHM adapter with analytic kernel checks."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from healpix_resample import PSFResampler
from healpix_resample.psf_geometry import psf_parameters


@pytest.mark.parametrize("notebook", ["test-resample-paper.ipynb","noise_sensitivity.ipynb"])
def test_notebook_fwhm_adapter_uses_shared_operator_parameters(notebook):
    root=Path(__file__).resolve().parents[1]
    nb=json.loads((root/"notebooks"/notebook).read_text(encoding="utf-8"))
    definitions=[]
    for cell in nb["cells"]:
        if cell["cell_type"]!="code":continue
        source="".join(cell["source"])
        if "def npt_for_fwhm" not in source:continue
        definitions.extend(node for node in ast.parse(source).body
                           if isinstance(node,ast.FunctionDef) and node.name=="npt_for_fwhm")
    assert len(definitions)==1
    namespace={"HEALPIX_LEVEL":20}
    exec(compile(ast.Module(body=definitions,type_ignores=[]),notebook,"exec"),namespace)
    for fwhm in (6.3,12.6,18.9):
        scale,count=namespace["npt_for_fwhm"](fwhm)
        assert count>=9
        # Independent half-maximum definition for exp(-2*d²/scale²).
        assert np.exp(-2*(fwhm/2)**2/scale**2)==pytest.approx(.5,rel=1e-14)


def test_shared_parameters_reach_real_operator_and_constant_reconstruction():
    parameters=psf_parameters(30000.,8)
    lon,lat=np.meshgrid(np.linspace(10,10.5,10),np.linspace(45,45.5,10))
    op=PSFResampler(lon.ravel(),lat.ravel(),8,ellipsoid="sphere",
                    dtype=torch.float64,device="cpu",verbose=False,**parameters)
    assert op.sigma_m==parameters["sigma_m"] and op.Npt==parameters["Npt"]
    actual=op._distance_weights(torch.tensor([15000.],dtype=torch.float64))
    torch.testing.assert_close(actual,torch.tensor([.5],dtype=torch.float64),rtol=1e-14,atol=0)
    result=op.resample(np.full(lon.size,3.),lam=.1,max_iter=100,tol=1e-12)
    np.testing.assert_allclose(result.cell_data,3.,rtol=1e-10)


def test_provenance_hashes_inputs_outputs_and_rejects_missing_data(tmp_path):
    from healpix_resample.diagnostics.run_manifest import manifest
    source=tmp_path/"input.bin"
    output=tmp_path/"output.bin"
    source.write_bytes(b"abc")
    output.write_bytes(b"result")
    report=manifest({"ellipsoid":"sphere","lam":.1},[source],[output])
    assert report["inputs"][0]["sha256"]=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert report["experiment_execution_verified"] is False
    source.write_bytes(b"changed")
    assert manifest({},[source],[output])["inputs"][0]["sha256"]!=report["inputs"][0]["sha256"]
    with pytest.raises(FileNotFoundError):
        manifest({},[tmp_path/"missing"],[output])

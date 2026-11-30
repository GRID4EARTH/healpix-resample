"""Ellipsoidal remapping against PROJ equal-area geometry and analytic integrals."""
import numpy as np
import pytest

from healpix_resample import OverlapConservativeResampler
from healpix_resample.overlap_conservative import _authalic_z, _project


@pytest.mark.parametrize("lonb,latb", [([-180,0,180],[-90,0,90]),
                                     ([170,185,200],[70,80,90]),
                                     ([-10,0,10],[-5,0,5])])
def test_source_area_matches_proj_cea(lonb, latb):
    pyproj = pytest.importorskip("pyproj")
    op = OverlapConservativeResampler(lonb, latb, level=3, ellipsoid="WGS84",
                                      normalization="covered")
    projection = pyproj.Proj("+proj=cea +ellps=WGS84 +lon_0=0 +over")
    x, _ = projection(np.array(lonb,dtype=float), np.zeros(len(lonb)))
    _, y = projection(np.zeros(len(latb)), np.array(latb,dtype=float))
    expected = (np.diff(y)[:,None] * np.diff(x)[None,:]).ravel()
    np.testing.assert_allclose(op.source_area * op.area_scale_m2, expected, rtol=2e-14)
    values = np.arange(len(expected), dtype=float) + 1
    destination = op.resample(values, quantity="extensive").cell_data
    np.testing.assert_allclose(destination.sum(), values.sum(), rtol=2e-12)
    constant = op.resample(np.full(len(expected), 3.)).cell_data
    np.testing.assert_allclose(constant, 3., rtol=2e-14)


def test_full_globe_integral_and_cell_geometry():
    lonb = np.linspace(-180,180,13)
    latb = np.linspace(-90,90,7)
    op = OverlapConservativeResampler(lonb,latb,level=3,ellipsoid="WGS84")
    assert len(op.cell_ids) == 12 * 4**3
    np.testing.assert_allclose(op.covered_area,op.target_area,rtol=0,atol=1e-13)
    np.testing.assert_allclose(op.source_area.sum(),4*np.pi,rtol=2e-15)
    np.testing.assert_allclose(op.authalic_radius,6371007.180918474,rtol=1e-14)
    values = np.arange(72).reshape(6,12) / 10
    actual = op.resample(values).cell_data
    np.testing.assert_allclose(np.sum(actual*op.target_area),np.sum(values.ravel()*op.source_area),rtol=2e-14)


def test_authalic_projection_matches_independent_proj():
    pyproj = pytest.importorskip("pyproj")
    lon = np.array([10.,80.,175.,250.])
    lat = np.array([0.,45.,80.,-75.])
    projection=pyproj.Proj("+proj=healpix +ellps=WGS84")
    x,y=projection(lon,lat)
    radius=6371007.180918474
    actual_x,actual_y=_project(np.radians(lon),_authalic_z(np.radians(lat)))
    expected_x=(x/radius) % (2*np.pi)
    np.testing.assert_allclose(actual_x,expected_x,atol=2e-14)
    np.testing.assert_allclose(actual_y,y/radius,atol=2e-14)


def test_default_sphere_unchanged_and_invalid_models():
    args=([0,10,20],[40,50,60])
    a=OverlapConservativeResampler(*args,level=3)
    b=OverlapConservativeResampler(*args,level=3,ellipsoid="sphere")
    np.testing.assert_array_equal(a.cell_ids,b.cell_ids)
    np.testing.assert_array_equal(a.overlap.toarray(),b.overlap.toarray())
    with pytest.raises(ValueError,match="ellipsoid"):
        OverlapConservativeResampler(*args,level=3,ellipsoid="unknown")

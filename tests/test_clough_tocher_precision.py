"""#114 investigation: retain signed barycentric weights in thin triangles."""
import pytest
import torch

from healpix_resample.clough_tocher import _barycentric_2d


@pytest.mark.parametrize("dtype, height", [(torch.float32, 2.**-12),
                                         (torch.float64, 2.**-28)])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("weights", [[.25, .25, .5], [-.25, 1.5, -.25]])
def test_thin_triangle_recovers_known_weights_and_affine_value(dtype, height, reverse, weights):
    # Binary fractions make both the vertices and query exactly representable.
    # The squared Gram determinant loses this triangle's nonzero area, even
    # though its signed 2-D determinant remains representable in this dtype.
    vertices = torch.tensor([[.25, -.5], [1.25, .5], [1.25, .5 + height]], dtype=dtype)
    expected = torch.tensor(weights, dtype=dtype)
    query = expected @ vertices
    if reverse:
        vertices = vertices[[0, 2, 1]]
        expected = expected[[0, 2, 1]]
    actual = _barycentric_2d(query[0:1], query[1:2],
                             vertices[0:1], vertices[1:2], vertices[2:3])[0]
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=8 * torch.finfo(dtype).eps)
    # Independent affine-field oracle, including a query outside the triangle.
    values = 3 + 2 * vertices[:, 0] - vertices[:, 1]
    expected_value = 3 + 2 * query[0] - query[1]
    torch.testing.assert_close(actual @ values, expected_value, rtol=0,
                               atol=32 * torch.finfo(dtype).eps)


def test_collinear_triangle_gives_finite_weights():
    # Exactly collinear in float32: the signed area is 0. The weights fall
    # back to linear interpolation along the longest edge (0,0)-(2,2).
    vertices = torch.tensor([[0., 0.], [1., 1.], [2., 2.]], dtype=torch.float32)
    query = torch.tensor([.5, .6], dtype=torch.float32)
    actual = _barycentric_2d(query[0:1], query[1:2],
                             vertices[0:1], vertices[1:2], vertices[2:3])[0]
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.sum(), torch.tensor(1.), rtol=0, atol=1e-6)
    torch.testing.assert_close(actual, torch.tensor([.725, 0., .275]), rtol=0, atol=1e-6)

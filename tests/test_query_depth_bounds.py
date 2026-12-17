"""A fixed depth bound and one from a scalar model are both applied."""
import numpy as np
import pytest

from integrate.integrate_query import _collect_needed_ims, _compute_metric

Z = np.arange(0.0, 31.0)          # 30 layers of 1 m
M = np.ones((3, 31), dtype=int)   # all class 1
SCALAR = {3: np.array([3.0, 8.0, 20.0])}


def metric(scalar=SCALAR, **bounds):
    return _compute_metric(M, Z, dict(im=2, classes=[1], **bounds), scalar).tolist()


def test_depth_max():
    assert metric(depth_max_im=3) == [3, 8, 20]
    assert metric(depth_max=5, depth_max_im=3) == [3, 5, 5]


def test_depth_min():
    assert metric(depth_min_im=3) == [27, 22, 10]
    assert metric(depth_min=10, depth_min_im=3) == [20, 20, 10]


def test_mixed_bounds():
    assert metric(depth_min=2, depth_max=15, depth_max_im=3) == [1, 6, 13]
    # the scalar model is below the fixed depth_max: nothing is left
    assert metric(depth_max=15, depth_min_im=3) == [12, 7, 0]


def test_null_bound_is_no_bound():
    assert metric(depth_max_im=None, depth_min_im=None) == [30, 30, 30]
    assert _collect_needed_ims({"im": 2, "depth_max_im": None, "depth_min_im": 3}) == {2, 3}


@pytest.mark.parametrize("scalar", [{}, None, {4: np.zeros(3)}])
def test_bound_from_a_non_scalar_model_raises(scalar):
    with pytest.raises(ValueError, match="depth_max_im"):
        metric(scalar, depth_max_im=3)

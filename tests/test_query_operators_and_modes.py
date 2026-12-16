"""Comparison operators and thickness modes of query constraints and metrics."""
import h5py
import numpy as np
import pytest

import integrate as ig

Z = np.array([0.0, 5.0, 10.0, 20.0, 30.0])
# sand = 2, clay = 1
LITHOLOGY = np.array([[2, 1, 1, 1, 1],      # sand at the surface, clay from 5 m
                      [1, 2, 2, 2, 2],      # 5 m clay on top
                      [1, 1, 2, 1, 1],      # 10 m clay on top, more clay below
                      [1, 1, 1, 1, 1]])     # only clay
RHO = np.array([[100.0, 50, 50, 50, 50]] * 4)
WATER = np.array([[5.0], [5.0], [15.0], [0.0]])


@pytest.fixture
def f_post(tmp_path):
    with h5py.File(tmp_path / "prior.h5", "w") as f:
        for name, M, x, discrete in (("M1", LITHOLOGY, Z, 1), ("M2", RHO, Z, 0),
                                     ("M3", WATER, np.zeros(1), 0)):
            f[name] = M
            f[name].attrs["x"], f[name].attrs["is_discrete"] = x, discrete
    with h5py.File(tmp_path / "post.h5", "w") as f:
        f.attrs["f5_prior"] = str(tmp_path / "prior.h5")
        f["i_use"] = np.arange(4)[:, None]       # sounding k has realization k only
        f["UTMX"], f["UTMY"] = np.arange(4.0), np.zeros(4)
    return str(tmp_path / "post.h5")


def _thickness(f_post, **metric):
    return ig.query(f_post, {"metric": metric, "percentiles": [50]})[0][:, 0]


def _P(f_post, **constraint):
    return ig.query(f_post, {"constraints": [constraint]})[0]


@pytest.mark.parametrize("op, thickness", [("<", 25), ("<=", 30), (">", 0), (">=", 5)])
def test_value_comparison_of_depth_model(f_post, op, thickness):
    np.testing.assert_allclose(
        _thickness(f_post, im=2, value_comparison=op, value_threshold=100.0), thickness)


@pytest.mark.parametrize("op, P", [("<", [0, 0, 0, 1]), ("<=", [1, 1, 0, 1]),
                                   (">", [0, 0, 1, 0]), (">=", [1, 1, 1, 0])])
def test_value_comparison_of_scalar_model(f_post, op, P):
    np.testing.assert_array_equal(_P(f_post, im=3, value_comparison=op, value_threshold=5.0), P)


@pytest.mark.parametrize("field, value", [
    ("value_comparison", "=="), ("thickness_comparison", "=="), ("thickness_mode", "total")])
def test_unknown_operator_or_mode_raises(f_post, field, value):
    constraint = dict(im=2, value_comparison="<", value_threshold=100.0,
                      thickness_comparison=">", thickness_threshold=1.0)
    constraint[field] = value
    with pytest.raises(ValueError, match="Unknown"):
        _P(f_post, **constraint)


def test_overburden_is_the_block_at_the_surface(f_post):
    overburden = dict(im=1, classes=[1])
    np.testing.assert_allclose(_thickness(f_post, thickness_mode="from_surface", **overburden), [0, 5, 10, 30])
    np.testing.assert_allclose(_thickness(f_post, thickness_mode="first_occurrence", **overburden), [25, 5, 10, 30])
    # sand is producible where the overburden is thin
    P = _P(f_post, thickness_mode="from_surface", thickness_comparison="<", thickness_threshold=8.0, **overburden)
    np.testing.assert_array_equal(P, [1, 1, 0, 0])


def test_from_surface_starts_at_depth_min(f_post):
    np.testing.assert_allclose(
        _thickness(f_post, im=1, classes=[1], thickness_mode="from_surface", depth_min=12.0, depth_max=25.0),
        [13, 0, 0, 13])


@pytest.mark.parametrize("mode, thickness", [("from_surface", [25, 0, 0, 30]),
                                             ("first_occurrence", [25, 0, 10, 30])])
def test_block_below_a_depth_from_a_scalar_model(f_post, mode, thickness):
    """Blocks above the water table (5, 5, 15, 0 m) do not count."""
    np.testing.assert_allclose(
        _thickness(f_post, im=1, classes=[1], thickness_mode=mode, depth_min_im=3), thickness)


def test_llm_prompt_uses_from_surface_for_overburden(f_post):
    with h5py.File(f_post, "r") as f:
        prompt = ig.integrate_query._build_llm_system_prompt(f.attrs["f5_prior"])
    example = prompt.split("where the overburden is less than 2 m thick")[1].split("### Example")[0]
    assert '"from_surface"' in example and "first_occurrence" not in example

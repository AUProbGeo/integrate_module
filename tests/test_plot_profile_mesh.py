"""Profile plots: every sounding is drawn, with each layer at its own depth."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

import integrate as ig
from plot_case import ND, NZ, Z, build, meshes


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    plt.close("all")


def panels(im, **kw):
    plt.close("all")
    ig.plot_profile("POST.h5", im=im, **kw)
    m = meshes(plt.gcf())
    assert len(m) == 2
    return m


@pytest.mark.parametrize("im", [1, 2])
@pytest.mark.parametrize("xaxis", ["index", "id", "x", "y"])
def test_corners(im, xaxis):
    build()
    ii = np.arange(ND)
    if xaxis == "y":
        ii = np.argsort(np.arange(ND) % 3 * 10.0)
    x = {"x": np.arange(ND) * 10.0, "y": np.sort(np.arange(ND) % 3 * 10.0)}.get(xaxis, np.arange(ND))
    surface = 50.7 + ii
    for title, xy, _ in panels(im, xaxis=xaxis):
        assert xy.shape == (NZ + 1, ND + 1, 2)
        top = np.append(surface, surface[-1])          # the last corner belongs to the last sounding
        np.testing.assert_allclose(xy[..., 1], top - np.append(Z, 20.0)[:, None], err_msg=title)
        np.testing.assert_allclose(xy[..., 0], np.tile(np.append(x - 0.5, x[-1] + 0.5), (NZ + 1, 1)))


@pytest.mark.parametrize("im", [1, 2])
def test_one_sounding(im):
    build()
    for _, xy, _ in panels(im, ii=[4]):
        np.testing.assert_allclose(xy[:, 0, 1], 54.7 - np.append(Z, 20.0))
        np.testing.assert_allclose(xy[:, 1, 1], xy[:, 0, 1])


def test_integer_depths_do_not_truncate_the_elevation(monkeypatch):
    import plot_case
    monkeypatch.setattr(plot_case, "Z", Z.astype(int))
    plot_case.build()
    for _, xy, _ in panels(2):
        assert xy[0, 0, 1] == pytest.approx(50.7)

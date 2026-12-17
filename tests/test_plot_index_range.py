"""i1 and i2 are 1-based and both included; the default is all soundings."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

import integrate as ig
from plot_case import ND, build, meshes, post


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build()
    yield
    plt.close("all")


RANGES = [({}, range(ND)), (dict(i1=1, i2=ND), range(ND)), (dict(i1=0, i2=ND), range(ND)),
          (dict(i1=3, i2=5), [2, 3, 4]), (dict(i1=4, i2=4), [3]), (dict(i1=10, i2=1e9), range(9, ND)),
          (dict(i2=5.0), range(5))]


@pytest.mark.parametrize("kw,expected", RANGES)
@pytest.mark.parametrize("im,key,name", [(1, "Median", "Median"), (2, None, "Mode")])
def test_profile(kw, expected, im, key, name):
    plt.close("all")
    ig.plot_profile("POST.h5", im=im, **kw, **({"key": key} if key else {}))
    values = meshes(plt.gcf())[0][2]
    np.testing.assert_allclose(values.reshape(4, -1), post("M%d/%s" % (im, name))[list(expected)].T, rtol=1e-5)


def scatter_x(monkeypatch, call):
    """UTMX of the soundings handed to plot_xy."""
    import integrate.integrate_plot as ip
    seen, orig = [], ip.plot_xy

    def spy(values, X=None, Y=None, **kw):
        seen.append((np.asarray(X) / 10).astype(int).tolist())
        return orig(values, X=X, Y=Y, **kw)
    monkeypatch.setattr(ip, "plot_xy", spy)
    call()
    return seen


@pytest.mark.parametrize("kw,expected", RANGES)
def test_feature_2d_and_T_EV(monkeypatch, kw, expected):
    assert scatter_x(monkeypatch, lambda: ig.plot_feature_2d("POST.h5", im=1, key="Median", **kw)) == [list(expected)]
    seen = scatter_x(monkeypatch, lambda: ig.plot_T_EV("POST.h5", pl="T", **kw))
    assert seen[-1] == list(expected)


@pytest.mark.parametrize("f", [ig.plot_profile, ig.plot_feature_2d, ig.plot_T_EV])
def test_start_after_the_last_sounding_raises(f):
    with pytest.raises(ValueError, match="i1"):
        f("POST.h5", i1=ND + 1, **({} if f is ig.plot_T_EV else {"im": 1}))

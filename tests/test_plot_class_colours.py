"""Colour scales of class models and of P, Entropy, LogStd and KL maps."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import LogNorm

import integrate as ig
from plot_case import build

CMAP3 = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    plt.close("all")


def class_colours(mappable):
    return [tuple(np.round(mappable.to_rgba(c), 3)) for c in (1, 2, 3)]


def scatter(**kw):
    """(scatter, its colorbar axes) of a plot_feature_2d map."""
    plt.close("all")
    ig.plot_feature_2d("POST.h5", **kw)
    fig = plt.gcf()
    return [c for ax in fig.axes for c in ax.collections if type(c).__name__ == "PathCollection"][-1], fig


@pytest.mark.parametrize("prior_kw", [{}, dict(cmap=CMAP3), dict(cmap=CMAP3, clim=[0.5, 3.5])])
def test_each_class_has_its_own_colour(prior_kw):
    build(**prior_kw)
    clim, cmap = ig.h5_get_clim_cmap("PRIOR.h5", "/M2")
    assert list(clim) == [0.5, 3.5]
    sets = [class_colours(scatter(im=2)[0])]
    for key in ("mode", "realization"):
        plt.close("all")
        ig.plot_profile("POST.h5", im=2, panels=[key])
        sets.append(class_colours(plt.gcf().axes[0].collections[0]))
    for f, name in ((ig.plot_prior_stats, "PRIOR.h5"), (ig.plot_post_stats, "POST.h5")):
        plt.close("all")
        f(name, im=2, hardcopy=False)
        meshes = [c for ax in plt.gcf().axes for c in ax.collections if c.get_array() is not None
                  and np.size(c.get_array()) > 100]
        sets.append(class_colours(meshes[0]))
    assert all(len(set(s)) == 3 for s in sets), sets
    assert all(s == sets[0] for s in sets), "plots use different colours for the same class: %s" % sets


def test_discrete_model_without_class_id():
    import h5py
    build()
    with h5py.File("PRIOR.h5", "a") as f:
        del f["M2"].attrs["class_id"]
    assert list(ig.h5_get_clim_cmap("PRIOR.h5", "/M2")[0]) == [0.5, 3.5]


def test_continuous_default_is_that_of_resistivity():
    import h5py
    build()
    with h5py.File("PRIOR.h5", "a") as f:
        del f["M1"].attrs["clim"]
    assert list(ig.h5_get_clim_cmap("PRIOR.h5", "/M1")[0]) == [0.1, 2600]


@pytest.mark.parametrize("im,key,label", [(2, "P", "P(till)"), (2, "Entropy", "Entropy"), (1, "LogStd", "LogStd")])
@pytest.mark.parametrize("where", [dict(iz=1), dict(elevation=52)])
def test_statistic_has_its_own_scale(im, key, label, where):
    build(cmap=CMAP3, clim=[0.5, 3.5])
    sc, fig = scatter(im=im, key=key, **where, **(dict(ic=1) if key == "P" else {}))
    assert sc.get_clim() == (0, 1)
    assert not isinstance(sc.norm, LogNorm)
    texts = [t.get_text() for ax in fig.axes for t in ax.get_yticklabels()] + [ax.get_ylabel() for ax in fig.axes]
    assert "clay" not in texts
    assert label in texts
    assert sc.cmap.N > 3


def test_given_cmap_and_clim_are_used():
    build(cmap=CMAP3, clim=[0.5, 3.5])
    sc, _ = scatter(im=2, key="P", ic=1, iz=1, clim=[0, 0.5], cmap="magma_r")
    assert sc.get_clim() == (0, 0.5) and sc.cmap.name == "magma_r"
    sc, _ = scatter(im=1, key="Median", iz=1)
    assert sc.get_clim() == (1, 1000) and isinstance(sc.norm, LogNorm)

"""Soundings that were not inverted have no posterior realizations to show."""
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

import integrate as ig
from integrate.integrate_plot import _profile_realization
from plot_case import ND, NZ, build, meshes, post

DONE = [0, 1, 2, 5, 9]
SKIPPED = [i for i in range(ND) if i not in DONE]


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build(ip_range=np.array(DONE))
    yield
    plt.close("all")


def test_realization_is_nan():
    for im in (1, 2):
        m = _profile_realization("POST.h5", "PRIOR.h5", "/M%d" % im, np.arange(ND), seed=1)
        assert m.shape == (NZ, ND)
        assert np.isnan(m[:, SKIPPED]).all() and np.isfinite(m[:, DONE]).all()


def test_prior_and_given_realizations_are_kept():
    kw = dict(Mstr="/M1", ii=np.arange(ND), seed=1)
    assert np.isfinite(_profile_realization("POST.h5", "PRIOR.h5", plot_prior=True, **kw)).all()
    assert np.isfinite(_profile_realization("POST.h5", "PRIOR.h5", i_plot_realization=np.arange(ND), **kw)).all()
    with h5py.File("POST.h5", "a") as f:
        f["i_use_3d"] = f["i_use"][:]      # e.g. simulated at all soundings
    assert np.isfinite(_profile_realization("POST.h5", "PRIOR.h5", i_use_key="i_use_3d", **kw)).all()


def test_sounding_without_active_data_is_still_shown():
    """Inverted, but no data: T may be NaN, and the posterior is the prior."""
    with h5py.File("POST.h5", "a") as f:
        f["T"][0] = np.nan
        f["EV"][0] = 0.0
    assert np.isfinite(_profile_realization("POST.h5", "PRIOR.h5", "/M1", np.arange(ND), seed=1)[:, 0]).all()


@pytest.mark.parametrize("im", [1, 2])
def test_profile_and_map(im):
    ig.plot_profile("POST.h5", im=im, panels=["realization"], seed=1)
    v = meshes(plt.gcf())[0][2].reshape(NZ, -1)
    assert np.isnan(v[:, SKIPPED]).all() and np.isfinite(v[:, DONE]).all()
    ig.plot_feature_2d("POST.h5", im=im, key="realization", iz=1)
    ig.plot_feature_2d("POST.h5", im=im, key="realization", elevation=52)


def test_post_stats(capsys):
    plt.close("all")
    ig.plot_post_stats("POST.h5", i_plot=SKIPPED[0], im=1, hardcopy=False)
    assert plt.get_fignums() == []
    assert "not inverted" in capsys.readouterr().out
    ig.plot_post_stats("POST.h5", i_plot=DONE[0], im=1, hardcopy=False)
    assert len(plt.get_fignums()) == 1

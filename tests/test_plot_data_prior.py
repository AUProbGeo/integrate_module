"""plot_data_prior and plot_data_prior_post: paths with folders, small surveys, what is drawn."""
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

import integrate as ig
from plot_case import ND, build


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    plt.close("all")


def lines(color):
    return [ln for ln in plt.gcf().axes[0].lines if ln.get_color() == color]


def test_plot_data_prior_file_names(tmp):
    build()
    assert ig.plot_data_prior("PRIOR.h5", "DATA.h5", hardcopy=True)
    assert os.path.isfile("DATA_PRIOR_id1_d_obs_prior_data.png")      # name unchanged
    os.makedirs("a/b")
    os.makedirs("c")
    os.rename("PRIOR.h5", "a/b/PRIOR.h5")
    os.rename("DATA.h5", "c/DATA.h5")
    for d in ("", str(tmp) + "/"):                                    # relative and absolute
        png = "c/DATA_PRIOR_id1_d_obs_prior_data.png"
        assert ig.plot_data_prior(d + "a/b/PRIOR.h5", d + "c/DATA.h5", hardcopy=True)
        assert os.path.isfile(png)
        os.remove(png)


def test_small_survey_default_call():
    build()
    ig.plot_data_prior_post("POST.h5")
    assert len(lines("red")) == 2 * ND           # a line and markers per sounding
    assert len(lines("black")) == 0              # no posterior without i_plot


@pytest.mark.parametrize("nr", [10, 30, 200])
def test_number_of_posterior_realizations_is_not_limited_by_soundings(nr):
    build()
    ig.plot_data_prior_post("POST.h5", i_plot=0, nr=nr)
    assert len(lines("black")) == min(nr, 30)    # 30 posterior realizations, 12 soundings


def test_is_log_default_call():
    build()
    ig.plot_data_prior_post("POST.h5", is_log=True)
    assert len(lines("black")) == 0 and len(lines("red")) == 2 * ND


@pytest.mark.parametrize("i_plot", [-1, 3])
def test_one_channel(i_plot, monkeypatch):
    build()
    with h5py.File("PRIOR.h5", "a") as f:
        d = f["D1"][:, :1] + 100
        del f["D1"]
        f["D1"] = d
    ig.save_data_gaussian(np.full((ND, 1), 101.0), D_std=np.ones((ND, 1)), f_data_h5="DATA.h5", id=1, showInfo=-1)
    seen = {}
    monkeypatch.setattr(plt, "hist", lambda x, label=None, **kw: seen.__setitem__(label, np.asarray(x)))
    ig.plot_data_prior_post("POST.h5", i_plot=i_plot)
    assert set(seen) == ({"d_prior", "d_obs"} if i_plot == -1 else {"d_prior", "d_post"})
    assert all(v.min() > 50 for v in seen.values()), "zeros are shown as data"


def test_not_inverted_and_missing_file(capsys):
    build(ip_range=np.array([0, 1]))
    ig.plot_data_prior_post("POST.h5", i_plot=5)
    assert plt.get_fignums() == []
    assert "not inverted" in capsys.readouterr().out
    ig.plot_data_prior_post("NOFILE.h5")
    assert "NOFILE.h5 does not exist" in capsys.readouterr().out

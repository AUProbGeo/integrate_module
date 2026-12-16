"""Uncertainty transparency in profiles with soundings or cells without a value."""
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

import integrate as ig
from plot_case import ND, NZ, build


@pytest.mark.parametrize("im,panel", [(1, "median"), (1, "mean"), (1, "harmonicmean"), (1, "realization"),
                                      (2, "mode"), (2, "realization")])
@pytest.mark.parametrize("ip_range", [None, np.array([0, 1, 4, 5])])
def test_alpha(tmp_path, monkeypatch, im, panel, ip_range):
    monkeypatch.chdir(tmp_path)
    build(ip_range=ip_range)
    ig.plot_profile("POST.h5", im=im, panels=[panel], alpha=0.8)
    fig = plt.gcf()
    fig.canvas.draw()
    mesh = fig.axes[0].collections[0]
    a = mesh.get_facecolors()[:, 3].reshape(NZ, ND)
    done = np.arange(ND) if ip_range is None else ip_range
    skipped = np.setdiff1d(np.arange(ND), done)
    assert (a[:, skipped] == 0).all()                          # nothing is drawn
    assert (a[:, done] >= 0.2 - 1e-6).all() and (a[:, done] < 1).any()
    plt.close("all")


def test_no_uncertainty_is_opaque(tmp_path, monkeypatch):
    """Entropy is NaN for a model with one class: the cell is certain."""
    monkeypatch.chdir(tmp_path)
    build()
    with h5py.File("POST.h5", "a") as f:
        f["M2/Entropy"][3, :] = np.nan
    ig.plot_profile("POST.h5", im=2, panels=["mode"], alpha=0.8)
    plt.gcf().canvas.draw()
    assert (plt.gcf().axes[0].collections[0].get_facecolors()[:, 3].reshape(NZ, ND)[:, 3] == 1).all()
    plt.close("all")

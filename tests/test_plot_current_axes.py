"""After a map, plt.plot() draws on the map and not on its colorbar."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

import integrate as ig
from plot_case import ND, build


@pytest.mark.parametrize("kw", [dict(im=1, key="Median", iz=1), dict(im=2, key="Mode", iz=1)])
def test_feature_2d(tmp_path, monkeypatch, kw):
    monkeypatch.chdir(tmp_path)
    build()
    ig.plot_feature_2d("POST.h5", **kw)
    assert len(plt.gcf().axes) == 2 and plt.gca() is plt.gcf().axes[0]
    plt.close("all")


def test_plot_xy():
    _, ax, _ = ig.plot_xy(np.arange(ND), X=np.arange(ND), Y=np.arange(ND) % 3)
    assert plt.gca() is ax
    plt.close("all")

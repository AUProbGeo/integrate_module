"""Queries have no answer at soundings that were not inverted, and volumes leave them out."""
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

import integrate as ig
from plot_case import ND, build

DONE = [0, 1, 2, 5, 6, 9]
SKIPPED = [i for i in range(ND) if i not in DONE]
METRIC = {"metric": {"im": 2, "classes": [3], "thickness_mode": "cumulative"}, "percentiles": [5, 50, 95]}
PROB = {"constraints": [dict(im=2, classes=[3], thickness_mode="cumulative", thickness_comparison=">",
                             thickness_threshold=4)]}
AREA = dict(mask=np.ones(ND, dtype=bool), cell_area=np.full(ND, 100.0))


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build(ip_range=np.array(DONE))
    yield
    plt.close("all")


def test_probability_and_percentiles():
    for q in (PROB, METRIC):
        v, meta = ig.query("POST.h5", q)
        v = np.asarray(v).reshape(ND, -1)
        assert np.isnan(v[SKIPPED]).all() and np.isfinite(v[DONE]).all()
        assert meta["N_data"] == ND
    _, meta = ig.query("POST.h5", PROB)
    assert len(meta["i_use_query"]) == ND and all(len(meta["i_use_query"][i]) == 0 for i in SKIPPED)


@pytest.mark.parametrize("method", ["sounding", "realization"])
@pytest.mark.parametrize("q", [METRIC, PROB])
def test_volume(method, q, capsys):
    V, meta = ig.query_volume("POST.h5", q, area=AREA, method=method)
    assert "6 soundings that were not inverted" in capsys.readouterr().out
    only = dict(AREA, mask=np.isin(np.arange(ND), DONE))
    V2, meta2 = ig.query_volume("POST.h5", q, area=only, method=method, showInfo=0)
    np.testing.assert_allclose(V, V2)
    assert meta["mean"] == pytest.approx(meta2["mean"])
    assert meta["n_sounding"] == len(DONE) and meta["n_not_inverted"] == len(SKIPPED)
    assert meta["area_m2"] == len(DONE) * 100
    assert meta["mask"].tolist() == only["mask"].tolist()
    assert meta2["n_not_inverted"] == 0


@pytest.mark.parametrize("method", ["sounding", "realization"])
def test_volume_of_an_area_without_inverted_soundings_is_nan(method):
    V, meta = ig.query_volume("POST.h5", METRIC, area=dict(AREA, mask=np.isin(np.arange(ND), SKIPPED)),
                              method=method, showInfo=0)
    assert np.isnan(V).all() and np.isnan(meta["mean"])


def test_other_realization_sets_are_used_everywhere():
    """3D realizations are simulated from the neighbours at soundings without a posterior."""
    with h5py.File("POST.h5", "a") as f:
        f["i_use_3d"] = f["i_use"][:]
    assert np.isfinite(ig.query("POST.h5", PROB, i_use_key="i_use_3d")[0]).all()
    _, meta = ig.query_volume("POST.h5", METRIC, area=AREA, i_use_key="i_use_3d", showInfo=0)
    assert meta["n_sounding"] == ND


def test_plots(capsys):
    P, meta = ig.query("POST.h5", PROB)
    ig.query_plot(P, meta)
    plt.close("all")
    ig.query_plot(P, meta, ip=SKIPPED[0], query_dict=PROB, f_post_h5="POST.h5")
    assert plt.get_fignums() == []
    assert "not inverted" in capsys.readouterr().out
    ig.query_plot(P, meta, ip=DONE[0], query_dict=PROB, f_post_h5="POST.h5")
    assert len(plt.get_fignums()) == 1
    fig = ig.query_percentile_plot(*ig.query("POST.h5", METRIC))
    assert not any("nan" in ax.get_title() for ax in fig.axes)


def test_coherent_area_starts_at_an_inverted_sounding():
    X, Y = [a.ravel().astype(float) for a in np.meshgrid(np.arange(8) * 10, np.arange(8) * 10)]
    P = np.full(64, 0.9)
    P[27] = np.nan
    r = ig.find_coherent_area(X, Y, P, 0.5, X_center=X[27], Y_center=Y[27])
    assert r["seed"] != 27 and 27 not in r["idx"] and len(r["idx"]) > 5
    with pytest.raises(ValueError, match="seed_index 27"):
        ig.find_coherent_area(X, Y, P, 0.5, seed_index=27)

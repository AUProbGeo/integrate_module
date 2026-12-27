"""Figures show the right soundings, classes and data sets."""
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import LogNorm

import integrate as ig
from plot_case import ND, NZ, Z, build, meshes


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    plt.close("all")


def _prior(im):
    with h5py.File("PRIOR.h5", "r") as f:
        return f["M%d" % im][:]


# --- profiles ----------------------------------------------------------------

@pytest.mark.parametrize("im", [1, 2])
@pytest.mark.parametrize("xaxis", ["x", "index"])
def test_realizations_follow_their_sounding(im, xaxis):
    build()
    ii = np.array([7, 2, 99, 5])           # 99 is outside the survey
    i_real = np.array([70, 20, 0, 50])     # prior index 10*ii
    order = [2, 5, 7] if xaxis == "x" else [7, 2, 5]
    full = 10 * np.arange(ND)
    for real in (i_real, full):
        plt.close("all")
        ig.plot_profile("POST.h5", im=im, ii=ii, xaxis=xaxis, panels=["realization"], i_plot_realization=real)
        values = meshes(plt.gcf())[0][2]
        np.testing.assert_allclose(values, _prior(im)[10 * np.array(order)].T)


@pytest.mark.parametrize("im", [1, 2])
def test_gap_hides_only_the_column_across_it(im):
    build()
    ig.plot_profile("POST.h5", im=im, ii=[0, 1, 2, 8, 9], xaxis="x", gap_threshold=30)
    for _, _, values in meshes(plt.gcf()):
        np.testing.assert_array_equal(np.isnan(values).all(axis=0), [False, False, True, False, False])
        assert not np.isnan(values[:, [0, 1, 3, 4]]).any()


def test_std_panel_without_logstd():
    build()
    with h5py.File("POST.h5", "a") as f:
        del f["M1/LogStd"]
        std = f["M1/Std"][:].T
    ig.plot_profile("POST.h5", im=1, alpha=0.5)
    title, _, values = meshes(plt.gcf())[1]
    assert title.startswith("Std ")
    np.testing.assert_allclose(values, std, rtol=1e-6)
    mesh = [c for ax in plt.gcf().axes if ax.get_title() == title for c in ax.collections][0]
    np.testing.assert_allclose(mesh.get_clim(), [std.min(), std.max()], rtol=1e-6)


# --- data --------------------------------------------------------------------

def test_plot_data_xy_log_leaves_out_missing_data():
    d = np.array([[1e-9], [np.nan], [-1e-10], [1e-7]])
    ig.save_data_gaussian(d, f_data_h5="DATA.h5", UTMX=np.arange(4.0), UTMY=np.arange(4.0) ** 2,
                          LINE=np.ones(4), ELEVATION=np.zeros(4), showInfo=-1)
    fig = ig.plot_data_xy("DATA.h5", uselog=True, hardcopy=False)
    sc = [c for c in fig.axes[0].collections if isinstance(c.norm, LogNorm)][0]
    np.testing.assert_allclose(sc.get_clim(), [1e-9, 1e-7])


def _three_data_sets():
    """D1 (d_std), D3 (Cd per sounding, compared to prior D1) and D4 (one Cd)."""
    build()
    d = np.full((ND, NZ), 1.5)
    s = np.arange(1, NZ + 1) / 10
    ig.save_data_gaussian(d, Cd=np.tile(np.diag(s**2), (ND, 1, 1)), id=3, id_prior=1, f_data_h5="DATA.h5", showInfo=-1)
    ig.save_data_gaussian(d, Cd=np.diag(s**2) + 1e-4, id=4, id_prior=1, f_data_h5="DATA.h5", showInfo=-1)
    return s


@pytest.mark.parametrize("kw, n", [({}, 3), (dict(Dkey="D3"), 1), (dict(Dkey=["D1", "D4"]), 2),
                                   (dict(id=3), 1), (dict(id=[1, 3]), 2)])
def test_plot_data_prior_post_selects_data_sets(kw, n):
    _three_data_sets()
    plt.close("all")
    ig.plot_data_prior_post("POST.h5", i_plot=2, **kw)
    assert len(plt.get_fignums()) == n


@pytest.mark.parametrize("key, extra", [("D3", 0.0), ("D4", 1e-4)])
def test_error_bars_from_covariance(key, extra):
    s = _three_data_sets()
    plt.close("all")
    ig.plot_data_prior_post("POST.h5", i_plot=2, Dkey=key, is_log=True)
    lines = [line.get_ydata() for line in plt.gca().lines[-2:]]
    std = np.sqrt(s**2 + extra)
    np.testing.assert_allclose(lines, [1.5 - 2 * std, 1.5 + 2 * std])


@pytest.mark.parametrize("plType", ["imshow", "plot"])
def test_plot_data_with_covariance_uses_the_plot_type(plType):
    _three_data_sets()
    plt.close("all")
    ig.plot_data("DATA.h5", id=3, plType=plType, hardcopy=False)
    ax = plt.gcf().axes[1]
    if plType == "imshow":
        np.testing.assert_allclose(ax.images[0].get_array()[:, 0], np.arange(1, NZ + 1) / 10)
    else:
        assert len(ax.lines) == NZ


def test_plot_data_with_one_channel_and_multinomial(capsys):
    ig.save_data_gaussian(np.ones((5, 1)), id=1, f_data_h5="DATA.h5", showInfo=-1)
    ig.save_data_multinomial(np.full((5, 2, 1), 0.5), id=2, f_data_h5="DATA.h5", showInfo=-1)
    ig.plot_data("DATA.h5", hardcopy=False)
    assert len(plt.get_fignums()) == 1 and len(plt.gcf().axes[0].lines) == 1
    assert "plot_discrete_data_entropy" in capsys.readouterr().out


# --- class ids that are not 1..n ---------------------------------------------

@pytest.mark.parametrize("ids", [[0, 1, 2], [3, 7, 20]])
def test_class_histograms(ids):
    build()
    ids = np.array(ids)
    cls = ids[_prior(2).astype(int) - 1]
    ig.save_prior_model("PRIOR.h5", cls, im=2, x=Z, is_discrete=1, class_id=ids, showInfo=-1,
                        class_name=["clay", "till", "sand"], force_replace=True)
    with h5py.File("POST.h5", "r") as f:
        post = cls[f["i_use"][2]]
    for plot, M in ((lambda: ig.plot_prior_stats("PRIOR.h5", Mkey="M2", hardcopy=False), cls),
                    (lambda: ig.plot_post_stats("POST.h5", i_plot=2, Mkey="M2", hardcopy=False), post)):
        plt.close("all")
        plot()
        fig = plt.gcf()
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.get_yticklabels()] == ["clay", "till", "sand"]
        np.testing.assert_array_equal([p.get_width() for p in ax.patches], [np.sum(M == c) for c in ids])
        np.testing.assert_allclose([p.get_y() + p.get_height() / 2 for p in ax.patches], [1, 2, 3])
        np.testing.assert_array_equal(fig.axes[-1].get_yticks(), ids)


# --- query -------------------------------------------------------------------

def test_percentile_map_with_soundings_not_inverted():
    values = np.array([[1.0, 2, 3], [np.nan] * 3, [2, 5, 9]])
    meta = dict(percentiles=[5, 50, 95], X=np.arange(3.0), Y=np.arange(3.0))
    fig = ig.query_percentile_plot(values, meta)
    assert fig.axes[0].collections[0].get_clim() == (1, 9)


# --- panels ------------------------------------------------------------------

def test_unknown_panels_and_keys_raise():
    build()
    for im, kw in ((1, dict(panels=["meen"])), (2, dict(panels=["modes"])), (1, dict(panels=["mode"])),
                   (2, dict(panels=["value"])), (1, dict(key="medain"))):
        with pytest.raises(ValueError, match="plot_profile"):
            ig.plot_profile("POST.h5", im=im, **kw)
    with pytest.raises(ValueError, match="discrete"):
        ig.plot_profile_continuous("POST.h5", im=2)
    with pytest.raises(ValueError, match="continuous"):
        ig.plot_profile_discrete("POST.h5", im=1)


def test_key_in_lower_case_and_no_debug_output(capsys):
    build(cmap=np.eye(3))
    capsys.readouterr()
    ig.plot_profile("POST.h5", im=1, key="median")
    assert meshes(plt.gcf())[0][0].startswith("Median")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("im, panel", [(1, "median"), (2, "mode"), (2, "entropy"), (1, "std")])
def test_stats_panel_is_as_wide_as_the_profile(im, panel):
    build()
    ig.plot_profile("POST.h5", im=im, panels=[panel, "stats"])
    fig = plt.gcf()
    top = [ax for ax in fig.axes[:2] if ax.collections][0].get_position()
    stats = fig.axes[2].get_position()
    np.testing.assert_allclose([stats.x0, stats.x1], [top.x0, top.x1], atol=1e-3)


def test_all_models_with_a_file_name(tmp_path):
    build()
    ig.plot_profile("POST.h5", im=0, hardcopy=True, f_png="fig.png")
    ig.plot_profile("POST.h5", im=0, hardcopy=True, f_png="mode.png", panels=["mode"])
    assert sorted(p.name for p in tmp_path.glob("*.png")) == ["fig_M1.png", "fig_M2.png", "mode_M2.png"]


@pytest.mark.parametrize("panels", [["value"], ["realization"]])
def test_profile_of_a_scalar_parameter(panels):
    build()
    v = np.random.default_rng(3).uniform(1, 9, (400, 1))
    ig.save_prior_model("PRIOR.h5", v, im=3, x=[0], name="Scalar", showInfo=-1)
    ig.integrate_posterior_stats("POST.h5", showInfo=-1)
    ig.plot_profile("POST.h5", im=3, panels=panels, i_plot_realization=np.arange(ND))
    ax = plt.gcf().axes[1]
    assert ax.axison and len(ax.lines) > 0
    if panels == ["realization"]:
        np.testing.assert_allclose(ax.lines[0].get_ydata(), v[:ND, 0], rtol=1e-6)


@pytest.mark.parametrize("discrete", [False, True])
def test_scalar_values_increase_upwards(discrete):
    build()
    v = np.random.default_rng(3).integers(1, 4, (400, 1))
    kw = dict(is_discrete=1, class_id=[1, 2, 3], class_name=["a", "b", "c"]) if discrete else {}
    ig.save_prior_model("PRIOR.h5", v, im=3, x=[0], name="Scalar", showInfo=-1, **kw)
    ig.integrate_posterior_stats("POST.h5", showInfo=-1)
    for f in (lambda: ig.plot_prior_stats("PRIOR.h5", Mkey="M3", hardcopy=False),
              lambda: ig.plot_post_stats("POST.h5", i_plot=1, Mkey="M3", hardcopy=False)):
        plt.close("all")
        f()
        assert not plt.gcf().axes[-1].yaxis_inverted()


def test_class_legend_without_the_realizations():
    build()
    ig.plot_prior_stats("PRIOR.h5", Mkey="M2", panels=["stats"], hardcopy=False)
    assert [t.get_text() for t in plt.gcf().axes[0].get_legend().get_texts()] == ["clay", "till", "sand"]


def test_model_without_class_attributes():
    build()
    with h5py.File("PRIOR.h5", "a") as f:
        for key in ("class_id", "class_name"):
            del f["M2"].attrs[key]
    ig.plot_profile("POST.h5", im=2)
    labels = [t.get_text() for t in plt.gcf().axes[3].get_yticklabels()]
    assert labels == ["1", "2", "3"]


# --- maps --------------------------------------------------------------------

def _line_survey():
    """All soundings at the same X."""
    build()
    ig.check_data("DATA.h5", UTMX=np.full(ND, 5.0), UTMY=np.arange(ND) * 1.0, showInfo=-1)


def test_maps_of_a_north_south_line():
    _line_survey()
    ig.plot_geometry("DATA.h5", pl="ELEVATION")
    ig.plot_data_xy("DATA.h5")
    ig.plot_T_EV("POST.h5", pl="T")


@pytest.mark.parametrize("lim", [(0, 5), (1.5, 5), (0, 0.8)])
def test_chi2_colour_limits(lim):
    build()
    ig.plot_T_EV("POST.h5", pl="CHI2", CHI2_min=lim[0], CHI2_max=lim[1])
    sc = plt.gcf().axes[0].collections[-1]
    assert sc.get_clim() == lim
    green, _, red = (sc.to_rgba(v)[:3] for v in (lim[0], 1.0, lim[1]))
    assert (green[1] > green[0]) == (lim[0] < 1)
    assert (red[0] > red[1]) == (lim[1] > 1)


def test_geometry_file_name_of_a_selection(tmp_path):
    build()
    for ii in ([2, 3], [7, 4]):
        ig.plot_geometry("DATA.h5", ii=np.array(ii), pl="LINE", hardcopy=True)
    assert {p.name for p in tmp_path.glob("*.png")} == {"DATA_2_4_LINE.png", "DATA_4_8_LINE.png"}


def test_title_of_the_data_ensemble():
    build()
    ig.plot_data_prior_post("POST.h5", i_plot=-1, title="My title")
    assert plt.gca().get_title() == "My title"


@pytest.mark.parametrize("depth_reduce, word", [("min", "Minimum"), ("mean", "Mean")])
def test_entropy_title(depth_reduce, word):
    ig.save_data_multinomial(np.full((4, 2, 3), 0.5), id=1, f_data_h5="D.h5", showInfo=-1)
    ig.check_data("D.h5", UTMX=np.arange(4.0), UTMY=np.arange(4.0), showInfo=-1)
    fig, ax, _ = ig.plot_discrete_data_entropy("D.h5", depth_reduce=depth_reduce)
    assert ax.get_title().startswith(word)


# --- boreholes and columns ---------------------------------------------------

def test_boreholes_have_the_colours_of_the_profile():
    build()                                # no cmap in the prior
    ig.plot_profile("POST.h5", im=2, panels=["mode"])
    mesh = plt.gcf().axes[0].collections[0]
    W = dict(name="A", X=1.0, Y=1.0, depth_top=[0, 5], depth_bottom=[5, 9], class_obs=[2, 3], class_prob=[1, 1])
    fig = ig.plot_boreholes(W, f_prior_h5="PRIOR.h5")
    np.testing.assert_allclose([p.get_facecolor() for p in fig.axes[0].patches],
                               [mesh.to_rgba(2), mesh.to_rgba(3)])


def test_boreholes_without_elevation():
    W = [dict(name="A", X=1.0, Y=1.0, depth_top=[0], depth_bottom=[9], class_obs=[1], elevation=e)
         for e in (None, -9999, np.nan)]
    fig = ig.plot_boreholes(W)
    assert fig.axes[0].get_ylim() == (9, 0)


def test_voronoi_columns_of_kl_and_p():
    pytest.importorskip("shapely")
    build()
    ig.integrate_posterior_stats("POST.h5", computeKL=True, showInfo=-1)
    col = ig.post_to_voronoi_columns("POST.h5", im=1, key="KL")
    v = col["values"][np.isfinite(col["values"])]
    assert not col["log"] and col["clim"] == [0, np.percentile(v, 99)]
    with pytest.raises(ValueError, match="more than one value"):
        ig.post_to_voronoi_columns("POST.h5", im=2, key="P")


# --- the same defaults in all plots ------------------------------------------

def test_no_files_without_hardcopy(tmp_path):
    build()
    before = set(tmp_path.iterdir())
    ig.plot_data("DATA.h5")
    ig.plot_data_prior("PRIOR.h5", "DATA.h5")
    ig.plot_prior_stats("PRIOR.h5")
    ig.plot_post_stats("POST.h5", i_plot=1)
    ig.plot_cumulative_probability_profile(np.full((2, 5), 0.5))
    assert set(tmp_path.iterdir()) == before


def test_same_colours_without_clim_and_cmap():
    build()
    with h5py.File("PRIOR.h5", "a") as f:
        del f["M1"].attrs["clim"]
    colours = []
    for call in (lambda: ig.plot_profile("POST.h5", im=1), lambda: ig.plot_feature_2d("POST.h5", im=1, iz=1),
                 lambda: ig.plot_prior_stats("PRIOR.h5", im=1, panels="reals")):
        plt.close("all")
        call()
        mappable = [c for c in plt.gcf().axes[0].collections if c.get_array() is not None][-1]
        assert tuple(mappable.get_clim()) == (0.1, 2600)
        colours.append(mappable.to_rgba([1.0, 30.0, 900.0]))
    np.testing.assert_allclose(colours[1], colours[0])
    np.testing.assert_allclose(colours[2], colours[0])


@pytest.mark.parametrize("clim", [None, [1, 3], [0.5, 3.5]])
def test_class_colour_bar_has_equal_bands(clim):
    build(**({} if clim is None else dict(clim=clim)))
    ig.plot_profile("POST.h5", im=2, panels=["mode"])
    assert plt.gcf().axes[0].collections[0].get_clim() == (0.5, 3.5)


def test_colour_arguments_of_the_class_profile():
    build(clim=[0.5, 3.5], cmap=np.eye(3))
    ig.plot_profile("POST.h5", im=2, panels=["mode"], clim=[0, 5], cmap="viridis")
    mesh = plt.gcf().axes[0].collections[0]
    assert mesh.get_clim() == (0, 5) and mesh.get_cmap().name == "viridis"


def test_linear_colour_scale_for_limits_below_zero():
    build()
    ig.plot_profile("POST.h5", im=1, clim=[-5, 5])
    norm = plt.gcf().axes[0].collections[0].norm
    assert norm(0.0) == 0.5


def test_depth_attribute_is_the_same_in_all_plots():
    pytest.importorskip("shapely")
    build()
    with h5py.File("PRIOR.h5", "a") as f:
        f["M1"].attrs["z"] = Z * 2
    ig.plot_profile("POST.h5", im=1, panels=["median"])
    y = meshes(plt.gcf())[0][1][:, 0, 1]
    np.testing.assert_allclose(y[0] - y[:4], Z * 2)
    plt.close("all")
    ig.plot_prior_stats("PRIOR.h5", im=1, panels="stats")
    np.testing.assert_allclose(plt.gca().lines[0].get_ydata(), Z * 2)
    np.testing.assert_allclose(ig.post_to_voronoi_columns("POST.h5", im=1)["z"][:4], Z * 2)


def test_data_map_in_metres():
    build()
    ig.plot_data_xy("DATA.h5")
    ax = plt.gcf().axes[0]
    assert ax.get_xlabel() == "X (m)" and ax.get_xlim()[1] > 100

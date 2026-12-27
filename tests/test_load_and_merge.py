"""load_data(ii), covariance and noise shapes, and merging of priors and posteriors."""
import h5py
import numpy as np
import pytest

import integrate as ig


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# --- load_data ---------------------------------------------------------------

@pytest.mark.parametrize("ii", [[1, 3], [3, 1, 3], np.array([False, True, False, True, False]), np.array([], dtype=int)])
def test_load_data_subsets_everything(ii):
    d = np.arange(10.0).reshape(5, 2)
    Cd = np.arange(1, 6)[:, None, None] * np.eye(2)
    ig.save_data_gaussian(d, Cd=Cd, id=1, f_data_h5="D.h5", showInfo=-1)
    ig.save_data_gaussian(d, Cd=np.eye(2), id=2, f_data_h5="D.h5", showInfo=-1)
    ig.save_data_gaussian(d, D_std=d + 1, id=3, f_data_h5="D.h5", showInfo=-1)
    D = ig.load_data("D.h5", ii=ii, showInfo=-1)
    for k in range(3):
        np.testing.assert_array_equal(D["d_obs"][k], d[ii])
        assert len(D["i_use"][k]) == len(d[ii])
    np.testing.assert_array_equal(D["Cd"][0], Cd[ii])
    np.testing.assert_array_equal(D["Cd"][1], np.eye(2))
    np.testing.assert_array_equal(D["d_std"][2], d[ii] + 1)


def test_one_d_std_for_all_soundings():
    ig.save_data_gaussian(np.zeros((4, 3)), D_std=np.array([[1.0, 2, 3]]), f_data_h5="D.h5", showInfo=-1)
    assert ig.load_data("D.h5", showInfo=-1)["d_std"][0].shape == (4, 3)
    np.testing.assert_array_equal(ig.load_data("D.h5", ii=[0, 2], showInfo=-1)["d_std"][0],
                                  [[1, 2, 3], [1, 2, 3]])
    X = np.random.default_rng(0).normal(size=(200, 3))
    ig.save_prior_model("P.h5", X, im=1, showInfo=-1)
    ig.save_prior_data("P.h5", X, id=1, showInfo=-1)
    ig.integrate_rejection("P.h5", "D.h5", f_post_h5="POST.h5", nr=10, parallel=False, showInfo=-1)
    with h5py.File("POST.h5", "r") as f:
        assert np.isfinite(f["EV"][:]).all()


def test_multinomial_i_use_is_a_column():
    ig.save_data_multinomial(np.full((4, 2, 3), 0.5), id=1, i_use=np.array([1, 0, 1, 0]), f_data_h5="D.h5", showInfo=-1)
    with h5py.File("D.h5", "r") as f:
        np.testing.assert_array_equal(f["D1/i_use"][:], [[1], [0], [1], [0]])


# --- merge_prior -------------------------------------------------------------

@pytest.mark.parametrize("order", [(3, 5), (5, 3)])
def test_merge_prior_keeps_depths_of_the_longest(order, capsys):
    for n in order:
        ig.save_prior_model("P%d.h5" % n, np.ones((4, n)), im=1, x=2.0 * np.arange(n), showInfo=-1)
    ig.merge_prior(["P%d.h5" % n for n in order], "PM.h5")
    with h5py.File("PM.h5", "r") as f:
        np.testing.assert_array_equal(f["M1"].attrs["x"], 2.0 * np.arange(5))
    assert "different depths" not in capsys.readouterr().out
    ig.save_prior_model("P9.h5", np.ones((4, 4)), im=1, x=np.arange(4.0), showInfo=-1)
    ig.merge_prior(["P9.h5", "P5.h5"], "PM2.h5")
    assert "different depths" in capsys.readouterr().out


# --- merge_posterior ---------------------------------------------------------

def _invert(k, M, D, nd=3, **kw):
    f_prior, f_data, f_post = ("%s%d.h5" % (s, k) for s in ("PRIOR", "DATA", "POST"))
    ig.save_prior_model(f_prior, M, im=1, x=np.arange(M.shape[1]), showInfo=-1)
    ig.save_prior_data(f_prior, D, id=1, showInfo=-1)
    ig.save_data_gaussian(D[:nd], D_std=np.full((nd, D.shape[1]), 0.5), f_data_h5=f_data,
                          UTMX=100.0 * k + np.arange(nd), UTMY=np.zeros(nd), LINE=np.ones(nd),
                          ELEVATION=np.zeros(nd), showInfo=-1)
    ig.integrate_rejection(f_prior, f_data, f_post_h5=f_post, nr=20, parallel=False, showInfo=-1, **kw)
    return f_post, f_data


def test_merge_posterior_of_copies_of_one_prior():
    """One model prior, forward modelled for two systems (different data)."""
    M = np.random.default_rng(0).normal(size=(300, 4))
    files = [_invert(0, M, M[:, :2]), _invert(1, M, 3 * M[:, :2], nd=2)]
    f_post, f_data = ig.merge_posterior([f[0] for f in files], [f[1] for f in files], "POM.h5")
    with h5py.File(f_post, "r") as f, h5py.File("POST0.h5", "r") as f0, h5py.File("POST1.h5", "r") as f1:
        for key in ("i_use", "T", "EV", "CHI2", "CHI2_all", "T_all", "EV_all", "N_UNIQUE",
                    "M1/Mean", "M1/Median", "M1/Std", "UTMX"):
            np.testing.assert_array_equal(f[key][:], np.concatenate((f0[key][:], f1[key][:])), err_msg=key)
        np.testing.assert_array_equal(f.attrs["id_use"], [1])
        assert f.attrs["f5_prior"] == "PRIOR0.h5" and f.attrs["f5_data"] == f_data
        assert list(f.attrs["f5_prior_files"]) == ["PRIOR0.h5", "PRIOR1.h5"]
        mean = f["M1/Mean"][:]
    ig.integrate_posterior_stats(f_post, showInfo=-1)
    with h5py.File(f_post, "r") as f:
        np.testing.assert_allclose(f["M1/Mean"][:], mean, rtol=1e-5)


@pytest.mark.parametrize("n", [300, 200])
def test_merge_posterior_of_different_priors_raises(n):
    rng = np.random.default_rng(0)
    M0, M1 = rng.normal(size=(300, 4)), rng.normal(size=(n, 4))
    files = [_invert(0, M0, M0), _invert(1, M1, M1)]
    with pytest.raises(ValueError, match="prior"):
        ig.merge_posterior([f[0] for f in files], [f[1] for f in files], "POM.h5")


# --- writing and copying -----------------------------------------------------

@pytest.mark.parametrize("kw, expected", [(dict(d_std=0.05), 0.1), (dict(D_std=0.3), 0.3), ({}, 0.02)])
def test_scalar_noise(kw, expected):
    ig.save_data_gaussian(np.full((3, 2), -2.0), f_data_h5="D.h5", showInfo=-1, **kw)
    with h5py.File("D.h5", "r") as f:
        np.testing.assert_allclose(f["D1/d_std"][:], np.full((3, 2), expected), rtol=1e-6)


def test_geometry_storage():
    x = 550000.123456789 + np.arange(4)
    ig.save_data_gaussian(np.ones((4, 2)), f_data_h5="D.h5", UTMX=x, UTMY=x, LINE=np.ones(4), ELEVATION=x,
                          showInfo=-1)
    ig.merge_data(["D.h5", "D.h5"], f_gex="../data.dir/x.y.gex", f_data_merged_h5="DM.h5")
    for name, n in (("D.h5", 4), ("DM.h5", 8)):
        with h5py.File(name, "r") as f:
            for key in ("UTMX", "UTMY", "ELEVATION"):
                assert f[key].compression == "gzip" and f[key].dtype == np.float64
                np.testing.assert_array_equal(f[key][:4, 0], x)
                assert f[key].shape == (n, 1)


def test_merge_data_default_name(tmp_path):
    ig.save_data_gaussian(np.ones((4, 2)), f_data_h5="D.h5", showInfo=-1)
    f = ig.merge_data(["D.h5", "D.h5"], f_gex=str(tmp_path / "a.b" / ".." / "x.y.gex").replace("a.b/../", ""))
    assert f.endswith("x.y_merged.h5")


def test_multinomial_never_overwrites():
    with h5py.File("D.h5", "w") as f:
        for i in range(1, 100):
            f.create_group("D%d" % i).attrs["keep"] = 1
    id_, _ = ig.save_data_multinomial(np.full((4, 2, 3), 0.5), f_data_h5="D.h5", showInfo=-1)
    assert id_ == 100
    with h5py.File("D.h5", "r") as f:
        assert f["D99"].attrs["keep"] == 1


def _prior5():
    M = np.arange(10.0).reshape(5, 2)
    ig.save_prior_model("P.h5", M, im=1, x=[0, 1], showInfo=-1)
    ig.save_prior_data("P.h5", 2 * M, id=1, showInfo=-1)
    return M


@pytest.mark.parametrize("loadtomem", [False, True])
@pytest.mark.parametrize("idx", [[3, 0, 3], [-1, 1]])
def test_copy_prior_keeps_the_order_of_idx(idx, loadtomem):
    M = _prior5()
    ig.copy_prior("P.h5", "P2.h5", idx=idx, loadtomem=loadtomem)
    with h5py.File("P2.h5", "r") as f:
        np.testing.assert_array_equal(f["M1"][:], M[idx])
        np.testing.assert_array_equal(f["D1"][:], 2 * M[idx])


def test_load_prior_limits_and_messages(capsys):
    M = _prior5()
    assert ig.load_prior_model("P.h5", N_use=100)[0][0].shape == (5, 2)
    np.testing.assert_array_equal(ig.load_prior_model("P.h5", idx=[4, 1])[0][0], M[[4, 1]])
    np.testing.assert_array_equal(ig.load_prior_data("P.h5", idx=[4, 1])[0][0], 2 * M[[4, 1]])
    assert "must be equal" not in capsys.readouterr().out


def test_copy_hdf5_file_with_n():
    _prior5()
    ig.copy_hdf5_file("P.h5", "P2.h5", N=3)
    with h5py.File("P2.h5", "r") as f:
        assert f["M1"].shape == (3, 2)
    ig.save_data_gaussian(np.ones((4, 2)), f_data_h5="D.h5", showInfo=-1)
    with pytest.raises(ValueError, match="prior files"):
        ig.copy_hdf5_file("D.h5", "D2.h5", N=2)
    ig.copy_hdf5_file("D.h5", "D2.h5", N=4)


def test_file_type_with_many_models():
    with h5py.File("P.h5", "w") as f:
        f["M10"] = np.ones((3, 2))
    assert ig.hdf5_info("P.h5", verbose=False)["file_type"] == "PRIOR"


def test_post_to_csv_without_statistics():
    M = np.random.default_rng(0).normal(size=(300, 4))
    f_post, _ = _invert(0, M, M, updatePostStat=False)
    with pytest.raises(KeyError, match="integrate_posterior_stats"):
        ig.post_to_csv(f_post, "/M1")


def test_borehole_class_ids():
    from integrate.integrate_io import _borehole_drop_invalid_class
    W = dict(class_obs=[1.0, 2.0], depth_top=[0, 1], depth_bottom=[1, 2], range_data=[4, 9])
    _borehole_drop_invalid_class(W)
    assert W["class_obs"] == [1, 2] and all(type(c) is int for c in W["class_obs"])
    W["class_obs"] = [1, None]
    with pytest.warns(RuntimeWarning):
        _borehole_drop_invalid_class(W)
    assert W == dict(class_obs=[1], depth_top=[0], depth_bottom=[1], range_data=[4, 9])

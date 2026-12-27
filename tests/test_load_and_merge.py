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

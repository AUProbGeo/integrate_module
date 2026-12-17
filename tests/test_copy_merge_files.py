"""Copying and merging HDF5 files: no input is destroyed, no sounding misplaced."""
import os

import h5py
import numpy as np
import pytest

import integrate as ig


def _prior(f_prior_h5, n=10, offset=0):
    M = np.arange(n * 4, dtype=float).reshape(n, 4) + offset
    ig.save_prior_model(f_prior_h5, M, im=1, showInfo=-1)
    ig.save_prior_data(f_prior_h5, M[:, :2], id=1, showInfo=-1)
    return M


@pytest.mark.parametrize("call", [
    lambda f: ig.copy_hdf5_file(f, f),
    lambda f: ig.copy_prior(f, f, idx=np.arange(5)),
    lambda f: ig.filter_prior(f, index_use=np.arange(5), f_prior_out_h5=f),
    lambda f: ig.merge_prior([f, f], f),
    lambda f: ig.copy_hdf5_file(f, os.path.join(os.path.dirname(f), ".", os.path.basename(f))),
], ids=["copy_hdf5_file", "copy_prior", "filter_prior", "merge_prior", "other_spelling"])
def test_output_equal_to_input_raises_and_keeps_file(tmp_path, call):
    f_prior_h5 = str(tmp_path / "PRIOR.h5")
    M = _prior(f_prior_h5)
    with pytest.raises(ValueError, match="input file"):
        call(f_prior_h5)
    with h5py.File(f_prior_h5, "r") as f:
        np.testing.assert_array_equal(f["M1"][:], M)


def test_filter_prior_in_place_still_works(tmp_path):
    f_prior_h5 = str(tmp_path / "PRIOR.h5")
    M = _prior(f_prior_h5)
    ig.filter_prior(f_prior_h5, index_use=np.arange(5), makeCopy=False)
    with h5py.File(f_prior_h5, "r") as f:
        np.testing.assert_array_equal(f["M1"][:], M[:5])


def _data(f_data_h5, n=5, nd=3, x0=0.0, i_use=None, **kw):
    kw.setdefault("D_std", np.full((n, nd), 0.1))
    ig.save_data_gaussian(np.full((n, nd), x0), f_data_h5=f_data_h5, i_use=i_use,
                          UTMX=x0 + np.arange(n), UTMY=np.zeros(n), LINE=np.ones(n),
                          ELEVATION=np.zeros(n), showInfo=-1, **kw)
    return f_data_h5


def test_merge_data_keeps_everything(tmp_path):
    i_use = [np.array([1, 0, 0, 1]), np.array([0, 0, 1, 1])]
    kw = dict(n=4, id=2, id_prior=3, is_log=1, name="tTEM", label="dB/dt", unit="V/m2")
    files = [_data(str(tmp_path / ("D%d.h5" % k)), x0=100.0 * k, i_use=i_use[k][:, None], **kw)
             for k in range(2)]
    f_out = ig.merge_data(files, "system.gex", delta_line=10, f_data_merged_h5=str(tmp_path / "DM.h5"))
    with h5py.File(f_out, "r") as f:
        np.testing.assert_array_equal(f["D2/i_use"][:, 0], np.concatenate(i_use))
        np.testing.assert_array_equal(f["D2/d_obs"][:, 0], np.repeat([0.0, 100.0], 4))
        np.testing.assert_array_equal(f["UTMX"][:, 0], np.r_[0:4, 100:104])
        np.testing.assert_array_equal(f["LINE"][:, 0], np.repeat([1, 11], 4))
        assert f["D2/id_prior"][()] == 3
        a = f["D2"].attrs
        assert (a["noise_model"], a["is_log"], a["name"], a["label"], a["unit"], a["gex"]) == \
            ("gaussian", 1, "tTEM", "dB/dt", "V/m2", "system.gex")
    D = ig.load_data(f_out, showInfo=-1)
    assert D["id_arr"] == [2] and D["id_prior"] == [3]


def test_merge_data_multinomial_and_covariance(tmp_path):
    files, P_all = [], []
    for k in range(2):
        f = _data(str(tmp_path / ("D%d.h5" % k)), D_std=[], Cd=(k + 1) * np.eye(3))
        P = np.random.default_rng(k).dirichlet(np.ones(4), (5, 2)).transpose(0, 2, 1)
        ig.save_data_multinomial(P, id=2, f_data_h5=f, showInfo=-1)
        files.append(f)
        P_all.append(P)
    D = ig.load_data(ig.merge_data(files, f_data_merged_h5=str(tmp_path / "DM.h5")), showInfo=-1)
    assert D["noise_model"] == ["gaussian", "multinomial"]
    np.testing.assert_array_equal(D["d_obs"][1], np.concatenate(P_all))
    np.testing.assert_array_equal(D["Cd"][0], np.repeat([np.eye(3), 2 * np.eye(3)], 5, axis=0))


@pytest.mark.parametrize("kw", [dict(nd=4), dict(id_prior=2), dict(id=2), dict(is_log=1)],
                         ids=lambda kw: list(kw)[0])
def test_merge_data_raises_if_files_do_not_fit(tmp_path, kw):
    files = [_data(str(tmp_path / "D0.h5")), _data(str(tmp_path / "D1.h5"), **kw),
             _data(str(tmp_path / "D2.h5"))]
    f_out = str(tmp_path / "DM.h5")
    with pytest.raises(ValueError, match="D1.h5"):
        ig.merge_data(files, f_data_merged_h5=f_out)
    assert not os.path.exists(f_out)


def test_merge_data_skip_incompatible_is_opt_in(tmp_path):
    files = [_data(str(tmp_path / ("D%d.h5" % k)), nd=nd, x0=100.0 * k)
             for k, nd in enumerate((3, 4, 3))]
    f_out = ig.merge_data(files, f_data_merged_h5=str(tmp_path / "DM.h5"), skip_incompatible=True)
    with h5py.File(f_out, "r") as f:
        np.testing.assert_array_equal(f["UTMX"][:, 0], np.r_[0:5, 200:205])
        np.testing.assert_array_equal(f["D1/d_obs"][:, 0], np.repeat([0.0, 200.0], 5))


def test_merge_posterior_never_misaligns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _prior("PRIOR.h5")
    f_data, f_post = [], []
    for k, nd in enumerate((2, 3, 2)):
        f_data.append(_data("D%d.h5" % k, nd=nd, x0=100.0 * k))
        f_post.append("PO%d.h5" % k)
        with h5py.File(f_post[-1], "w") as f:
            f["i_use"] = np.full((5, 4), k)
            f["T"] = np.ones(5)
            f["EV"] = np.full(5, float(k))
            f.attrs["f5_prior"], f.attrs["f5_data"] = "PRIOR.h5", f_data[-1]
    with pytest.raises(ValueError, match="D1.h5"):
        ig.merge_posterior(f_post, f_data, f_post_merged_h5="POM.h5")
    ig.merge_posterior(f_post[::2], f_data[::2], f_post_merged_h5="POM.h5")
    with h5py.File("POM.h5", "r") as f, h5py.File("DATA_merged_N2.h5", "r") as d:
        np.testing.assert_array_equal(f["EV"][:], d["UTMX"][:, 0] // 100)

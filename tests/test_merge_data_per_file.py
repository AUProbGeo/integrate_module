"""merge_data(data_type_per_file=True): one data type per file, also with different gates."""
import h5py
import numpy as np
import pytest

import integrate as ig


def save(f_data_h5, value, n, ngates, f_gex, x0):
    d_obs = np.full((n, ngates), float(value))
    ig.save_data_gaussian(d_obs, D_std=np.full_like(d_obs, 0.1), f_data_h5=f_data_h5, f_gex=f_gex,
                          UTMX=x0 + np.arange(n), UTMY=np.zeros(n), LINE=np.ones(n),
                          ELEVATION=np.zeros(n), showInfo=-1)


@pytest.fixture
def merged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save("A.h5", 2.0, 3, 4, "A.gex", 0)     # 3 soundings, 4 gates
    save("B.h5", -7.0, 2, 5, "B.gex", 100)  # 2 soundings, 5 gates
    return ig.merge_data(["A.h5", "B.h5"], data_type_per_file=True, f_data_merged_h5="AB.h5")


def test_one_data_type_per_file(merged):
    with h5py.File(merged, "r") as f:
        assert sorted(k for k in f if k.startswith("D")) == ["D1", "D2"]
        np.testing.assert_array_equal(f["UTMX"][:, 0], [0, 1, 2, 100, 101])
        assert f["D1/d_obs"].shape == (5, 4) and f["D2/d_obs"].shape == (5, 5)
        np.testing.assert_array_equal(f["D1/i_use"][:, 0], [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(f["D2/i_use"][:, 0], [0, 0, 0, 1, 1])
        assert np.all(f["D1/d_obs"][:3] == 2) and np.all(np.isnan(f["D1/d_obs"][3:]))
        assert np.all(np.isnan(f["D2/d_std"][:3])) and np.all(f["D2/d_std"][3:] == 0.1)
        assert int(np.squeeze(f["D1/id_prior"][()])) == 1
        assert int(np.squeeze(f["D2/id_prior"][()])) == 2
    assert ig.get_gex_file_from_data(merged, id=1) == "A.gex"
    assert ig.get_gex_file_from_data(merged, id=2) == "B.gex"
    DATA = ig.load_data(merged, showInfo=-1)
    assert [d.shape for d in DATA["d_obs"]] == [(5, 4), (5, 5)]


def test_default_merge_still_refuses_different_gates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save("A.h5", 2.0, 3, 4, "A.gex", 0)
    save("B.h5", -7.0, 2, 5, "B.gex", 100)
    with pytest.raises(ValueError, match="number of data per sounding"):
        ig.merge_data(["A.h5", "B.h5"], f_data_merged_h5="AB.h5")


def test_file_with_two_data_types_is_refused(merged):
    with pytest.raises(ValueError, match="exactly one"):
        ig.merge_data([merged, "A.h5"], data_type_per_file=True, f_data_merged_h5="X.h5")


def test_each_sounding_is_inverted_with_its_own_data_type(merged):
    # One model parameter v; prior data D1 = v (4 gates), D2 = -v (5 gates).
    # The soundings of A observe D1 = 2, those of B observe D2 = -7.
    v = np.random.default_rng(0).uniform(0, 10, (20000, 1))
    ig.save_prior_model("PRIOR.h5", v, im=1, showInfo=-1)
    ig.save_prior_data("PRIOR.h5", np.tile(v, (1, 4)), id=1, showInfo=-1)
    ig.save_prior_data("PRIOR.h5", np.tile(-v, (1, 5)), id=2, showInfo=-1)
    np.random.seed(1)
    ig.integrate_rejection("PRIOR.h5", merged, f_post_h5="POST.h5", nr=100, autoT=0, parallel=False,
                           backend="numpy", showInfo=-1, updatePostStat=False)
    with h5py.File("POST.h5", "r") as f:
        i_use = f["i_use"][:]
    v_post = v[i_use, 0].mean(axis=1)
    np.testing.assert_allclose(v_post, [2, 2, 2, 7, 7], atol=0.1)

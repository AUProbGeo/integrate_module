"""The class at an elevation is the class of a layer, never a value between classes."""
import h5py
import numpy as np
import pytest

import integrate as ig


@pytest.fixture
def post(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    z = np.array([0.0, 10.0, 20.0])
    for im, disc in ((1, 0), (2, 1)):
        kw = dict(is_discrete=1, class_id=[1, 2, 3], class_name=list("abc")) if disc else {}
        ig.save_prior_model("PRIOR.h5", np.ones((5, 3), dtype=int if disc else float), im=im, x=z, showInfo=-1, **kw)
    ig.save_data_gaussian(np.ones((2, 1)), D_std=np.ones((2, 1)), f_data_h5="DATA.h5", UTMX=np.arange(2.),
                          UTMY=np.zeros(2), ELEVATION=np.array([0.0, 3.0]), showInfo=-1)
    with h5py.File("POST.h5", "w") as f:
        f.attrs["f5_prior"], f.attrs["f5_data"] = "PRIOR.h5", "DATA.h5"
        f["M1/Median"] = np.array([[10.0, 30, 30]] * 2)
        f["M2/Mode"] = np.array([[1, 3, 1]] * 2)
        f["M2/Entropy"] = np.array([[0.0, 1, 1]] * 2)
        f["M2/P"] = np.tile(np.array([[1.0, 0, 1], [0, 0, 0], [0, 1, 0]]), (2, 1, 1))
    return "POST.h5"


@pytest.mark.parametrize("key", ["Mode", ""])
def test_mode(post, key):
    for elevation in np.arange(-16.5, 0, 1.0):
        v = ig.extract_feature_at_elevation(post, elevation, im=2, key=key)
        assert set(v) <= {1, 3}, (elevation, v)
    assert ig.extract_feature_at_elevation(post, -3.0, im=2, key=key).tolist() == [1, 3]   # depths 3 and 6 m


def test_continuous_statistics_are_still_interpolated(post):
    assert ig.extract_feature_at_elevation(post, -5.0, im=1, key="Median")[0] == 20
    assert ig.extract_feature_at_elevation(post, -5.0, im=2, key="Entropy")[0] == 0.5
    assert ig.extract_feature_at_elevation(post, -5.0, im=2, key="P", ic=0)[0] == 0.5

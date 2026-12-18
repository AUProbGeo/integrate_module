"""Full covariance matrix with a missing (NaN) channel: the other channels are used."""
import h5py
import numpy as np
import pytest

import integrate as ig

BACKENDS = ["numpy", "jax"]


def invert(backend):
    np.random.seed(1)
    ig.integrate_rejection("PRIOR.h5", "DATA.h5", f_post_h5="POST.h5", nr=300, autoT=0, parallel=False,
                           backend=backend, showInfo=-1, updatePostStat=False)
    with h5py.File("POST.h5", "r") as f:
        return f["i_use"][:], f["EV"][:]


@pytest.fixture
def prior(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    D = np.random.default_rng(0).normal(0, 1, (2000, 6))
    ig.save_prior_model("PRIOR.h5", D, im=1, showInfo=-1)
    ig.save_prior_data("PRIOR.h5", D, id=1, showInfo=-1)
    return D


@pytest.mark.parametrize("backend", BACKENDS)
def test_full_cd_with_a_missing_channel_keeps_the_others(prior, backend):
    """Correlated noise; channel 2 has no covariance. Same result as without channel 2."""
    Cd = 0.1 * 0.5**np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
    Cd_nan = Cd.copy()
    Cd_nan[2, :] = Cd_nan[:, 2] = np.nan
    ig.save_data_gaussian(np.full((1, 6), 0.3), Cd=Cd_nan, f_data_h5="DATA.h5", showInfo=-1)
    i_use, EV = invert(backend)
    assert len(np.unique(i_use)) < 290, "posterior equals the prior"
    d_obs = np.full((1, 6), 0.3)
    d_obs[:, 2] = np.nan
    ig.save_data_gaussian(d_obs, Cd=Cd, f_data_h5="DATA.h5", id=1, showInfo=-1)
    i_use2, EV2 = invert(backend)
    np.testing.assert_allclose(EV, EV2, rtol=1e-5)
    np.testing.assert_array_equal(i_use, i_use2)


def test_full_cd_with_scattered_nan_raises():
    Cd = np.eye(3)
    Cd[0, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ig.likelihood_gaussian_full(np.zeros((4, 3)), np.zeros(3), Cd)

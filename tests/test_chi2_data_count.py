"""CHI2 = -2 logL / (number of data used in the likelihood), in both backends."""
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
        return f["i_use"][:], f["CHI2_all"][:], f["CHI2"][:], f["EV"][:]


@pytest.fixture
def prior(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    D = np.random.default_rng(0).normal(0, 1, (2000, 6))
    ig.save_prior_model("PRIOR.h5", D, im=1, showInfo=-1)
    ig.save_prior_data("PRIOR.h5", D, id=1, showInfo=-1)
    return D


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("noise", ["d_std", "Cd", "Cd_per_sounding"])
def test_channels_without_noise_are_not_counted(prior, backend, noise):
    d_std = np.full(6, 0.7)
    d_std[[1, 4]] = np.nan
    d_obs = np.full((2, 6), 0.3)
    d_obs[:, 5] = np.nan
    if noise == "d_std":
        kw = dict(D_std=np.tile(d_std, (2, 1)))
    else:
        Cd = np.diag(d_std**2)
        kw = dict(Cd=Cd if noise == "Cd" else np.tile(Cd, (2, 1, 1)))
    ig.save_data_gaussian(d_obs, f_data_h5="DATA.h5", showInfo=-1, **kw)
    i_use, chi2, chi2_comb, _ = invert(backend)
    used = [0, 2, 3]
    expected = [np.mean((((prior[i][:, used] - 0.3) / 0.7)**2).sum(axis=1)) / 3 for i in i_use]
    np.testing.assert_allclose(chi2[:, 0], expected, rtol=1e-4)
    np.testing.assert_allclose(chi2_comb, expected, rtol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_class_data_count_features_not_classes(tmp_path, monkeypatch, backend):
    monkeypatch.chdir(tmp_path)
    M = np.random.default_rng(0).integers(1, 4, (2000, 5))
    ig.save_prior_model("PRIOR.h5", M, im=1, is_discrete=1, class_id=[1, 2, 3], class_name=list("abc"), showInfo=-1)
    ig.save_prior_data("PRIOR.h5", M, id=1, showInfo=-1)
    P = np.tile(np.array([0.6, 0.3, 0.1])[None, :, None], (1, 1, 5))
    P[:, :, 4] = np.nan       # one feature is not observed
    ig.save_data_multinomial(P, f_data_h5="DATA.h5", id=1, showInfo=-1)
    i_use, chi2, _, _ = invert(backend)
    logL = np.log(np.array([0.6, 0.3, 0.1]))[M[i_use[0]][:, :4] - 1].sum(axis=1)
    np.testing.assert_allclose(chi2[0, 0], np.mean(-2 * logL) / 4, rtol=1e-4)

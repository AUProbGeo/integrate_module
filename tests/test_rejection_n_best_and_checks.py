"""use_N_best, noise model checks and index handling of the rejection sampler."""
import h5py
import numpy as np
import pytest

import cases
import integrate as ig
from conftest import run_rejection
from integrate.integrate_rejection import (
    integrate_rejection_range, likelihood_gaussian_diagonal, likelihood_gaussian_full,
    select_subset_for_inversion)

BACKENDS = ["numpy", pytest.param("jax", marks=pytest.mark.jax)]
NAMES = ["gauss_diag", "gauss_em_scaled", "gauss_fullcd", "multinomial", "multi_type_masked"]


def _range(backend):
    if backend == "numpy":
        return integrate_rejection_range
    from integrate.integrate_rejection_jax import integrate_rejection_range_jax
    return integrate_rejection_range_jax


def _loaded(case, ids=(1,)):
    D = ig.load_prior_data(case.f_prior_h5, id_use=list(ids), showInfo=-1)[0]
    return D, ig.load_data(case.f_data_h5, id_arr=list(ids), showInfo=-1)


@pytest.mark.parametrize("full", [False, True])
def test_n_app_ranks_on_the_likelihood(full):
    """A large gate with a large noise must not decide which samples are kept."""
    d_obs, d_std = np.array([100.0, 0.01]), np.array([5.0, 1e-4])
    D = np.array([[104.0, 0.01], [100.0, 0.018], [120.0, 0.02]])
    if full:
        L = likelihood_gaussian_full(D, d_obs, np.diag(d_std**2), N_app=1)
        L_all = likelihood_gaussian_full(D, d_obs, np.diag(d_std**2))
    else:
        L = likelihood_gaussian_diagonal(D, d_obs, d_std, N_app=1)
        L_all = likelihood_gaussian_diagonal(D, d_obs, d_std)
    assert np.argmax(L) == np.argmax(L_all) == 0
    np.testing.assert_allclose(L[0], -0.32)
    assert np.all(L[1:] == -1e15)


@pytest.mark.parametrize("n", [3, 10])
def test_n_app_of_all_samples_or_more(n):
    D, s = np.arange(6.0).reshape(3, 2), np.ones(2)
    ref = likelihood_gaussian_diagonal(D, np.zeros(2), s)
    np.testing.assert_array_equal(likelihood_gaussian_diagonal(D, np.zeros(2), s, N_app=n), ref)
    np.testing.assert_allclose(likelihood_gaussian_full(D, np.zeros(2), np.eye(2), N_app=n), ref)
    assert sorted(select_subset_for_inversion(D, n)) == [0, 1, 2]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("autoT", [0, 1, [1, 0]])
@pytest.mark.parametrize("name", NAMES)
def test_use_n_best_samples_are_the_best(name, autoT, backend, build_case, tmp_path):
    case = build_case(name)
    if isinstance(autoT, list):
        autoT = autoT[:case.n_types]
    # 5 is less than T_N_above (10), used for the automatic temperature
    r = run_rejection(case, backend, tmp_path, use_N_best=5, autoT=autoT)
    assert r["N_UNIQUE"].max() <= 5
    if name in ("gauss_diag", "gauss_em_scaled"):
        (D,), DATA = _loaded(case)
        for ip in range(cases.NDP):
            L = likelihood_gaussian_diagonal(D, DATA["d_obs"][0][ip], DATA["d_std"][0][ip])
            assert set(r["i_use"][ip]) <= set(np.argsort(L)[-5:])


@pytest.mark.parametrize("backend", BACKENDS)
def test_use_n_best_of_the_whole_prior_changes_nothing(backend, build_case, tmp_path):
    case = build_case("gauss_diag")
    a = run_rejection(case, backend, tmp_path)
    b = run_rejection(case, backend, tmp_path, use_N_best=10 * cases.N_PRIOR)
    np.testing.assert_array_equal(a["EV"], b["EV"])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("noise_model", [None, "Gaussian"])
def test_unknown_noise_model_raises(backend, noise_model, tmp_path):
    case = cases.build_case("gauss_diag", tmp_path)
    with h5py.File(case.f_data_h5, "a") as f:
        del f["D1"].attrs["noise_model"]
        if noise_model:
            f["D1"].attrs["noise_model"] = noise_model
    with pytest.raises(ValueError, match="noise_model"):
        run_rejection(case, backend, tmp_path)
    D, DATA = _loaded(case)
    with pytest.raises(ValueError, match="noise_model"):
        _range(backend)(D, DATA, nr=10, console_progress=False)


@pytest.mark.parametrize("backend", BACKENDS)
def test_range_maps_rows_to_prior_indices(backend, build_case):
    """i_use refers to the prior, for idx as a list and with N_use < N."""
    case = build_case("gauss_diag")
    D, DATA = _loaded(case)
    kw = dict(nr=50, console_progress=False)
    idx = (5000 + np.arange(cases.N_PRIOR)).tolist()
    assert _range(backend)(D, DATA, idx=idx, **kw)[0].min() >= 5000
    assert _range(backend)(D, DATA, idx=idx, useRandomData=False, **kw)[0].min() >= 5000
    out = _range(backend)(D, DATA, N_use=100, **kw)
    assert out[0].max() < 100
    ref = _range(backend)([D[0][:100]], DATA, **kw)
    np.testing.assert_allclose(out[2], ref[2])
    assert D[0].shape[0] == cases.N_PRIOR


@pytest.mark.parametrize("backend", BACKENDS)
def test_range_default_data_ids(backend, build_case):
    """Without id_use the ids are those of the data, so a dict keyed by id works."""
    case = build_case("multi_type_masked")
    for ids in ((1, 2), (2,)):
        D, DATA = _loaded(case, ids)
        out = _range(backend)(D, DATA, nr=10, autoT={ids[-1]: 0}, T_base={ids[-1]: 3},
                              return_per_type=True, console_progress=False)
        T = out[-1]["T_types"][:, -1]
        np.testing.assert_allclose(T[~np.isnan(T)], 3)


def test_hypothesis_probability_of_soundings_not_inverted(tmp_path):
    files = [str(tmp_path / ("P%d.h5" % k)) for k in range(2)]
    for f_post, EV in zip(files, ([-3.0, np.nan, -1.0], [-1.0, -2.0, -900.0])):
        with h5py.File(f_post, "w") as f:
            f["EV"] = np.array(EV)
    P, mode, ent = ig.compute_hypothesis_probability(files, showInfo=1)
    assert list(mode) == [1, -1, 0]
    assert np.isnan(P[1]).all() and np.isnan(ent[1])

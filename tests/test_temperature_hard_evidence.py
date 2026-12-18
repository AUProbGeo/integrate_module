"""Automatic temperature when few realizations have non-zero likelihood.

Data with probability 0 for some class give logL = -inf for most realizations.
The estimated temperature must stay finite, so such data are not ignored.
"""
import h5py
import numpy as np
import pytest

import integrate as ig

BACKENDS = ["numpy", pytest.param("jax", marks=pytest.mark.jax)]


def _T(backend, L, **kw):
    if backend == "numpy":
        return ig.logl_T_est(L, **kw)
    from integrate.integrate_rejection_jax import _logl_T_est_jax
    return float(_logl_T_est_jax(L, kw.get("N_above", 10), kw.get("P_acc_lev", 0.2)))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n_finite", [1, 4, 10, 11, 30])
def test_few_finite(backend, n_finite):
    L = np.full(1000, -np.inf)
    L[:n_finite] = -5.0 * np.arange(n_finite)
    L[-1] = np.nan
    T_expected = max(1, 5.0 * min(n_finite - 1, 10) / -np.log(0.2))
    assert _T(backend, L) == pytest.approx(T_expected, rel=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fewer_realizations_than_N_above(backend):
    assert _T(backend, -5.0 * np.arange(4)) == pytest.approx(15 / -np.log(0.2), rel=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", [np.nan, -np.inf])
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
def test_no_finite(backend, value):
    assert _T(backend, np.full(100, value)) == np.inf


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("autoT", [1, [1, 1]])
def test_certain_class_is_honoured(tmp_path, backend, autoT):
    """4 of 2000 realizations have the class observed with probability 1."""
    f_prior_h5, f_data_h5, f_post_h5 = (str(tmp_path / f) for f in ("P.h5", "D.h5", "O.h5"))
    N = 2000
    rng = np.random.default_rng(0)
    m = np.full(N, 2)
    m[[10, 500, 900, 1500]] = 1
    D1 = rng.normal(0, 0.1, (N, 3))
    ig.save_prior_model(f_prior_h5, m, im=1, is_discrete=1, class_id=np.array([1, 2]),
                        class_name=["a", "b"], x=np.zeros(1), showInfo=-1)
    ig.save_prior_data(f_prior_h5, D1, id=1, showInfo=-1)
    ig.save_prior_data(f_prior_h5, m, id=2, showInfo=-1)
    ig.save_data_gaussian(np.zeros((2, 3)), D_std=np.ones((2, 3)), id=1, f_data_h5=f_data_h5, showInfo=-1)
    P = np.tile(np.array([1.0, 0.0])[None, :, None], (2, 1, 1))
    ig.save_data_multinomial(P, id=2, f_data_h5=f_data_h5, showInfo=-1)
    ig.integrate_rejection(f_prior_h5, f_data_h5, f_post_h5=f_post_h5, nr=200, autoT=autoT,
                           backend=backend, parallel=False, showInfo=-1, updatePostStat=False)
    with h5py.File(f_post_h5, "r") as f:
        assert np.all(m[f["i_use"][:].astype(int)] == 1)
        assert np.all(np.isfinite(f["T"][:]))

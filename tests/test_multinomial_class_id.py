"""Multinomial data: rows of d_obs are matched to classes by class_id.

A class that never occurs in the prior data (e.g. a thin layer that is never the
most frequent class of a borehole interval) must not shift the other classes to
the wrong rows of the observed probabilities.
"""
import subprocess
import sys

import h5py
import numpy as np
import pytest

import integrate as ig

N, NZ = 3000, 10
CLASS_ID = np.array([1, 2, 3])
BACKENDS = ["numpy", pytest.param("jax", marks=pytest.mark.jax)]


def _prior(f_prior_h5, classes=(1, 3), class_id=CLASS_ID):
    """Homogeneous lithology models; only ``classes`` occur."""
    m = np.random.default_rng(0).choice(classes, N)
    M = np.repeat(m[:, None], NZ, axis=1)
    ig.save_prior_model(f_prior_h5, M, im=1, is_discrete=1, class_id=class_id,
                        class_name=["c%d" % c for c in class_id],
                        x=np.arange(NZ, dtype=float), showInfo=-1)
    return m


def _survey(f_data_h5, n=4):
    ig.save_data_gaussian(np.ones((n, 3)), D_std=np.ones((n, 3)), f_data_h5=f_data_h5,
                          UTMX=np.arange(n, dtype=float), UTMY=np.zeros(n),
                          LINE=np.ones(n), ELEVATION=np.zeros(n), showInfo=-1)


def _borehole(class_obs, method):
    return dict(depth_top=[2.0], depth_bottom=[6.0], class_obs=[class_obs],
                class_prob=[0.9], X=0.0, Y=0.0, name="w", method=method)


def _posterior_class(tmp_path, f_prior_h5, f_data_h5, m, id_use, backend):
    f_post_h5 = str(tmp_path / "POST.h5")
    np.random.seed(1)
    ig.integrate_rejection(f_prior_h5, f_data_h5, f_post_h5=f_post_h5, id_use=[id_use],
                           nr=2000, autoT=0, T_base=1, backend=backend, showInfo=-1,
                           updatePostStat=False, parallel=False, Ncpu=1)
    with h5py.File(f_post_h5, "r") as f:
        return m[f["i_use"][0].astype(int)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["mode_probability", "layer_probability"])
@pytest.mark.parametrize("class_obs,p3", [(1, 0.05 / 0.95), (2, 0.5), (3, 0.9 / 0.95)])
def test_borehole_class_missing_in_prior_data(tmp_path, backend, method, class_obs, p3):
    """Class 2 is defined, but never occurs in the prior."""
    f_prior_h5, f_data_h5 = str(tmp_path / "PRIOR.h5"), str(tmp_path / "DATA.h5")
    m = _prior(f_prior_h5)
    _survey(f_data_h5)
    _, id_use = ig.save_borehole_data(f_prior_h5, f_data_h5, _borehole(class_obs, method),
                                      im_prior=1, showInfo=-1)
    post = _posterior_class(tmp_path, f_prior_h5, f_data_h5, m, id_use, backend)
    if method == "layer_probability" and class_obs != 2:
        # several independent layers: much stronger evidence than one interval
        assert np.mean(post == class_obs) > 0.99
    else:
        assert np.mean(post == 3) == pytest.approx(p3, abs=0.06)


def test_borehole_class_missing_parallel(tmp_path):
    """The worker processes get class_id too (own process: no fork after JAX starts)."""
    f_prior_h5, f_data_h5 = str(tmp_path / "PRIOR.h5"), str(tmp_path / "DATA.h5")
    f_post_h5 = str(tmp_path / "POST.h5")
    m = _prior(f_prior_h5)
    _survey(f_data_h5)
    _, id_use = ig.save_borehole_data(f_prior_h5, f_data_h5,
                                      _borehole(3, "mode_probability"),
                                      im_prior=1, showInfo=-1)
    code = ("import integrate as ig; ig.integrate_rejection(%r, %r, f_post_h5=%r, "
            "id_use=[%d], nr=2000, autoT=0, T_base=1, backend='numpy', parallel=True, "
            "Ncpu=2, showInfo=-1, updatePostStat=False)"
            % (f_prior_h5, f_data_h5, f_post_h5, id_use))
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
    with h5py.File(f_post_h5, "r") as f:
        post = m[f["i_use"][0].astype(int)]
    assert np.mean(post == 3) == pytest.approx(0.9 / 0.95, abs=0.06)


def _observe_class_3(f_data_h5, n=2):
    P = np.tile(np.array([0.05, 0.05, 0.9])[None, :, None], (n, 1, 1))
    ig.save_data_multinomial(P, id=1, f_data_h5=f_data_h5, showInfo=-1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_file_without_class_id_uses_model(tmp_path, backend):
    """Files written before /D had class_id: taken from the discrete model."""
    f_prior_h5, f_data_h5 = str(tmp_path / "PRIOR.h5"), str(tmp_path / "DATA.h5")
    m = _prior(f_prior_h5)
    ig.save_prior_data(f_prior_h5, m, id=1, showInfo=-1)
    _observe_class_3(f_data_h5)
    post = _posterior_class(tmp_path, f_prior_h5, f_data_h5, m, 1, backend)
    assert np.mean(post == 3) == pytest.approx(0.9 / 0.95, abs=0.06)


def test_ambiguous_class_id_raises(tmp_path):
    """Three observed classes, two in the prior, and no class_id anywhere."""
    f_prior_h5, f_data_h5 = str(tmp_path / "PRIOR.h5"), str(tmp_path / "DATA.h5")
    m = np.random.default_rng(0).choice([1, 3], N)
    ig.save_prior_model(f_prior_h5, m.astype(float), im=1, showInfo=-1)
    ig.save_prior_data(f_prior_h5, m, id=1, showInfo=-1)
    _observe_class_3(f_data_h5)
    with pytest.raises(ValueError, match="class_id"):
        _posterior_class(tmp_path, f_prior_h5, f_data_h5, m, 1, "numpy")


def test_range_functions_keep_callers_D():
    """D is converted to row indices internally, not in the caller's list."""
    from integrate.integrate_rejection import integrate_rejection_range
    D = [np.array([[1], [3], [1], [3]])]
    D_in = D[0]
    DATA = dict(noise_model=["multinomial"], d_std=[None], Cd=[None],
                d_obs=[np.array([[[0.05], [0.05], [0.9]]])], i_use=[np.ones((1, 1))],
                class_id=[CLASS_ID])
    for _ in range(2):   # a second call must give the same answer
        i_use = integrate_rejection_range(D, DATA, nr=2000, autoT=0, showInfo=-1)[0]
        assert np.mean(D_in[i_use[0], 0] == 3) == pytest.approx(0.9 / 0.95, abs=0.06)
        assert D[0] is D_in

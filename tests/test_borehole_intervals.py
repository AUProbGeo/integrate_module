"""Borehole intervals near and below the bottom of the prior model."""
import numpy as np
import pytest

import integrate as ig

Z = np.arange(10.0)     # 10 cells of 1 m: the model ends at 10 m
#              0  1  2  3  4  5  6  7  8  9
M = np.array([[1, 1, 1, 1, 3, 3, 3, 1, 2, 2],
              [3, 3, 3, 2, 2, 2, 2, 2, 1, 1]])


def run(top, bottom, z=Z, M=M):
    n = len(top)
    return ig.welllog_compute_P_obs_class_mode(M, top, bottom, [2] * n, z, [1, 2, 3],
                                               lithology_prob=0.8, showInfo=0)


def test_inside_the_model_is_unchanged():
    P, mode = run([0, 4, 5.2], [4, 7, 5.4])
    assert mode.T.tolist() == [[1, 3], [3, 2], [3, 2]]
    np.testing.assert_allclose(P[:, 0], [0.1, 0.8, 0.1])
    assert np.isfinite(P).all()


@pytest.mark.parametrize("bottom", [10, 12, 100])
def test_last_cell_is_included(bottom):
    P, mode = run([7], [bottom])     # cells 1,2,2 and 2,1,1
    assert mode[:, 0].tolist() == [2, 1]
    assert np.isfinite(P).all()


def test_interval_below_the_model_is_not_observed():
    P, mode = run([0, 10, 50], [4, 12, 60])
    assert np.isfinite(P[:, 0]).all()
    assert np.isnan(P[:, 1:]).all()
    assert mode.shape == (2, 3)


def test_deep_borehole_does_not_constrain_the_bottom(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    M = np.repeat(rng.integers(1, 3, (2000, 1)), 10, axis=1)
    ig.save_prior_model("PRIOR.h5", M, im=2, z=None, x=Z, is_discrete=1, class_id=[1, 2],
                        class_name=["a", "b"], showInfo=-1)
    ig.save_data_gaussian(np.ones((1, 2)), D_std=np.ones((1, 2)), f_data_h5="DATA.h5",
                          UTMX=np.zeros(1), UTMY=np.zeros(1), showInfo=-1)
    BH = dict(depth_top=[50], depth_bottom=[60], class_obs=[2], class_prob=[0.99], X=0.0, Y=0.0, name="w")
    _, id_bh = ig.save_borehole_data("PRIOR.h5", "DATA.h5", BH, im_prior=2, showInfo=-1)
    np.random.seed(1)
    ig.integrate_rejection("PRIOR.h5", "DATA.h5", f_post_h5="POST.h5", id_use=[id_bh], nr=1000, autoT=0,
                           parallel=False, backend="numpy", showInfo=-1, updatePostStat=False)
    import h5py
    with h5py.File("POST.h5", "r") as f:
        p2 = np.mean(M[f["i_use"][0], 0] == 2)
    assert 0.4 < p2 < 0.6, "P(class 2) = %.2f" % p2

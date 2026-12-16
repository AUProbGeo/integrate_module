"""Posterior statistics and the synthetic wedge, against directly computed values."""
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

import integrate as ig


def _post(tmp_path, i_use, **models):
    """PRIOR/DATA/POST files with the given prior models (name -> (values, attrs))."""
    f_prior_h5, f_data_h5, f_post_h5 = (str(tmp_path / f) for f in ("PRIOR.h5", "DATA.h5", "POST.h5"))
    for im, (M, kw) in models.items():
        ig.save_prior_model(f_prior_h5, M, im=int(im[1:]), showInfo=-1, **kw)
    n = len(i_use)
    ig.save_data_gaussian(np.ones((n, 2)), D_std=np.ones((n, 2)), f_data_h5=f_data_h5,
                          UTMX=np.arange(n, dtype=float), UTMY=np.zeros(n), LINE=np.ones(n),
                          ELEVATION=np.zeros(n), showInfo=-1)
    with h5py.File(f_post_h5, "w") as f:
        f["i_use"] = i_use
        f.attrs["f5_prior"], f.attrs["f5_data"] = f_prior_h5, f_data_h5
    return f_post_h5


# row k has k layers (of 10 m) of class 7, above class 3
LITHOLOGY = np.array([[7] * k + [3] * (5 - k) for k in range(5)])
KW = dict(is_discrete=1, class_id=np.array([3, 7]), class_name=["clay", "sand"], x=np.arange(5) * 10.0)


def test_cumulative_thickness_uses_the_posterior_realizations(tmp_path):
    f_post_h5 = _post(tmp_path, np.array([[0, 0, 0], [1, 2, 4]]), M1=(LITHOLOGY, KW))
    mean, median, std, names, X, Y = ig.posterior_cumulative_thickness(f_post_h5, im=1, icat=[1])
    np.testing.assert_allclose(mean, [0, 70 / 3])
    np.testing.assert_allclose(median, [0, 20])
    assert list(names) == ["sand"]


def test_plot_cumulative_thickness_uses_im(tmp_path):
    M2 = np.full_like(LITHOLOGY, 3)
    f_post_h5 = _post(tmp_path, np.array([[4, 4], [2, 2]]), M1=(LITHOLOGY, KW), M2=(M2, KW))
    fig = ig.plot_posterior_cumulative_thickness(f_post_h5, im=1, icat=[1])
    np.testing.assert_allclose(fig.axes[0].collections[0].get_array(), [40, 20])
    plt.close(fig)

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


@pytest.mark.parametrize("nr", [20, 21])
def test_continuous_statistics(tmp_path, nr):
    rng = np.random.default_rng(1)
    M = rng.normal(-5, 2, (100, 3))             # negative values, e.g. an elevation
    M[:, 1] = rng.lognormal(4, 1, 100)          # positive
    M[:, 2] = rng.lognormal(4, 1, 100)
    M[::2, 2] = np.nan                          # NaN padding
    i_use = np.stack([rng.choice(100, nr), np.arange(1, 2 * nr, 2)])   # sounding 1: no NaN
    f_post_h5 = _post(tmp_path, i_use, M1=(M, dict(is_discrete=0)))
    ig.integrate_posterior_stats(f_post_h5, showInfo=-1)
    with h5py.File(f_post_h5, "r") as f:
        median, mean, harmonic = (f["M1/" + k][:] for k in ("Median", "Mean", "HarmonicMean"))
    expected = np.median(M[i_use], axis=1)
    assert np.isnan(expected[0, 2]) and np.isfinite(expected[1, 2])
    np.testing.assert_allclose(median, expected, rtol=1e-5)
    np.testing.assert_allclose(mean, np.mean(M[i_use], axis=1), rtol=1e-5)
    np.testing.assert_array_equal(np.isnan(harmonic), np.isnan(expected))


def test_synthetic_wedge_has_a_wedge():
    M, x, z, lith, depths = ig.synthetic_case(case="Wedge", wedge_angle=10, z_max=60, dz=0.5,
                                              x_max=100, dx=5, z1=15, rho=[100, 200, 120])
    z2 = 15 + x[:, None] * np.tan(np.deg2rad(10))
    expected = np.where(z < 15, 1, np.where(z <= z2, 2, 3))
    np.testing.assert_array_equal(lith, expected)
    np.testing.assert_array_equal(M, np.array([0, 100, 200, 120])[lith])
    np.testing.assert_allclose(depths[:, 2], z2[:, 0])


def test_cumulative_thickness_of_soundings_not_inverted(tmp_path):
    f_post_h5 = _post(tmp_path, np.array([[4, 4], [2, 2]]), M1=(LITHOLOGY, KW))
    with h5py.File(f_post_h5, "a") as f:
        f["T"], f["EV"] = np.array([1.0, np.nan]), np.array([-1.0, np.nan])
    mean, median, std = ig.posterior_cumulative_thickness(f_post_h5, im=1, icat=[1])[:3]
    np.testing.assert_allclose(mean, [40, np.nan])
    np.testing.assert_allclose(median, [40, np.nan])
    np.testing.assert_allclose(std, [0, np.nan])

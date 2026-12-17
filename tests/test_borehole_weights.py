"""Distance/data weights of boreholes for soundings with missing gates."""
import numpy as np
import pytest

import integrate as ig

N, ND = 200, 5
P_OBS = np.array([[0.9], [0.05], [0.05]])


def _survey(f_data_h5, d_obs):
    n = len(d_obs)
    ig.save_data_gaussian(d_obs, D_std=0.05 * np.abs(d_obs), f_data_h5=f_data_h5,
                          UTMX=np.arange(n, dtype=float), UTMY=np.zeros(n),
                          LINE=np.ones(n), ELEVATION=np.zeros(n), showInfo=-1)


@pytest.mark.parametrize("missing", [np.nan, 0.0, -1e-12])
def test_missing_gate_does_not_exclude_borehole(tmp_path, missing):
    f_data_h5 = str(tmp_path / "DATA.h5")
    d_obs = np.full((N, ND), 1e-9)
    d_obs[50:80, -1] = missing
    _survey(f_data_h5, d_obs)
    P, i_use, T = ig.Pobs_to_datagrid(P_OBS, 0.0, 0.0, f_data_h5, range_data=1e6, range_xyz=1e5)
    assert np.all(i_use == 1)
    np.testing.assert_allclose(T, 1.0, rtol=1e-4)
    assert np.all(np.isfinite(P))


def test_data_distance_does_not_depend_on_number_of_missing_gates(tmp_path):
    f_data_h5 = str(tmp_path / "DATA.h5")
    d_obs = np.full((N, ND), 1e-9)
    d_obs[1:] *= 10**0.2                  # 0.2 decades from the well in every gate
    d_obs[50:80, -1] = np.nan
    _survey(f_data_h5, d_obs)
    _, _, w_data, _ = ig.get_weight_from_position(f_data_h5, 0.0, 0.0, range_data=2, range_xyz=1e5)
    assert w_data[0] == 1
    np.testing.assert_allclose(w_data[1:], np.exp(-(0.2 * ND)**2 / 2**2), rtol=1e-6)


def test_sounding_without_data_gets_no_data_weight(tmp_path):
    f_data_h5 = str(tmp_path / "DATA.h5")
    d_obs = np.full((N, ND), 1e-9)
    d_obs[60] = np.nan
    _survey(f_data_h5, d_obs)
    _, i_use, T = ig.Pobs_to_datagrid(P_OBS, 0.0, 0.0, f_data_h5, range_data=2, range_xyz=1e5)
    assert i_use[60, 0] == 0 and T[60] == 100
    assert i_use.sum() == N - 1

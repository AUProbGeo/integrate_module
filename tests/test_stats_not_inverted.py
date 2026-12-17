"""integrate_posterior_stats leaves out soundings that were not inverted."""
import h5py
import numpy as np
import pytest

import integrate as ig
from plot_case import ND, build

DONE = [0, 1, 2, 5, 6, 9]
KEYS = ("M1/Mean", "M1/Median", "M1/KL", "M2/Mode", "M2/Entropy", "M2/P", "M2/KL", "N_UNIQUE")


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def with_values():
    with h5py.File("POST.h5", "r") as f:
        return {k: np.where(np.isfinite(f[k][:].reshape(ND, -1)).any(axis=1))[0].tolist() for k in KEYS}


def test_rerun_without_ip_range(capsys):
    build(ip_range=np.array(DONE))
    with h5py.File("POST.h5", "r") as f:
        before = f["M1/Mean"][:]
    ig.integrate_posterior_stats("POST.h5", computeKL=True, showInfo=1)
    assert with_values() == {k: DONE for k in KEYS}
    with h5py.File("POST.h5", "r") as f:
        np.testing.assert_array_equal(f["M1/Mean"][:], before)
    out = capsys.readouterr().out
    assert "6 of 12 data points" in out and "not inverted" in out


def test_full_survey_is_unchanged():
    build()
    ig.integrate_posterior_stats("POST.h5", computeKL=True)
    assert with_values() == {k: list(range(ND)) for k in KEYS}


def test_explicit_ip_range_is_used_as_given():
    build(ip_range=np.array(DONE))
    ig.integrate_posterior_stats("POST.h5", ip_range=[0, 3], computeKL=True)
    assert with_values() == {k: [0, 3] for k in KEYS}


@pytest.mark.parametrize("kw", [dict(i_use_key="i_use_3d"), dict(usePrior=True)])
def test_other_realizations_cover_all_soundings(kw):
    """3D realizations are simulated everywhere, and prior statistics need no posterior."""
    build(ip_range=np.array(DONE))
    with h5py.File("POST.h5", "a") as f:
        f["i_use_3d"] = f["i_use"][:]
    ig.integrate_posterior_stats("POST.h5", computeKL=True, **kw)
    assert with_values() == {k: list(range(ND)) for k in KEYS}


def test_post_file_without_T_and_EV():
    build()
    with h5py.File("POST.h5", "a") as f:
        del f["T"], f["EV"]
    ig.integrate_posterior_stats("POST.h5", computeKL=True)
    assert with_values() == {k: list(range(ND)) for k in KEYS}

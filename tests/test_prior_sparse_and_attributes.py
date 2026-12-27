"""/M2 (sparse layers) of the prior generators, ig.prior_set and ig.entropy."""
import h5py
import numpy as np
import pytest

import integrate as ig


def _layered(sparse, nlay, z):
    """Resistivity at depths z from one row of /M2: nlay-1 interfaces, then nlay values."""
    n = int(nlay)
    assert np.isfinite(sparse[:2 * n - 1]).all() and np.isnan(sparse[2 * n - 1:]).all()
    return sparse[n - 1:2 * n - 1][np.searchsorted(sparse[:n - 1], z, side="right")]


@pytest.mark.parametrize("z1", [0, 5])
@pytest.mark.parametrize("reg", ["L2", "L1", "MGS"])
def test_sparse_model_describes_the_gridded_model(tmp_path, reg, z1):
    np.random.seed(0)
    f_prior = ig.prior_model_smooth(N=50, regularization=reg, nlayers=5, z1=z1, z_max=90, dz=1,
                                    f_prior_h5=str(tmp_path / "PRIOR.h5"), showInfo=-1)
    with h5py.File(f_prior, "r") as f:
        z, M1, M2, M3 = f["M1"].attrs["x"][:], f["M1"][:], f["M2"][:], f["M3"][:, 0]
    for m1, m2, n in zip(M1, M2, M3):
        # float32 depths: compare halfway between the grid nodes' interfaces
        np.testing.assert_allclose(_layered(m2, n, z.astype(np.float32)), m1, rtol=1e-6)


@pytest.mark.parametrize("nclass", [3, 4])
def test_prior_set_cmap_array(tmp_path, nclass):
    f_prior = str(tmp_path / "PRIOR.h5")
    ig.save_prior_model(f_prior, np.ones((5, 2), dtype=int), im=1, is_discrete=1, showInfo=-1)
    cmap = np.random.default_rng(0).random((4, nclass))
    ig.prior_set(f_prior, im=1, cmap=cmap)
    with h5py.File(f_prior, "r") as f:
        np.testing.assert_array_equal(f["M1"].attrs["cmap"], cmap)
    if nclass != 4:
        ig.prior_set(f_prior, im=1, cmap=cmap.T)
        with h5py.File(f_prior, "r") as f:
            np.testing.assert_array_equal(f["M1"].attrs["cmap"], cmap)
    with pytest.raises(ValueError, match="cmap"):
        ig.prior_set(f_prior, im=1, cmap=np.ones((3, 5)))


def test_entropy_of_certain_and_missing():
    H = ig.entropy(np.array([[1.0, 0.0], [0.5, 0.5], [np.nan, 0.5]]))
    np.testing.assert_allclose(H, [0, 1, np.nan], atol=1e-15)

"""Copying and merging HDF5 files: no input is destroyed, no sounding misplaced."""
import os

import h5py
import numpy as np
import pytest

import integrate as ig


def _prior(f_prior_h5, n=10, offset=0):
    M = np.arange(n * 4, dtype=float).reshape(n, 4) + offset
    ig.save_prior_model(f_prior_h5, M, im=1, showInfo=-1)
    ig.save_prior_data(f_prior_h5, M[:, :2], id=1, showInfo=-1)
    return M


@pytest.mark.parametrize("call", [
    lambda f: ig.copy_hdf5_file(f, f),
    lambda f: ig.copy_prior(f, f, idx=np.arange(5)),
    lambda f: ig.filter_prior(f, index_use=np.arange(5), f_prior_out_h5=f),
    lambda f: ig.merge_prior([f, f], f),
    lambda f: ig.copy_hdf5_file(f, os.path.join(os.path.dirname(f), ".", os.path.basename(f))),
], ids=["copy_hdf5_file", "copy_prior", "filter_prior", "merge_prior", "other_spelling"])
def test_output_equal_to_input_raises_and_keeps_file(tmp_path, call):
    f_prior_h5 = str(tmp_path / "PRIOR.h5")
    M = _prior(f_prior_h5)
    with pytest.raises(ValueError, match="input file"):
        call(f_prior_h5)
    with h5py.File(f_prior_h5, "r") as f:
        np.testing.assert_array_equal(f["M1"][:], M)


def test_filter_prior_in_place_still_works(tmp_path):
    f_prior_h5 = str(tmp_path / "PRIOR.h5")
    M = _prior(f_prior_h5)
    ig.filter_prior(f_prior_h5, index_use=np.arange(5), makeCopy=False)
    with h5py.File(f_prior_h5, "r") as f:
        np.testing.assert_array_equal(f["M1"][:], M[:5])

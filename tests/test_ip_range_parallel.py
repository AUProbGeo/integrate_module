"""Parallel numpy backend: only the soundings in ip_range are inverted."""
import subprocess
import sys

import pytest

# In a subprocess: forking is not safe once another test has started JAX.
CODE = """
import h5py, numpy as np
import integrate as ig
ig.save_prior_model('PRIOR.h5', np.arange(500, dtype=float)[:, None], im=1, showInfo=-1)
ig.save_prior_data('PRIOR.h5', np.random.default_rng(0).normal(0, 1, (500, 2)), id=1, showInfo=-1)
ig.save_data_gaussian(np.zeros((25, 2)), D_std=np.ones((25, 2)), f_data_h5='DATA.h5', showInfo=-1)
ig.integrate_rejection('PRIOR.h5', 'DATA.h5', f_post_h5='POST.h5', nr=20, ip_range=%s, Ncpu=8, Nchunks=%d,
                       parallel=True, backend='numpy', showInfo=-1, updatePostStat=False)
with h5py.File('POST.h5', 'r') as f:
    done = np.where(np.isfinite(f['T'][:]))[0].tolist()
assert done == [3, 4], 'inverted %%s' %% done
"""


@pytest.mark.parametrize("ip_range,Nchunks", [
    ("np.array([3, 4])", 0), ("np.array([3, 4])", 8), ("[3, 4]", 0), ("range(3, 5)", 0), ("(3, 4)", 0)])
def test_fewer_soundings_than_chunks(tmp_path, ip_range, Nchunks):
    r = subprocess.run([sys.executable, "-c", CODE % (ip_range, Nchunks)], cwd=tmp_path,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]

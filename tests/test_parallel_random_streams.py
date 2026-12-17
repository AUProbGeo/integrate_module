"""Parallel workers of the numpy backend must not share random numbers."""
import subprocess
import sys

# In a subprocess: forking is not safe once another test has started JAX.
CODE = """
import sys
import h5py, numpy as np
import integrate as ig
N, n = 5000, 24
ig.save_prior_model('PRIOR.h5', np.arange(N, dtype=float)[:, None], im=1, showInfo=-1)
ig.save_prior_data('PRIOR.h5', np.random.default_rng(0).normal(0, 1, (N, 2)), id=1, showInfo=-1)
# identical data: soundings differ only by their random numbers
ig.save_data_gaussian(np.zeros((n, 2)), D_std=np.ones((n, 2)), f_data_h5='DATA.h5', showInfo=-1)
out = []
for seed in (1, 1, 2):
    np.random.seed(seed)
    ig.integrate_rejection('PRIOR.h5', 'DATA.h5', f_post_h5='POST.h5', nr=50, Ncpu=4, parallel=True,
                           backend='numpy', showInfo=-1, updatePostStat=False)
    with h5py.File('POST.h5', 'r') as f:
        out.append(f['i_use'][:])
assert len(np.unique(out[0], axis=0)) == n, 'soundings share realizations: %d distinct of %d' % (
    len(np.unique(out[0], axis=0)), n)
assert np.array_equal(out[0], out[1]), 'np.random.seed does not give reproducible results'
assert not np.array_equal(out[0], out[2])
"""


def test_chunks_draw_different_random_numbers(tmp_path):
    r = subprocess.run([sys.executable, "-c", CODE], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]

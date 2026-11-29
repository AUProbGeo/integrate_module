"""HDF5 storage settings: compression and floating point precision of
PRIOR / PRIOR_DATA / POST / DATA files (``get_hdf5_settings``,
``write_hdf5_dataset``, ``hdf5_file_type``, ``hdf5_compress``), and their
environment variables ``INTEGRATE_H5_COMPRESSION``,
``INTEGRATE_H5_COMPRESSION_OPTS`` and ``INTEGRATE_H5_FLOAT_BITS``."""
import os

import h5py
import numpy as np
import pytest

import integrate as ig

ENV = ('INTEGRATE_H5_COMPRESSION', 'INTEGRATE_H5_COMPRESSION_OPTS', 'INTEGRATE_H5_FLOAT_BITS')


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)


def _info(f_h5, key):
    with h5py.File(f_h5, 'r') as f:
        d = f[key]
        return d.dtype, d.compression, d.compression_opts, d[...]


def _raw_file(f_h5, kind, N=2000, rng=None):
    """Write a file the old way: uncompressed float64/int64."""
    rng = np.random.default_rng(0) if rng is None else rng
    with h5py.File(f_h5, 'w') as f:
        f.attrs['note'] = 'root attribute'
        if kind in ('PRIOR', 'PRIOR_DATA'):
            f['M1'] = 10 ** rng.uniform(0, 3, (N, 30))
            f['M1'].attrs['x'] = np.arange(30)
            f['M1'].attrs['is_discrete'] = 0
            f['M2'] = rng.integers(1, 4, (N, 30)).astype(np.int64)
            f['M2'].attrs['is_discrete'] = 1
        if kind == 'PRIOR_DATA':
            f['D1'] = 10 ** rng.uniform(-12, -6, (N, 20))   # linear dB/dt
            f['D2'] = rng.uniform(-12, -6, (N, 20))         # log10 data
            f['D1'].attrs['method'] = 'test'
        if kind == 'POST':
            f['i_use'] = rng.integers(0, 10 ** 6, (N, 100)).astype(np.int64)
            f['T'] = rng.uniform(1, 10, N)
            f['EV'] = rng.uniform(-5000, -10, N) + 1e-7
            f['M1/Mean'] = 10 ** rng.uniform(0, 3, (N, 30))
            f['M1'].attrs['name'] = 'group attribute'
        if kind == 'DATA':
            f['UTMX'] = 500000.123 + rng.uniform(0, 1e4, (N, 1))
            f['UTMY'] = 6200000.456 + rng.uniform(0, 1e4, (N, 1))
            f['D1/d_obs'] = 10 ** rng.uniform(-12, -6, (N, 20))
            f['D1/d_std'] = 0.03 * f['D1/d_obs'][...]
    return f_h5


# --- settings and environment variables ------------------------------------

def test_settings_defaults():
    assert ig.get_hdf5_settings() == ('gzip', 1, 32)


def test_settings_env_and_argument_precedence(monkeypatch):
    monkeypatch.setenv('INTEGRATE_H5_COMPRESSION_OPTS', '9')
    monkeypatch.setenv('INTEGRATE_H5_FLOAT_BITS', '16')
    assert ig.get_hdf5_settings() == ('gzip', 9, 16)
    assert ig.get_hdf5_settings(compression_opts=4, float_bits=64) == ('gzip', 4, 64)
    monkeypatch.setenv('INTEGRATE_H5_COMPRESSION', 'none')
    assert ig.get_hdf5_settings()[:2] == (None, None)
    monkeypatch.setenv('INTEGRATE_H5_COMPRESSION', 'lzf')
    assert ig.get_hdf5_settings()[:2] == ('lzf', None)
    assert ig.get_hdf5_settings(compression=False)[:2] == (None, None)


@pytest.mark.parametrize('kw', [dict(compression='zip'), dict(compression_opts=10),
                                dict(float_bits=8)])
def test_settings_invalid(kw):
    with pytest.raises(ValueError):
        ig.get_hdf5_settings(**kw)


# --- writers ---------------------------------------------------------------

def test_save_prior_default_float32_gzip(tmp_path):
    f = str(tmp_path / 'prior.h5')
    M = np.random.default_rng(1).uniform(1, 100, (100, 5))
    ig.save_prior_model(f, M, im=1)
    ig.save_prior_model(f, np.arange(100, dtype=np.int64), im=2)
    ig.save_prior_data(f, M * 1e-9, id=1)
    for key, dtype in (('M1', 'f4'), ('M2', 'i4'), ('D1', 'f4')):
        dt, comp, opts, _ = _info(f, key)
        assert dt == np.dtype(dtype) and comp == 'gzip' and opts == 1


def test_save_prior_data_env_float16(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('INTEGRATE_H5_FLOAT_BITS', '16')
    monkeypatch.setenv('INTEGRATE_H5_COMPRESSION_OPTS', '9')
    f = str(tmp_path / 'prior.h5')
    d_log = np.random.default_rng(2).uniform(-12, -6, (100, 10))
    ig.save_prior_data(f, d_log, id=1)
    dt, comp, opts, D = _info(f, 'D1')
    assert dt == np.float16 and opts == 9
    np.testing.assert_allclose(D, d_log, rtol=1e-3)
    # linear dB/dt data underflows float16: falls back to float32 with a warning
    ig.save_prior_data(f, 10 ** d_log, id=2)
    assert _info(f, 'D2')[0] == np.float32
    assert 'does not fit in float16' in capsys.readouterr().out


def test_write_dataset_keeps_precision_of_coordinates_and_ev(tmp_path):
    f = str(tmp_path / 'x.h5')
    with h5py.File(f, 'w') as h:
        ig.write_hdf5_dataset(h, 'UTMX', np.array([500000.123]))
        ig.write_hdf5_dataset(h, 'EV', np.array([-1234.5678901]))
        ig.write_hdf5_dataset(h, 'M1/Mean', np.array([1.5]))
    assert _info(f, 'UTMX')[0] == np.float64
    assert _info(f, 'EV')[0] == np.float64
    assert _info(f, 'M1/Mean')[0] == np.float32


def test_write_dataset_in_place_does_not_grow_file(tmp_path):
    f = str(tmp_path / 'x.h5')
    a = np.random.default_rng(3).uniform(size=(20000, 10))
    with h5py.File(f, 'w') as h:
        ig.write_hdf5_dataset(h, 'A', a)
    size = os.path.getsize(f)
    for _ in range(3):
        with h5py.File(f, 'a') as h:
            ig.write_hdf5_dataset(h, 'A', a)
    assert os.path.getsize(f) <= size * 1.05


# --- file type -------------------------------------------------------------

@pytest.mark.parametrize('kind', ['PRIOR', 'PRIOR_DATA', 'POST', 'DATA'])
def test_hdf5_file_type(tmp_path, kind):
    f = _raw_file(str(tmp_path / ('%s.h5' % kind)), kind, N=50)
    assert ig.hdf5_file_type(f) == kind


# --- hdf5_compress ---------------------------------------------------------

def test_compress_prior_data_in_place(tmp_path):
    f = _raw_file(str(tmp_path / 'pd.h5'), 'PRIOR_DATA')
    with h5py.File(f, 'r') as h:
        ref = {k: h[k][...] for k in ('M1', 'M2', 'D1', 'D2')}
    size0 = os.path.getsize(f)
    assert ig.hdf5_compress(f, showInfo=0) == f
    assert os.path.getsize(f) < size0 / 2
    assert not os.path.exists(f + '.compress_tmp')
    with h5py.File(f, 'r') as h:
        assert h.attrs['note'] == 'root attribute'
        assert h['D1'].attrs['method'] == 'test'
        assert h['M1'].attrs['is_discrete'] == 0
        assert h['M1'].dtype == np.float32 and h['M1'].compression == 'gzip'
        assert h['M2'].dtype == np.int32
        np.testing.assert_array_equal(h['M2'][...], ref['M2'])
        for k in ('M1', 'D1', 'D2'):
            np.testing.assert_allclose(h[k][...], ref[k], rtol=1e-7)


def test_compress_stronger_and_float16(tmp_path):
    f = _raw_file(str(tmp_path / 'pd.h5'), 'PRIOR_DATA')
    f1 = ig.hdf5_compress(f, str(tmp_path / 'pd_1.h5'), showInfo=0)
    f16 = ig.hdf5_compress(f, str(tmp_path / 'pd_16.h5'), compression_opts=9,
                           float_bits=16, showInfo=0)
    assert os.path.getsize(f16) < os.path.getsize(f1)
    assert _info(f16, 'D1')[0] == np.float32   # linear data: does not fit float16
    dt, _, opts, D2 = _info(f16, 'D2')
    assert dt == np.float16 and opts == 9
    assert _info(f16, 'M1')[0] == np.float16


def test_compress_post_keeps_indices_and_ev(tmp_path):
    f = _raw_file(str(tmp_path / 'post.h5'), 'POST')
    with h5py.File(f, 'r') as h:
        i_use, EV = h['i_use'][...], h['EV'][...]
    ig.hdf5_compress(f, showInfo=0)
    with h5py.File(f, 'r') as h:
        assert h['i_use'].dtype == np.int32
        np.testing.assert_array_equal(h['i_use'][...], i_use)
        assert h['EV'].dtype == np.float64
        np.testing.assert_array_equal(h['EV'][...], EV)
        assert h['M1/Mean'].dtype == np.float32
        assert h['M1'].attrs['name'] == 'group attribute'


def test_compress_and_copy_data_keep_float64(tmp_path):
    f = _raw_file(str(tmp_path / 'data.h5'), 'DATA')
    with h5py.File(f, 'r') as h:
        utmy, d_obs = h['UTMY'][...], h['D1/d_obs'][...]
    f_copy = ig.copy_hdf5_file(f, str(tmp_path / 'data_copy.h5'))
    ig.hdf5_compress(f, float_bits=16, showInfo=0)
    for fi in (f, f_copy):
        with h5py.File(fi, 'r') as h:
            np.testing.assert_array_equal(h['UTMY'][...], utmy)
            np.testing.assert_array_equal(h['D1/d_obs'][...], d_obs)
    assert _info(f, 'D1/d_obs')[1] == 'gzip'


def test_compress_unknown_type_raises(tmp_path):
    f = str(tmp_path / 'other.h5')
    with h5py.File(f, 'w') as h:
        h['stuff'] = np.arange(10.0)
    with pytest.raises(ValueError):
        ig.hdf5_compress(f, showInfo=0)
    ig.hdf5_compress(f, file_type='PRIOR', showInfo=0)
    assert _info(f, 'stuff')[0] == np.float32


# --- merge_prior -----------------------------------------------------------

def test_merge_prior_is_compressed_float32(tmp_path):
    files = [_raw_file(str(tmp_path / ('p%d.h5' % i)), 'PRIOR_DATA', N=300,
                       rng=np.random.default_rng(i)) for i in range(2)]
    f = ig.merge_prior(files, str(tmp_path / 'merged.h5'))
    for key in ('M1', 'D1', 'D2'):
        dt, comp, _, _ = _info(f, key)
        assert dt == np.float32 and comp == 'gzip'
    assert _info(f, 'M3')[0] == np.int32


def test_prior_data_identity_uses_save_prior_data(tmp_path):
    f = str(tmp_path / 'prior.h5')
    ig.save_prior_model(f, np.random.default_rng(4).uniform(1, 100, (200, 5)), im=1)
    f_out, id = ig.prior_data_identity(f, id=1, im=1)
    dt, comp, _, D = _info(f_out, 'D%d' % id)
    assert dt == np.float32 and comp == 'gzip'
    assert _info(f_out, 'D%d' % id)[3].shape == (200, 5)
    with h5py.File(f_out, 'r') as h:
        assert h['D%d' % id].attrs['description'] == 'Identity of /M1'

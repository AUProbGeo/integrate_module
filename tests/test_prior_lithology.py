"""Lithological layered prior, ``ig.prior_model_layered_lithology``: the GeoPrior1D
Excel file it writes, the layout of the prior file (M1 resistivity, M2 lithology,
M3 water level, M4 number of layers) and the lithology-resistivity relations."""
import os

import h5py
import numpy as np
import pandas as pd
import pytest

import integrate as ig
from geoprior1d import extract_prior_info


def _prior(tmp_path, name='prior.h5', **kw):
    kw.setdefault('N', 300)
    kw.setdefault('n_processes', 0)
    kw.setdefault('seed', 1)
    kw.setdefault('showInfo', -1)
    return ig.prior_model_layered_lithology(f_prior_h5=str(tmp_path / name), **kw)


@pytest.mark.parametrize('lith_prior, names', [
    ('sand_clay', ['Meltwater sand', 'Clay till']),
    ('sand_clay_paleogene', ['Meltwater sand', 'Clay till', 'Paleogene clay']),
    ('sand_clay_chalk', ['Meltwater sand', 'Clay till', 'Chalk']),
    ('sand_clay_paleogene_chalk', ['Meltwater sand', 'Clay till', 'Paleogene clay', 'Chalk']),
])
def test_presets_layout(tmp_path, lith_prior, names):
    f = _prior(tmp_path, lith_prior=lith_prior, z_max=60)
    with h5py.File(f, 'r') as h:
        assert sorted(k for k in h if k[0] == 'M') == ['M1', 'M2', 'M3', 'M4']
        assert h['M1'].shape == (300, 60) and h['M2'].shape == (300, 60)
        assert h['M3'].shape == (300, 1) and h['M4'].shape == (300, 1)
        assert h['M1'].attrs['is_discrete'] == 0 and h['M2'].attrs['is_discrete'] == 1
        assert [n.decode() for n in h['M2'].attrs['class_name']] == names
        assert set(np.unique(h['M2'][:])) <= set(range(1, len(names) + 1))
        assert np.all(h['M3'][:] == 0)
        assert np.all(h['M1'][:] > 0)
        assert h['M4'][:].min() >= 1
    # the GeoPrior1D Excel file is kept next to the prior file
    info, _ = extract_prior_info(f[:-3] + '.xlsx')
    assert info['Classes']['names'] == names


def test_sand_clay_number_of_layers(tmp_path):
    f = _prior(tmp_path, lith_prior='sand_clay', NLAY_min=2, NLAY_max=4)
    with h5py.File(f, 'r') as h:
        nlay = h['M4'][:, 0]
    assert set(np.unique(nlay)) == {2, 3, 4}


def test_layer_count_matches_resistivity_changes(tmp_path):
    f = _prior(tmp_path, lith_prior='sand_clay_paleogene_chalk')
    with h5py.File(f, 'r') as h:
        rho, nlay = h['M1'][:], h['M4'][:, 0]
    assert np.array_equal(nlay, 1 + np.count_nonzero(np.diff(rho, axis=1), axis=1))


def test_res_model_medians(tmp_path):
    f = _prior(tmp_path, lith_prior='sand_clay_chalk', res_model='barfod2016_west_jutland', N=2000)
    model = ig.lithology_resistivity_models('barfod2016_west_jutland', showInfo=0)
    with h5py.File(f, 'r') as h:
        rho, lith = h['M1'][:], h['M2'][:]
    for cid, c in enumerate(['meltwater_sand', 'clay_till', 'chalk'], start=1):
        med = np.median(rho[lith == cid])
        assert abs(np.log10(med / model[c][0])) < 0.1


def test_res_model_dict_overrides(tmp_path):
    f_xlsx = str(tmp_path / 'p.xlsx')
    ig.prior_lithology_xlsx(f_xlsx, lith_prior='sand_clay', res_model={'clay_till': (12, 2)})
    T = pd.read_excel(f_xlsx, sheet_name='Resistivity')
    assert list(T['Resistivity']) == [90, 12]
    assert list(T['Resistivity uncertainty']) == [pytest.approx(4.9), 2]


def test_res_model_dict_base(tmp_path):
    f_xlsx = str(tmp_path / 'p.xlsx')
    ig.prior_lithology_xlsx(f_xlsx, lith_prior='sand_clay',
                            res_model={'base': 'barfod2016_east_jutland', 'meltwater_sand': (150, 10)})
    T = pd.read_excel(f_xlsx, sheet_name='Resistivity')
    assert list(T['Resistivity']) == [150, 32]
    assert list(T['Resistivity uncertainty']) == [10, pytest.approx(3.2)]
    with pytest.raises(ValueError):
        ig.prior_lithology_xlsx(f_xlsx, res_model={'base': 'nowhere'})


def test_water_table(tmp_path):
    f = _prior(tmp_path, lith_prior='sand_clay',
               res_model={'meltwater_sand': (90, 4.9, 1000, 3)}, water_table=(2, 8))
    with h5py.File(f, 'r') as h:
        w = h['M3'][:, 0]
    assert w.min() >= 2 and w.max() <= 8 and w.std() > 0
    T = pd.read_excel(f[:-3] + '.xlsx', sheet_name='Resistivity')
    assert list(T['Unsaturated resistivity']) == [1000, 30]


def test_custom_units(tmp_path):
    units = [dict(classes=['clay_till'], NLAY_min=1, NLAY_max=1, THK_min=5, THK_max=10),
             dict(classes=['chalk'])]
    f = _prior(tmp_path, lith_prior=units)
    with h5py.File(f, 'r') as h:
        lith = h['M2'][:]
        assert [n.decode() for n in h['M2'].attrs['class_name']] == ['Clay till', 'Chalk']
        assert np.all(h['M4'][:] == 2)
    assert np.all(lith[:, 0] == 1) and np.all(lith[:, -1] == 2)


def test_seed_is_reproducible(tmp_path):
    a = _prior(tmp_path, 'a.h5', seed=5)
    b = _prior(tmp_path, 'b.h5', seed=5)
    with h5py.File(a, 'r') as ha, h5py.File(b, 'r') as hb:
        assert np.array_equal(ha['M1'][:], hb['M1'][:])


def test_timing_attributes(tmp_path):
    f = _prior(tmp_path)
    with h5py.File(f, 'r') as h:
        calls = {str(h[k].attrs['compute_call']) for k in ('M1', 'M2', 'M3', 'M4')}
    assert len(calls) == 1 and calls.pop().startswith('prior_model_layered_lithology@')


@pytest.mark.parametrize('bad', [
    dict(lith_prior='gravel_only'),
    dict(res_model='nowhere'),
    dict(res_model={'gravel': (100, 2)}),
    dict(res_model={'chalk': (100, 0.5)}),
    dict(P_sand=1.5),
])
def test_bad_input_raises(tmp_path, bad):
    with pytest.raises(ValueError):
        _prior(tmp_path, N=10, **bad)


def test_storage_settings_reach_all_models(tmp_path):
    f_h5 = _prior(tmp_path, name='prior_no_extension', compression='gzip', compression_opts=4)
    assert os.path.isfile(f_h5) and not list(tmp_path.glob('*.tmp.h5'))
    with h5py.File(f_h5, 'r') as f:
        for key in ('M1', 'M2', 'M3', 'M4'):
            assert (f[key].compression, f[key].compression_opts) == ('gzip', 4), key
        assert {'name', 'x', 'class_id', 'class_name', 'cmap'} <= set(f['M2'].attrs)
        assert 'Class table' in f.attrs

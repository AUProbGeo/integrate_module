"""
Lithological layered prior models.

``prior_model_layered_lithology`` builds a layered prior where each layer is a
lithology (meltwater sand, clay till, Paleogene clay, chalk) and the
resistivity of each layer is drawn from a lithology-resistivity relation.

The prior is described in an Excel file in the GeoPrior1D format
(https://github.com/GEUSjesper/geoprior1d), and the realizations are generated
with ``geoprior1d``. The Excel file is kept next to the prior file, so the
prior can be opened and edited in the GeoPrior1D app.

Sources of the lithology-resistivity relations
-----------------------------------------------
Barfod, A.A.S., Møller, I., Christiansen, A.V., 2016. Compiling a national
resistivity atlas of Denmark based on airborne and ground-based transient
electromagnetic data. Journal of Applied Geophysics 134, 199-209.

    Meltwater sand/gravel and clay till. Fig. 8b (one 10x10 km cell): sand
    median 90 Ohm-m, IQR(log10) 0.31; clay till median 30 Ohm-m, IQR 0.23.
    Regional medians (text, Figs. 9-10): sand W/N Jutland ~100-500, Funen and
    Zealand ~35-125; clay till W Jutland ~35-250, E Jutland ~20-50,
    Zealand ~40-125 Ohm-m.

Poulsen, L.H., Wittrup, C., Klitten, K., Larsen, F., 2006. Saltvandsgrænsen
i kalkmagasinerne i Nordøstsjælland, delrapport 3. GEUS Rapport 2006/18.

    Chalk. Danian limestone 100-200 Ohm-m in the TEM models, 67-100 Ohm-m in
    borehole logs; writing chalk with fresh pore water ~60 Ohm-m, < 40 Ohm-m
    when the pore water becomes saline.

Paleogene clay: 5 Ohm-m, uncertainty factor 2, as in the GeoPrior1D example
``daugaard_standard.xlsx``.
"""

import multiprocessing
import os

import numpy as np

from integrate.integrate import _timed_prior_model, _report_progress, _resistivity_clim_cmap


def _iqr_to_factor(iqr_log10):
    """GeoPrior1D resistivity uncertainty factor F from a log10 interquartile range.

    GeoPrior1D draws log10(rho) ~ N(log10(rho_0), sigma) with
    sigma = log10(F)/3. For a normal distribution IQR = 1.349 sigma, so
    F = 10**(3 IQR / 1.349).
    """
    return 10 ** (3 * iqr_log10 / 1.349)


# Lithology classes: label, thickness range of a single layer [m], RGB colour.
_LITH_CLASSES = {
    'meltwater_sand': dict(label='Meltwater sand', min_thick=1, max_thick=50, rgb='255,100,0'),
    'clay_till': dict(label='Clay till', min_thick=1, max_thick=50, rgb='200,175,0'),
    'paleogene_clay': dict(label='Paleogene clay', min_thick=1, max_thick=200, rgb='81,255,255'),
    'chalk': dict(label='Chalk', min_thick=1, max_thick=500, rgb='153,204,102'),
}

_F_SAND = round(_iqr_to_factor(0.31), 1)   # 4.9, Barfod et al. (2016), Fig. 8b
_F_TILL = round(_iqr_to_factor(0.23), 1)   # 3.2, Barfod et al. (2016), Fig. 8b
_PALEOGENE_CLAY = (5.0, 2.0)               # daugaard_standard.xlsx
_CHALK = (100.0, 3.0)                      # GEUS 2006/18: +-2 sigma covers ~48-208 Ohm-m

# Lithology-resistivity relations: class -> (median resistivity [Ohm-m], uncertainty factor).
# The regional variants move the median to the geometric centre of the regional
# range and keep the within-cell factors from Fig. 8b.
_RES_MODELS = {
    'barfod2016': {
        'meltwater_sand': (90.0, _F_SAND),
        'clay_till': (30.0, _F_TILL),
        'paleogene_clay': _PALEOGENE_CLAY,
        'chalk': _CHALK,
    },
    'barfod2016_west_jutland': {
        'meltwater_sand': (224.0, _F_SAND),   # ~100-500
        'clay_till': (94.0, _F_TILL),         # ~35-250
        'paleogene_clay': _PALEOGENE_CLAY,
        'chalk': _CHALK,
    },
    'barfod2016_east_jutland': {
        'meltwater_sand': (90.0, _F_SAND),    # no regional value given, Fig. 8b
        'clay_till': (32.0, _F_TILL),         # ~20-50
        'paleogene_clay': _PALEOGENE_CLAY,
        'chalk': _CHALK,
    },
    'barfod2016_islands': {
        'meltwater_sand': (66.0, _F_SAND),    # Funen and Zealand, ~35-125
        'clay_till': (71.0, _F_TILL),         # Zealand, ~40-125
        'paleogene_clay': _PALEOGENE_CLAY,
        'chalk': _CHALK,
    },
}

_LITH_PRIORS = ('sand_clay', 'sand_clay_paleogene', 'sand_clay_chalk', 'sand_clay_paleogene_chalk')


def lithology_resistivity_models(res_model=None, showInfo=1):
    """
    Return the built-in lithology-resistivity relations.

    Parameters
    ----------
    res_model : str or dict, optional
        Name of one relation, or a dict as for
        :func:`prior_model_layered_lithology`. If None (default), all
        relations are returned.
    showInfo : int, optional
        If > 0, print the relations as a table. Default is 1.

    Returns
    -------
    dict
        ``{name: {class: (median resistivity [Ohm-m], uncertainty factor)}}``,
        or ``{class: (...)}`` when ``res_model`` is given. The uncertainty
        factor F is the GeoPrior1D convention: log10(F) is three standard
        deviations of log10(resistivity).
    """
    if res_model is None:
        models = {k: dict(v) for k, v in _RES_MODELS.items()}
    else:
        name = res_model if isinstance(res_model, str) else 'custom'
        models = {name: _resolve_res_model(res_model)}
    if showInfo > 0:
        for name, model in models.items():
            print(name)
            for c, val in model.items():
                rho, F = val[0], val[1]
                s = np.log10(F) / 3
                print('  %-16s %7.1f Ohm-m  F=%.1f  (+-2 std: %.1f-%.1f Ohm-m)'
                      % (c, rho, F, rho * 10 ** (-2 * s), rho * 10 ** (2 * s)))
    if res_model is None:
        return models
    return models[name]


def _resolve_res_model(res_model):
    """Return ``{class: (rho, F[, rho_unsat, F_unsat])}`` for a preset name or a dict."""
    if isinstance(res_model, dict):
        res_model = dict(res_model)
        base = res_model.pop('base', 'barfod2016')
        if base not in _RES_MODELS:
            raise ValueError("res_model['base'] must be one of %s, got %r" % (list(_RES_MODELS), base))
        model = dict(_RES_MODELS[base])
        for c, val in res_model.items():
            if c not in _LITH_CLASSES:
                raise ValueError("res_model: unknown lithology %r, use one of %s"
                                 % (c, list(_LITH_CLASSES)))
            if len(val) not in (2, 4):
                raise ValueError("res_model[%r] must be (rho, F) or (rho, F, rho_unsat, F_unsat)" % c)
            model[c] = tuple(float(v) for v in val)
        for c, val in model.items():
            if val[0] <= 0 or val[1] <= 1 or (len(val) == 4 and (val[2] <= 0 or val[3] <= 1)):
                raise ValueError('res_model[%r]: need rho > 0 and uncertainty factor > 1, got %s'
                                 % (c, val))
        return model
    if res_model not in _RES_MODELS:
        raise ValueError("res_model must be one of %s or a dict, got %r"
                         % (list(_RES_MODELS), res_model))
    return dict(_RES_MODELS[res_model])


def _lith_units(lith_prior, z_max, NLAY_min, NLAY_max, THK_top_min, THK_top_max, P_sand,
                THK_paleogene_min, THK_paleogene_max, P_paleogene):
    """List of units, top to bottom, for a preset name (or a user list of units)."""
    if not isinstance(lith_prior, str):
        units = [dict(u) for u in lith_prior]
        if len(units) < 1:
            raise ValueError('lith_prior: give at least one unit')
        return units
    if lith_prior not in _LITH_PRIORS:
        raise ValueError("lith_prior must be one of %s or a list of units, got %r"
                         % (list(_LITH_PRIORS), lith_prior))
    if not 0 <= P_sand <= 1:
        raise ValueError('P_sand must be in [0, 1], got %g' % P_sand)

    quaternary = dict(classes=['meltwater_sand', 'clay_till'], prob=[P_sand, 1 - P_sand],
                      NLAY_min=NLAY_min, NLAY_max=NLAY_max,
                      THK_min=THK_top_min, THK_max=THK_top_max)
    if lith_prior == 'sand_clay':
        # The sand/clay unit fills the whole model. GeoPrior1D always ends with
        # a single-layer unit that fills the rest, so put it below z_max.
        quaternary['THK_min'] = quaternary['THK_max'] = z_max + 1
        return [quaternary, dict(classes=['meltwater_sand', 'clay_till'], prob=[P_sand, 1 - P_sand])]
    if lith_prior == 'sand_clay_paleogene':
        return [quaternary, dict(classes=['paleogene_clay'])]
    if lith_prior == 'sand_clay_chalk':
        return [quaternary, dict(classes=['chalk'])]
    # sand_clay_paleogene_chalk
    return [quaternary,
            dict(classes=['paleogene_clay'], NLAY_min=1, NLAY_max=1,
                 THK_min=THK_paleogene_min, THK_max=THK_paleogene_max, frequency=P_paleogene),
            dict(classes=['chalk'])]


def prior_lithology_xlsx(f_xlsx, lith_prior='sand_clay_paleogene', res_model='barfod2016',
                         z_max=90, NLAY_min=2, NLAY_max=6,
                         THK_top_min=10, THK_top_max=60, P_sand=0.5,
                         THK_paleogene_min=10, THK_paleogene_max=40, P_paleogene=0.5,
                         water_table=None, showInfo=0):
    """
    Write a lithological prior to an Excel file in the GeoPrior1D format.

    The file can be used directly with ``geoprior1d``, or opened and edited in
    the GeoPrior1D app. See :func:`prior_model_layered_lithology` for the
    parameters.

    Returns
    -------
    str
        Path of the Excel file.
    """
    import pandas as pd

    res = _resolve_res_model(res_model)
    units = _lith_units(lith_prior, z_max, NLAY_min, NLAY_max, THK_top_min, THK_top_max,
                        P_sand, THK_paleogene_min, THK_paleogene_max, P_paleogene)

    # Only the lithologies used by the units are written, in library order,
    # so the class ids in /M2 run 1..n.
    used = [c for c in _LITH_CLASSES if any(c in u['classes'] for u in units)]
    for u in units:
        for c in u['classes']:
            if c not in _LITH_CLASSES:
                raise ValueError("Unknown lithology %r, use one of %s" % (c, list(_LITH_CLASSES)))
    class_id = {c: i + 1 for i, c in enumerate(used)}

    geo1 = pd.DataFrame({
        'Class': [_LITH_CLASSES[c]['label'] for c in used],
        'Min thickness': [_LITH_CLASSES[c]['min_thick'] for c in used],
        'Max thickness': [_LITH_CLASSES[c]['max_thick'] for c in used],
        'RGB color': [_LITH_CLASSES[c]['rgb'] for c in used],
    })

    rows = []
    for i, u in enumerate(units):
        prob = u.get('prob', None)
        if prob is None or len(u['classes']) == 1:
            prob_str = '1'
        else:
            prob = np.asarray(prob, dtype=float)
            if len(prob) != len(u['classes']) or prob.sum() <= 0:
                raise ValueError('Unit %d: give one probability per class' % (i + 1))
            prob_str = ','.join('%g' % p for p in prob / prob.sum())
        nmin = int(u.get('NLAY_min', 1))
        nmax = int(max(u.get('NLAY_max', nmin), nmin))
        if nmin < 1:
            raise ValueError('Unit %d: NLAY_min must be at least 1' % (i + 1))
        tmin = float(u.get('THK_min', 1))
        tmax = float(max(u.get('THK_max', tmin), tmin))
        rows.append({
            # Stored as text so that GeoPrior1D reads e.g. '1' and '1,2' alike.
            'Classes': ','.join(str(class_id[c]) for c in u['classes']),
            'Probabilities': prob_str,
            'Min no of layers': nmin,
            'Max no of layers': nmax,
            'Min unit thickness': tmin,
            'Max unit thickness': tmax,
            'Frequency': float(u.get('frequency', 1.0)),
            'Repeat': int(u.get('repeat', 1)),
            'Min depth': float(u.get('min_depth', 0)),
        })
    if all(',' not in r['Classes'] for r in rows):
        # geoprior1d (io.py) calls s.split(',') on every 'Classes' cell, and
        # pandas reads an all-integer column as int. Writing the last unit (a
        # single layer, whose class is just drawn) as 'c,c' keeps the column text.
        rows[-1]['Classes'] = rows[-1]['Classes'] + ',' + rows[-1]['Classes']
        rows[-1]['Probabilities'] = '1'
    geo2 = pd.DataFrame(rows)

    res_df = pd.DataFrame({
        'Class': [_LITH_CLASSES[c]['label'] for c in used],
        'Resistivity': [res[c][0] for c in used],
        'Resistivity uncertainty': [res[c][1] for c in used],
    })
    if water_table is not None:
        w_min, w_max = float(water_table[0]), float(water_table[1])
        if not 0 <= w_min <= w_max:
            raise ValueError('water_table must be (min, max) with 0 <= min <= max, got %s'
                             % (water_table,))
        # Without unsaturated values in res_model the saturated values are used.
        res_df['Unsaturated resistivity'] = [res[c][2] if len(res[c]) == 4 else res[c][0] for c in used]
        res_df['Unsaturated resistivity uncertainty'] = [res[c][3] if len(res[c]) == 4 else res[c][1]
                                                         for c in used]

    d = os.path.dirname(os.path.abspath(f_xlsx))
    os.makedirs(d, exist_ok=True)
    with pd.ExcelWriter(f_xlsx, engine='openpyxl') as writer:
        geo1.to_excel(writer, sheet_name='Geology1', index=False)
        geo2.to_excel(writer, sheet_name='Geology2', index=False)
        res_df.to_excel(writer, sheet_name='Resistivity', index=False)
        if water_table is not None:
            pd.DataFrame({'Min depth to water table': [w_min],
                          'Max depth to water table': [w_max]}).to_excel(
                writer, sheet_name='Water table', index=False)

    if showInfo > 0:
        print('prior_lithology_xlsx: wrote %s' % f_xlsx)
        if showInfo > 1:
            print(geo1.to_string(index=False))
            print(geo2.to_string(index=False))
            print(res_df.to_string(index=False))
    return f_xlsx


def _count_layers(ns, ms, ws, z_vec):
    """Number of layers in each realization, counted from resistivity changes with depth.

    Every layer gets its own resistivity draw, so each layer boundary is a
    change in resistivity. The changes at the water table (unsaturated to
    saturated within one layer) are not counted, unless the lithology changes there.
    """
    change = np.diff(ns, axis=1) != 0
    nz = len(z_vec)
    for i_real in np.where(ws > 0)[0]:
        w = ws[i_real]
        # geoprior1d: n[z < w] is unsaturated, and when w lies strictly between
        # z[i] and z[i+1] cell i+1 is a thickness-weighted mean of the two.
        k = np.searchsorted(z_vec, w, side='left')   # first cell with z >= w
        if k == 0 or k >= nz:
            continue
        for j in (k - 1, k) if (z_vec[k] > w and k + 1 < nz) else (k - 1,):
            change[i_real, j] = ms[i_real, j] != ms[i_real, j + 1]
    return 1 + np.count_nonzero(change, axis=1)


@_timed_prior_model
def prior_model_layered_lithology(lith_prior='sand_clay_paleogene', res_model='barfod2016',
                                  dz=1, z_max=90, NLAY_min=2, NLAY_max=6,
                                  THK_top_min=10, THK_top_max=60, P_sand=0.5,
                                  THK_paleogene_min=10, THK_paleogene_max=40, P_paleogene=0.5,
                                  water_table=None, N=100000, n_processes=-1, seed=None,
                                  **kwargs):
    """
    Generate a layered prior model of lithology and resistivity.

    The prior has a Quaternary unit of alternating meltwater sand and clay till
    layers, optionally above Paleogene clay and/or chalk. The resistivity of
    each layer is drawn from a log-normal lithology-resistivity relation, by
    default from the Danish resistivity atlas (Barfod et al., 2016).

    The prior is written to an Excel file in the GeoPrior1D format (see
    :func:`prior_lithology_xlsx`), and the realizations are generated with
    ``geoprior1d`` (https://github.com/GEUSjesper/geoprior1d).

    Parameters
    ----------
    lith_prior : str or list of dict, optional
        The stratigraphy, top to bottom. Options are

        - 'sand_clay': sand and clay till layers down to ``z_max``.
        - 'sand_clay_paleogene': sand/clay over Paleogene clay.
        - 'sand_clay_chalk': sand/clay over chalk.
        - 'sand_clay_paleogene_chalk': sand/clay over Paleogene clay (present
          with probability ``P_paleogene``) over chalk.

        For full control give a list of units, top to bottom. Each unit is a
        dict with ``classes`` (list of lithologies: 'meltwater_sand',
        'clay_till', 'paleogene_clay', 'chalk') and optionally ``prob``,
        ``NLAY_min``, ``NLAY_max``, ``THK_min``, ``THK_max``, ``frequency``,
        ``repeat`` and ``min_depth`` (see the GeoPrior1D manual). The last unit
        is a single layer that fills the rest of the model.
        Default is 'sand_clay_paleogene'.
    res_model : str or dict, optional
        The lithology-resistivity relation. Options are 'barfod2016' (Fig. 8b
        of Barfod et al., 2016), 'barfod2016_west_jutland',
        'barfod2016_east_jutland' and 'barfod2016_islands' (Funen and
        Zealand). A dict ``{lithology: (rho, F)}`` or
        ``{lithology: (rho, F, rho_unsat, F_unsat)}`` replaces values in
        the relation named by the optional key ``'base'`` (default
        'barfod2016'), e.g.
        ``{'base': 'barfod2016_east_jutland', 'meltwater_sand': (150, 10)}``.
        ``rho`` is the median resistivity in Ohm-m and ``F`` the
        GeoPrior1D uncertainty factor (log10(F) is three standard deviations of
        log10(rho)). See :func:`lithology_resistivity_models`.
        Default is 'barfod2016'.
    dz : float, optional
        Depth discretization step. Default is 1.
    z_max : float, optional
        Maximum depth in m. Default is 90.
    NLAY_min : int, optional
        Minimum number of layers in the sand/clay unit. Default is 2.
    NLAY_max : int, optional
        Maximum number of layers in the sand/clay unit. Default is 6.
    THK_top_min : float, optional
        Minimum thickness of the sand/clay unit in m. Not used for
        'sand_clay', where the unit fills the model. Default is 10.
    THK_top_max : float, optional
        Maximum thickness of the sand/clay unit in m. Default is 60.
    P_sand : float, optional
        Probability that a layer in the sand/clay unit is sand. Default is 0.5.
    THK_paleogene_min : float, optional
        Minimum thickness of the Paleogene clay in 'sand_clay_paleogene_chalk'.
        Default is 10.
    THK_paleogene_max : float, optional
        Maximum thickness of the Paleogene clay in 'sand_clay_paleogene_chalk'.
        Default is 40.
    P_paleogene : float, optional
        Probability that the Paleogene clay is present in
        'sand_clay_paleogene_chalk'. Default is 0.5.
    water_table : tuple of float, optional
        (min, max) depth to the water table in m. Above it the unsaturated
        resistivities from ``res_model`` are used (the saturated ones if none
        are given). Default is None: no water table.
    N : int, optional
        Number of prior models to generate. Default is 100000.
    n_processes : int, optional
        Number of processes used by geoprior1d: -1 for all cores, 0 for
        sequential. Default is -1.
    seed : int, optional
        Random seed, for reproducible priors. Default is None.
    f_prior_h5 : str, optional
        Path to the prior model file in HDF5 format. Default is
        'PRIOR_LITH_<lith_prior>_<res_model>_N<N>.h5'.
    f_xlsx : str, optional
        Path to the GeoPrior1D Excel file. Default is f_prior_h5 with the
        extension '.xlsx'.
    showInfo : int, optional
        Level of verbosity for output.

    Returns
    -------
    str
        Filepath of the saved prior model, holding

        - ``/M1``: resistivity (Ohm-m) in ``dz`` thick cells down to ``z_max``.
        - ``/M2``: lithology (discrete), with the class names and colours.
        - ``/M3``: depth to the water table (0 when no water table is used).
        - ``/M4``: number of layers.

    Notes
    -----
    ``/M4`` is counted from the resistivity changes with depth. Without a water
    table it is exact. With a water table, a boundary between two layers of the
    same lithology inside the water-table cell is missed, so a few percent of
    the realizations are counted one layer short.

    The layout differs from :func:`prior_model_layered`, where ``/M2`` holds the
    sparse depth-resistivity parameters and ``/M3`` the number of layers.
    """

    # Safety guard: if somehow called from a worker process, do nothing.
    if multiprocessing.current_process().name != 'MainProcess':
        return None

    import random
    import h5py
    import integrate as ig
    from geoprior1d import extract_prior_info, generate_prior_realizations, save_prior_to_hdf5

    showInfo = kwargs.get('showInfo', 0)
    f_prior_h5 = kwargs.get('f_prior_h5', '')
    f_xlsx = kwargs.get('f_xlsx', '')
    progress_callback = kwargs.get('progress_callback', None)

    if len(f_prior_h5) < 1:
        s_lith = lith_prior if isinstance(lith_prior, str) else 'custom'
        s_res = res_model if isinstance(res_model, str) else 'custom'
        f_prior_h5 = 'PRIOR_LITH_%s_%s_N%d.h5' % (s_lith, s_res, N)
    if len(f_xlsx) < 1:
        f_xlsx = os.path.splitext(f_prior_h5)[0] + '.xlsx'

    _report_progress(progress_callback, 0, N, 'setup', 'Writing %s' % f_xlsx)
    prior_lithology_xlsx(f_xlsx, lith_prior=lith_prior, res_model=res_model, z_max=z_max,
                         NLAY_min=NLAY_min, NLAY_max=NLAY_max,
                         THK_top_min=THK_top_min, THK_top_max=THK_top_max, P_sand=P_sand,
                         THK_paleogene_min=THK_paleogene_min, THK_paleogene_max=THK_paleogene_max,
                         P_paleogene=P_paleogene, water_table=water_table, showInfo=showInfo)

    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    _report_progress(progress_callback, 0, N, 'generating', 'Generating prior realizations')
    info, cmaps = extract_prior_info(f_xlsx)
    z_vec = np.arange(dz, z_max + dz, dz)
    ms, ns, ws, flags = generate_prior_realizations(info, z_vec, N, n_processes)
    if flags[0] == 1 and showInfo > -1:
        print('prior_model_layered_lithology: geoprior1d could not meet all thickness '
              'constraints; check NLAY_* and THK_* against the layer thicknesses.')

    if showInfo > 0:
        print("prior_model_layered_lithology: Saving prior model to %s" % f_prior_h5)
    _report_progress(progress_callback, N, N, 'saving', 'Saving prior model to %s' % f_prior_h5)

    # /M1 resistivity, /M2 lithology, /M3 water level (if any) and the Excel tables as attributes
    # geoprior1d writes uncompressed; copy its file with the storage settings of INTEGRATE
    save_kwargs = {k: kwargs[k] for k in ('compression', 'compression_opts', 'float_bits')
                   if k in kwargs}
    f_tmp_h5 = f_prior_h5 + '.tmp.h5'
    try:
        save_prior_to_hdf5(f_tmp_h5, ms, ns, ws, info, cmaps, z_vec, z_max, dz, flags, f_xlsx)
        with h5py.File(f_tmp_h5, 'r') as f_in, h5py.File(f_prior_h5, 'w') as f_out:
            f_out.attrs.update(f_in.attrs)
            for key in f_in:
                dset = ig.write_hdf5_dataset(f_out, key, f_in[key][:], **save_kwargs)
                dset.attrs.update(f_in[key].attrs)
    finally:
        if os.path.exists(f_tmp_h5):
            os.remove(f_tmp_h5)

    rho_clim, rho_cmap = _resistivity_clim_cmap()
    with h5py.File(f_prior_h5, 'a') as f:
        f['M1'].attrs['clim'] = rho_clim
        f['M1'].attrs['cmap'] = rho_cmap
        f['M1'].attrs['label'] = 'Resistivity'
        f['M1'].attrs['unit'] = 'ohmm'
        f['M2'].attrs['label'] = 'Lithology'
        f.attrs['lith_prior'] = str(lith_prior)
        f.attrs['res_model'] = str(res_model)
        f.attrs['f_xlsx'] = os.path.basename(f_xlsx)

    ws = np.asarray(ws, dtype=float)
    if water_table is None:
        # Keep the models contiguous (M1..M4): no water table means fully saturated.
        ig.save_prior_model(f_prior_h5, np.zeros((N, 1), dtype=np.float32), im=3,
                            name='Waterlevel', is_discrete=0,
                            x=np.array([0]), z=np.array([0]),
                            force_replace=True, showInfo=showInfo, **save_kwargs)

    NLAY = _count_layers(ns, ms, ws, z_vec)
    ig.save_prior_model(f_prior_h5, NLAY[:, np.newaxis].astype(np.float32), im=4,
                        name='Number of layers', is_discrete=0,
                        x=np.array([0]), z=np.array([0]),
                        force_replace=True, showInfo=showInfo, **save_kwargs)

    _report_progress(progress_callback, N, N, 'completed', 'Prior model saved to %s' % f_prior_h5)

    return f_prior_h5

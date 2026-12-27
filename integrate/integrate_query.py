"""
Query posterior realizations based on geophysical constraints.

This module provides tools to compute probabilities that posterior realizations
from Bayesian inversion satisfy user-defined constraints (e.g., thickness of
lithology classes, resistivity thresholds).
"""

import json
import os
import numpy as np
import h5py
from tqdm import tqdm

from integrate.integrate_io import _not_inverted

# Default model (LiteLLM name) of query_from_text, title_from_json and query_test_llm.
# It always thinks before it answers, and the thinking counts towards max_tokens.
DEFAULT_LLM = 'anthropic/claude-sonnet-5-6'


def _decode_hdf5_strings(arr):
    if arr is None:
        return None
    return np.array([r.decode('utf-8') if isinstance(r, bytes) else str(r)
                     for r in np.asarray(arr).flatten()])


def _get_clipped_thickness(z, depth_min, depth_max):
    """
    Compute per-layer thickness clipped to a depth interval.

    Parameters
    ----------
    z : ndarray (N_depth,)
        Depth values [m] at layer interfaces.
    depth_min : float, None, or ndarray (N_samples,)
        Lower depth bound [m]. Array triggers per-sample mode.
    depth_max : float, None, or ndarray (N_samples,)
        Upper depth bound [m]. Array triggers per-sample mode.

    Returns
    -------
    t : ndarray (N_depth - 1,) or (N_samples, N_depth - 1)
        Clipped thickness per layer. 2-D when bounds are per-sample.
    mask : ndarray (N_depth - 1,) bool or None
        True where clipped thickness > 0 (scalar bounds). None when 2-D.
    """
    n_layers = len(z) - 1
    top = z[:n_layers]
    bot = z[1:]
    lo = depth_min if depth_min is not None else -np.inf
    hi = depth_max if depth_max is not None else np.inf

    if np.ndim(lo) > 0 or np.ndim(hi) > 0:
        # Per-sample bounds: broadcast (N_samples,1) against (N_layers,)
        lo2 = np.asarray(lo)[:, np.newaxis] if np.ndim(lo) > 0 else lo
        hi2 = np.asarray(hi)[:, np.newaxis] if np.ndim(hi) > 0 else hi
        t = np.maximum(np.minimum(bot, hi2) - np.maximum(top, lo2), 0.0)
        return t, None      # 2-D t; mask handled downstream
    else:
        t = np.maximum(np.minimum(bot, hi) - np.maximum(top, lo), 0.0)
        return t, t > 0


_COMPARISONS = {'<': np.less, '<=': np.less_equal, '>': np.greater, '>=': np.greater_equal}

# Values accepted in queries, for callers that validate a query before running it
COMPARISONS = tuple(_COMPARISONS)
THICKNESS_MODES = ('cumulative', 'first_occurrence', 'from_surface')


def _compare(values, comparison, threshold):
    """Compare values with a threshold; raise ValueError if the operator is unknown."""
    if comparison not in _COMPARISONS:
        raise ValueError("Unknown comparison %r in query: use one of %s"
                         % (comparison, ', '.join(COMPARISONS)))
    return _COMPARISONS[comparison](values, threshold)


def _from_surface_thickness(condition, t):
    """
    Thickness of the contiguous True run that starts at the top, per sample row.

    Parameters
    ----------
    condition : ndarray (N_samples, N_layers) bool
    t : ndarray (N_layers,) or (N_samples, N_layers) float
        Thickness inside the depth interval. Layers with thickness 0 are outside it.

    Returns
    -------
    metric : ndarray (N_samples,) float
        0 where the first layer in the interval is not True.
    """
    run = np.logical_and.accumulate(condition | (t <= 0), axis=1)
    return (run * t).sum(axis=1)


def _first_occurrence_thickness(condition, t):
    """
    Thickness of the first contiguous True run per sample row.

    Parameters
    ----------
    condition : ndarray (N_samples, N_layers) bool
    t : ndarray (N_layers,) float

    Returns
    -------
    metric : ndarray (N_samples,) float
    """
    condition = np.asarray(condition, dtype=bool)
    n_layers = condition.shape[1]
    has_true = condition.any(axis=1)
    first_idx = np.argmax(condition, axis=1)
    idx = np.arange(n_layers)[None, :]
    after_first = idx >= first_idx[:, None]
    # end of the first run: first False at or after first_idx (n_layers if none)
    stop = after_first & ~condition
    end_idx = np.where(stop.any(axis=1), np.argmax(stop, axis=1), n_layers)
    in_run = after_first & (idx < end_idx[:, None]) & has_true[:, None]
    t_2d = t if t.ndim == 2 else t[None, :]
    return (in_run * t_2d).sum(axis=1).astype(float)


def _depth_bound(metric_def, field, tightest, scalar_model_values):
    """
    Depth bound of a query: ``field`` (fixed), ``field + '_im'`` (per realization, from
    a scalar model), or the ``tightest`` (np.minimum/np.maximum) of both if both are given.
    None if there is no bound.
    """
    fixed = metric_def.get(field, None)
    im = metric_def.get(field + '_im', None)
    if im is None:
        return fixed
    if not scalar_model_values or im not in scalar_model_values:
        raise ValueError("%s_im=%s in query: model M%s is not a scalar model (one value per "
                         "realization)" % (field, im, im))
    values = scalar_model_values[im]
    return values if fixed is None else tightest(values, fixed)


def _compute_metric(M_samples, z, metric_def, scalar_model_values=None):
    """
    Compute the raw per-realization metric value for a model.

    Parameters
    ----------
    M_samples : ndarray (N_samples, N_depth)
        Model values for the sampled realizations.
    z : ndarray (N_depth,)
        Depth values [m].
    metric_def : dict
        Metric definition — same fields as a constraint minus comparison fields.
        Supports: im, classes, value_comparison, value_threshold, thickness_mode,
        depth_min, depth_max, depth_max_im, depth_min_im.
    scalar_model_values : dict {im: ndarray (N_samples,)}, optional
        Per-sample scalar model values for dynamic depth bounds.

    Returns
    -------
    metric : ndarray (N_samples,)
        For scalar models: raw model value per realization.
        For depth models: thickness [m] of layers satisfying the class/value
        condition: all ('cumulative'), the first contiguous block at any depth
        ('first_occurrence'), or the block that starts at the surface or at
        ``depth_min`` ('from_surface', 0 if there is none).
    """
    depth_min = _depth_bound(metric_def, 'depth_min', np.maximum, scalar_model_values)
    depth_max = _depth_bound(metric_def, 'depth_max', np.minimum, scalar_model_values)

    t, layer_mask = _get_clipped_thickness(z, depth_min, depth_max)
    n_layers = len(z) - 1

    # Scalar model: return the single value directly (no thickness concept)
    if (z[-1] - z[0]) == 0 or n_layers == 0:
        return M_samples[:, 0].copy()

    if layer_mask is None:
        M_sel = M_samples[:, :n_layers]
        t_sel = t
    else:
        M_sel = M_samples[:, :n_layers][:, layer_mask]
        t_sel = t[layer_mask]

    if 'classes' in metric_def:
        condition = np.isin(np.round(M_sel).astype(int), metric_def['classes'])
    else:
        condition = _compare(M_sel, metric_def.get('value_comparison', '<'),
                             metric_def.get('value_threshold', 0.0))

    mode = metric_def.get('thickness_mode', 'cumulative')
    if mode == 'cumulative':
        return (condition * t_sel).sum(axis=1)
    elif mode == 'first_occurrence':
        # only layers inside the depth interval can start the first block
        return _first_occurrence_thickness(condition & (t_sel > 0), t_sel)
    elif mode == 'from_surface':
        return _from_surface_thickness(condition, t_sel)
    raise ValueError("Unknown thickness_mode %r in query: use one of %s"
                     % (mode, ', '.join(THICKNESS_MODES)))


def _evaluate_constraint(M_samples, z, constraint, scalar_model_values=None):
    """
    Evaluate one constraint for a batch of realizations.

    Parameters
    ----------
    M_samples : ndarray (N_samples, N_depth)
        Model values for the sampled realizations.
    z : ndarray (N_depth,)
        Depth values [m].
    constraint : dict
        Constraint definition.
    scalar_model_values : dict {im: ndarray (N_samples,)}, optional
        Per-sample values of scalar models. Used to resolve `depth_max_im`
        and `depth_min_im` constraint fields into per-sample depth bounds.

    Returns
    -------
    valid : ndarray (N_samples,) bool
        True for each realization that satisfies the constraint.
    """
    n_layers = len(z) - 1
    is_scalar = (z[-1] - z[0]) == 0 or n_layers == 0

    raw = _compute_metric(M_samples, z, constraint, scalar_model_values)

    if is_scalar:
        if 'classes' in constraint:
            valid = np.isin(np.round(raw).astype(int), constraint['classes'])
        else:
            valid = _compare(raw, constraint.get('value_comparison', '<'),
                             constraint.get('value_threshold', 0.0))
    else:
        valid = _compare(raw, constraint.get('thickness_comparison', '>'),
                         constraint.get('thickness_threshold', 0.0))

    return ~valid if constraint.get('negate', False) else valid


# Fields of a constraint; a metric uses all but the last three
_CONSTRAINT_KEYS = ('im', 'classes', 'value_comparison', 'value_threshold', 'thickness_mode',
                    'depth_min', 'depth_max', 'depth_min_im', 'depth_max_im',
                    'thickness_comparison', 'thickness_threshold', 'negate')


def _collect_needed_ims(items):
    """Return the set of model indices (im) referenced in a constraint list or metric dict."""
    needed = set()
    if isinstance(items, dict):
        items = [items]
    for c in items:
        unknown = sorted(set(c) - set(_CONSTRAINT_KEYS))
        if unknown:
            raise ValueError("Unknown key(s) in query: %s. Use: %s"
                             % (', '.join(unknown), ', '.join(_CONSTRAINT_KEYS)))
        if 'im' not in c:
            raise ValueError("Missing key 'im' (model number) in query: %r" % (c,))
        needed.add(c['im'])
        for field in ('depth_max_im', 'depth_min_im'):
            if c.get(field) is not None:
                needed.add(c[field])
    return needed


def _load_query_inputs(f_post_h5, needed_ims, i_use_key='i_use'):
    """
    Load posterior indices, coordinates, and prior model arrays.

    Parameters
    ----------
    f_post_h5 : str
        Path to the posterior HDF5 file.
    needed_ims : set of int
        Model indices to pre-load from the prior file.
    i_use_key : str, optional
        Dataset in ``f_post_h5`` holding the realization indices into the
        prior, shape (N_data, N_real). Default ``'i_use'``; e.g. ``'i_use_3d'``
        for 3D realizations.

    Returns
    -------
    i_use : ndarray (N_data, N_post)
    X, Y : ndarray or None
    prior_models : dict {im: (M, z, is_discrete)}
    N_data, N_post : int
    skip : ndarray (N_data,) bool
        Soundings that were not inverted: their rows of ``/i_use`` are random.
    """
    with h5py.File(f_post_h5, 'r') as f:
        if i_use_key not in f:
            cand = [k for k in f.keys()
                    if isinstance(f[k], h5py.Dataset) and f[k].ndim == 2
                    and np.issubdtype(f[k].dtype, np.integer)]
            raise KeyError("Dataset '/%s' not found in '%s'. 2-D integer datasets in the file: %s"
                           % (i_use_key, f_post_h5, cand))
        i_use = f[i_use_key][:]
        skip = _not_inverted(f, i_use_key)
        f_prior_h5 = str(f.attrs.get('f5_prior', ''))
        f_data_h5 = str(f.attrs.get('f5_data', ''))
        X = f['UTMX'][:] if 'UTMX' in f else None
        Y = f['UTMY'][:] if 'UTMY' in f else None

    if not f_prior_h5:
        raise ValueError("Posterior file missing 'f5_prior' attribute.")
    if not os.path.isfile(f_prior_h5):
        raise FileNotFoundError(f"Prior file not found: {f_prior_h5}")

    if (X is None or Y is None) and f_data_h5 and os.path.isfile(f_data_h5):
        with h5py.File(f_data_h5, 'r') as f:
            if X is None and 'UTMX' in f:
                X = f['UTMX'][:]
            if Y is None and 'UTMY' in f:
                Y = f['UTMY'][:]

    N_data, N_post = i_use.shape

    prior_models = {}
    for im in needed_ims:
        key = f'M{im}'
        with h5py.File(f_prior_h5, 'r') as f:
            M = f[key][:]
            z = f[key].attrs['x'].astype(float)
            is_discrete = bool(f[key].attrs.get('is_discrete', 0))
        prior_models[im] = (M, z, is_discrete)

    return i_use, X, Y, prior_models, N_data, N_post, skip


def _build_scalar_vals(prior_models, idx):
    """Return per-sample values for all scalar models in prior_models."""
    scalar_vals = {}
    for im_s, (M_s, z_s, _) in prior_models.items():
        if (z_s[-1] - z_s[0]) == 0 or len(z_s) - 1 == 0:
            scalar_vals[im_s] = M_s[idx, 0]
    return scalar_vals


def _query_values(prior_models, query_dict, idx):
    """
    Evaluate a query for the realizations of one sounding.

    Parameters
    ----------
    prior_models : dict {im: (M, z, is_discrete)}
        From :func:`_load_query_inputs`.
    query_dict : dict
        May hold ``"constraints"`` (list), ``"metric"`` (dict), or both.
    idx : ndarray (N_real,)
        Prior row indices of this sounding's realizations.

    Returns
    -------
    values : ndarray (N_real,) or None
        Metric value per realization; None if the query has no ``"metric"``.
    valid : ndarray (N_real,) bool
        True where all ``"constraints"`` hold (all True if there are none).
    """
    scalar_vals = _build_scalar_vals(prior_models, idx)
    valid = np.ones(len(idx), dtype=bool)
    for c in query_dict.get('constraints', []):
        M, z, _ = prior_models[c['im']]
        valid &= _evaluate_constraint(M[idx, :], z, c, scalar_model_values=scalar_vals)
    values = None
    if 'metric' in query_dict:
        m = query_dict['metric']
        M, z, _ = prior_models[m['im']]
        values = _compute_metric(M[idx, :], z, m, scalar_model_values=scalar_vals)
    return values, valid


def _query_needed_ims(query_dict):
    """Model indices referenced by the constraints and/or metric of a query."""
    items = list(query_dict.get('constraints', []))
    if 'metric' in query_dict:
        items.append(query_dict['metric'])
    return _collect_needed_ims(items)


def query_probability(f_post_h5, query_dict, i_use_key='i_use'):
    """
    Compute per-data-point probability that posterior realizations satisfy a query.

    Parameters
    ----------
    f_post_h5 : str
        Path to the posterior HDF5 file.
    query_dict : str or dict
        Path to a JSON file, or a dict with a ``"constraints"`` key.
    i_use_key : str, optional
        Dataset in ``f_post_h5`` with the realization indices, shape
        (N_data, N_real). Default ``'i_use'``; any other name such as
        ``'i_use_3d'`` or ``'i_3d_real'`` can be given.

    Returns
    -------
    P : ndarray (N_data,)
        Probability [0, 1] for each data location. NaN at locations that were not
        inverted (e.g. outside ``ip_range``), when ``i_use_key='i_use'``.
    meta : dict
        Keys: 'X', 'Y', 'N_data', 'N_post', 'i_use', 'i_use_query', 'i_use_key'.

    Examples
    --------
    >>> query_def = {
    ...     "constraints": [{
    ...         "im": 2, "classes": [2],
    ...         "thickness_mode": "cumulative",
    ...         "thickness_comparison": ">",
    ...         "thickness_threshold": 10.0,
    ...         "depth_min": 0.0, "depth_max": 30.0
    ...     }]
    ... }
    >>> P, meta = query_probability('f_post.h5', query_def)
    """
    if isinstance(query_dict, str):
        with open(query_dict, 'r') as fh:
            query_dict = json.load(fh)

    q_c = {'constraints': query_dict['constraints']}
    needed_ims = _query_needed_ims(q_c)
    i_use, X, Y, prior_models, N_data, N_post, skip = _load_query_inputs(f_post_h5, needed_ims, i_use_key)

    P = np.full(N_data, np.nan)
    i_use_query = []
    for i in tqdm(range(N_data), desc='Evaluating probability query', unit='location'):
        idx = i_use[i]
        if skip[i]:
            i_use_query.append(idx[:0])
            continue
        _, valid = _query_values(prior_models, q_c, idx)
        P[i] = valid.mean()
        i_use_query.append(idx[valid])

    meta = {
        'X': X, 'Y': Y,
        'N_data': N_data, 'N_post': N_post,
        'i_use': i_use, 'i_use_query': i_use_query,
        'i_use_key': i_use_key,
    }
    return P, meta


def query_percentile(f_post_h5, query_dict, i_use_key='i_use'):
    """
    Compute per-data-point percentiles of a metric over posterior realizations.

    Rather than asking "what fraction of realizations satisfy condition X?", this
    asks "what is the p5/p50/p95 of metric X across realizations?".  The metric
    is defined by the same fields as a probability constraint, minus the comparison
    fields (``thickness_comparison``, ``thickness_threshold``, ``negate``).

    Parameters
    ----------
    f_post_h5 : str
        Path to the posterior HDF5 file.
    query_dict : str or dict
        Path to a JSON file, or a dict with a ``"metric"`` key and an optional
        ``"percentiles"`` key (default ``[5, 50, 95]``). An optional
        ``"constraints"`` list gates the metric: in realizations where the
        constraints fail the metric counts as 0 (e.g. raw-material thickness
        counted only where the overburden is thin).
    i_use_key : str, optional
        Dataset in ``f_post_h5`` with the realization indices, shape
        (N_data, N_real). Default ``'i_use'``; any other name such as
        ``'i_use_3d'`` or ``'i_3d_real'`` can be given.

    Returns
    -------
    percentile_values : ndarray (N_data, n_percentiles)
        Requested percentile values for each data location. NaN at locations that
        were not inverted (e.g. outside ``ip_range``), when ``i_use_key='i_use'``.
    meta : dict
        Keys: 'X', 'Y', 'N_data', 'N_post', 'i_use', 'i_use_key', 'percentiles'.

    Examples
    --------
    >>> query_def = {
    ...     "metric": {
    ...         "im": 2, "classes": [1, 2],
    ...         "thickness_mode": "cumulative",
    ...         "depth_max": 30.0
    ...     },
    ...     "percentiles": [5, 50, 95]
    ... }
    >>> pct_values, meta = query_percentile('f_post.h5', query_def)
    >>> # pct_values shape: (N_data, 3) — p5, p50, p95 per location
    """
    if isinstance(query_dict, str):
        with open(query_dict, 'r') as fh:
            query_dict = json.load(fh)

    percentiles = query_dict.get('percentiles', [5, 50, 95])
    needed_ims = _query_needed_ims(query_dict)
    i_use, X, Y, prior_models, N_data, N_post, skip = _load_query_inputs(f_post_h5, needed_ims, i_use_key)

    n_pct = len(percentiles)
    result = np.full((N_data, n_pct), np.nan)

    for i in tqdm(range(N_data), desc='Evaluating percentile query', unit='location'):
        if skip[i]:
            continue
        values, valid = _query_values(prior_models, query_dict, i_use[i])
        result[i, :] = np.percentile(values * valid, percentiles)

    meta = {
        'X': X, 'Y': Y,
        'N_data': N_data, 'N_post': N_post,
        'i_use': i_use, 'i_use_key': i_use_key,
        'percentiles': percentiles,
    }
    return result, meta


def query(f_post_h5, query_dict, i_use_key='i_use', **kwargs):
    """
    Dispatcher: route to query_volume(), query_percentile() or query_probability().

    - ``query_dict['query_type'] == 'volume'`` (e.g. from
      :func:`query_from_text`): calls :func:`query_volume`.
    - otherwise, a ``"metric"`` key: calls :func:`query_percentile`.
    - otherwise: calls :func:`query_probability` (backward compatible with
      all existing ``"constraints"``-based dicts).

    Parameters
    ----------
    f_post_h5 : str
        Path to the posterior HDF5 file.
    query_dict : str or dict
        Query definition.  See :func:`query_probability`,
        :func:`query_percentile` and :func:`query_volume` for the schemas.
    i_use_key : str, optional
        Dataset in ``f_post_h5`` with the realization indices. Default
        ``'i_use'``; e.g. ``'i_use_3d'`` or ``'i_3d_real'``.
    **kwargs
        Passed to :func:`query_volume` for volume queries (``area``,
        ``method``, ``percentiles``, ``hull_ratio``, ``showInfo``). Not
        allowed for the other query types.

    Returns
    -------
    result, meta
        See the delegated function for details.
    """
    if not os.path.isfile(str(f_post_h5)):
        print(f"[ig.query] Posterior file not found: {f_post_h5}")
        return None, {}
    if isinstance(query_dict, str):
        with open(query_dict, 'r') as fh:
            query_dict = json.load(fh)
    if query_dict.get('query_type') == 'volume':
        return query_volume(f_post_h5, query_dict, i_use_key=i_use_key, **kwargs)
    if kwargs:
        raise TypeError("ig.query: %s only apply to volume queries (query_type='volume')"
                        % sorted(kwargs))
    if 'metric' in query_dict:
        return query_percentile(f_post_h5, query_dict, i_use_key=i_use_key)
    return query_probability(f_post_h5, query_dict, i_use_key=i_use_key)


def query_plot(P, meta, ip=None, query_dict=None, f_prior_h5=None, f_post_h5=None, title=None,
               query_text=None, interpretation=None, text_panel=False, hardcopy=False, **kwargs):
    """
    Plot query results and optionally detailed model visualization for a data point.

    If ip is None, displays the XY probability map showing P(x, y).
    If ip is provided (together with query_dict and f_prior_h5/f_post_h5), skips the
    probability map and shows only the detailed single-point visualization of all
    posterior realizations and the query-matching subset.

    Parameters
    ----------
    P : ndarray (N_data,)
        Probability array from query().
    meta : dict
        Metadata dict from query() containing 'X', 'Y', 'i_use', 'i_use_query'.
    ip : int, optional
        Data point index to visualize in detail. If None, only shows probability map.
    query_dict : dict, optional
        Query dict used in query(). Required for detailed visualization.
    f_prior_h5 : str, optional
        Path to prior HDF5 file. If not provided, will be extracted from f_post_h5.
    f_post_h5 : str, optional
        Path to posterior HDF5 file. Used to automatically extract prior file path
        if f_prior_h5 is not provided.
    title : str, optional
        Custom title for the probability map. If None, a title is built from
        query_text and interpretation (if provided), or 'Query Probability Map'.
    query_text : str, optional
        The original natural-language query string. Shown in the figure title,
        or in the text panel if text_panel=True.
    interpretation : str, optional
        The LLM interpretation string returned by query_from_text(). Shown as a
        second line in the figure title, or in the text panel if text_panel=True.
    text_panel : bool, optional
        If True and query_text or interpretation is provided, adds a narrow text
        column to the right of the probability map. The query text appears at the
        top and the interpretation below. Default False.
    hardcopy : bool or str, optional
        Save the figure in the current folder. If True, the name is made from
        f_post_h5 or f_prior_h5. If a string, it is the filename: ':' and '/' are
        replaced by '_', and '.png' is appended if it has no image extension.
        Default False.
    **kwargs
        All remaining keyword arguments are forwarded to :func:`plot_xy`, giving
        full control over ``cmap``, ``clim``, ``uselog``, ``colorbar``,
        ``colorbar_label``, ``plotPoints``, ``plotPoints_color``,
        ``plotPoints_marker``, ``s``, etc.
        ``cmap`` defaults to ``'hot_r'`` and ``clim`` defaults to ``[0, 1]``.

    Examples
    --------
    >>> P, meta = query(f_post_h5, query_def)
    >>> query_plot(P, meta)  # Just probability map
    >>> query_plot(P, meta, title='Custom Query Title')  # Custom title
    >>> query_plot(P, meta, ip=1000, query_dict=query_def, f_post_h5='posterior.h5')
    >>> query_plot(P, meta, ip=1000, query_dict=query_def, f_prior_h5='prior.h5')
    >>> # With LLM query text and interpretation:
    >>> query_dict, interp, prompt = ig.query_from_text(text, f_prior_h5)
    >>> P, meta = ig.query(f_post_h5, query_dict)
    >>> ig.query_plot(P, meta, query_text=text, interpretation=interp)
    """
    import matplotlib.pyplot as plt

    # Auto-extract prior file path from posterior file if needed
    if f_prior_h5 is None and f_post_h5 is not None:
        with h5py.File(f_post_h5, 'r') as f:
            f_prior_h5 = str(f.attrs.get('f5_prior', ''))
            if not f_prior_h5:
                print("Warning: Could not extract f5_prior attribute from posterior file")

    if np.ndim(P) != 1 or (ip is not None and query_dict is not None
                           and not query_dict.get('constraints')):
        raise ValueError("query_plot shows the result of a probability query (with 'constraints'). "
                         "Use query_percentile_plot for a percentile query.")

    X = meta['X']
    Y = meta['Y']

    # Plot XY probability map only when no specific point is requested
    if ip is None:
        has_text = text_panel and (query_text is not None or interpretation is not None)
        if has_text:
            fig = plt.figure(figsize=(11, 6))
            gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.05)
            ax = fig.add_subplot(gs[0])
            ax_text = fig.add_subplot(gs[1])
        else:
            fig, ax = plt.subplots(figsize=(8, 6))

        # Determine title
        if has_text:
            _title = 'Query Probability Map'
        elif title is not None:
            _title = title
        elif query_text is not None or interpretation is not None:
            parts = []
            if query_text is not None:
                parts.append(f"Query: {query_text}")
            if interpretation is not None:
                parts.append(f"Interpreted as: {interpretation}")
            _title = '\n'.join(parts)
        else:
            _title = 'Query Probability Map'

        import textwrap
        _title = '\n'.join(
            '\n'.join(textwrap.wrap(line, width=60)) if len(line) > 60 else line
            for line in _title.splitlines()
        )

        # Background dots so P=0 (white) areas are visible, then probability scatter
        _cmap = kwargs.pop('cmap', 'hot_r')
        _clim = kwargs.pop('clim', [0, 1])
        _s = kwargs.pop('s', 1)
        _colorbar = kwargs.pop('colorbar', True)
        _colorbar_label = kwargs.pop('colorbar_label', 'Probability')
        _plotPoints = kwargs.pop('plotPoints', True)
        from integrate.integrate_plot import plot_xy
        _, ax, sc = plot_xy(P, X=X, Y=Y,
                            cmap=_cmap, clim=_clim,
                            title=_title, colorbar=_colorbar, colorbar_label=_colorbar_label,
                            ax=ax, s=_s, plotPoints=_plotPoints, **kwargs)

        if has_text:
            import textwrap
            ax_text.set_axis_off()
            CHARS = 36       # characters per wrapped line
            LH = 0.062       # axes-fraction height per text line (fontsize 8)
            LABEL_GAP = 0.03 # gap between bold label and text box
            SECTION_GAP = 0.07  # gap between sections

            y = 0.97
            if query_text is not None:
                ax_text.text(0.02, y, "Query:", transform=ax_text.transAxes,
                             fontsize=8, fontweight='bold', va='top')
                y -= LH + LABEL_GAP
                wrapped_q = textwrap.fill(query_text, CHARS)
                n_q = wrapped_q.count('\n') + 1
                ax_text.text(0.02, y, wrapped_q, transform=ax_text.transAxes,
                             fontsize=7.5, va='top',
                             bbox=dict(boxstyle='round,pad=0.4', facecolor='#f0f0f0', edgecolor='none'))
                y -= n_q * LH + SECTION_GAP
            if interpretation is not None:
                ax_text.text(0.02, y, "Interpretation:", transform=ax_text.transAxes,
                             fontsize=8, fontweight='bold', va='top')
                y -= LH + LABEL_GAP
                wrapped_i = textwrap.fill(interpretation, CHARS)
                ax_text.text(0.02, y, wrapped_i, transform=ax_text.transAxes,
                             fontsize=7.5, va='top',
                             bbox=dict(boxstyle='round,pad=0.4', facecolor='#e8f4e8', edgecolor='none'))

        plt.tight_layout()

    # If ip provided and we have necessary data, plot detailed model view
    if ip is not None and np.all(np.isnan(P[ip])):
        print("query_plot: data point ip=%d was not inverted, nothing to plot" % ip)
        return
    if ip is not None and query_dict is not None and f_prior_h5 is not None:
        # Load prior model for the first constraint
        im = query_dict['constraints'][0]['im']
        with h5py.File(f_prior_h5, 'r') as f:
            M = f[f'M{im}'][:]
            # Read model attributes
            is_discrete = bool(f[f'M{im}'].attrs.get('is_discrete', 0))
            class_id = None
            class_name = None
            prior_cmap = None

            # Always try to read colormap from prior file if available
            if 'cmap' in f[f'M{im}'].attrs.keys():
                try:
                    cmap_array = f[f'M{im}'].attrs['cmap'][:]
                    from matplotlib.colors import ListedColormap
                    # Format is [3, nlev] or [4, nlev] - transpose to get [nlev, 3] or [nlev, 4]
                    prior_cmap = ListedColormap(cmap_array.T)
                except Exception:
                    prior_cmap = None

            # Read class information for discrete models
            if is_discrete:
                if 'class_id' in f[f'M{im}'].attrs.keys():
                    class_id = f[f'M{im}'].attrs['class_id'][:].flatten()
                if 'class_name' in f[f'M{im}'].attrs.keys():
                    class_name = _decode_hdf5_strings(f[f'M{im}'].attrs['class_name'])

        # Get posterior and query-matching indices
        i_use = meta['i_use'][ip, :]
        i_use_query = meta['i_use_query'][ip]

        # Calculate statistics
        n_total = len(i_use)
        n_accepted = len(i_use_query)
        probability = P[ip]

        # Get all posterior realizations
        M_use_all = M[i_use]

        # Create filtered version with NaN for non-matching realizations
        # Convert to float to allow NaN values
        M_use_filtered = M_use_all.astype(float)
        # Create mask: True where i_use is in i_use_query
        matching_mask = np.isin(i_use, i_use_query)
        # Set non-matching realizations to NaN
        M_use_filtered[~matching_mask, :] = np.nan

        # Create detailed model plot
        plt.figure(figsize=(12, 8))

        # Determine color limits for discrete models
        # Use the full range of class IDs from the prior file
        if is_discrete and class_id is not None:
            vmin_plot = np.min(class_id) - 0.5
            vmax_plot = np.max(class_id) + 0.5
        else:
            vmin_plot = None
            vmax_plot = None

        # Subplot 1: All posterior realizations
        plt.subplot(2, 1, 1)
        # Use colormap from prior file if available
        if prior_cmap is not None and vmin_plot is not None:
            im1 = plt.imshow(M_use_all.T, aspect='auto', cmap=prior_cmap, interpolation='nearest',
                           vmin=vmin_plot, vmax=vmax_plot)
        elif prior_cmap is not None:
            im1 = plt.imshow(M_use_all.T, aspect='auto', cmap=prior_cmap, interpolation='nearest')
        else:
            im1 = plt.imshow(M_use_all.T, aspect='auto', cmap='jet', interpolation='nearest')

        plt.title(f'All Posterior Realizations (Point {ip})\n'
                  f'Total Realizations: {n_total} | Accepted: {n_accepted} | Probability: {probability:.3f}')
        plt.xlabel('Realization index')
        plt.ylabel('Layer index')

        # Create colorbar with class names if discrete
        if is_discrete and class_id is not None and class_name is not None:
            cbar1 = plt.colorbar(im1)
            cbar1.set_ticks(class_id)
            # Create tick labels with format "ClassName (ID)"
            tick_labels = [f'{name} ({int(cid)})' for name, cid in zip(class_name, class_id)]
            cbar1.set_ticklabels(tick_labels)
            cbar1.ax.invert_yaxis()
        else:
            plt.colorbar(im1, label='Model value')

        # Subplot 2: Query-matching realizations only (others set to NaN)
        plt.subplot(2, 1, 2)
        # Use colormap from prior file if available
        if prior_cmap is not None and vmin_plot is not None:
            im2 = plt.imshow(M_use_filtered.T, aspect='auto', cmap=prior_cmap, interpolation='nearest',
                           vmin=vmin_plot, vmax=vmax_plot)
        elif prior_cmap is not None:
            im2 = plt.imshow(M_use_filtered.T, aspect='auto', cmap=prior_cmap, interpolation='nearest')
        else:
            im2 = plt.imshow(M_use_filtered.T, aspect='auto', cmap='jet', interpolation='nearest')

        plt.title('Query-Matching Realizations Only (non-matching set to NaN)')
        plt.xlabel('Realization index')
        plt.ylabel('Layer index')

        # Create colorbar with class names if discrete
        if is_discrete and class_id is not None and class_name is not None:
            cbar2 = plt.colorbar(im2)
            cbar2.set_ticks(class_id)
            tick_labels = [f'{name} ({int(cid)})' for name, cid in zip(class_name, class_id)]
            cbar2.set_ticklabels(tick_labels)
            cbar2.ax.invert_yaxis()
        else:
            plt.colorbar(im2, label='Model value')

        plt.tight_layout()

    _VALID_EXTS = {'.png', '.jpg', '.jpeg', '.pdf', '.svg', '.eps', '.tif', '.tiff', '.webp'}
    if hardcopy is not False and hardcopy is not None:
        if isinstance(hardcopy, str):
            safe = hardcopy.replace(':', '_').replace('/', '_')
            f_png = safe if os.path.splitext(safe)[1].lower() in _VALID_EXTS else safe + '.png'
        else:
            if f_post_h5 is not None:
                base = os.path.splitext(os.path.basename(f_post_h5))[0]
            elif f_prior_h5 is not None:
                base = os.path.splitext(os.path.basename(f_prior_h5))[0]
            else:
                base = 'query'
            suffix = f'_ip{ip}' if ip is not None else '_map'
            f_png = f'{base}_query_plot{suffix}.png'
        plt.savefig(f_png)
        print(f"Figure saved to {f_png}")

    plt.show()


def query_percentile_plot(percentile_values, meta, query_text=None, interpretation=None,
                          text_panel=False, hardcopy=False, **kwargs):
    """
    Plot one map per requested percentile as side-by-side subplots.

    Parameters
    ----------
    percentile_values : ndarray (N_data, n_percentiles)
        Output of query_percentile().
    meta : dict
        Metadata dict from query_percentile() containing 'X', 'Y', 'percentiles'.
    query_text : str, optional
        Original query string — shown as figure suptitle.
    interpretation : str, optional
        LLM interpretation string — shown below query_text if provided.
    text_panel : bool, optional
        If True, add a narrow text column to the right of the maps.
    hardcopy : bool or str, optional
        Save figure to disk.  True → 'query_percentile_plot.png'; a string is
        used as the filename (.png appended if no extension).
    **kwargs
        All remaining keyword arguments are forwarded to :func:`plot_xy`, giving
        full control over ``cmap``, ``clim``, ``uselog``, ``colorbar``,
        ``colorbar_label``, ``plotPoints``, ``plotPoints_color``,
        ``plotPoints_marker``, ``s``, etc.
        ``clim`` defaults to the range of ``percentile_values`` (NaN ignored)
        so that all subplots share the same colour scale.
        ``cmap`` defaults to ``'viridis'``.

    Returns
    -------
    fig : matplotlib Figure
    """
    import matplotlib.pyplot as plt

    percentiles = meta.get('percentiles', [5, 50, 95])
    n_pct = len(percentiles)
    X = meta.get('X')
    Y = meta.get('Y')

    # Shared colour scale across all subplots unless caller overrides.
    cmap = kwargs.pop('cmap', 'viridis')
    clim = kwargs.pop('clim', [float(np.nanmin(percentile_values)), float(np.nanmax(percentile_values))])

    ncols = n_pct + (1 if text_panel else 0)
    width_ratios = [4] * n_pct + ([1.5] if text_panel else [])
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * n_pct + (1.5 if text_panel else 0), 5),
                             gridspec_kw={'width_ratios': width_ratios} if text_panel else {},
                             squeeze=False)

    map_axes = axes[0, :n_pct]

    from integrate.integrate_plot import plot_xy
    for k, (pct, ax) in enumerate(zip(percentiles, map_axes)):
        vals = percentile_values[:, k]
        if X is not None and Y is not None:
            _, ax, _ = plot_xy(vals, X=X, Y=Y,
                               cmap=cmap, clim=clim,
                               ax=ax, **kwargs)
            if k != 0:
                ax.set_ylabel('')
        else:
            ax.plot(vals)
            ax.set_xlabel('Location index')
        ax.set_title(f'P{pct}  (median={np.nanmedian(vals):.1f})')

    if text_panel:
        tax = axes[0, n_pct]
        tax.axis('off')
        txt = ''
        if query_text:
            txt += f'Query:\n{query_text}\n\n'
        if interpretation:
            txt += f'Interpretation:\n{interpretation}'
        if txt:
            tax.text(0.05, 0.95, txt, transform=tax.transAxes,
                     fontsize=7, va='top', wrap=True)

    suptitle_parts = [t for t in [query_text, interpretation] if t]
    if suptitle_parts and not text_panel:
        fig.suptitle('\n'.join(suptitle_parts), fontsize=8, y=1.01)

    plt.tight_layout()

    if hardcopy:
        fname = hardcopy if isinstance(hardcopy, str) else 'query_percentile_plot'
        if '.' not in os.path.basename(fname):
            fname += '.png'
        plt.savefig(fname, bbox_inches='tight', dpi=150)
        print(f"Figure saved to {fname}")

    plt.show()
    return fig


def save_query(query, path):
    """
    Save a query dict to a JSON file.

    Parameters
    ----------
    query : dict
        Query definition dictionary.
    path : str
        Output JSON file path.
    """
    with open(path, 'w') as f:
        json.dump(query, f, indent=2)
    print(f"Query saved to {path}")


def load_query(path):
    """
    Load a query dict from a JSON file.

    Parameters
    ----------
    path : str
        Input JSON file path.

    Returns
    -------
    query : dict
        Query definition dictionary.
    """
    with open(path, 'r') as f:
        return json.load(f)


def get_prior_model_info(f_prior_h5, im):
    """
    Return metadata for prior model im.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the prior HDF5 file.
    im : int
        Model index.

    Returns
    -------
    info : dict
        Keys: 'name', 'is_discrete', 'z', 'class_id', 'class_name'.
    """
    key = f'M{im}'
    with h5py.File(f_prior_h5, 'r') as f:
        ds = f[key]
        info = {
            'name':        ds.attrs.get('name', key),
            'is_discrete': bool(ds.attrs.get('is_discrete', 0)),
            'z':           ds.attrs['x'].astype(float),
            'class_id':    ds.attrs.get('class_id', None),
            'class_name':  _decode_hdf5_strings(ds.attrs.get('class_name', None)),
        }
    return info


def prior_describe(f_prior_h5):
    """
    Print a human-readable summary of all models in a prior HDF5 file.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the prior HDF5 file.

    Examples
    --------
    >>> ig.prior_describe('prior.h5')
    Prior file: prior.h5
    N realizations: 1000000
      im=1  Resistivity   CONTINUOUS   depth 0–89 m  (89 layers)
      im=2  Lithology     DISCRETE     depth 0–89 m  (89 layers)
              class 1 = Sand
              class 2 = Grus
      im=3  Waterlevel    SCALAR
    """
    with h5py.File(f_prior_h5, 'r') as f:
        model_keys = sorted(
            [k for k in f.keys() if k.startswith('M') and k[1:].isdigit()],
            key=lambda k: int(k[1:])
        )
        N = f[model_keys[0]].shape[0] if model_keys else 0

    print(f"Prior file: {f_prior_h5}")
    print(f"N realizations: {N}")

    for key in model_keys:
        im = int(key[1:])
        info = get_prior_model_info(f_prior_h5, im)
        z = info['z']
        depth_min, depth_max = float(z[0]), float(z[-1])
        n_layers = len(z) - 1
        is_scalar = (depth_max - depth_min) == 0 or n_layers == 0
        name = info['name']

        if is_scalar:
            kind = 'SCALAR-DISCRETE' if info['is_discrete'] else 'SCALAR'
            print(f"  im={im}  {name:<20s}  {kind}")
        elif info['is_discrete']:
            print(f"  im={im}  {name:<20s}  DISCRETE     depth {depth_min:.0f}–{depth_max:.0f} m  ({n_layers} layers)")
        else:
            print(f"  im={im}  {name:<20s}  CONTINUOUS   depth {depth_min:.0f}–{depth_max:.0f} m  ({n_layers} layers)")

        if info['is_discrete'] and info['class_id'] is not None and info['class_name'] is not None:
            for cid, cname in zip(info['class_id'].flatten(), info['class_name'].flatten()):
                print(f"          class {int(cid):>3} = {cname}")

    from integrate.integrate_io import get_prior_timing
    timing = get_prior_timing(f_prior_h5, showInfo=0)
    if any(v['compute_time'] is not None for v in timing['datasets'].values()):
        print(f"Computation time: models {timing['T_model']:.1f} s, "
              f"data {timing['T_data']:.1f} s, total {timing['T_total']:.1f} s "
              f"(ig.get_prior_timing for details)")


def _resolve_llm_context(context):
    """Return user-supplied LLM context as a stripped string ('' if none).

    ``context`` may be None, a string, or a path to a text/markdown file.
    """
    if context is None:
        return ''
    context = str(context)
    if os.path.isfile(context):
        with open(context, 'r', encoding='utf-8') as fh:
            context = fh.read()
    return context.strip()


def _llm_context_section(context):
    """Format user context as a system-prompt section ('' if empty)."""
    if not context:
        return ''
    return (
        "## Use-case context\n\n"
        "The following context was provided by an expert user for this specific\n"
        "problem. Use it to interpret vocabulary, default depth intervals, thresholds\n"
        "and class groupings in the user's query. It refines, but does not override,\n"
        "the schema: still use only the model indices (im) and class IDs listed under\n"
        "Available Prior Models.\n\n"
        f"{context}\n\n"
    )


def _build_llm_system_prompt(f_prior_h5, context=None):
    """
    Build a system prompt for the LLM that includes the query schema and prior model context.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the prior HDF5 file.
    context : str, optional
        Additional use-case context (text, or path to a text/markdown file),
        inserted as a "Use-case context" section after the list of available
        prior models. Default None adds nothing.

    Returns
    -------
    prompt : str
        System prompt string.
    """
    # Collect all model keys from the prior file
    with h5py.File(f_prior_h5, 'r') as f:
        model_keys = sorted([k for k in f.keys() if k.startswith('M') and k[1:].isdigit()])

    model_sections = []
    for key in model_keys:
        im = int(key[1:])
        info = get_prior_model_info(f_prior_h5, im)
        z = info['z']
        n_layers = len(z) - 1
        depth_min = float(z[0])
        depth_max = float(z[-1])
        name = info['name'] if info['name'] != key else key

        is_scalar = (depth_max - depth_min) == 0 or n_layers == 0

        if is_scalar:
            kind = 'SCALAR-DISCRETE' if info['is_discrete'] else 'SCALAR'
            lines = [f"  Model im={im}: {name} ({kind}) — single value per realization, no depth profile"]
            has_classes = info['is_discrete'] and info['class_id'] is not None and info['class_name'] is not None
            fields = "'classes'" if has_classes else "'value_comparison' and 'value_threshold'"
            lines.append("    Use only %s. Do NOT include any thickness fields." % fields)
            if has_classes:
                lines.append("    Classes (use these integer IDs in the 'classes' field):")
                ids = info['class_id'].flatten()
                names = info['class_name'].flatten()
                for cid, cname in zip(ids, names):
                    lines.append(f"      {int(cid)} = {cname}")
        elif info['is_discrete']:
            lines = [f"  Model im={im}: {name} (DISCRETE), depth {depth_min:.1f}–{depth_max:.1f} m, {n_layers} layers"]
            if info['class_id'] is not None and info['class_name'] is not None:
                lines.append("    Classes (use these integer IDs in the 'classes' field):")
                ids = info['class_id'].flatten()
                names = info['class_name'].flatten()
                for cid, cname in zip(ids, names):
                    lines.append(f"      {int(cid)} = {cname}")
            else:
                lines.append("    (Class IDs not available in prior file)")
        else:
            lines = [f"  Model im={im}: {name} (CONTINUOUS), depth {depth_min:.1f}–{depth_max:.1f} m, {n_layers} layers"]
            lines.append("    Use 'value_comparison' ('<', '<=', '>' or '>=') and 'value_threshold' for this model.")

        model_sections.append('\n'.join(lines))

    models_text = '\n'.join(model_sections)
    context_text = _llm_context_section(_resolve_llm_context(context))

    prompt = f"""You are a geophysics query assistant for the INTEGRATE probabilistic inversion module.
Your task is to translate a natural-language query about geological or geophysical properties
into a valid JSON query dict that can be executed by the query() function.

## Query types

Choose the query type based on the user's intent:

**"probability"** — the user asks for a probability, likelihood, or yes/no fraction.
  Example: "What is the probability that clay thickness exceeds 10 m?"
  Response includes "query_type": "probability" and a "constraints" list.

**"percentile"** — the user asks for a distribution, typical value, or p5/p50/p95 of a thickness
  or value AT EACH LOCATION (a map).
  Example: "What are the p5, p50, p95 of the cumulative thickness of sand above 10 m depth?"
  Response includes "query_type": "percentile", a single "metric" object, and a "percentiles" list.

**"volume"** — the user asks for a TOTAL summed over the survey or over an area: a volume
  (m3, cubic metres, "how much sand", "total amount", "tonnage"), or an area (m2, "how large an
  area", "area where ..."). The result is one total (with p5/p50/p95), not a map.
  Example: "What is the total volume of sand within 0-30 m?" or "How large is the area where clay is
  thicker than 10 m?"
  Response includes "query_type": "volume", a "percentiles" list, and:
    - a "metric" for a volume (the thickness summed x area), and/or
    - "constraints" for an area (the area where all constraints hold), or, together with a
      metric, to count the metric only where the constraints hold (e.g. "producible" or
      "extractable" volume: raw material counted only where the overburden is thin).

## Response format

You must always respond with a single JSON object. Required top-level keys:
- "interpretation": 1–2 sentence plain-English confirmation of what you understood.
- "query_type": "probability", "percentile" or "volume".
- For probability: "constraints" (list of constraint objects — see below).
- For percentile: "metric" (a single metric object — see below) and "percentiles" (list of ints,
  default [5, 50, 95] if not specified by the user). Optionally "constraints": the metric then
  counts as 0 in realizations where the constraints do not hold.
- For volume: "percentiles" (default [5, 50, 95]) and "metric" and/or "constraints".

Probability response structure:
```json
{{
  "interpretation": "...",
  "query_type": "probability",
  "constraints": [ {{ ... }} ]
}}
```

Percentile response structure:
```json
{{
  "interpretation": "...",
  "query_type": "percentile",
  "metric": {{ ... }},
  "percentiles": [5, 50, 95]
}}
```

Volume response structure (metric, constraints, or both):
```json
{{
  "interpretation": "...",
  "query_type": "volume",
  "metric": {{ ... }},
  "constraints": [ {{ ... }} ],
  "percentiles": [5, 50, 95]
}}
```

Which soundings are summed over (the whole survey, a named area, a polygon), and whether 1D or
3D realizations are used, are NOT part of the JSON: they are chosen outside the query. If the
user names an area or region, write the query for the quantity only and mention in the
interpretation that the area is chosen separately. Do not answer UNSUPPORTED for this reason.

## Constraint fields

A constraint list contains one or more constraint objects combined with logical AND
(every constraint must be satisfied).

## Constraint Fields

| Field                | Type        | Required          | Valid values                        | Description                                      |
|----------------------|-------------|-------------------|-------------------------------------|--------------------------------------------------|
| im                   | int         | always            | 1, 2, 3, ...                        | Prior model index (see Available Models below)   |
| classes              | list[int]   | discrete only     | class IDs from the model            | Match any of these class IDs (discrete models)   |
| value_comparison     | str         | continuous only   | "<", "<=", ">" or ">="              | Compare model value against threshold            |
| value_threshold      | float       | continuous only   | any float                           | Threshold for continuous value comparison        |
| thickness_mode       | str         | depth models only | "cumulative", "first_occurrence" or "from_surface" | How to aggregate thickness of matching layers |
| thickness_comparison | str         | depth models only | ">", "<", ">=", "<="                | Operator applied to the computed thickness       |
| thickness_threshold  | float       | depth models only | any float (meters)                  | Thickness threshold in meters                    |
| depth_min            | float       | optional          | any float                           | Upper boundary of depth interval [m]             |
| depth_max            | float       | optional          | any float                           | Lower boundary of depth interval [m]             |
| depth_max_im         | int         | optional          | SCALAR model im                     | Per-realization depth_max from a scalar model    |
| depth_min_im         | int         | optional          | SCALAR model im                     | Per-realization depth_min from a scalar model    |
| negate               | bool        | optional          | true or false (default: false)      | If true, invert the constraint result            |

> **Cross-model depth bounds:** `depth_max_im` / `depth_min_im` take the `im` index of a
> SCALAR model and use its per-realization value as the depth boundary. This enables
> queries like "Sand above the water table" where the cutoff depth varies per realization.
> Use `depth_max_im` to cut at the scalar model's value from above; use `depth_min_im`
> to cut from below. These may be combined with fixed `depth_min` / `depth_max`.

### thickness_mode explained
- "cumulative": sum the thickness of ALL matching layers within the depth interval
- "first_occurrence": thickness of the FIRST contiguous block of matching layers, at ANY depth within the interval
- "from_surface": thickness of the contiguous block of matching layers that STARTS at the surface (or at depth_min).
  It is 0 if the top layer does not match. Use this for overburden, cover and top layers.

### Scalar models (marked SCALAR or SCALAR-DISCRETE above)
These store a single value per realization, not a depth profile. For scalar models:
- Omit ALL thickness fields (`thickness_mode`, `thickness_comparison`, `thickness_threshold`, `depth_min`, `depth_max`).
- Use only `im`, `value_comparison`, `value_threshold`, and optionally `negate`.
  For SCALAR-DISCRETE models use `classes` instead of `value_comparison` and `value_threshold`.

## Available Prior Models

{models_text}

{context_text}## Metric fields (for percentile and volume queries)

A metric object defines WHAT to measure per realization (no comparison or threshold).
It uses the same fields as a constraint, minus: thickness_comparison, thickness_threshold, negate.

| Field            | Type      | Required          | Valid values                        | Description                                   |
|------------------|-----------|-------------------|-------------------------------------|-----------------------------------------------|
| im               | int       | always            | 1, 2, 3, ...                        | Prior model index                             |
| classes          | list[int] | DISCRETE only     | class IDs from the model            | Thickness of these classes is measured        |
| value_comparison | str       | CONTINUOUS only   | "<", "<=", ">" or ">="              | Condition on value before measuring thickness |
| value_threshold  | float     | CONTINUOUS only   | any float                           | Threshold for the value condition             |
| thickness_mode   | str       | depth models only | "cumulative", "first_occurrence" or "from_surface" | How to aggregate thickness     |
| depth_min        | float     | optional          | any float                           | Upper depth boundary [m]                      |
| depth_max        | float     | optional          | any float                           | Lower depth boundary [m]                      |
| depth_max_im     | int       | optional          | SCALAR model im                     | Per-realization depth_max from scalar model   |
| depth_min_im     | int       | optional          | SCALAR model im                     | Per-realization depth_min from scalar model   |

For SCALAR models used as a metric: returns the raw scalar value; no thickness fields needed.

For a volume query, use a thickness metric on a depth model (DISCRETE or CONTINUOUS): the volume
is the thickness times the area of each location.

## Examples

### Example 1: Discrete cumulative constraint
Query: "Probability that cumulative clay thickness exceeds 10 m within 0–30 m depth"
```json
{{
  "interpretation": "Probability that the cumulative thickness of clay (class 2) exceeds 10 m within 0–30 m depth.",
  "query_type": "probability",
  "constraints": [
    {{
      "im": 2,
      "classes": [2],
      "thickness_mode": "cumulative",
      "thickness_comparison": ">",
      "thickness_threshold": 10.0,
      "depth_min": 0.0,
      "depth_max": 30.0,
      "negate": false
    }}
  ]
}}
```

### Example 2: Continuous cumulative constraint
Query: "Probability that resistivity is below 100 ohm-m for at least 25 m within 0–50 m"
```json
{{
  "interpretation": "Probability that resistivity (im=1) is below 100 ohm-m for a cumulative thickness of at least 25 m within 0–50 m depth.",
  "query_type": "probability",
  "constraints": [
    {{
      "im": 1,
      "value_comparison": "<",
      "value_threshold": 100.0,
      "thickness_mode": "cumulative",
      "thickness_comparison": ">=",
      "thickness_threshold": 25.0,
      "depth_min": 0.0,
      "depth_max": 50.0,
      "negate": false
    }}
  ]
}}
```

### Example 3: Multi-constraint AND
Query: "Probability that clay > 5 m within 0–20 m AND resistivity > 500 ohm-m for >= 1 m within 20–60 m"
```json
{{
  "interpretation": "Probability that cumulative clay (class 2) thickness exceeds 5 m within 0–20 m AND resistivity (im=1) exceeds 500 ohm-m for at least 1 m within 20–60 m. Both constraints must hold simultaneously.",
  "query_type": "probability",
  "constraints": [
    {{
      "im": 2,
      "classes": [2],
      "thickness_mode": "cumulative",
      "thickness_comparison": ">",
      "thickness_threshold": 5.0,
      "depth_min": 0.0,
      "depth_max": 20.0,
      "negate": false
    }},
    {{
      "im": 1,
      "value_comparison": ">",
      "value_threshold": 500.0,
      "thickness_mode": "cumulative",
      "thickness_comparison": ">=",
      "thickness_threshold": 1.0,
      "depth_min": 20.0,
      "depth_max": 60.0,
      "negate": false
    }}
  ]
}}
```

### Example 4: Layer at the surface
Query: "Probability that the clay layer at the surface is less than 3 m thick"
```json
{{
  "interpretation": "Probability that the block of clay (class 2) starting at the surface is less than 3 m thick (0 m if there is no clay at the surface), within 0–30 m depth.",
  "query_type": "probability",
  "constraints": [
    {{
      "im": 2,
      "classes": [2],
      "thickness_mode": "from_surface",
      "thickness_comparison": "<",
      "thickness_threshold": 3.0,
      "depth_min": 0.0,
      "depth_max": 30.0,
      "negate": false
    }}
  ]
}}
```

### Example 5: Scalar model query (no thickness fields)
Query: "Probability that the water table is shallower than 5 m"
```json
{{
  "interpretation": "Probability that the water table depth (im=3, SCALAR) is less than 5 m.",
  "query_type": "probability",
  "constraints": [
    {{
      "im": 3,
      "value_comparison": "<",
      "value_threshold": 5.0,
      "negate": false
    }}
  ]
}}
```

### Example 6: Cross-model depth constraint (dynamic depth bound from scalar model)
Query: "Probability that Sand and Grus have a cumulative thickness above the water table exceeding 5 m"
```json
{{
  "interpretation": "Probability that Sand (class 1) and Grus (class 2) have a cumulative thickness exceeding 5 m within the zone above the water table (im=3), starting from the surface.",
  "query_type": "probability",
  "constraints": [
    {{
      "im": 2,
      "classes": [1, 2],
      "thickness_mode": "cumulative",
      "thickness_comparison": ">",
      "thickness_threshold": 5.0,
      "depth_min": 0.0,
      "depth_max_im": 3,
      "negate": false
    }}
  ]
}}
```

### Example 7: Percentile query — thickness distribution
Query: "What are the p5, p50, and p95 of the cumulative thickness of Sand and Grus within 0 to 30 m depth?"
```json
{{
  "interpretation": "P5/P50/P95 of the cumulative thickness of Sand (class 1) and Grus (class 2) within 0–30 m depth.",
  "query_type": "percentile",
  "metric": {{
    "im": 2,
    "classes": [1, 2],
    "thickness_mode": "cumulative",
    "depth_min": 0.0,
    "depth_max": 30.0
  }},
  "percentiles": [5, 50, 95]
}}
```

### Example 8: Percentile query — cross-model depth bound
Query: "What is the typical (median) thickness of Sand and Grus above the water table?"
```json
{{
  "interpretation": "P5/P50/P95 of the cumulative thickness of Sand (class 1) and Grus (class 2) above the water table (depth bounded per realization by im=3).",
  "query_type": "percentile",
  "metric": {{
    "im": 2,
    "classes": [1, 2],
    "thickness_mode": "cumulative",
    "depth_min": 0.0,
    "depth_max_im": 3
  }},
  "percentiles": [5, 50, 95]
}}
```

### Example 9: Volume query — total volume
Query: "What is the total volume of Sand and Grus within the top 30 m?"
```json
{{
  "interpretation": "P5/P50/P95 of the total volume of Sand (class 1) and Grus (class 2) within 0–30 m depth, summed over the selected locations.",
  "query_type": "volume",
  "metric": {{
    "im": 2,
    "classes": [1, 2],
    "thickness_mode": "cumulative",
    "depth_min": 0.0,
    "depth_max": 30.0
  }},
  "percentiles": [5, 50, 95]
}}
```

### Example 10: Volume query — producible volume (metric counted only where constraints hold)
Query: "How much Sand and Grus can be extracted where the overburden is less than 2 m thick?"
```json
{{
  "interpretation": "P5/P50/P95 of the total volume of Sand (class 1) and Grus (class 2), counted only where the block of other material starting at the surface (the overburden) is less than 2 m thick.",
  "query_type": "volume",
  "metric": {{
    "im": 2,
    "classes": [1, 2],
    "thickness_mode": "cumulative",
    "depth_min": 0.0
  }},
  "constraints": [
    {{
      "im": 2,
      "classes": [3, 4, 5],
      "thickness_mode": "from_surface",
      "thickness_comparison": "<",
      "thickness_threshold": 2.0,
      "depth_min": 0.0,
      "negate": false
    }}
  ],
  "percentiles": [5, 50, 95]
}}
```

### Example 11: Volume query — area where a condition holds
Query: "How large is the area in Area 2 where clay is thicker than 10 m within 0–30 m?"
```json
{{
  "interpretation": "P5/P50/P95 of the total area where the cumulative clay (class 2) thickness exceeds 10 m within 0–30 m depth. The area ('Area 2') is chosen separately.",
  "query_type": "volume",
  "constraints": [
    {{
      "im": 2,
      "classes": [2],
      "thickness_mode": "cumulative",
      "thickness_comparison": ">",
      "thickness_threshold": 10.0,
      "depth_min": 0.0,
      "depth_max": 30.0,
      "negate": false
    }}
  ],
  "percentiles": [5, 50, 95]
}}
```

## Instructions

- Respond with ONLY a valid JSON object. No markdown fences, no extra commentary.
- Always include "interpretation" (1–2 sentences) and "query_type" ("probability", "percentile" or "volume").
- Use "volume" only when the user asks for a total (volume or area) over locations; use
  "percentile" when they ask for the thickness or value distribution at each location.
- Use only the model indices (im) and class IDs listed under Available Prior Models above.
- If the query cannot be expressed with the available schema and models, respond with exactly:
  UNSUPPORTED: <brief reason>
- Do not invent class IDs or model indices that are not listed above.
"""
    return prompt


def _litellm_extra(model):
    """Return extra kwargs for litellm.completion on Ollama models.

    Disables thinking, and routes to a remote Ollama server when
    OLLAMA_API_BASE or OLLAMA_HOST is set. litellm only reads
    OLLAMA_API_BASE itself; OLLAMA_HOST is the standard Ollama client
    variable, honored here so both are respected.
    """
    if model.startswith('ollama'):
        extra = {'extra_body': {'think': False}}
        host = os.environ.get('OLLAMA_API_BASE') or os.environ.get('OLLAMA_HOST')
        if host:
            extra['api_base'] = host.rstrip('/')
        return extra
    return {}


def query_from_text(text, f_prior_h5, model=DEFAULT_LLM, api_key=None, max_tokens=16000, verbose=False, system_prompt=None, context=None):
    """
    Translate a natural-language query into a query dict using an LLM.

    Uses LiteLLM to interpret the user's text query in the context of the
    available prior models and the integrate query schema, returning a query
    dict and a plain-English interpretation of what the LLM understood.

    Parameters
    ----------
    text : str
        Natural language description of the query, e.g.
        "What is the probability that cumulative clay thickness exceeds 10 m?".
    f_prior_h5 : str
        Path to the prior HDF5 file. Model metadata (class names, depth ranges,
        discrete/continuous type) is read automatically and included in the
        LLM prompt so the model knows what constraints are valid.
    model : str, optional
        LiteLLM model string (default: ``DEFAULT_LLM``, 'anthropic/claude-sonnet-5-6'). Any
        LiteLLM-supported model works, e.g. 'openai/gpt-4o'.
    api_key : str, optional
        Provider API key. If None, the relevant environment variable
        (e.g. ANTHROPIC_API_KEY) is used.
    verbose : bool, optional
        If True, print the system prompt and LLM response for inspection.
    system_prompt : str, optional
        Custom system prompt overriding the default built from the prior file.
        Use to hand-tune the translation instructions (model list and schema
        context). The effective prompt is still returned for inspection.
    context : str, optional
        Additional use-case context from an expert user, as a string or a path
        to a text/markdown file. Use it to define project vocabulary (e.g.
        "clay" means classes 2 and 3 of im=2), default depth intervals, or
        typical thresholds. It is added as a "Use-case context" section after
        the list of available prior models. If ``system_prompt`` is also given,
        the context section is appended to it. Default None: prompt unchanged.

    Returns
    -------
    query_dict : dict
        Query dict ready to pass to ig.query(f_post_h5, query_dict). Three
        types: probability (``"constraints"``), percentile (``"metric"``,
        optionally gated by ``"constraints"``), and volume
        (``"query_type": "volume"``, a total volume or area over locations).
        ``ig.query`` routes a volume dict to :func:`query_volume`; which
        soundings to sum over and which realizations to use are passed there,
        e.g. ``ig.query(f_post_h5, query_dict, area=AREA, method='realization',
        i_use_key='i_use_3d')``.
    interpretation : str
        Plain English confirmation of what the LLM understood the query to mean.
        Check this before running ig.query() to catch misunderstandings cheaply.
    system_prompt : str
        The full system prompt sent to the LLM. Useful for inspection and debugging.

    Raises
    ------
    ImportError
        If the litellm package is not installed.
    ValueError
        If the LLM reports the query is unsupported, or if the response
        cannot be parsed as valid JSON.

    Notes
    -----
    Requires either the api_key parameter or the relevant provider environment
    variable to be set. Install the dependency with: pip install litellm

    Examples
    --------
    >>> import integrate as ig
    >>> query_dict, interpretation, system_prompt = ig.query_from_text(
    ...     "Probability that cumulative clay thickness > 10 m within 0-30 m",
    ...     f_prior_h5='prior.h5',
    ...     api_key='sk-ant-...',
    ... )
    >>> print(interpretation)
    >>> P, meta = ig.query('posterior.h5', query_dict)
    >>> ig.query_plot(P, meta)

    Add use-case context (string or path to a .md/.txt file):

    >>> ctx = '"Clay" means classes 2 and 3 of im=2. "Shallow" means 0-20 m.'
    >>> query_dict, interpretation, _ = ig.query_from_text(
    ...     "Is there more than 5 m of shallow clay?", 'prior.h5', context=ctx)
    """
    try:
        import litellm
    except ImportError:
        raise ImportError(
            "The 'litellm' package is required for query_from_text(). "
            "Install it with: pip install litellm"
        )

    if system_prompt is None:
        system_prompt = _build_llm_system_prompt(f_prior_h5, context=context)
    else:
        context_text = _llm_context_section(_resolve_llm_context(context))
        if context_text:
            system_prompt = system_prompt.rstrip() + "\n\n" + context_text.rstrip() + "\n"

    if verbose:
        print("=== SYSTEM PROMPT ===")
        print(system_prompt)
        print("=== USER TEXT ===")
        print(text)

    def _strip_fences(s):
        if s.startswith("```"):
            s = s.split("\n", 1)[-1]
            if s.endswith("```"):
                s = s.rsplit("```", 1)[0].strip()
        return s

    def complete(messages):
        response_obj = litellm.completion(
            model=model,
            max_tokens=max_tokens,
            messages=messages,
            api_key=api_key,
            **_litellm_extra(model),
        )
        response = _strip_fences((response_obj.choices[0].message.content or '').strip())
        if not response:
            raise ValueError(
                f"Model '{model}' returned empty content. "
                "If this is a thinking model (e.g. Qwen3, DeepSeek-R1), ensure /no_think "
                "is in the prompt or increase max_tokens."
            )
        if verbose:
            print("=== LLM RESPONSE ===")
            print(response)
        if response.startswith("UNSUPPORTED:"):
            reason = response[len("UNSUPPORTED:"):].strip()
            raise ValueError(f"Query cannot be expressed with the current schema: {reason}")
        return response

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]
    response = complete(messages)
    try:
        parsed = json.loads(response)
    except json.JSONDecodeError:
        if verbose:
            print("=== JSON PARSE FAILED — RETRYING ===")
        response = complete(messages + [
            {"role": "assistant", "content": response},
            {"role": "user", "content": "Your response was not valid JSON. Output ONLY the JSON object with no extra text, no markdown fences, no explanation."},
        ])
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError as e2:
            raise ValueError(
                f"LLM response could not be parsed as JSON after retry: {e2}\nRaw response:\n{response}"
            )

    query_dict, interpretation = _normalize_llm_query(parsed)
    print(f"Interpretation: {interpretation}")
    return query_dict, interpretation, system_prompt


def _normalize_llm_query(parsed):
    """
    Turn the parsed LLM response into a canonical query dict.

    Parameters
    ----------
    parsed : dict
        JSON object from the LLM, with ``interpretation``, ``query_type`` and
        the query keys.

    Returns
    -------
    query_dict : dict
        - probability: ``{'constraints': [...]}``
        - percentile:  ``{'metric': {...}, 'percentiles': [...]}`` plus
          ``'constraints'`` if the LLM gave any (they gate the metric)
        - volume:      ``{'query_type': 'volume', 'percentiles': [...]}`` plus
          ``'metric'`` and/or ``'constraints'``. :func:`query` routes it to
          :func:`query_volume`.
    interpretation : str
    """
    parsed = dict(parsed)
    interpretation = parsed.pop('interpretation', '')
    query_type = parsed.pop('query_type', 'probability')
    constraints = parsed.get('constraints') or []
    percentiles = parsed.get('percentiles') or [5, 50, 95]

    if query_type == 'volume':
        query_dict = {'query_type': 'volume'}
        if parsed.get('metric'):
            query_dict['metric'] = parsed['metric']
        if constraints:
            query_dict['constraints'] = constraints
        if 'metric' not in query_dict and 'constraints' not in query_dict:
            raise ValueError("LLM returned a volume query with neither 'metric' nor 'constraints'.")
        query_dict['percentiles'] = percentiles
    elif query_type == 'percentile':
        if not parsed.get('metric'):
            raise ValueError("LLM returned a percentile query without 'metric'.")
        query_dict = {'metric': parsed['metric'], 'percentiles': percentiles}
        if constraints:
            query_dict['constraints'] = constraints
    else:
        # probability (default, backward compatible)
        if not constraints:
            raise ValueError("LLM returned a probability query without 'constraints'.")
        query_dict = {'constraints': constraints}
    return query_dict, interpretation


def title_from_json(file_json, f_prior_h5=None, model=DEFAULT_LLM,
                    api_key=None, showInfo=1):
    """
    Return a plain-language description of what a query JSON dict will do.

    Uses an LLM to produce a short human-readable summary suitable for a figure
    title or log message. If the LLM is unavailable (missing package, no API key,
    network error), returns an empty string.

    Parameters
    ----------
    file_json : str or dict
        Path to a query JSON file, or a query dict directly (e.g. from
        ``ig.load_query()``).
    f_prior_h5 : str, optional
        Path to the prior HDF5 file. When provided, real model names, depth
        ranges, and class labels are included in the prompt so the description
        uses geological names instead of numeric model/class IDs.
    model : str, optional
        LiteLLM model string (default: ``DEFAULT_LLM``, 'anthropic/claude-sonnet-5-6').
    api_key : str, optional
        Provider API key. If None, the relevant environment variable is used.
    showInfo : int, optional
        0 = silent; 1 = print a message when the LLM cannot be reached (default);
        2 = also print the exception detail.

    Returns
    -------
    description : str
        One-sentence plain-English summary of the query, or an empty string if
        the LLM could not be reached.

    Examples
    --------
    >>> description = ig.title_from_json('my_query.json')
    >>> description = ig.title_from_json('my_query.json', f_prior_h5='prior.h5')
    >>> query = ig.load_query('query_ex1.json')
    >>> title = ig.title_from_json(query, f_prior_h5='prior.h5')
    >>> title = ig.title_from_json(query, showInfo=0)  # silent on failure
    """
    try:
        import litellm
    except ImportError:
        if showInfo >= 1:
            print("[ig.title_from_json] LLM unavailable: 'litellm' package not installed "
                  "(pip install litellm). Returning empty description.")
        return ''

    if isinstance(file_json, str):
        try:
            with open(file_json, 'r') as fh:
                query_dict = json.load(fh)
        except Exception as e:
            if showInfo >= 1:
                print(f"[ig.title_from_json] Could not read query file: {e}")
            return ''
    else:
        query_dict = dict(file_json)

    # Collect the im indices referenced by this query (constraints and metric)
    try:
        needed_ims = _query_needed_ims(query_dict)
    except ValueError as e:
        if showInfo >= 1:
            print(f"[ig.title_from_json] Invalid query: {e}")
        return ''

    # Build an optional model-context block from the prior file
    model_context = ''
    if f_prior_h5 and needed_ims:
        try:
            lines = ['Available models referenced in this query:']
            for im in sorted(needed_ims):
                info = get_prior_model_info(f_prior_h5, im)
                z = info['z']
                depth_min, depth_max = float(z[0]), float(z[-1])
                is_scalar = (depth_max - depth_min) == 0 or len(z) - 1 == 0
                name = info['name']
                if is_scalar:
                    kind = 'scalar-discrete' if info['is_discrete'] else 'scalar'
                    lines.append(f"  im={im}: '{name}' ({kind})")
                elif info['is_discrete']:
                    lines.append(f"  im={im}: '{name}' (discrete), depth {depth_min:.1f}–{depth_max:.1f} m")
                    if info['class_id'] is not None and info['class_name'] is not None:
                        ids = info['class_id'].flatten()
                        names = info['class_name'].flatten()
                        for cid, cname in zip(ids, names):
                            lines.append(f"    class {int(cid)} = {cname}")
                else:
                    lines.append(f"  im={im}: '{name}' (continuous), depth {depth_min:.1f}–{depth_max:.1f} m")
            model_context = '\n'.join(lines)
        except Exception:
            model_context = ''

    system_prompt = (
        "You are a geophysics assistant for the INTEGRATE probabilistic inversion module. "
        "The user will provide a query dict in JSON format. "
        "Suggest a short figure title (max ~10 words) for the result this query produces. "
        "A 'constraints' list alone gives a probability; a 'metric' gives percentiles of a "
        "thickness or value, counted only where any 'constraints' hold; "
        "'query_type': 'volume' gives a total volume (metric) or area (constraints only). "
        "Use geological language and real model/class names where available. "
        "Write the title in title case. Do not start with 'Computes', 'Shows', or 'Displays'. "
        "Do not include JSON syntax. Reply with only the title — no preamble, no full stop."
    )
    if model_context:
        system_prompt += f"\n\n{model_context}"

    try:
        response_obj = litellm.completion(
            model=model,
            max_tokens=4096,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(query_dict)},
            ],
            api_key=api_key,
            **_litellm_extra(model),
        )
        description = (response_obj.choices[0].message.content or '').strip()
        return description
    except Exception as e:
        if showInfo >= 1:
            print(f"[ig.title_from_json] LLM call failed — returning empty description. "
                  f"Use ig.query_test_llm() to diagnose. (model='{model}')")
        if showInfo >= 2:
            print(f"  Detail: {e}")
        return ''


def query_test_llm(model=DEFAULT_LLM, api_key=None, verbose=1):
    """
    Test whether a given LLM model and API key are working correctly.

    Sends a minimal JSON-generation prompt and checks that the response is
    valid JSON. Prints a summary and returns a status dict.

    Parameters
    ----------
    model : str, optional
        LiteLLM model string (default: ``DEFAULT_LLM``, 'anthropic/claude-sonnet-5-6').
    api_key : str, optional
        Provider API key. If None, the relevant environment variable is used.
    verbose : int, optional
        0 = silent, 1 = summary only (default), 2 = full response included.

    Returns
    -------
    result : dict
        Keys: 'ok' (bool), 'model', 'response' (str or None), 'error' (str or None).
    """
    try:
        import litellm
    except ImportError:
        raise ImportError(
            "The 'litellm' package is required. Install it with: pip install litellm"
        )

    test_prompt = 'Reply with exactly this JSON and nothing else: {"status": "ok"}'
    result = {'ok': False, 'model': model, 'response': None, 'error': None}

    try:
        response_obj = litellm.completion(
            model=model,
            max_tokens=4096,
            messages=[{"role": "user", "content": test_prompt}],
            api_key=api_key,
            **_litellm_extra(model),
        )
        msg = response_obj.choices[0].message
        raw = (msg.content or '').strip()
        # strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
            if raw.endswith("```"):
                raw = raw.rsplit("```", 1)[0].strip()
        result['response'] = raw

        if not raw:
            reasoning = getattr(msg, 'reasoning_content', None)
            hint = " (model returned empty content — it may be a thinking model with all tokens used for reasoning)" if not reasoning else f" (content was empty; reasoning_content present, length {len(reasoning)})"
            raise ValueError(f"Empty response from model{hint}")

        json.loads(raw)  # validate JSON
        result['ok'] = True
        if verbose >= 1:
            print(f"[query_test_llm] OK — model '{model}' responded with valid JSON.")
        if verbose >= 2:
            print(f"  Response: {raw}")
    except Exception as e:
        result['error'] = str(e)
        if verbose >= 1:
            print(f"[query_test_llm] FAILED — model '{model}'")
            print(f"  Error: {e}")
        if verbose >= 2 and result['response']:
            print(f"  Raw response: {result['response']}")

    return result


# ----------------------------------------------------------------------
# Coherent-area search: grow a connected high-probability region
# ----------------------------------------------------------------------
import heapq
from scipy.spatial import Voronoi, ConvexHull
from shapely import concave_hull, voronoi_polygons, distance
from shapely import points as sh_points
from shapely import MultiPoint, STRtree
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union


def voronoi_graph(X, Y):
    """(vor, neighbors): scipy Voronoi object + neighbour-index lists (cells sharing an edge).

    Fails on exactly-duplicated coordinates -- deduplicate X, Y first if that happens.
    """
    vor = Voronoi(np.column_stack([X, Y]))
    nb = [set() for _ in range(len(X))]
    for a, b in vor.ridge_points:
        nb[a].add(int(b))
        nb[b].add(int(a))
    return vor, [sorted(s) for s in nb]


def voronoi_cells_ordered(X, Y, boundary):
    """Per-sounding Voronoi cell polygons, in input order, clipped to `boundary`.

    Always returns exactly ``len(X)`` entries with ``cells[i]`` belonging to
    sounding ``i`` (each cell is matched to the sounding point it contains, or
    the nearest sounding as a fallback), so ``cells`` / ``cell_area`` stay
    aligned with ``X`` / ``Y`` / ``P``.
    """
    XY = np.column_stack([X, Y])
    raw = list(voronoi_polygons(MultiPoint(XY), extend_to=boundary).geoms)
    tree = STRtree([Point(xy) for xy in XY])
    cells = [None] * len(XY)
    for cell in raw:
        inside = tree.query(cell, predicate="contains")
        idx = int(inside[0]) if len(inside) else int(tree.nearest(cell.centroid))
        cells[idx] = cell.intersection(boundary)
    return cells


def sounding_cell_area(X, Y, hull_ratio=0.10, polygon=None):
    """Representative area of each sounding: its Voronoi cell clipped to the survey outline.

    The survey outline is a concave hull of the soundings (convex-hull
    fallback), so cells on the survey rim get a finite, meaningful area.

    Parameters
    ----------
    X, Y : ndarray (N,) or (N, 1)
        Sounding coordinates [m].
    hull_ratio : float, optional
        Concave-hull tightness for the survey outline (0 = tight, 1 = convex).
    polygon : shapely geometry, optional
        If given, the cells are also clipped to this polygon; soundings whose
        cell lies outside it get area 0.

    Returns
    -------
    cell_area : ndarray (N,)
        Area [m^2] of each sounding's clipped cell.
    cells : list
        Clipped cell polygons, aligned with ``X``/``Y`` (None/empty if outside).
    boundary : shapely Polygon
        The survey outline.
    """
    X = np.asarray(X, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float).ravel()
    XY = np.column_stack([X, Y])
    boundary = concave_hull(MultiPoint(XY), ratio=hull_ratio)
    if boundary.geom_type == "MultiPolygon":
        boundary = max(boundary.geoms, key=lambda g: g.area)
    if boundary.is_empty or boundary.geom_type != "Polygon":
        boundary = Polygon(XY[ConvexHull(XY).vertices])         # convex-hull fallback
    cells = voronoi_cells_ordered(X, Y, boundary)
    if polygon is not None:
        cells = [c.intersection(polygon) if (c is not None and not c.is_empty) else c
                 for c in cells]
    cell_area = np.array([c.area if (c is not None and not c.is_empty) else 0.0
                          for c in cells])
    return cell_area, cells, boundary


def touching_neighbors(neighbors, cells, min_shared=1e-6):
    """Keep only neighbour pairs whose clipped Voronoi cells share an edge.

    ``voronoi_graph`` links soundings by the *unclipped* Voronoi ridges. After
    the cells are clipped to the survey outline, two linked cells may no longer
    touch (e.g. across a gap between survey parts). Growing a region over such
    links makes it jump across the gap, so its cells fall apart into several
    pieces. This returns the adjacency restricted to cells that share a
    boundary of length > ``min_shared`` [m].

    Parameters
    ----------
    neighbors : list[list[int]]
        Adjacency from :func:`voronoi_graph`.
    cells : list
        Clipped cell polygons (None/empty for cells outside the outline).
    min_shared : float, optional
        Minimum shared boundary length [m] (default 1e-6).

    Returns
    -------
    list[list[int]]
        Filtered adjacency, same format as ``neighbors``.
    """
    n = len(neighbors)
    keep = [set() for _ in range(n)]
    for i in range(n):
        ci = cells[i]
        if ci is None or ci.is_empty:
            continue
        for j in neighbors[i]:
            if j <= i:
                continue
            cj = cells[j]
            if cj is None or cj.is_empty:
                continue
            if ci.intersection(cj).length > min_shared:
                keep[i].add(j)
                keep[j].add(i)
    return [sorted(s) for s in keep]


def cells_to_polygon(cells, mask, seed=None):
    """Union of the masked Voronoi cells -> a single shapely Polygon.

    If the union falls apart into several parts, the part containing the cell
    of ``seed`` is returned (the largest part if ``seed`` is None), and a
    warning gives the area that is left out of the outline.
    """
    poly = unary_union([c for i, c in enumerate(cells)
                        if c is not None and mask[i]]).buffer(0)
    if poly.geom_type == "MultiPolygon":
        parts = list(poly.geoms)
        chosen = None
        if seed is not None and cells[seed] is not None and not cells[seed].is_empty:
            pt = cells[seed].representative_point()
            chosen = next((g for g in parts if g.buffer(1e-6).contains(pt)), None)
        if chosen is None:
            chosen = max(parts, key=lambda g: g.area)
        dropped = poly.area - chosen.area
        print("cells_to_polygon: region has %d separate parts; outline shows the %s part "
              "(%.0f m^2 not in the outline)"
              % (len(parts), 'seed' if seed is not None else 'largest', dropped))
        poly = chosen
    return poly


def flag_edge_cells(X, Y, vor, cells, boundary, edge_buffer=None, k=6.0, elong_max=None):
    """Boolean `good` mask -- False for edge-affected soundings on the sparse survey rim.

    A sounding is dropped if its Voronoi cell is unbounded (a convex-hull
    vertex), or if it lies within `edge_buffer` of the survey outline AND its
    cell is either much larger than the interior-median cell (> k x) or very
    elongated (perimeter^2 / (4 pi area) > elong_max). Large cells that are
    NOT near the rim (interior data gaps) are kept.

    Returns (good, edge_affected, info).
    """
    n = len(X)
    area = np.array([c.area if (c is not None and not c.is_empty) else 0.0 for c in cells])
    peri = np.array([c.length if (c is not None and not c.is_empty) else 0.0 for c in cells])

    # unbounded Voronoi cell -> the sounding is a convex-hull vertex -> definitely edge
    is_open = np.array([
        (len(vor.regions[vor.point_region[i]]) == 0) or (-1 in vor.regions[vor.point_region[i]])
        for i in range(n)])

    if edge_buffer is None:
        base = area[(~is_open) & (area > 0)]
        edge_buffer = 2.0 * np.sqrt(np.median(base)) if base.size else 0.0

    near_boundary = distance(sh_points(np.asarray(X), np.asarray(Y)), boundary.exterior) < edge_buffer

    interior = (~is_open) & (~near_boundary) & (area > 0)
    a_med = float(np.median(area[interior])) if interior.any() else float(np.median(area[area > 0]))
    oversized = area > k * a_med

    if elong_max is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
            elong = peri ** 2 / (4.0 * np.pi * np.where(area > 0, area, np.nan))
        stretched = np.nan_to_num(elong, nan=0.0) > elong_max
    else:
        stretched = np.zeros(n, dtype=bool)

    edge_affected = is_open | (near_boundary & (oversized | stretched))
    info = dict(edge_buffer=float(edge_buffer), a_med=a_med,
                n_open=int(is_open.sum()), n_near=int(near_boundary.sum()),
                n_dropped=int(edge_affected.sum()))
    return ~edge_affected, edge_affected, info


def grow_connected_region(P, neighbors, cell_area, p_min, max_area_m2=None, seed=None):
    """Grow one connected high-probability region outward from a seed sounding.

    Starting at ``seed``, repeatedly add the adjacent sounding with the highest
    ``P``, keeping only those with ``P >= p_min``.  Growth stops on its own when
    no untried adjacent sounding is likely enough, or when the accumulated area
    reaches ``max_area_m2`` (if given).

    This is the pure graph step -- it needs a pre-built adjacency graph and
    per-sounding areas but no Voronoi/shapely.  Use :func:`find_coherent_area`
    for the full geometry pipeline (Voronoi + edge filter + boundary polygon).

    Parameters
    ----------
    P : ndarray (N,)
        Per-sounding score/probability; ``NaN``/``-inf`` soundings are never
        added (use this to make edge-dropped soundings unreachable).
    neighbors : list of iterable of int
        Adjacency graph; ``neighbors[i]`` = indices of soundings adjacent to i.
    cell_area : ndarray (N,)
        Per-sounding representative area [m^2]; summed into ``area``.
    p_min : float
        Inclusion cutoff -- the region grows while the best neighbour has
        ``P >= p_min``.
    max_area_m2 : float, optional
        Hard cap on the accumulated area [m^2]; None = no cap.
    seed : int, optional
        Starting sounding index; None -> argmax of ``P``.

    Returns
    -------
    indices : ndarray (M,) int
        Indices of the soundings in the grown region (includes the seed).
    area : float
        Accumulated area [m^2], sum of ``cell_area`` over ``indices``.
    order : list of int
        ``indices`` in the order they were added (growth path; order[0] = seed).
    """
    P = np.where(np.isfinite(P), P, -np.inf)
    if seed is None:
        seed = int(np.argmax(P))
    in_region = np.zeros(len(P), dtype=bool)
    in_region[seed] = True
    area = float(cell_area[seed])
    order = [seed]
    seen = np.zeros(len(P), dtype=bool)
    seen[seed] = True
    frontier = []                       # max-heap on P via negative key
    for j in neighbors[seed]:
        heapq.heappush(frontier, (-P[j], j))
        seen[j] = True
    while frontier:
        if max_area_m2 is not None and area >= max_area_m2:
            break
        negp, j = heapq.heappop(frontier)
        if -negp < p_min:               # best remaining neighbour is below cutoff -> done
            break
        if in_region[j]:
            continue
        in_region[j] = True
        area += float(cell_area[j])
        order.append(j)
        for k in neighbors[j]:
            if not seen[k]:
                heapq.heappush(frontier, (-P[k], k))
                seen[k] = True
    return np.asarray(order, dtype=int), area, order


def find_coherent_area(X, Y, P, p_min, X_center=None, Y_center=None, max_area_m2=None,
                       seed_index=None, xy=None,
                       hull_ratio=0.10, edge_buffer=None, cell_area_k=6.0, elong_max=4.0):
    """Grow one coherent high-probability area and return its indices + polygon.

    Full geometry pipeline in one call.  From the sounding coordinates a
    Voronoi tessellation defines the adjacency graph and the per-sounding cell
    areas; the cells are clipped to a concave hull of the survey so their areas
    are meaningful.  Edge-affected soundings (huge, badly constrained cells on
    the sparse survey rim) are dropped -- they can neither seed a region nor be
    reached by growth.  A connected region is then grown with
    :func:`grow_connected_region` and its boundary returned as a polygon.
    Two soundings are neighbours only if their clipped cells share an edge
    (:func:`touching_neighbors`), so the region cannot jump across gaps in the
    survey and its outline is one piece that contains the seed.

    Parameters
    ----------
    X, Y : ndarray (N,) or (N, 1)
        Sounding coordinates [m]; column vectors (raw HDF5) are flattened.
    P : ndarray (N,) or (N, 1)
        Per-sounding probability/score, aligned with ``X``/``Y``.  Soundings
        failing the edge filter are made unreachable internally.
    p_min : float
        Inclusion probability cutoff (the region "width"/area knob).
    X_center, Y_center : float, optional
        Seed the region near this (x, y) -- the nearest *kept* sounding is used
        as the center.  If both are None (and no ``seed_index``/``xy``), the
        sounding with the maximum ``P`` is used.  The resolved center is
        returned in the output as ``X_center`` / ``Y_center``.
    max_area_m2 : float, optional
        Hard cap on the region area [m^2]; None = no cap.
    seed_index : int, optional
        Seed at this exact sounding index (bypasses ``X_center``/``Y_center``).
    xy : (float, float), optional
        Deprecated alias for ``(X_center, Y_center)``.  At most one seed
        selector (``X_center``/``Y_center``/``xy``, ``seed_index``) may be set.
    hull_ratio : float, optional
        Concave-hull tightness for the survey outline (0 = tight, 1 = convex).
    edge_buffer, cell_area_k, elong_max : optional
        Edge-filter parameters; see :func:`flag_edge_cells`.

    Returns
    -------
    region : dict
        ``idx`` (int (M,) region sounding indices), ``polygon`` (shapely
        Polygon outline), ``seed`` (int), ``area`` (float [m^2]), ``order``
        (list[int] growth path), ``X_center`` / ``Y_center`` (float -- the
        sounding coordinates actually used as the region center/seed: the
        requested ``X_center``/``Y_center`` snapped to its nearest sounding, or
        the argmax-``P`` sounding if no center was given), plus the reusable
        Voronoi scaffold:
        ``vor`` (scipy Voronoi), ``neighbors`` (list[list[int]] adjacency of
        clipped cells sharing an edge), ``cells``
        (per-sounding clipped cell polygons), ``cell_area`` ((N,) float),
        ``boundary`` (concave survey outline Polygon), ``good`` ((N,) bool
        edge-filter keep mask) and ``mask`` ((N,) bool) -- ``mask[i] = i in idx``.
        To grow extra regions without recomputing the geometry, pass ``neighbors``
        and ``cell_area`` to :func:`grow_connected_region` (see the example).

    Examples
    --------
    >>> region = find_coherent_area(X, Y, P_raw, p_min=0.5)
    >>> region['idx'], region['polygon'].area, region['area']
    >>> # extra region on the same scaffold, no recompute:
    >>> idx2, area2, _ = grow_connected_region(
    ...     np.where(region['good'], P_raw, -np.inf),
    ...     region['neighbors'], region['cell_area'], p_min=0.5,
    ...     seed=region['seed'])
    """
    # Accept 1-D (N,) or column (N,1) arrays (raw HDF5 UTMX/UTMY are (N,1));
    # canonicalize to 1-D. A genuine N mismatch is still an error.
    X = np.asarray(X, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float).ravel()
    P = np.asarray(P, dtype=float).ravel()
    if not (X.size == Y.size == P.size):
        raise ValueError("X, Y and P must have the same length N (got %d / %d / %d)"
                         % (X.size, Y.size, P.size))
    # Resolve the optional center/seed selectors into a single target point.
    if (X_center is None) != (Y_center is None):
        raise ValueError("X_center and Y_center must be given together (or both None).")
    if xy is not None:
        if X_center is not None:
            raise ValueError("Give either X_center/Y_center or xy, not both.")
        X_center, Y_center = xy
    n_seed_selectors = int((X_center is not None) or (Y_center is not None)) + int(seed_index is not None)
    if n_seed_selectors > 1:
        raise ValueError("Give only one seed selector: X_center/Y_center (or xy), or seed_index.")

    # Voronoi adjacency graph + concave survey outline + per-sounding cells.
    vor, neighbors = voronoi_graph(X, Y)
    cell_area, cells, boundary = sounding_cell_area(X, Y, hull_ratio=hull_ratio)
    # Grow only through cells that still touch after clipping to the outline;
    # otherwise a region can jump across survey gaps and fall apart.
    neighbors = touching_neighbors(neighbors, cells)

    # Drop edge-affected soundings: they can neither seed nor join a region.
    good, _, _ = flag_edge_cells(X, Y, vor, cells, boundary,
                                 edge_buffer=edge_buffer, k=cell_area_k, elong_max=elong_max)
    good_P = good & np.isfinite(P)       # P is NaN where there is no posterior
    P_eff = np.where(good_P, P, -np.inf)

    # Resolve the seed: explicit index, nearest kept sounding to the requested
    # center, or (default) the highest-probability kept sounding.
    if seed_index is not None:
        seed = int(seed_index)
        if not good[seed]:
            raise ValueError("seed_index %d is an edge-affected (dropped) sounding" % seed)
        if not good_P[seed]:
            raise ValueError("seed_index %d has no probability (P is NaN)" % seed)
    elif X_center is not None:
        cand = np.where(good_P)[0]
        seed = int(cand[np.argmin((X[cand] - X_center) ** 2 + (Y[cand] - Y_center) ** 2)])
    else:
        seed = int(np.nanargmax(P_eff))

    idx, _, order = grow_connected_region(P_eff, neighbors, cell_area,
                                          p_min=p_min, max_area_m2=max_area_m2, seed=seed)
    mask = np.zeros(len(P), dtype=bool)
    mask[idx] = True
    polygon = cells_to_polygon(cells, mask, seed=seed)

    return {'idx': idx, 'polygon': polygon, 'seed': seed,
            'X_center': float(X[seed]), 'Y_center': float(Y[seed]),
            'area': float(cell_area[idx].sum()), 'order': order, 'mask': mask,
            'vor': vor, 'neighbors': neighbors, 'cells': cells,
            'cell_area': cell_area, 'boundary': boundary, 'good': good}


def region_volumes(pct, area):
    """Volume at each percentile, summed over an area's soundings.

    Parameters
    ----------
    pct : ndarray (N_sounding, N_pct)
        Per-sounding posterior thickness percentiles [m] (e.g. the array
        returned by ``ig.query(f_post_h5, {"metric": ..., "percentiles": ...})``).
    area : dict
        Must provide ``mask`` ((N,) bool -- which soundings to sum over) and
        ``cell_area`` ((N,) float [m^2] -- the representative area of each
        sounding). A dict returned by :func:`find_coherent_area` works directly;
        so does any ``{'mask': ..., 'cell_area': ...}`` (e.g. one built from the
        soundings inside a hand-drawn polygon).

    Returns
    -------
    ndarray (N_pct,)
        ``sum(pct[mask] * cell_area[mask])`` -- one volume [m^3] per percentile.
    """
    m = area['mask']
    return np.nansum(pct[m, :] * area['cell_area'][m, None], axis=0)


def _resolve_volume_area(area, X, Y, N_data, hull_ratio=0.10):
    """Turn the ``area`` argument of :func:`query_volume` into ``(mask, cell_area)``."""
    def _xy():
        if X is None or Y is None:
            raise ValueError("No UTMX/UTMY in the posterior/data file: pass area={'mask', 'cell_area'}.")
        return np.asarray(X, dtype=float).ravel(), np.asarray(Y, dtype=float).ravel()

    if isinstance(area, dict):
        mask = np.asarray(area['mask'], dtype=bool).ravel()
        cell_area = np.asarray(area['cell_area'], dtype=float).ravel()
    elif hasattr(area, 'geom_type'):                  # shapely polygon
        cell_area, _, _ = sounding_cell_area(*_xy(), hull_ratio=hull_ratio, polygon=area)
        mask = cell_area > 0
    else:
        cell_area, _, _ = sounding_cell_area(*_xy(), hull_ratio=hull_ratio)
        if area is None:
            mask = np.ones(N_data, dtype=bool)
        else:
            a = np.asarray(area).ravel()
            if a.dtype == bool:
                mask = a
            else:
                mask = np.zeros(N_data, dtype=bool)
                mask[a.astype(int)] = True
    if mask.size != N_data or cell_area.size != N_data:
        raise ValueError("area mask/cell_area have length %d/%d, but the posterior has %d soundings"
                         % (mask.size, cell_area.size, N_data))
    return mask, cell_area


def query_volume(f_post_h5, query_dict, area=None, method='sounding', i_use_key='i_use',
                 percentiles=None, hull_ratio=0.10, showInfo=1):
    """
    Total volume (or area) of a query, summed over a set of soundings.

    :func:`query` answers per sounding. This sums the answer over soundings,
    weighting each sounding by the area it represents (its Voronoi cell), and
    returns percentiles of the total.

    What is summed, per sounding *i* and realization *r* (``A_i`` = cell area):

    - ``"metric"`` only: ``metric[i,r] * A_i``. For a thickness metric this is
      a volume [m^3], e.g. the volume of class 5 in M2.
    - ``"constraints"`` only: ``valid[i,r] * A_i``, the area [m^2] where the
      query holds.
    - both: ``metric[i,r] * valid[i,r] * A_i``, the metric counted only where
      the constraints hold, e.g. *producible* raw material: raw-material
      thickness counted only where the overburden is thinner than 5 m.

    Two ways to get percentiles of the total:

    - ``method='sounding'`` (default): take the percentiles at each sounding,
      multiply by ``A_i`` and sum. This treats all soundings as perfectly
      correlated (all at their P5 at once), so the spread is an upper bound.
      Equals ``region_volumes(query(...), area)`` for a metric query.
    - ``method='realization'``: for each realization *r* (column of
      ``/<i_use_key>``) sum over soundings to get one total ``V_r``, then take
      percentiles over *r*. With spatially consistent realizations (e.g.
      ``i_use_key='i_use_3d'``) this is the correct total uncertainty. With the
      default ``'i_use'`` the columns are drawn independently per sounding, so
      the spread is a lower bound.

    For the same ``i_use_key`` both methods give the same mean.

    With ``i_use_key='i_use'``, soundings that were not inverted (e.g. outside
    ``ip_range``) are left out: their area is not part of the total.

    Parameters
    ----------
    f_post_h5 : str
        Path to the posterior HDF5 file.
    query_dict : str or dict
        Path to a JSON file, or a dict with ``"metric"`` and/or
        ``"constraints"`` (same schema as :func:`query`), and optionally
        ``"percentiles"``.
    area : None, dict, array, or shapely Polygon, optional
        Which soundings to sum over, and their areas:

        - None (default): all soundings, Voronoi cell areas clipped to the
          survey outline (:func:`sounding_cell_area`).
        - dict with ``mask`` (N,) bool and ``cell_area`` (N,) [m^2], used as
          given, e.g. the output of :func:`find_coherent_area`.
        - bool mask (N,) or index array: those soundings, Voronoi cell areas.
        - shapely Polygon: Voronoi cells clipped to the polygon.
    method : {'sounding', 'realization'}, optional
        See above. Default ``'sounding'``.
    i_use_key : str, optional
        Dataset in ``f_post_h5`` with the realization indices into the prior,
        shape (N_data, N_real). Default ``'i_use'``; any other name such as
        ``'i_use_3d'`` or ``'i_3d_real'`` can be given.
    percentiles : list of float, optional
        Percentiles of the total. Default ``query_dict['percentiles']`` or
        ``[5, 50, 95]``.
    hull_ratio : float, optional
        Concave-hull tightness of the survey outline used for the cell areas.
    showInfo : int, optional
        0 = silent, 1 = progress bar and a summary line.

    Returns
    -------
    V_pct : ndarray (n_percentiles,)
        Percentiles of the total volume [m^3] (or area [m^2]).
    meta : dict
        ``V_real`` ((N_real,) total per realization, or None for
        ``method='sounding'``), ``mean``, ``percentiles``, ``method``,
        ``i_use_key``, ``unit`` ('m3', 'm2' or 'value*m2' for a scalar
        metric), ``mask``, ``cell_area``, ``area_m2`` (summed area of the
        soundings used), ``n_sounding`` (soundings used), ``n_not_inverted``
        (selected, but left out), ``N_real``.

    Examples
    --------
    >>> q = {"metric": {"im": 2, "classes": [5], "thickness_mode": "cumulative"}}
    >>> V_pct, meta = ig.query_volume(f_post_h5, q)                          # all soundings
    >>> V_pct, meta = ig.query_volume(f_post_h5, q, area=AREA,               # one area,
    ...                               method='realization', i_use_key='i_use_3d')  # 3D realizations
    >>> # producible: class 5 counted only where overburden (classes 1-2) is < 5 m thick
    >>> q["constraints"] = [{"im": 2, "classes": [1, 2], "thickness_mode": "cumulative",
    ...                      "thickness_comparison": "<", "thickness_threshold": 5.0}]
    >>> V_pct, meta = ig.query_volume(f_post_h5, q)
    """
    if isinstance(query_dict, str):
        with open(query_dict, 'r') as fh:
            query_dict = json.load(fh)
    if 'metric' not in query_dict and not query_dict.get('constraints'):
        raise ValueError("query_dict needs a 'metric' and/or 'constraints'.")
    if method not in ('sounding', 'realization'):
        raise ValueError("method must be 'sounding' or 'realization', got %r" % (method,))
    if percentiles is None:
        percentiles = query_dict.get('percentiles', [5, 50, 95])
    percentiles = list(percentiles)

    needed_ims = _query_needed_ims(query_dict)
    i_use, X, Y, prior_models, N_data, N_real, skip = _load_query_inputs(f_post_h5, needed_ims, i_use_key)
    mask, cell_area = _resolve_volume_area(area, X, Y, N_data, hull_ratio=hull_ratio)
    n_not_inverted = int(np.sum(mask & skip & (cell_area > 0)))
    mask = mask & ~skip
    isel = np.where(mask & (cell_area > 0))[0]
    if n_not_inverted > 0 and showInfo > 0:
        print("query_volume: %d soundings that were not inverted are left out, and their area "
              "is not part of the total" % n_not_inverted)

    if 'metric' in query_dict:
        _, z_m, _ = prior_models[query_dict['metric']['im']]
        unit = 'value*m2' if ((z_m[-1] - z_m[0]) == 0 or len(z_m) < 2) else 'm3'
    else:
        unit = 'm2'

    V_real = np.zeros(N_real)
    V_pct = np.zeros(len(percentiles))
    for i in tqdm(isel, desc='Evaluating volume query', unit='location', disable=showInfo < 1):
        values, valid = _query_values(prior_models, query_dict, i_use[i])
        q = valid.astype(float) if values is None else values * valid
        if method == 'realization':
            V_real += q * cell_area[i]
        else:
            V_real[0] += q.mean() * cell_area[i]           # running total of the mean
            V_pct += np.percentile(q, percentiles) * cell_area[i]

    if method == 'realization':
        mean = float(V_real.mean())
        V_pct = np.percentile(V_real, percentiles)
    else:
        mean = float(V_real[0])
        V_real = None
    if isel.size == 0 and n_not_inverted > 0:      # unknown, not 0
        mean = np.nan
        V_pct = np.full(len(percentiles), np.nan)

    meta = {
        'V_real': V_real, 'mean': mean, 'percentiles': percentiles,
        'method': method, 'i_use_key': i_use_key, 'unit': unit,
        'mask': mask, 'cell_area': cell_area,
        'area_m2': float(cell_area[isel].sum()), 'n_sounding': int(isel.size),
        'n_not_inverted': n_not_inverted,
        'N_real': int(N_real),
    }
    if showInfo > 0:
        print("query_volume (%s, /%s, %d soundings, %.3g m^2): P%s = %s %s, mean %.4g %s" % (
            method, i_use_key, isel.size, meta['area_m2'], percentiles,
            '[' + ', '.join('%.4g' % v for v in V_pct) + ']', unit, mean, unit))
    return V_pct, meta

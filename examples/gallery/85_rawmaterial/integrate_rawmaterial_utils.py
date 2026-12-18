"""
Shared helpers for the raw-material volume/uncertainty analysis in
``integrate_rawmaterial_daugaard.py`` and ``integrate_rawmaterial_sdrfelding.py``.

These two example scripts each run the full INTEGRATE probabilistic workflow
for one GEUS raw-material exploration site, and compare the resulting
area-integrated raw-material volumes (with uncertainty) to the single-number
estimates from the traditional, deterministic workflow (the
råstofundersøgelse; see
``examples/ReferenceProjects/``). The non-trivial, site-agnostic pieces of
that comparison — reading the target-area shapefiles, resolving lithology
class IDs to "raw material" / "coarser material" by name, turning point-wise
tTEM sounding statistics into an area-integrated volume with uncertainty, and
building the final comparison table/plot — live here so they are not
duplicated between the two scripts.

Requires geopandas and shapely (``pip install geopandas shapely``, or
``pip install .[examples]`` from the repository root), in addition to the
core INTEGRATE dependencies.
"""

import numpy as np
import h5py
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely import contains_xy
from scipy.spatial import cKDTree

import integrate as ig


# ----------------------------------------------------------------------
# 1. Target-area polygons
# ----------------------------------------------------------------------

def load_target_polygons(shp_path, name_field=None, area_id_map=None):
    """
    Read a target-area shapefile and return {name: shapely polygon}.

    Two ways of naming the sub-areas are supported, because the two
    reference shapefiles are set up differently:

    - ``name_field``: read the sub-area name directly from an attribute
      column (used for the Sdr Felding shapefile, which has a populated
      ``'Delområde'`` field).
    - ``area_id_map``: a ``{area_m2: name}`` dict; each polygon is matched
      to the reference name whose area is closest (used for the Daugaard
      shapefile, whose attribute table is almost entirely empty — the only
      reliable way to tell the 3 Delområder apart is by polygon area, which
      matches the areas already reported in the old-approach PowerPoint).

    Parameters
    ----------
    shp_path : str
    name_field : str or None
    area_id_map : dict or None

    Returns
    -------
    polygons : dict {name: shapely.Polygon}
    """
    gdf = gpd.read_file(shp_path)
    print("Loaded %s : CRS=%s, %d feature(s)" % (shp_path, gdf.crs, len(gdf)))

    polygons = {}
    if name_field is not None:
        for _, row in gdf.iterrows():
            polygons[str(row[name_field])] = row.geometry
    elif area_id_map is not None:
        ref_areas = np.array(list(area_id_map.keys()), dtype=float)
        for geom in gdf.geometry.values:
            a = geom.area
            j = int(np.argmin(np.abs(ref_areas - a)))
            name = area_id_map[ref_areas[j]]
            polygons[name] = geom
    else:
        raise ValueError("Provide either name_field or area_id_map")

    for name, geom in polygons.items():
        print("  %-20s area = %10.1f m^2" % (name, geom.area))
    return polygons


def plot_polygons_over_points(X, Y, polygons, title='', hardcopy=False,
                               profile_xy=None, profile_idx=None, suffix=''):
    """
    Sanity-check plot: survey sounding locations plus target-area outlines,
    on the same axes. Used right after loading the data and the shapefile to
    visually confirm that both are in the same coordinate frame (both the
    tTEM data and the reference shapefiles are UTM32N, but this is worth
    checking rather than assuming).

    Optionally overlays a selected profile line: the line itself (through
    `profile_xy`, e.g. polygon centroids) and every sounding location that
    was matched onto it (`profile_idx`, e.g. from
    `ig.find_points_along_line_segments`), so the profile actually used for
    later resistivity/lithology sections can be checked visually against
    the target-area polygons in the same figure.

    Parameters
    ----------
    X, Y : ndarray (N,)
        Survey point coordinates.
    polygons : dict {name: shapely.Polygon}
    title : str
    hardcopy : bool
    profile_xy : tuple (Xl, Yl) or None
        Waypoint coordinates the profile line passes through (e.g. the
        sorted polygon centroids), drawn as a connected line.
    profile_idx : array-like of int or None
        Indices into `X`/`Y` of the sounding locations found along the
        profile (e.g. the `indices` returned by
        `ig.find_points_along_line_segments`), highlighted as dots.
    suffix : str
        Appended to the hardcopy file name (e.g. an ``N<N>_`` / run tag) so
        the figure is specific to the current run settings.
    """
    fig, ax = plt.subplots(figsize=(9, 8))
    # Plotted with a tiny markersize (there can be tens of thousands of
    # soundings), but given its own larger legend handle below so it stays
    # legible -- a blanket legend markerscale would also inflate the
    # profile/line markers added further down.
    ax.plot(X, Y, '.', markersize=1, color='0.6')
    soundings_handle = plt.Line2D([], [], marker='.', linestyle='', markersize=8,
                                   color='0.6', label='tTEM soundings')
    handles = [soundings_handle]

    colors = plt.cm.tab10.colors
    for i, (name, geom) in enumerate(polygons.items()):
        xs, ys = geom.exterior.xy
        line, = ax.plot(xs, ys, '-', color=colors[i % len(colors)], linewidth=2, label=name)
        handles.append(line)
    if profile_idx is not None:
        h, = ax.plot(np.asarray(X)[profile_idx], np.asarray(Y)[profile_idx], '.',
                      markersize=6, color='red', zorder=3, label='Profile soundings')
        handles.append(h)
    if profile_xy is not None:
        Xl, Yl = profile_xy
        h, = ax.plot(Xl, Yl, 'k*--', markersize=10, linewidth=1.5, zorder=4, label='Profile line')
        handles.append(h)
    ax.set_xlabel('UTM X (m)')
    ax.set_ylabel('UTM Y (m)')
    ax.set_aspect('equal')
    ax.set_title(title or 'Survey points vs. target-area polygons')
    ax.legend(handles=handles, fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.4)
    if hardcopy:
        fig.savefig('%s_polygon_alignment%s.png' % (title.replace(' ', '_') or 'check', suffix), dpi=200)
    plt.show()


# ----------------------------------------------------------------------
# 2. Lithology class resolution (by name, not hard-coded ID)
# ----------------------------------------------------------------------

def resolve_material_classes(f_prior_h5, im=2,
                              raw_keywords=('sand', 'grus', 'gravel'),
                              coarse_keywords=('grus', 'gravel')):
    """
    Resolve which lithology class IDs count as "raw material" (sand+gravel,
    Danish "råstof") and "coarser material" (gravel only, Danish "grovere
    aflejringer" / stable gravel) for the discrete lithology model `im` in a
    prior HDF5 file, by matching class *names* (case-insensitive, whole-word
    match against the space-separated tokens of the class name), not
    hard-coded class IDs.

    This matters because different sites' priors are not guaranteed to use
    the same class ordering, IDs, or even the same number of classes (e.g.
    the real Daugaard "detailed" prior has 9 classes including "Sandy Till"
    and "Miocene sand" alongside "Meltwater sand"/"Meltwater gravel", not
    just the 8 simple classes in the example geoprior1d Excel sheets).
    Whole-word matching (rather than plain substring matching) is used
    deliberately: a substring match on "sand" would incorrectly tag "Sandy
    Till" (a glacial diamicton, not an exploitable resource) as raw
    material, since "sand" is a substring of "sandy".

    The printed classification is a mechanical first pass, not a geological
    judgement call — always read the printed class list and confirm it
    matches the intended definition of "raw material" before trusting any
    downstream volume estimate (in particular, whether older/deeper units
    like Miocene sand should count as producible raw material at all is a
    genuine geological question, not something this keyword match can
    decide).

    Returns
    -------
    raw_ids : list of int
    coarse_ids : list of int
    """
    info = ig.get_prior_model_info(f_prior_h5, im=im)
    class_id = np.asarray(info['class_id']).astype(int).ravel()
    class_name = np.asarray(info['class_name']).ravel()

    raw_ids, coarse_ids = [], []
    print("Lithology classes in %s (M%d):" % (f_prior_h5, im))
    for cid, name in zip(class_id, class_name):
        tokens = str(name).lower().replace('-', ' ').replace('/', ' ').split()
        is_raw = any(k in tokens for k in raw_keywords)
        is_coarse = any(k in tokens for k in coarse_keywords)
        if is_raw:
            raw_ids.append(int(cid))
        if is_coarse:
            coarse_ids.append(int(cid))
        tag = ' '.join(t for t, flag in (('RAW', is_raw), ('COARSE', is_coarse)) if flag)
        print("  class %2d: %-20s %s" % (cid, name, tag))
    print("  -> verify this classification matches the intended definition "
          "of 'raw material' before trusting downstream volume estimates.")

    if len(raw_ids) == 0:
        raise ValueError("No lithology class name matched %s in %s" % (raw_keywords, f_prior_h5))
    return raw_ids, coarse_ids


# ----------------------------------------------------------------------
# 3. Point footprint area within a polygon
# ----------------------------------------------------------------------

def compute_point_footprint_area(X, Y, polygon, cell_size=5.0):
    """
    Approximate the ground area (m^2) represented by each data point,
    restricted to `polygon`.

    tTEM soundings are dense along flight lines but much more widely spaced
    across lines, so a fixed per-point area is not appropriate. Instead the
    polygon's bounding box is rasterized into `cell_size` x `cell_size`
    cells; cells whose centre falls inside the polygon are each assigned to
    their nearest data point (nearest-neighbour tessellation); a point's
    footprint area is then (number of assigned cells) * cell_size**2. Points
    outside the polygon (or too far from it to be nearest to any interior
    cell) get area 0 and drop out of any area-integrated sum automatically.

    Parameters
    ----------
    X, Y : ndarray (N,)
        Survey point coordinates (all survey points, not pre-filtered).
    polygon : shapely.Polygon
    cell_size : float
        Grid resolution [m] for the area rasterization.

    Returns
    -------
    area : ndarray (N,)
        Footprint area [m^2] per point; 0 for points that own no cell.
    """
    minx, miny, maxx, maxy = polygon.bounds
    xs = np.arange(minx, maxx + cell_size, cell_size) + cell_size / 2
    ys = np.arange(miny, maxy + cell_size, cell_size) + cell_size / 2
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()

    inside = contains_xy(polygon, gx, gy)
    gx, gy = gx[inside], gy[inside]
    if len(gx) == 0:
        return np.zeros(len(X))

    tree = cKDTree(np.column_stack([X, Y]))
    _, nearest_idx = tree.query(np.column_stack([gx, gy]))

    counts = np.bincount(nearest_idx, minlength=len(X))
    return counts.astype(float) * cell_size ** 2


# ----------------------------------------------------------------------
# 4. Area-integrated volume with uncertainty (Monte Carlo over the posterior)
# ----------------------------------------------------------------------

def posterior_volume_montecarlo(f_post_h5, polygon, raw_classes, coarse_classes,
                                 im=2, n_boot=500, area_cell_size=5.0,
                                 percentiles=(5, 50, 95), random_state=None):
    """
    Monte Carlo estimate, with uncertainty, of the area-integrated volumes
    of overburden, raw material (sand+gravel), and coarser material
    (gravel) within `polygon`.

    There is no built-in area-integrated volume function in INTEGRATE (its
    query engine — ``ig.query`` / ``ig.query_percentile`` — only returns
    per-sounding-location thickness statistics; this function turns those
    into a single area-integrated total with uncertainty).

    Method
    ------
    For each of `n_boot` bootstrap draws:
      1. Independently sample one posterior realization index per sounding
         location from that location's own accepted ensemble
         (``i_use[i, :]``, `N_post` values per location).
      2. From the prior lithology model, compute for that realization:
         - overburden thickness: depth from the surface to the first
           occurrence of a raw-material class (``thickness_mode =
           'first_occurrence'``); if no raw-material class occurs anywhere
           in the modelled depth range, the whole profile counts as
           overburden.
         - raw-material thickness: cumulative thickness of `raw_classes`
           over the full profile.
         - coarser-material thickness: cumulative thickness of
           `coarse_classes` over the full profile.
      3. Multiply each per-point thickness by that point's footprint area
         (see `compute_point_footprint_area`) and sum over all points whose
         footprint lies inside `polygon`.
    Repeating this `n_boot` times gives a distribution of total volume
    [m^3] for each of the three quantities; the requested percentiles are
    returned.

    Caveat: this treats per-point uncertainty as *independent* across
    sounding locations (each bootstrap draw samples every point separately).
    It does not model spatial correlation of the inversion uncertainty
    between neighbouring soundings, which would narrow the true
    area-integrated uncertainty somewhat. This is the same level of
    approximation as INTEGRATE's own per-point ``ig.query_percentile``
    output, just aggregated over an area.

    Parameters
    ----------
    f_post_h5 : str
        Path to the posterior HDF5 file (must have `/i_use`, `/UTMX`,
        `/UTMY`, and attrs `f5_prior`).
    polygon : shapely.Polygon
        Target area to integrate over.
    raw_classes, coarse_classes : list of int
        Lithology class IDs, e.g. from `resolve_material_classes`.
    im : int
        Lithology (discrete) model index, default 2.
    n_boot : int
        Number of Monte Carlo draws.
    area_cell_size : float
        Passed to `compute_point_footprint_area`.
    percentiles : sequence of float
    random_state : int or None

    Returns
    -------
    result : dict
        'overburden', 'raw_material', 'coarser' : ndarray (len(percentiles),)
            Requested percentiles of total volume [m^3].
        'samples' : dict of ndarray (n_boot,)
            Raw bootstrap totals, for further analysis/plotting.
        'percentiles' : ndarray
        'n_points_in_polygon' : int
        'area_total_m2' : float
    """
    rng = np.random.default_rng(random_state)

    with h5py.File(f_post_h5, 'r') as f:
        i_use = f['i_use'][:]                       # (N_data, N_post)
        f_prior_h5 = str(f.attrs['f5_prior'])
        f_data_h5 = str(f.attrs.get('f5_data', ''))
        X = f['UTMX'][:] if 'UTMX' in f else None
        Y = f['UTMY'][:] if 'UTMY' in f else None

    if X is None or Y is None:
        # Coordinates are not always duplicated into the posterior file --
        # fall back to the data file referenced by its 'f5_data' attribute
        # (same fallback ig.query()/ig.query_percentile() use internally).
        X, Y, _, _ = ig.get_geometry(f_data_h5)

    with h5py.File(f_prior_h5, 'r') as f:
        M = f['M%d' % im][:]                         # (N_prior, N_depth)
        z = f['M%d' % im].attrs['x'][:].astype(float)

    N_data, N_post = i_use.shape
    n_layers = len(z) - 1
    top, bot = z[:n_layers], z[1:]
    t = bot - top                                    # layer thickness (m)

    area = compute_point_footprint_area(X, Y, polygon, cell_size=area_cell_size)
    in_poly = area > 0
    if not np.any(in_poly):
        raise ValueError("No survey points found inside the target polygon "
                          "-- check that the data and the polygon share a CRS.")
    idx_pts = np.where(in_poly)[0]
    w = area[idx_pts]

    overburden_tot = np.zeros(n_boot)
    raw_tot = np.zeros(n_boot)
    coarse_tot = np.zeros(n_boot)

    for b in range(n_boot):
        draw = rng.integers(0, N_post, size=len(idx_pts))
        real_idx = i_use[idx_pts, draw]              # one realization index per point
        classes = np.round(M[real_idx, :n_layers]).astype(int)   # (n_pts, n_layers)

        is_raw = np.isin(classes, raw_classes)
        is_coarse = np.isin(classes, coarse_classes) if len(coarse_classes) else np.zeros_like(is_raw)

        has_raw = is_raw.any(axis=1)
        first_idx = np.argmax(is_raw, axis=1)
        overburden_thick = np.where(has_raw, top[first_idx], z[-1])

        raw_thick = (is_raw * t).sum(axis=1)
        coarse_thick = (is_coarse * t).sum(axis=1)

        overburden_tot[b] = np.sum(overburden_thick * w)
        raw_tot[b] = np.sum(raw_thick * w)
        coarse_tot[b] = np.sum(coarse_thick * w)

    pct = np.asarray(percentiles)
    return {
        'overburden': np.percentile(overburden_tot, pct),
        'raw_material': np.percentile(raw_tot, pct),
        'coarser': np.percentile(coarse_tot, pct),
        'samples': {'overburden': overburden_tot, 'raw_material': raw_tot, 'coarser': coarse_tot},
        'percentiles': pct,
        'n_points_in_polygon': int(len(idx_pts)),
        'area_total_m2': float(w.sum()),
    }


# ----------------------------------------------------------------------
# 5. Comparison with the deterministic reference (the råstofundersøgelse)
# ----------------------------------------------------------------------

def annotate_bar(ax, x, p50, lo=None, hi=None, scale=1e6, fmt='%.1f'):
    """Write the values of a volume bar on the plot, in units of ``scale`` (default mio. m^3).

    P50 (bold) at the top of the bar: left of the whisker if the bar has one
    (``lo``/``hi`` given), else centred above the bar. P5 (``lo``) and P95
    (``hi``) right of the whisker's lower and upper end.
    """
    box = {'boxstyle': 'round,pad=0.15', 'fc': 'w', 'ec': 'none', 'alpha': 0.8}
    has_whisker = lo is not None or hi is not None
    ax.annotate(fmt % (p50 / scale), xy=(x, p50), xytext=(-6, 3) if has_whisker else (0, 3),
                textcoords='offset points', ha='right' if has_whisker else 'center', va='bottom',
                fontweight='bold', bbox=box)
    for v in (lo, hi):
        if v is not None:
            ax.annotate(fmt % (v / scale), xy=(x, v), xytext=(11, 0), textcoords='offset points',
                        ha='left', va='center', fontsize=8, bbox=box)


def compare_to_reference(prob_results, reference, quantities=('overburden', 'raw_material', 'coarser'),
                          quantity_labels=None, hardcopy=False, f_name='comparison',
                          reference_label='råstofkortlægning'):
    """
    Print a comparison table and plot an error-bar chart of the
    deterministic single-number estimates (the råstofundersøgelse) against the new probabilistic
    P5/P50/P95 estimates, for a set of target sub-areas.

    Parameters
    ----------
    prob_results : dict {area_name: result}
        `result` as returned by `posterior_volume_montecarlo` (must have
        keys matching `quantities`, each an array of percentiles matching
        `reference`'s single 50th-percentile-like point estimate).
    reference : dict {area_name: {quantity: value_m3}}
        Deterministic estimates, e.g. from the PPTX-derived numbers.
    quantities : tuple of str
        Keys to compare, must exist in both `prob_results[name]` and
        `reference[name]`.
    quantity_labels : dict or None
        Optional {quantity: display label} for plot titles.
    hardcopy : bool
    f_name : str
        Base filename for the saved figure (if hardcopy).
    reference_label : str
        Label of the reference estimates in the table and the legend,
        default 'råstofkortlægning'.

    Returns
    -------
    None (prints the table; shows one plot per quantity, saved as
    ``<f_name>_<quantity>.png`` if hardcopy).
    """
    if quantity_labels is None:
        quantity_labels = {
            'overburden': 'Overjord, volumen (m$^3$)',
            'raw_material': 'Råstof (mellem-groft sand, grus, sten), volumen (m$^3$)',
            'coarser': 'Grovere materiale (grus), volumen (m$^3$)',
        }

    names = [n for n in prob_results if n in reference]
    if not names:
        print("compare_to_reference: no area names in common between the results %s and the "
              "reference %s -- nothing to compare" % (sorted(prob_results), sorted(reference)))
        return

    print("\n" + "=" * 100)
    print("Comparison: %s vs. INTEGRATE (probabilistic)" % reference_label)
    print("=" * 100)
    for q in quantities:
        print("\n-- %s --" % quantity_labels.get(q, q))
        print("%-20s %18s %28s" % ("Area", reference_label, "INTEGRATE: P5 / P50 / P95"))
        for name in names:
            old_val = reference[name].get(q, np.nan)
            p5, p50, p95 = prob_results[name][q]
            print("%-20s %18s m3   %10s / %10s / %10s m3" % (
                name, "{:,.0f}".format(old_val),
                "{:,.0f}".format(p5), "{:,.0f}".format(p50), "{:,.0f}".format(p95)))

    # One figure per quantity, saved as <f_name>_<quantity>.png
    titles = {'overburden': 'Overjord: deterministisk og probabilistisk volumen',
              'raw_material': 'Råstof: deterministisk og probabilistisk volumen',
              'coarser': 'Grovere materiale: deterministisk og probabilistisk volumen'}
    x = np.arange(len(names))
    width = 0.35
    for q in quantities:
        old_vals = np.array([reference[n].get(q, np.nan) for n in names])
        p5 = np.array([prob_results[n][q][0] for n in names])
        p50 = np.array([prob_results[n][q][1] for n in names])
        p95 = np.array([prob_results[n][q][2] for n in names])

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(x - width / 2, old_vals, width, color='0.7', label=reference_label)
        ax.bar(x + width / 2, p50, width, color='C0', label='INTEGRATE (probabilistisk, P50, P5-P95)',
               yerr=[p50 - p5, p95 - p50], capsize=4, ecolor='k')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha='right')
        ax.set_ylabel(quantity_labels.get(q, q))
        ax.grid(True, axis='y', linestyle='--', alpha=0.4)
        ax.legend(fontsize=9)
        ax.set_title(titles.get(q, q))
        fig.tight_layout()
        if hardcopy:
            fig.savefig('%s_%s.png' % (f_name, q), dpi=200, bbox_inches='tight')
        plt.show()


# ----------------------------------------------------------------------
# 6. Volume of connected raw-material bodies in 3D realizations
# ----------------------------------------------------------------------

def _read_used_prior_rows(f_post_h5, im=2, i_use_key='i_use_3d', chunk=200_000):
    """Read only the rows of the prior ``/M<im>`` that ``/<i_use_key>`` uses.

    The prior is ``attrs['f5_prior']`` of ``f_post_h5``; it is read block by
    block (fast, low memory).

    Returns
    -------
    inv : ndarray (Nsoundings, N_SIM)
        Row of ``Mu`` for each entry of ``/<i_use_key>``.
    Mu : ndarray (n_used, nz)
        The used prior rows.
    z : ndarray (nz,)
        Depth of the top of each depth cell [m].
    dz : ndarray (nz,)
        Thickness of each depth cell [m] (the last cell as the one above it).
    """
    with h5py.File(f_post_h5, 'r') as f:
        i_use = f[i_use_key][:]
        f_prior_h5 = f.attrs['f5_prior']
    u, inv = np.unique(i_use, return_inverse=True)
    inv = inv.reshape(i_use.shape)
    with h5py.File(f_prior_h5, 'r') as f:
        M = f['/M%d' % im]
        z = M.attrs['z'][:].flatten() if 'z' in M.attrs else M.attrs['x'][:].flatten()
        Mu = np.empty((len(u), M.shape[1]), dtype=M.dtype)
        for i0 in range(0, M.shape[0], chunk):
            sel = (u >= i0) & (u < i0 + chunk)
            if sel.any():
                Mu[sel] = M[i0:min(i0 + chunk, M.shape[0])][u[sel] - i0]
    dz = np.diff(z)
    dz = np.append(dz, dz[-1])
    return inv, Mu, z, dz


def raw_bodies_3d(f_post_h5, areas, raw_classes=(5,), im=2, i_use_key='i_use_3d',
                  depth_max=None, chunk=200_000, showInfo=1):
    """
    All raw-material voxels inside each area, per 3D realization.

    Unlike :func:`connected_volume_3d`, which keeps only the body connected to
    a seed, this keeps every voxel of ``raw_classes`` in the area's soundings,
    so the volume is the total raw-material volume in the area (as
    ``ig.query_volume(..., method='realization')`` of a cumulative-thickness
    query; the deepest depth cell is also counted here).

    Parameters
    ----------
    f_post_h5 : str
        Posterior file holding ``/<i_use_key>``; the prior is ``attrs['f5_prior']``.
    areas : list of dict
        Each with ``mask`` (N,) bool and ``cell_area`` (N,) [m^2], e.g.
        ``{'mask': footprint_area > 0, 'cell_area': footprint_area}`` for a
        polygon (see :func:`compute_point_footprint_area`).
    raw_classes : sequence of int
        Lithology class ids counted as raw material.
    depth_max : float, optional
        Count only the depth cells whose top is above this depth [m].

    Returns
    -------
    V : ndarray (len(areas), N_SIM)
        Volume [m^3] per area and realization.
    bodies : list of dict
        One per area, as in :func:`connected_volume_3d`: ``idx`` (n,) sounding
        indices of the area, and ``body`` bool (N_SIM, n, nz).
    """
    inv, Mu, z, dz = _read_used_prior_rows(f_post_h5, im=im, i_use_key=i_use_key, chunk=chunk)
    n_sim, nz = inv.shape[1], len(z)
    in_depth = np.ones(nz, dtype=bool) if depth_max is None else (z < depth_max)

    V = np.zeros((len(areas), n_sim))
    bodies = []
    for ia, area in enumerate(areas):
        idx = np.where(area['mask'])[0]
        vox_vol = area['cell_area'][idx][:, None] * dz[None, :]   # (n, nz) [m^3]
        B = np.zeros((n_sim, len(idx), nz), dtype=bool)
        for r in range(n_sim):
            B[r] = np.isin(Mu[inv[idx, r]], raw_classes) & in_depth[None, :]
            V[ia, r] = vox_vol[B[r]].sum()
        bodies.append({'idx': idx, 'body': B})
        if showInfo > 0:
            print("Area %d: 3D raw-material volume P5/P50/P95 = %s m^3 (%d soundings)" % (
                ia, np.round(np.percentile(V[ia], [5, 50, 95])).astype(int), len(idx)))
    return V, bodies


def make_body_movie(f_post_h5, bodies, V, names, outlines, X, Y, ELEVATION, title, d_movie,
                    im=2, n_frames=None, zscale=10, fps=2, r_max=25, showInfo=1):
    """
    Movie of 3D raw-material bodies: one PNG frame per 3D realization.

    Area ``k`` is drawn in colour ``C<k>``, as terrain-following Voronoi
    prisms (one per sounding and depth cell), with its outline drawn at the
    surface. The camera is fixed (from the south, obliquely down), so the
    frames differ only by the bodies. Each frame lists the volume of each area.

    Parameters
    ----------
    f_post_h5 : str
        3D posterior file (for the sounding geometry and depth cells).
    bodies : list of dict
        From :func:`connected_volume_3d` (``return_bodies=True``) or
        :func:`raw_bodies_3d`: ``idx`` and ``body`` (N_SIM, n, nz) per area.
    V : ndarray (n_area, N_SIM)
        Volume [m^3] per area and realization, printed on each frame.
    names : list of str
        Area names (legend and volume list).
    outlines : list of shapely Polygon
        Outline of each area, drawn at the surface.
    X, Y, ELEVATION : ndarray (Nsoundings,)
        Sounding coordinates and surface elevation.
    title : str
        Text at the top of every frame.
    d_movie : str
        Folder for the frames ``frame_###.png``. If ffmpeg is installed, the
        frames are also assembled into ``<d_movie>.mp4`` at ``fps`` frames/s.
    n_frames : int, optional
        Number of frames (realizations); default all.

    Returns
    -------
    str or None
        Path of the MP4, or None if ffmpeg is not installed.
    """
    import os
    import shutil
    import subprocess

    import pyvista as pv
    from matplotlib.colors import ListedColormap, to_hex

    n_sim = bodies[0]['body'].shape[0]
    n_frames = n_sim if n_frames is None else min(n_frames, n_sim)

    # Voronoi prisms (1 m layers) for the soundings of all areas, down to the deepest body voxel
    ii = np.unique(np.concatenate([b['idx'] for b in bodies]))
    z_max = 1 + max(np.where(b['body'].any(axis=(0, 1)))[0].max() for b in bodies)
    columns = ig.post_to_voronoi_columns(f_post_h5, ii=ii, im=im, key='Mode', z_max=z_max, r_max=r_max)
    columns['values'] = np.zeros_like(columns['values'])   # keep all cells
    grid = ig.voronoi_columns_to_grid(columns)
    nz_grid = grid.cell_data['iz'].max() + 1

    tree = cKDTree(np.column_stack((X, Y)))
    colors = [to_hex('C%d' % k) for k in range(len(names))]

    os.makedirs(d_movie, exist_ok=True)
    pl = pv.Plotter(off_screen=True, window_size=(1920, 1080))
    pl.set_background('white')
    pl.enable_depth_peeling()
    pl.set_scale(zscale=zscale)
    for k, polygon in enumerate(outlines):   # area outlines, on the surface
        xy = np.array(polygon.exterior.coords)
        pl.add_mesh(pv.lines_from_points(np.column_stack((xy, ELEVATION[tree.query(xy)[1]] + 1.0))),
                    color=colors[k], line_width=4)
    pl.add_legend([(n, c) for n, c in zip(names, colors)], bcolor='white', size=(0.1, 0.12), loc='upper right')
    pl.add_text(title, position='upper_left', font_size=14, color='k')
    pl.view_vector((0.15, -1, 0.9), viewup=(0, 0, 1))   # from the south, obliquely down
    pl.reset_camera(bounds=grid.bounds)   # frame all areas (same in all frames)
    pl.camera.zoom(1.3)
    cam = pl.camera_position

    for r in range(n_frames):
        # area_id per cell: k+1 inside the body of area k in realization r, else 0
        lookup = np.zeros((len(X), nz_grid), dtype=np.int8)
        for k, b in enumerate(bodies):
            L = lookup[b['idx']]
            L[b['body'][r][:, :nz_grid]] = k + 1
            lookup[b['idx']] = L
        grid.cell_data['area_id'] = lookup[grid.cell_data['sounding'], grid.cell_data['iz']]
        body = grid.extract_cells(grid.cell_data['area_id'] > 0).extract_surface(algorithm='dataset_surface')
        pl.add_mesh(body, scalars='area_id', cmap=ListedColormap(colors), clim=[0.5, len(colors) + 0.5],
                    show_scalar_bar=False, name='bodies')
        pl.add_text('Realisation %2d / %d\n' % (r + 1, n_sim) + '\n'.join(
            f'{n}: {V[k, r] / 1e6:.2f} mio. m³' for k, n in enumerate(names)),
            position='lower_left', font_size=16, color='k', name='info')
        pl.camera_position = cam
        pl.screenshot(os.path.join(d_movie, 'frame_%03d.png' % r))
    pl.close()
    if showInfo > 0:
        print("Wrote %d frames to %s/" % (n_frames, d_movie))

    # Assemble the frames into an MP4 next to the frame folder, if ffmpeg is installed
    ffmpeg_cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps),
                  '-i', os.path.join(d_movie, 'frame_%03d.png'),
                  '-c:v', 'libx264', '-pix_fmt', 'yuv420p', d_movie + '.mp4']
    if shutil.which('ffmpeg') is None:
        print("ffmpeg not found; make the MP4 with:\n  " + ' '.join(ffmpeg_cmd))
        return None
    subprocess.run(ffmpeg_cmd, check=True)
    if showInfo > 0:
        print("Wrote %s.mp4" % d_movie)
    return d_movie + '.mp4'


def connected_volume_3d(f_post_h5, areas, raw_classes=(5,), im=2, i_use_key='i_use_3d',
                        depth_max=None, chunk=200_000, return_bodies=False, showInfo=1):
    """
    Volume of the connected raw-material body around each area's seed, per 3D realization.

    For each realization in ``/<i_use_key>`` (shape (Nsoundings, N_SIM), rows
    of the prior ``/M<im>``) and each area:

    1. In the seed sounding's column, take the thickest run of ``raw_classes``
       and use its central depth cell as the start voxel. No raw material at
       the seed -> volume 0.
    2. Grow the connected body of raw-material voxels from the start voxel.
       Voxels are connected vertically (same sounding, depth cell +-1) and
       laterally (Voronoi neighbours, ``area['neighbors']``, same depth cell).
       Growth is limited to the area's soundings (``area['mask']``).
    3. Volume = sum over the body's voxels of ``cell_area * dz``.

    Parameters
    ----------
    f_post_h5 : str
        Posterior file holding ``/<i_use_key>``; the prior is ``attrs['f5_prior']``.
    areas : list of dict
        Areas from ``ig.find_coherent_area`` (need ``mask``, ``seed``,
        ``neighbors``, ``cell_area``).
    raw_classes : sequence of int
        Lithology class ids counted as raw material.
    depth_max : float, optional
        Count only the depth cells whose top is above this depth [m] (None =
        the full model depth). Raw material below it is treated as not raw,
        so it can neither join the body nor connect two parts of it.
    return_bodies : bool
        Also return the bodies (for plotting).

    Returns
    -------
    V : ndarray (len(areas), N_SIM)
        Volume [m^3] per area and realization.
    bodies : list of dict, only if ``return_bodies``
        One per area: ``idx`` (n,) sounding indices of the area, and ``body``
        bool (N_SIM, n, nz), True for the body's voxels.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    inv, Mu, z, dz = _read_used_prior_rows(f_post_h5, im=im, i_use_key=i_use_key, chunk=chunk)
    n_sim = inv.shape[1]
    nz = len(z)
    in_depth = np.ones(nz, dtype=bool) if depth_max is None else (z < depth_max)

    V = np.zeros((len(areas), n_sim))
    bodies = []
    for ia, area in enumerate(areas):
        idx = np.where(area['mask'])[0]
        loc = -np.ones(len(area['mask']), dtype=int)
        loc[idx] = np.arange(len(idx))
        # lateral neighbour pairs (local index) inside the area
        pairs = np.array([(loc[i], loc[j]) for i in idx for j in area['neighbors'][i]
                          if i < j and loc[j] >= 0], dtype=int).reshape(-1, 2)
        s = loc[area['seed']]
        vox_vol = area['cell_area'][idx][:, None] * dz[None, :]   # (n, nz) [m^3]
        node = np.arange(len(idx) * nz).reshape(len(idx), nz)
        B = np.zeros((n_sim, len(idx), nz), dtype=bool)
        bodies.append({'idx': idx, 'body': B})

        for r in range(n_sim):
            raw = np.isin(Mu[inv[idx, r]], raw_classes) & in_depth[None, :]   # (n, nz)

            # start voxel: centre of the thickest raw run in the seed column
            col = np.concatenate(([0], raw[s].astype(int), [0]))
            starts, ends = np.where(np.diff(col) == 1)[0], np.where(np.diff(col) == -1)[0]
            if len(starts) == 0:
                continue   # no raw material at the seed -> V = 0
            k = np.argmax(ends - starts)
            z_start = (starts[k] + ends[k] - 1) // 2

            # voxel graph: vertical + lateral edges between raw voxels
            v = raw[:, :-1] & raw[:, 1:]
            e1 = np.column_stack((node[:, :-1][v], node[:, 1:][v]))
            l = raw[pairs[:, 0]] & raw[pairs[:, 1]]
            e2 = np.column_stack((node[pairs[:, 0]][l], node[pairs[:, 1]][l]))
            e = np.vstack((e1, e2))
            G = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(node.size, node.size))
            _, label = connected_components(G, directed=False)

            body = label.reshape(raw.shape) == label[node[s, z_start]]
            V[ia, r] = vox_vol[body].sum()
            B[r] = body

        if showInfo > 0:
            print("Area %d: 3D connected volume P5/P50/P95 = %s m^3 (%d of %d realizations without raw material at seed)" % (
                ia, np.round(np.percentile(V[ia], [5, 50, 95])).astype(int), np.sum(V[ia] == 0), n_sim))
    if return_bodies:
        return V, bodies
    return V

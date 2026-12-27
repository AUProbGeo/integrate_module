"""
Sdr. Felding: probabilistic raw-material assessment with INTEGRATE
==================================================================

GEUS previously assessed the raw-material (sand/gravel) potential in
a target sub-area ("delområde", ca. 389 ha) at Sdr. Felding using a
**sequential, deterministic** workflow: invert the tTEM data to a single
best-fit resistivity model, interpret lithology in raw-material boreholes,
and hand-estimate overburden and raw-material volumes (results in
``PRESENTATION_BLOK2/BLOK_2_Kortlægningseksempel_råstof_SdrFelding.pptx``;
the sub-area outline is
``Sdr_Felding_delområde.shp``).

This example redoes the assessment probabilistically, following the same
linear order as ``integrate_rawmaterial_daugaard.py``:

1. Load the tTEM data (several survey dates with different GEX files,
   converted and merged into one data file) and the boreholes.
2. Set up the lithology prior with ``geoprior1d`` from
   ``sdr_felding_rostof_201126.xlsx`` (resistivity + lithology).
3. Compute prior data: tTEM data, and (unless ``skip_boreholes``) borehole
   data.
4. Check prior data against the observed data before inverting.
5. Invert: tTEM only, and (unless ``skip_boreholes``) boreholes only and
   tTEM + boreholes.
6. Plot the posteriors.
7. Estimate the overburden, raw-material and coarser-material volumes in the
   delområde polygon and compare them with the deterministic estimate.

No deterministic (WorkBench) inversion is available for Sdr. Felding, so the
comparison with a least-squares inversion done for Daugaard is skipped.

``skip_boreholes = True`` (the default for now): ``SdrFelding_boreholes.json``
uses its own 5 class codes, not the 8 classes of the rostof prior (code 1 is
sand/gravel, while class 1 of the prior is 'Organic rich'), so only the tTEM
data are inverted. ``integrate_rawmaterial_sdrfelding_mularea.py`` uses a file
classified with the rostof classes; that file is not part of the case data. With ``skip_boreholes = False``, the profiles, maps and volumes are
based on the tTEM + borehole posterior.

Every expensive step writes to a fixed file name. With ``reuse_h5 = True``
a step is skipped when its file already exists, so the script can be
re-run cheaply; with ``reuse_h5 = False`` all files are deleted and
recomputed.

Run this script from within its own directory, so that the case data and
the ``integrate_rawmaterial_utils`` helper module are found.
"""
# %%
try:
    get_ipython() # type: ignore
    get_ipython().run_line_magic('load_ext', 'autoreload') # type: ignore
    get_ipython().run_line_magic('autoreload', '2') # type: ignore
except Exception:  # noqa: BLE001
    pass

# %%
# 0. Settings
# -----------
import os

# Trim JAX/XLA compile time on the first run. XLA_FLAGS is read when jax is
# first imported (via `import integrate`), so this must come first.
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=1 --xla_backend_optimization_level=1"

import time

import h5py
import integrate_rawmaterial_utils as rmu
import matplotlib.pyplot as plt
import numpy as np

import integrate as ig

hardcopy = True

N = 10_000           # number of prior realizations (small, for a quick test run)
N = 100_000
#N = 1_000_000       # production-quality run

inflateNoise = 2     # multiply the tTEM data std by this (0 = use as-is)
reuse_h5 = False     # True: reuse existing HDF5 files; False: delete them and recompute everything

# Boreholes: SdrFelding_boreholes.json is not classified with the 8
# classes of the rostof prior, so skip the borehole data for now. Set to
# False when F_BOREHOLES points to a rostof-classified borehole file.
skip_boreholes = True
F_BOREHOLES = 'SdrFelding_boreholes.json'
F_PRIOR_XLSX = 'sdr_felding_rostof_201126.xlsx'

# Lithology classes of the rostof prior (see ig.prior_describe below):
#   1 Organic rich, 2 Meltwater clay, 3 Tills/Clayey deposits, 4 Fine sand,
#   5 Coarse sand/Gravel/Stone, 6 Miocene sand, 7 Miocene clay, 8 Paleogene clay
RAW_CLASSES = [4, 5]                   # raw material: Quaternary sand and gravel ([5] in ..._mularea.py)
COARSE_CLASSES = [5]                   # coarser material: coarse sand/gravel/stone
FINE_CLASSES = [1, 2, 3, 6, 7, 8]      # everything else: overburden / not raw material
VOLUME_DEPTH_MAX = None                # m; count volumes only above this depth (None = full model depth)

# Appended to every generated file name, so a different N / inflateNoise
# writes to its own set of files.
SUFFIX = '_N%d_iN%d' % (N, inflateNoise)


def compute(f_h5):
    """Return True if f_h5 must be computed. If reuse_h5 is False, an existing f_h5 is deleted."""
    if os.path.exists(f_h5):
        if reuse_h5:
            print(f"Using existing {f_h5}")
            return False
        print(f"Deleting existing {f_h5}")
        os.remove(f_h5)
    return True

t_start = time.time()

# %%
# 1. Load the data
# ----------------
#
# The survey was driven on several dates with different system (GEX)
# configurations, so the case data come as ``(gex, xyz-files)`` groups (see
# ``README_SOENDER_FELDING``). Each group is converted to HDF5, and the
# groups are merged into one data file. ``ig.merge_data`` skips groups whose
# gates do not match the first GEX file: the last three groups (Oct/Dec 2024)
# have 40 instead of 39 gates and are left out ("Could not merge ..."). This
# drops ca. 3,250 of the ca. 11,700 soundings inside the delområde; the
# volumes below still cover the whole polygon, as the remaining soundings'
# footprints fill the gaps.
#
# A working copy of the merged data is used, with the data std inflated by
# ``inflateNoise``. The borehole data are later added to this copy.

# %%
case = 'SOENDER_FELDING'
ig.get_case_data(case=case, showInfo=1)

gex_xyz_groups = [
    ('TX07_20240802_2x4_RC20-39.gex',
     ['20240819_AVG_export.xyz', '20240820_AVG_export.xyz',
      '20240821_AVG_export.xyz', '20240911_AVG_export.xyz']),
    ('TX07_20240802_2x4_RC20-39_eksternGPS.gex',
     ['20240911_eksterngps_AVG_export.xyz']),
    ('TX07_20240912_2x4_RC20-39_eksterngps.gex',
     ['20240924_AVG_export.xyz', '20240924_test_AVG_export.xyz',
      '20241007_AVG_export.xyz', '20241008_AVG_export.xyz']),
    ('TX07_20241014_2x4_RC20_33_and_57_EksternGPS.gex',
     ['20241029_AVG_export.xyz']),
    ('TX07_20241202_2x4_RC20_57_EksternGPS.gex',
     ['20241210_AVG_export.xyz']),
    ('TX07_20241202_2x4_RC20_57.gex',
     ['20241210_InternGPS_AVG_export.xyz']),
]
file_gex = gex_xyz_groups[0][0]   # GEX file of the merged data (used for the forward model)

f_data_merged_h5 = 'SDR_FELDING_ALL.h5'
if compute(f_data_merged_h5):
    f_data_sub = [ig.xyz_to_h5(file_xyz, gex, f_data_h5='%s_data.h5' % os.path.splitext(gex)[0], showInfo=-1)
                  for gex, file_xyz in gex_xyz_groups]
    ig.merge_data(f_data_sub, file_gex, f_data_merged_h5=f_data_merged_h5, skip_incompatible=True)

f_data_h5 = f'SDR_FELDING_gf{inflateNoise:g}{SUFFIX}.h5'
if compute(f_data_h5):
    ig.copy_hdf5_file(f_data_merged_h5, f_data_h5)
    if inflateNoise != 0:
        D = ig.load_data(f_data_merged_h5)
        ig.save_data_gaussian(D['d_obs'][0], D_std=D['d_std'][0] * inflateNoise,
                              f_data_h5=f_data_h5, f_gex=file_gex)
print(f"Using data file: {f_data_h5}")
print(f"Using GEX file: {file_gex}")

X, Y, LINE, ELEVATION = ig.get_geometry(f_data_h5)

ig.plot_data(f_data_h5, uselog=0, hardcopy=hardcopy)
ig.plot_data_xy(f_data_h5, data_channel=20, cmap='jet')
plt.show()

# %%
# 2. Load the boreholes
# ---------------------
#
# Some boreholes have no elevation (-9999); use the elevation of the nearest
# tTEM sounding (for plotting only: the borehole data use depths below the
# borehole top). Only boreholes within ``min_dis`` of a tTEM sounding are kept.

# %%
BHOLES = ig.read_borehole(F_BOREHOLES, showInfo=1)
for bh in BHOLES:
    if bh['elevation'] == -9999:
        bh['elevation'] = ELEVATION[np.argmin((X - bh['X']) ** 2 + (Y - bh['Y']) ** 2)]

N_before = len(BHOLES)
min_dis = 50.0
BHOLES = [bh for bh in BHOLES if np.min(np.sqrt((X - bh['X'])**2 + (Y - bh['Y'])**2)) <= min_dis]
N_after = len(BHOLES)
print(f"Filtered boreholes: {N_before} -> {N_after} (kept those within {min_dis} m of any tTEM sounding)")

# %%
# 3. Map of data, boreholes, profile and target area
# --------------------------------------------------
#
# A west-to-east profile through the raw-material boreholes (FEL_xx) in the
# delområde is used for all profile plots below (``id_line``). It crosses the
# (roughly north-south) tTEM lines. ``pl_data`` are two example soundings
# used for single-sounding plots.

# %%
BH_PROFILE_NAMES = ['94. 3856', '94. 3857', '94. 3858', '94. 3945', '94. 3944']   # FEL_02/03/04/11/12
bh_profile = sorted([bh for bh in ig.read_borehole(F_BOREHOLES, showInfo=0)
                     if bh['name'].strip() in BH_PROFILE_NAMES],
                    key=lambda bh: bh['X'])   # west -> east
# Extend the line beyond the data at both ends so it covers the full W-E range
buffer = 10.0
Xl = np.concatenate(([X.min() - buffer], [bh['X'] for bh in bh_profile], [X.max() + buffer]))
Yl = np.concatenate(([bh_profile[0]['Y']], [bh['Y'] for bh in bh_profile], [bh_profile[-1]['Y']]))
id_line, _, _ = ig.find_points_along_line_segments(X, Y, Xl, Yl, tolerance=buffer)
print("Found %d soundings within %.0f m of the W-E profile" % (len(id_line), buffer))

pl_data = [id_line[len(id_line) // 3], id_line[2 * len(id_line) // 3]]

polygons = rmu.load_target_polygons('Sdr_Felding_delområde.shp',
                                    name_field='Delområde')
polygons = {'Delområde': next(iter(polygons.values()))}   # a single sub-area

# %%
fig, ax, sc = ig.plot_xy(ELEVATION, X=X, Y=Y, cmap='jet', colorbar_label='Elevation [m]',
                         title='Sdr. Felding: data, boreholes, profile and target area', s=3)
x_sorted_idx = np.argsort(X[id_line])
ax.plot(X[id_line][x_sorted_idx], Y[id_line][x_sorted_idx], 'k-', lw=3, label='profile')
for j, i in enumerate(pl_data):
    ax.plot(X[i], Y[i], '*', ms=24, mfc='magenta', mec='k', mew=1.5, zorder=10,
            label='selected soundings' if j == 0 else None)
    ax.annotate('d%d (%d)' % (j + 1, i), (X[i], Y[i]), xytext=(10, 10), textcoords='offset points',
                fontsize=12, fontweight='bold', zorder=11, rotation=30,
                rotation_mode='anchor', ha='left', va='bottom',
                bbox={'boxstyle': 'round,pad=0.2', 'fc': 'w', 'ec': 'k', 'alpha': 0.8})
ax.plot([bh['X'] for bh in BHOLES], [bh['Y'] for bh in BHOLES], 'ko', ms=12, mew=1.5, label='boreholes')
for bh in BHOLES:
    ax.annotate(bh['name'], (bh['X'], bh['Y']), xytext=(4, 4), textcoords='offset points',
                fontsize=7, color='r')
for name, polygon in polygons.items():
    ax.plot(*polygon.exterior.xy, 'k-', lw=1.5)
    ax.annotate(name, (polygon.centroid.x, polygon.bounds[3]), xytext=(0, 3),
                textcoords='offset points', color='k', fontsize=10, ha='center', va='bottom')
ax.legend(loc='best')
if hardcopy:
    fig.savefig('sdrfelding_data_map' + SUFFIX + '.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 4. Prior
# --------
#
# Built with ``geoprior1d`` (https://github.com/GEUSjesper/geoprior1d) from
# the geological specification ``sdr_felding_rostof_201126.xlsx``. It holds
# resistivity (``/M1``) and lithology (``/M2``).

# %%
f_prior_xls_h5 = f'SDR_FELDING_PRIOR_ROSTOF{SUFFIX}.h5'
if compute(f_prior_xls_h5):
    from geoprior1d import geoprior1d

    t0 = time.time()
    geoprior1d(F_PRIOR_XLSX, Nreals=N, dz=1, dmax=90, output_file=f_prior_xls_h5)
    # geoprior1d is not part of INTEGRATE, so store its computation time on
    # the model arrays here (INTEGRATE's own generators do this themselves).
    with h5py.File(f_prior_xls_h5, 'r') as f:
        M_keys = ['/' + k for k in f if k[0] == 'M']
    ig.save_compute_time(f_prior_xls_h5, M_keys, time.time() - t0, 'geoprior1d', t0)

ig.plot_prior_stats(f_prior_xls_h5, hardcopy=hardcopy)
ig.prior_describe(f_prior_xls_h5)

# %%
# 5. Prior data
# -------------
#
# tTEM prior data (``/D1``). Unless ``skip_boreholes``, the boreholes are then
# added as extra data types (``/D2``, ``/D3``, ...), one per borehole, in a
# copy of the tTEM prior-data file. This also writes the borehole
# observations into ``f_data_h5``.

# %% Prior tTEM data
f_prior_data_xls_h5 = f'SDR_FELDING_PRIOR_ROSTOF_DATA{SUFFIX}.h5'
f_prior_data_xls_bh_h5 = f'SDR_FELDING_PRIOR_ROSTOF_DATA_BH{SUFFIX}.h5'

if compute(f_prior_data_xls_h5):
    ig.prior_data_em(f_prior_xls_h5, file_gex, doMakePriorCopy=True,
                     f_prior_data_h5=f_prior_data_xls_h5)

# %% Prior borehole data
if skip_boreholes:
    f_prior_data_h5 = f_prior_data_xls_h5
    id_borehole_list = []
else:
    f_prior_data_h5 = f_prior_data_xls_bh_h5
    id_borehole_list = list(range(2, 2 + len(BHOLES)))   # /D index of each borehole
    if compute(f_prior_data_xls_bh_h5):
        ig.copy_hdf5_file(f_prior_data_xls_h5, f_prior_data_xls_bh_h5)
        _, id_borehole_list = ig.save_borehole_data(
            f_prior_data_xls_bh_h5, f_data_h5, BHOLES,
            im_prior=2, range_xyz=100, range_data=1,
            doPlot=True, showInfo=0)

# %%
# 6. Prior data vs. observed data
# -------------------------------
#
# Before inverting, check that the observed tTEM data lie within the spread
# of the prior tTEM data. If they do not, the prior is inconsistent with the
# data and should be revised.

# %%
ig.plot_data_prior(f_prior_data_h5, f_data_h5, nr=1000, id=1, hardcopy=hardcopy)
plt.show()

# %%
# The boreholes (against the lithology classes of the prior, if they are
# used), and a map of where the borehole data are informative (low entropy =
# strong constraint).

# %%
if skip_boreholes:
    # Not classified with the prior's classes: plot the borehole's own class codes
    ig.plot_boreholes(BHOLES, n_per_figure=8, hardcopy=hardcopy)
    plt.show()
else:
    ig.plot_boreholes(BHOLES, f_prior_xls_h5, fontsize=17, n_per_figure=8, hardcopy=hardcopy)
    plt.show()

    fig, ax, sc = ig.plot_discrete_data_entropy(f_data_h5, cmap='hot',
                                                plotPoints=True, plotPoints_size=1, plotPoints_color='k',
                                                plotPoints_alpha=0.1, hardcopy=False)
    ax.plot([bh['X'] for bh in BHOLES], [bh['Y'] for bh in BHOLES], 'rx', ms=9, mew=1.5, label='boreholes')
    ax.legend(loc='best')
    if hardcopy:
        fig.savefig('sdrfelding_borehole_entropy' + SUFFIX + '.png', dpi=150, bbox_inches='tight')
    plt.show()

# %%
# 7. Inversion
# ------------
#
# Rejection sampling with tTEM only, and (unless ``skip_boreholes``) with
# boreholes only and tTEM + boreholes. ``label_main`` is the posterior used
# for the detailed plots and the volume comparison below: tTEM + boreholes if
# the boreholes are used, else tTEM only.

# %%
inversions = [('XLS_EM', f_prior_data_h5, [1])]   # (label, prior data file, data types to use)
if not skip_boreholes:
    inversions += [('XLS_BH',    f_prior_data_h5, id_borehole_list),
                   ('XLS_EM_BH', f_prior_data_h5, [1] + id_borehole_list)]
label_main = 'XLS_EM' if skip_boreholes else 'XLS_EM_BH'

f_post_h5_list = []
t_inversion = {}
for label, f_prior_data_h5_inv, id_use in inversions:
    f_post_h5 = f'SDR_FELDING_POST_{label}{SUFFIX}.h5'
    if compute(f_post_h5):
        t0 = time.time()
        # Anneal the tTEM data (autoT=1) but not the borehole data (autoT=0, T=1),
        # e.g. autoT = [1, 0, 0] for id_use = [1, 2, 3].
        autoT = [1 if i == 1 else 0 for i in id_use]   # data id 1 is tTEM
        ig.integrate_rejection(f_prior_data_h5_inv, f_data_h5, f_post_h5=f_post_h5,
                               N_use=N, id_use=id_use, nr=1000,
                               T_N_above=50,
                               T_P_acc_level=0.2,
                               autoT=autoT, showInfo=1, updatePostStat=True)
        t_inversion[label] = time.time() - t0
    f_post_h5_list.append(f_post_h5)

for label, t in t_inversion.items():
    print(f'Inversion {label}: {t:.1f} s')

f_post = dict(zip([inv[0] for inv in inversions], f_post_h5_list))

for f_post_h5 in f_post_h5_list:
    ig.plot_T_EV(f_post_h5, pl='CHI2', plotPoints=True, hardcopy=hardcopy)

# %%
# 7b. tTEM data fit
# -----------------
#
# Prior, posterior and observed tTEM data at the example soundings, for all
# posteriors.

# %%
for i_plot in pl_data:
    for f_post_h5 in f_post_h5_list:
        ig.plot_data_prior_post(f_post_h5, i_plot=i_plot, id=1, hardcopy=hardcopy)

# %%
# 8. Posterior profiles
# ---------------------
#
# Resistivity (harmonic mean and std) and lithology along the W-E profile for
# all posteriors. The boreholes are overlaid as lithology columns when they
# are used in the inversion.

# %%
bhole_kw = {} if skip_boreholes else {'BHOLES': BHOLES, 'bhole_im': 2, 'bhole_max_dist': 100,
                                      'bhole_width': 10, 'bhole_label': True}
profile_kw = {'ii': id_line, 'xaxis': 'x', 'gap_threshold': 100, 'hardcopy': hardcopy}

for label, f_post_h5 in f_post.items():
    ig.plot_profile(f_post_h5, im=1, txt=label, **profile_kw, **bhole_kw)
    ig.plot_profile(f_post_h5, im=1, panels=['harmonicmean', 'std'], txt=label, **profile_kw, **bhole_kw)
    # same, with the colors faded where the posterior std is large
    ig.plot_profile(f_post_h5, im=1, panels=['harmonicmean', 'std'], alpha=0.95,
                    logstd_min=0.1, logstd_max=1.0, txt=label + '_alpha', **profile_kw, **bhole_kw)
    ig.plot_profile(f_post_h5, im=2, txt=label, **profile_kw, **bhole_kw)
    # same, with the colors faded where the lithology entropy is large
    ig.plot_profile(f_post_h5, im=2, alpha=0.95, entropy_min=0.1, entropy_max=1.0,
                    txt=label + '_alpha', **profile_kw, **bhole_kw)
    # probability of coarse sand/gravel along the profile
    ig.plot_profile(f_post_h5, im=2, panels=['prob', 'entropy'], prob_class=COARSE_CLASSES[0],
                    txt=label, **profile_kw, **bhole_kw)

# %%
# Details for the main posterior (``label_main``): posterior models and data
# at the two example soundings, and depth-slice maps.

# %%
f_post_h5 = f_post[label_main]
for i_plot in pl_data:
    ig.plot_post_stats(f_post_h5, i_plot=i_plot, im=1, hardcopy=hardcopy)
    ig.plot_post_stats(f_post_h5, i_plot=i_plot, im=2, hardcopy=hardcopy)
    ig.plot_data_prior_post(f_post_h5, i_plot=i_plot, hardcopy=hardcopy)

for elevation in [30, 20, 10, 0]:
    ig.plot_feature_2d(f_post_h5, im=1, key='HarmonicMean', elevation=elevation,
                       uselog=1, s=2, hardcopy=hardcopy)
    plt.show()
    ig.plot_feature_2d(f_post_h5, im=2, key='Mode', elevation=elevation,
                       s=2, hardcopy=hardcopy)
    plt.show()

# %%
# 9. Raw-material volume
# ----------------------
#
# Where is there raw material worth producing? The query below asks for the
# probability that the cumulative raw-material (sand/gravel) thickness in
# the top 30 m exceeds 10 m, AND the overburden (the top layer of non-raw
# material) is at most 3 m thick.

# %%
query_raw = {'constraints': [
    {'im': 2, 'classes': RAW_CLASSES, 'thickness_mode': 'cumulative',
     'thickness_comparison': '>', 'thickness_threshold': 10.0,
     'depth_min': 0.0, 'depth_max': 30.0, 'negate': False},
    {'im': 2, 'classes': FINE_CLASSES, 'thickness_mode': 'first_occurrence',
     'thickness_comparison': '<=', 'thickness_threshold': 3.0,
     'depth_min': 0.0, 'depth_max': 30.0, 'negate': False}]}

# %%
# For each posterior: the raw-material probability map ``P_raw``, and the
# P5/P50/P95 overburden, raw-material and coarser-material volume inside the
# delområde polygon (sum of thickness percentile x area of each sounding's
# footprint inside the polygon). Overburden is counted as in the Daugaard
# example: the thickness of the non-raw classes from the surface down to the
# first raw material.

# %%
PCT = [5, 50, 95]   # -> low / median / high
CELL_SIZE = 5.0     # m; raster resolution for the per-sounding footprint area


def thickness_query(classes, thickness_mode="cumulative"):
    """Percentile query of the thickness of `classes` (above VOLUME_DEPTH_MAX, if set)."""
    metric = {"im": 2, "classes": classes, "thickness_mode": thickness_mode, "depth_min": 0.0}
    if VOLUME_DEPTH_MAX is not None:
        metric["depth_max"] = VOLUME_DEPTH_MAX
    return {"metric": metric, "percentiles": PCT}


volume_queries = {'overburden': thickness_query(FINE_CLASSES, 'from_surface'),
                  'raw_material': thickness_query(RAW_CLASSES),
                  'coarser': thickness_query(COARSE_CLASSES)}

polygon_area = {}
for name, polygon in polygons.items():
    footprint_area = rmu.compute_point_footprint_area(X, Y, polygon, cell_size=CELL_SIZE)
    polygon_area[name] = {'mask': footprint_area > 0, 'cell_area': footprint_area}
    print("%s: %d soundings, footprint area %.0f m^2 (polygon area %.0f m^2)" % (
        name, polygon_area[name]['mask'].sum(), footprint_area.sum(), polygon.area))

P_raw = {}
pct_thickness = {}   # pct_thickness[label][quantity] = (N_sounding, len(PCT)) thickness percentiles
prob_results = {}    # prob_results[label][polygon name][quantity] = P5/P50/P95 volume
for label, f_post_h5 in f_post.items():
    P_raw[label], meta_raw = ig.query(f_post_h5, query_raw)
    ig.query_plot(P_raw[label], meta_raw, query_text=f"P(raw material), {label}", text_panel=True,
                  hardcopy=f'sdrfelding_P_raw_{label}{SUFFIX}' if hardcopy else False)
    pct_thickness[label] = {q: ig.query(f_post_h5, query)[0] for q, query in volume_queries.items()}

    prob_results[label] = {}
    for name, area in polygon_area.items():
        prob_results[label][name] = {q: ig.region_volumes(pct, area)
                                     for q, pct in pct_thickness[label].items()}
        for q, V in prob_results[label][name].items():
            print("%-10s %-10s %-13s PCT%s = %s m^3" % (label, name, q, PCT, np.round(V).astype(int)))

# %%
# Raw-material thickness (P50) map from the main posterior
ig.plot_xy(pct_thickness[label_main]['raw_material'][:, 1], X=X, Y=Y, cmap='jet',
           colorbar_label='Raw-material thickness, P50 [m]',
           title=f'Raw-material thickness (P50), {label_main}', s=2)
for name, polygon in polygons.items():
    plt.plot(*polygon.exterior.xy, 'k-', lw=1.5)
if hardcopy:
    plt.savefig(f'sdrfelding_raw_thickness_P50_{label_main}{SUFFIX}.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 10. Comparison with the deterministic estimate
# ----------------------------------------------
#
# From the råstofundersøgelse (slide 13 of the BLOK 2 presentation), for the
# 389 ha delområde: 60.7 mio. m^3 raw material (15.6 m on average), 16 mio.
# m^3 coarser raw material, and an average overburden of 2.8 m
# (2.8 m x 389 ha = ca. 10.9 mio. m^3).
#
# The deterministic estimate was limited to the depth documented by the
# raw-material boreholes (15-25 m). The probabilistic volumes count the full
# model depth (90 m) unless ``VOLUME_DEPTH_MAX`` is set, so larger volumes
# are expected.

# %%
REFERENCE_LABEL = 'Deterministic (råstofundersøgelse)'
SDRFELDING_REFERENCE = {   # keys must match the polygon names
    'Delområde': {'overburden': 10_900_000, 'raw_material': 60_700_000, 'coarser': 16_000_000},
}

for label in f_post:
    print(f"=== {label} ===")
    rmu.compare_to_reference(prob_results[label], SDRFELDING_REFERENCE,
                             quantities=('overburden', 'raw_material', 'coarser'), hardcopy=hardcopy,
                             reference_label=REFERENCE_LABEL,
                             f_name=f'sdrfelding_rawmaterial_comparison_{label}{SUFFIX}')

# %%
# All volumes in the delområde in one figure: one bar per posterior
# (bar = P50, whiskers = P5-P95) next to the deterministic estimate.

# %%
name = 'Delområde'
quantities = ['overburden', 'raw_material', 'coarser']
labels = list(f_post)
width = 0.8 / (len(labels) + 1)
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(quantities))
for k, label in enumerate(labels):
    V = np.array([prob_results[label][name][q] for q in quantities])
    ax.bar(x + k * width, V[:, 1], width, yerr=[V[:, 1] - V[:, 0], V[:, 2] - V[:, 1]],
           capsize=4, color='C%d' % k, label=label)
ax.bar(x + len(labels) * width, [SDRFELDING_REFERENCE[name][q] for q in quantities], width,
       color='0.5', label=REFERENCE_LABEL)
ax.set_xticks(x + 0.4 - width / 2)
ax.set_xticklabels(['Overburden', 'Raw material (sand+gravel)', 'Coarser (gravel)'])
ax.set_ylabel('Volume (m$^3$)')
ax.set_title(f'Sdr. Felding, {name}: volumes (bar = P50, whiskers = P5-P95)')
ax.grid(True, axis='y', ls='--', alpha=0.4)
ax.legend(fontsize=8)
if hardcopy:
    fig.savefig(f'sdrfelding_volumes{SUFFIX}.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# Discussion
# ^^^^^^^^^^
#
# The probabilistic estimates come with a P5-P95 range instead of a single
# number. Note that the P5/P95 volumes are sums of per-sounding percentiles
# (as if all soundings were at their P5 at the same time), so the range is
# wider than the true range of the total.
#
# The deterministic estimate was capped at the depth documented by the
# raw-material boreholes, even where the tTEM inversion suggested raw
# material could extend deeper; the probabilistic estimate is not, unless
# ``VOLUME_DEPTH_MAX`` is set. Which classes count as raw material
# (``RAW_CLASSES``; here fine sand + coarse sand/gravel, not Miocene sand) is
# a geological judgement that should be reviewed.

# %%
# Computation times: prior models and prior data (stored as attributes on each
# /M and /D array), and the inversions (stored as ``inv_time`` in each posterior).
ig.get_prior_timing(f_prior_data_h5)
for label, f_post_h5 in f_post.items():
    with h5py.File(f_post_h5, 'r') as f:
        print("Inversion %-10s: %.1f s" % (label, f.attrs.get('inv_time', np.nan)))
print("Inversion times [s] (this run): %s" % {k: round(v, 1) for k, v in t_inversion.items()})
print("Total running time: %.1f s" % (time.time() - t_start))

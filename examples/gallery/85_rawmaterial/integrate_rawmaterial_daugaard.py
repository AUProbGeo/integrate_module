"""
Daugaard: probabilistic raw-material assessment with INTEGRATE
==============================================================

The råstofundersøgelse (raw-material survey, carried out by WSP) assessed
the raw-material (sand/gravel) potential at three hand-drawn sub-areas in
Daugaard ("Delområde 1/2/3") with a **traditional, deterministic**
workflow: invert the tTEM data to a single best-fit resistivity model (the
traditional inversion), interpret lithology, and hand-estimate overburden
and raw-material volumes per sub-area (from
``Sdr Felding og Daugard til Integrate.pptx``).

Naming convention in the figures (the same as in the BLOK 2 presentation):
the deterministic estimate is "Råstofkortlægning"
(``REFERENCE_LABEL``), its sub-areas are "Delområde 1/2/3"
(``SUBAREA_NAMES``), the deterministic least-squares tTEM inversion is the
"traditional inversion" (Workbench), and areas grown from the posterior
are "data-driven areas".

This example redoes the assessment probabilistically, in a linear order:

1. Load the tTEM data and the boreholes, and show them on a map.
2. Set up two priors: a **generic** resistivity-only prior, and an
   **XLS** prior built with ``geoprior1d`` from ``daugaard_rostof.xlsx``
   (resistivity + lithology).
3. Compute prior data: tTEM data for both priors, and borehole data for
   the XLS prior (the generic prior has no lithology).
4. Check prior data against the observed data before inverting.
5. Invert: generic prior with tTEM, and XLS prior with tTEM only,
   boreholes only, and tTEM + boreholes. This gives ``f_post_h5_list``
   (4 posteriors) from ``f_prior_h5_list`` (2 priors).
6. Plot the posteriors, and compare the generic posterior with the
   traditional (deterministic) inversion from Workbench.
7. Estimate the producible raw-material volume and compare it with the
   råstofundersøgelse.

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
# By default JAX reserves 75% of the GPU memory per process when it first uses
# the GPU, so a second Python process (e.g. another interactive window) may
# run out of GPU memory. Take GPU memory as needed instead (also read when jax
# is first imported).
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

# Choose the forward model (the default is anemone)
#os.environ["EM_FORWARD_METHOD"] = "anemone"
#os.environ["EM_FORWARD_DEVICE"] = "cuda"
#os.environ["EM_FORWARD_DEVICE"] = "cpu"
#os.environ["EM_FORWARD_METHOD"] = "ga-aem"

# Rejection-sampling backend used by ig.integrate_rejection: 'jax' or 'numpy'
#os.environ["REJECTION_BACKEND"] = "numpy"
#os.environ["REJECTION_BACKEND"] = "jax"


import time

import h5py
import integrate_rawmaterial_utils as rmu
import matplotlib.pyplot as plt
import numpy as np

import integrate as ig

hardcopy = True

#N = 50_001
N = 100_000        # number of prior realizations (use e.g. 10_000 for a quick demo)
N = 500_000        # number of prior realizations (use e.g. 10_000 for a quick demo)
N = 100_000 
#N = 4_000_000
N = 5_000_000        # number of prior realizations (use e.g. 10_000 for a quick demo)

inflateNoise = 2     # multiply the tTEM data std by this (0 = use as-is)
reuse_h5 = False      # True: reuse existing HDF5 files; False: delete them and recompute everything

# Appended to every generated file name, so a different N / inflateNoise
# writes to its own set of files.
SUFFIX = '_N%d_iN%d' % (N, inflateNoise)

# Names used in the figure labels (see the naming convention above)
REFERENCE_LABEL = 'Råstofkortlægning'   # the deterministic estimate
REFERENCE_TICK = 'Traditionel\nkortlægning'  # the same, as a short bar label
SUBAREA_NAMES = ['Delområde 1', 'Delområde 2', 'Delområde 3']   # the råstofundersøgelse's sub-areas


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
# tTEM data and GEX system file. A working copy of the data file is used,
# with the data std inflated by ``inflateNoise``. The borehole data are
# later added to this copy, so the downloaded file is never modified.

# %%
case = 'DAUGAARD'
f_data_h5 = ig.get_case_data(case=case, showInfo=1)[0]
file_gex = ig.get_gex_file_from_data(f_data_h5)
print(f"Using data file: {f_data_h5}")
print(f"Using GEX file: {file_gex}")

f_data_org_h5 = f_data_h5
f_data_h5 = f'DAUGAARD_AVG_gf{inflateNoise:g}{SUFFIX}.h5'
if compute(f_data_h5):
    ig.copy_hdf5_file(f_data_org_h5, f_data_h5)
    if inflateNoise != 0:
        D = ig.load_data(f_data_org_h5)
        ig.save_data_gaussian(D['d_obs'][0], D_std=D['d_std'][0] * inflateNoise,
                              f_data_h5=f_data_h5, f_gex=file_gex)

X, Y, LINE, ELEVATION = ig.get_geometry(f_data_h5)

ig.plot_data(f_data_h5, hardcopy=hardcopy)
ig.plot_data_xy(f_data_h5, data_channel=15, cmap='jet')
plt.show()

# %%
# 2. Load the boreholes
# ---------------------

# %%
f_boreholes = ig.get_case_data(case=case, filelist=['rawmaterial/Daugaard_boringer_rostof.json'])[0]
BHOLES = ig.read_borehole(f_boreholes, showInfo=1)

# Go through all the boreholes, and only retain those that 
# are within min_dis 0m of any tTEM sounding. This is to avoid including boreholes that are too far away from the tTEM survey area.
N_before = len(BHOLES)
min_dis = 50.0
BHOLES = [bh for bh in BHOLES if np.min(np.sqrt((X - bh['X'])**2 + (Y - bh['Y'])**2)) <= min_dis]
N_after = len(BHOLES)
print(f"Filtered boreholes: {N_before} -> {N_after} (kept those within {min_dis} m of any tTEM sounding)")

# %%
# 3. Map of data, boreholes, profile and target areas
# ---------------------------------------------------
#
# A west-to-east profile through a band of boreholes is used for all
# profile plots below (``id_line``). ``pl_data`` are two example soundings
# used for single-sounding plots. The råstofundersøgelse's sub-area polygons
# (Delområde 1/2/3) are matched to their names by polygon area.

# %%
BH_PROFILE_NAMES = ['Dau02', 'Dau04', '116. 1602', '116. 1867',
                    'Dau07', '116.  535', 'Dau05', 'Dau03']
bh_profile = sorted([bh for bh in BHOLES if bh['name'] in BH_PROFILE_NAMES],
                    key=lambda bh: bh['X'])   # west -> east
# Extend the line beyond the data at both ends so it covers the full W-E range
buffer = 10.0
Xl = np.concatenate(([X.min() - buffer], [bh['X'] for bh in bh_profile], [X.max() + buffer]))
Yl = np.concatenate(([bh_profile[0]['Y']], [bh['Y'] for bh in bh_profile], [bh_profile[-1]['Y']]))
id_line, _, _ = ig.find_points_along_line_segments(X, Y, Xl, Yl, tolerance=buffer)
print("Found %d soundings within %.0f m of the W-E profile" % (len(id_line), buffer))

pl_data = [id_line[10], id_line[100]]

DAUGAARD_AREA_ID_MAP = {
    308812.2: SUBAREA_NAMES[0],
    106727.7: SUBAREA_NAMES[1],
    196598.0: SUBAREA_NAMES[2],
}
polygons = rmu.load_target_polygons('Fokusområder_polygon_daugaard.shp', area_id_map=DAUGAARD_AREA_ID_MAP)

# %%
fig, ax, sc = ig.plot_xy(ELEVATION, X=X, Y=Y, cmap='jet', colorbar_label='Kote [m]',
                         title='Daugård: data, boringer, profil og delområde 1-3', s=3)
# sort X[id_line], Y[id_line] by X to get a continuous profile line
x_sorted_idx = np.argsort(X[id_line])
ax.plot(X[id_line][x_sorted_idx], Y[id_line][x_sorted_idx], 'k-', lw=3, ms=8, label='profil')
# Selected soundings (shown in detail later): large magenta stars drawn on top of everything
for j, i in enumerate(pl_data):
    ax.plot(X[i], Y[i], '*', ms=24, mfc='magenta', mec='k', mew=1.5, zorder=10,        
            label='udvalgte soundings' if j == 0 else None)
    ax.annotate('d%d (%d)' % (j + 1, i), (X[i], Y[i]), xytext=(10, 10), textcoords='offset points',
                fontsize=12, fontweight='bold', zorder=11, rotation=30,
                rotation_mode='anchor', ha='left', va='bottom',
                bbox={'boxstyle': 'round,pad=0.2', 'fc': 'w', 'ec': 'k', 'alpha': 0.8})
ax.plot([bh['X'] for bh in BHOLES], [bh['Y'] for bh in BHOLES], 'ko', ms=12, mew=1.5, label='boringer')
for bh in BHOLES:
    ax.annotate(bh['name'], (bh['X'], bh['Y']), xytext=(4, 4), textcoords='offset points',
                fontsize=7, color='r')
# Plot the name on TOP of the polygon, not at the centroid, to avoid overlapping with the polygon boundary
for name, polygon in polygons.items():
    ax.plot(*polygon.exterior.xy, 'k-', lw=1.5)
    ax.annotate(name, (polygon.centroid.x, polygon.bounds[3]), xytext=(0, 3),
                textcoords='offset points', color='k', fontsize=10, ha='center', va='bottom')
ax.legend(loc='best')
if hardcopy:
    fig.savefig('daugaard_data_map' + SUFFIX + '.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 4. Two priors
# -------------
#
# * **Generic**: a plain layered-Earth resistivity model (no lithology).
# * **XLS**: built with ``geoprior1d`` (https://github.com/GEUSjesper/geoprior1d)
#   from the geological specification ``daugaard_rostof.xlsx``. It holds
#   resistivity (``/M1``) and lithology (``/M2``).

# %%
f_prior_generic_h5 = f'DAUGAARD_PRIOR_GENERIC{SUFFIX}.h5'
if compute(f_prior_generic_h5):
    ig.prior_model_layered(N=N, lay_dist='uniform', 
                           NLAY_min=2, NLAY_max = 6,
                           RHO_min=5, RHO_max=1000,
                           f_prior_h5=f_prior_generic_h5, showInfo=1)

f_prior_xls_h5 = f'DAUGAARD_PRIOR_ROSTOF{SUFFIX}.h5'
if compute(f_prior_xls_h5):
    from geoprior1d import geoprior1d
    f_xlsx = ig.get_case_data(case=case, filelist=['rawmaterial/daugaard_rostof.xlsx'])[0]

    t0 = time.time()
    geoprior1d(f_xlsx, Nreals=N,
               dz=1, dmax=90, output_file=f_prior_xls_h5)
    # geoprior1d is not part of INTEGRATE, so store its computation time on
    # the model arrays here (INTEGRATE's own generators do this themselves).
    with h5py.File(f_prior_xls_h5, 'r') as f:
        M_keys = ['/' + k for k in f if k[0] == 'M']
    ig.save_compute_time(f_prior_xls_h5, M_keys, time.time() - t0, 'geoprior1d', t0)

f_prior_h5_list = [f_prior_generic_h5, f_prior_xls_h5]

for f_prior_h5 in f_prior_h5_list:
    ig.plot_prior_stats(f_prior_h5, hardcopy=hardcopy)
ig.prior_describe(f_prior_xls_h5)

# %%
# 5. Prior data
# -------------
#
# tTEM prior data (``/D1``) are computed for both priors. For the XLS prior
# the boreholes are then added as extra data types (``/D2``, ``/D3``, ...),
# one per borehole, in a copy of the tTEM prior-data file. This also writes
# the borehole observations into ``f_data_h5``.

# %% Prior tTEM data
f_prior_data_generic_h5 = f'DAUGAARD_PRIOR_GENERIC_DATA{SUFFIX}.h5'
f_prior_data_xls_h5 = f'DAUGAARD_PRIOR_ROSTOF_DATA{SUFFIX}.h5'
f_prior_data_xls_bh_h5 = f'DAUGAARD_PRIOR_ROSTOF_DATA_BH{SUFFIX}.h5'

for f_prior_h5, f_prior_data_h5 in [(f_prior_generic_h5, f_prior_data_generic_h5),
                                    (f_prior_xls_h5, f_prior_data_xls_h5)]:
    if compute(f_prior_data_h5):
        ig.prior_data_em(f_prior_h5, file_gex, doMakePriorCopy=True,
                         f_prior_data_h5=f_prior_data_h5)

# %% Prior borehole data
id_borehole_list = list(range(2, 2 + len(BHOLES)))   # /D index of each borehole
if compute(f_prior_data_xls_bh_h5):
    ig.copy_hdf5_file(f_prior_data_xls_h5, f_prior_data_xls_bh_h5)
    _, id_borehole_list = ig.save_borehole_data(
        f_prior_data_xls_bh_h5, f_data_h5, BHOLES,
        im_prior=2, range_xyz=100,
        range_data=1, range_data_i_use=[17, 18, 19, 20],
        doPlot=True, showInfo=0)

f_prior_data_h5_list = [f_prior_data_generic_h5, f_prior_data_xls_bh_h5]

# %%
# 6. Prior data vs. observed data
# -------------------------------
#
# Before inverting, check that the observed tTEM data lie within the spread
# of the prior tTEM data, for both priors. If they do not, the prior is
# inconsistent with the data and should be revised.

# %%
for f_prior_data_h5 in f_prior_data_h5_list:
    ig.plot_data_prior(f_prior_data_h5, f_data_h5, nr=1000, id=1, hardcopy=hardcopy)
    plt.show()

# %%
# The boreholes against the lithology classes of the XLS prior, and a map of
# where the borehole data are informative (low entropy = strong constraint).

# %%
ig.plot_boreholes(BHOLES, f_prior_xls_h5, fontsize=17, n_per_figure=8, hardcopy=hardcopy)
plt.show()

fig, ax, sc = ig.plot_discrete_data_entropy(f_data_h5, cmap='hot',
                                            plotPoints=True, plotPoints_size=1, plotPoints_color='k',
                                            plotPoints_alpha=0.1, hardcopy=False)
ax.plot([bh['X'] for bh in BHOLES], [bh['Y'] for bh in BHOLES], 'rx', ms=9, mew=1.5, label='boringer')
ax.legend(loc='best')
if hardcopy:
    fig.savefig('daugaard_borehole_entropy' + SUFFIX + '.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# 7. Inversion
# ------------
#
# Four rejection-sampling inversions: the generic prior with tTEM data, and
# the XLS prior with tTEM only, boreholes only, and tTEM + boreholes.

# %%
inversions = [  # (label, prior data file, data types to use)
    ('GENERIC_EM', f_prior_data_generic_h5, [1]),
    ('XLS_EM',     f_prior_data_xls_bh_h5,  [1]),
    ('XLS_BH',     f_prior_data_xls_bh_h5,  id_borehole_list),
    ('XLS_EM_BH',  f_prior_data_xls_bh_h5,  [1] + id_borehole_list),
]


f_post_h5_list = []
t_inversion = {}
for label, f_prior_data_h5, id_use in inversions:
    f_post_h5 = f'DAUGAARD_POST_{label}{SUFFIX}.h5'
    if compute(f_post_h5):
        t0 = time.time()
        # Anneal the tTEM data (autoT=1) but not the borehole data (autoT=0, T=1),
        # e.g. autoT = [1, 0, 0] for id_use = [1, 2, 3].
        autoT = [1 if i == 1 else 0 for i in id_use]   # data id 1 is tTEM
        ig.integrate_rejection(f_prior_data_h5, f_data_h5, f_post_h5=f_post_h5,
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
# four posteriors.

# %%
for i_plot in pl_data:
    for f_post_h5 in f_post_h5_list:
        ig.plot_data_prior_post(f_post_h5, i_plot=i_plot, id=1, hardcopy=hardcopy)

# %%
# 8. Posterior profiles
# ---------------------
#
# Resistivity (harmonic mean and std) along the W-E profile for all four
# posteriors. For the XLS posteriors the lithology (``im=2``) is also
# shown, and the boreholes are overlaid as lithology columns.

# %%
bhole_kw = {'BHOLES': BHOLES, 'bhole_im': 2, 'bhole_max_dist': 100, 'bhole_width': 10, 'bhole_label': True}
profile_kw = {'ii': id_line, 'xaxis': 'x', 'gap_threshold': 100, 'hardcopy': hardcopy}

for label, f_post_h5 in f_post.items():
    is_xls = label.startswith('XLS')
    kw = bhole_kw if is_xls else {}
    ig.plot_profile(f_post_h5, im=1, txt=label, **profile_kw, **kw)
    ig.plot_profile(f_post_h5, im=1, panels=['harmonicmean', 'std'], txt=label, **profile_kw, **kw)
    # same, with the colors faded where the posterior std is large
    ig.plot_profile(f_post_h5, im=1, panels=['harmonicmean', 'std'], alpha=0.95,
                    logstd_min=0.1, logstd_max=1.0, txt=label + '_alpha', **profile_kw, **kw)
    if is_xls:
        ig.plot_profile(f_post_h5, im=2, txt=label, **profile_kw, **bhole_kw)
        # same, with the colors faded where the lithology entropy is large
        ig.plot_profile(f_post_h5, im=2, alpha=0.95, entropy_min=0.1, entropy_max=1.0,
                        txt=label + '_alpha', **profile_kw, **bhole_kw)

# %%
# Details for the joint (tTEM + borehole) posterior: posterior models and
# data at the two example soundings, and depth-slice maps.

# %%
f_post_h5 = f_post['XLS_EM_BH']
for i_plot in pl_data:
    ig.plot_post_stats(f_post_h5, i_plot=i_plot, im=1, hardcopy=hardcopy)
    ig.plot_post_stats(f_post_h5, i_plot=i_plot, im=2, hardcopy=hardcopy)
    ig.plot_data_prior_post(f_post_h5, i_plot=i_plot, hardcopy=hardcopy)

for elevation in [40, 30, 20, 10]:
    ig.plot_feature_2d(f_post_h5, im=1, key='HarmonicMean', elevation=elevation,
                       uselog=1, s=2, hardcopy=hardcopy)
    plt.show()
    ig.plot_feature_2d(f_post_h5, im=2, key='Mode', elevation=elevation,
                       s=2, hardcopy=hardcopy)
    plt.show()

# %%
# 8b. Generic posterior vs. traditional (deterministic) inversion
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# The traditional inversion: the Workbench least-squares results (smooth and
# sharp). They are put onto the
# depth grid of the generic posterior (in a copy of its file) and plotted
# along the same profile, for comparison with the generic posterior above.

# %%
import libaarhusxyz

ig.get_case_data(case=case, loadType='WB_smooth')
ig.get_case_data(case=case, loadType='WB_sharp')

f_xyz_list = {
    'smooth': 'SCI7_40_ml_Daugaard_I01_MOD_inv.xyz',
    'sharp':  'SCI7_40_ml_sharp2_I02_MOD_inv.xyz',
}

with h5py.File(f_prior_data_generic_h5, 'r') as f:
    z = f['/M1'].attrs['x'][:].flatten()

for label, f_xyz in f_xyz_list.items():
    f_lsq_h5 = os.path.splitext(f_xyz)[0] + '.h5'
    ig.copy_hdf5_file(f_post['GENERIC_EM'], f_lsq_h5)

    with h5py.File(f_lsq_h5, 'r') as f:
        M1_median = f['/M1/Median'][:]

    model = libaarhusxyz.XYZ(f_xyz)
    rho = model.layer_data['rho'].values
    rho_std = model.layer_data['rho_std'].values
    dep_top = model.layer_data['dep_top'].values
    utmx = model.flightlines['utmx'].values
    utmy = model.flightlines['utmy'].values

    M1_mean = np.full_like(M1_median, np.nan)
    M1_stdf = np.full_like(M1_median, np.nan)
    for i in range(len(utmx)):
        idx = np.argmin((X - utmx[i]) ** 2 + (Y - utmy[i]) ** 2)
        j_idx = np.searchsorted(dep_top[i], z, side='right') - 1
        valid = j_idx >= 0
        M1_mean[idx, valid] = rho[i, j_idx[valid]]
        M1_stdf[idx, valid] = rho_std[i, j_idx[valid]]

    # WorkBench RHO_STD is a multiplicative std factor (STDF):
    # std(log10 rho) = log10(RHO_STD), which is what the std panel plots.
    M1_logstd = np.log10(M1_stdf)
    M1_std = M1_mean * np.log(M1_stdf)   # approx. linear-space std [ohm-m]

    # Overwrite every statistic plot_profile may read. The LSQ result is a
    # single model, so mean = median = harmonic mean = the model itself.
    with h5py.File(f_lsq_h5, 'a') as f:
        for key in ['/M1/Mean', '/M1/LogMean', '/M1/Median', '/M1/HarmonicMean',
                    '/M1/Std', '/M1/LogStd']:
            if key in f:
                del f[key]
        f['/M1/Mean'] = M1_mean
        f['/M1/Median'] = M1_mean
        f['/M1/HarmonicMean'] = M1_mean
        f['/M1/LogMean'] = np.log10(M1_mean)
        f['/M1/Std'] = M1_std
        f['/M1/LogStd'] = M1_logstd

    ig.plot_profile(f_lsq_h5, im=1, panels=['mean', 'std'], txt=f'WB_{label}', **profile_kw)   # 'WB' = Workbench, the traditional inversion

# %%
# 9. Raw-material volume
# ----------------------
#
# Where is there raw material worth producing? The query below asks for the
# probability that the cumulative raw-material (sand/gravel) thickness in
# the top 30 m exceeds 10 m, AND the overburden (the top layer of non-raw
# material) is at most 3 m thick. If ``useLLM`` is True (needs ``ANTHROPIC_API_KEY``), the
# query is built from the text with ``ig.query_from_text``.

# %%
query_text = ('What is the probability that the cumulative thickness of raw materials '
              '(any sand and gravel) is greater than 10 m within the top 30 m, and where '
              'the overburden (the top layer of non-raw material) is no more than 3 meters thick?')
useLLM = False  # True: let an LLM choose the classes (the volumes may then change)
if useLLM:
    query_raw, _, _ = ig.query_from_text(query_text, f_prior_h5=f_prior_xls_h5,
                                         api_key=os.environ.get('ANTHROPIC_API_KEY'))
else:
    query_raw = {'constraints': [
        {'im': 2, 'classes': [5], 'thickness_mode': 'cumulative',
         'thickness_comparison': '>', 'thickness_threshold': 10.0,
         'depth_min': 0.0, 'depth_max': 30.0, 'negate': False},
        {'im': 2, 'classes': [1, 2, 3, 4, 6, 7, 8], 'thickness_mode': 'from_surface',
         'thickness_comparison': '<=', 'thickness_threshold': 3.0,
         'depth_min': 0.0, 'depth_max': 30.0, 'negate': False}]}

raw_classes = query_raw['constraints'][0]['classes']    # sand + gravel: raw material
fine_classes = query_raw['constraints'][1]['classes']   # everything else: overburden

# %%
# For each XLS posterior: the raw-material probability map ``P_raw``, and the
# P5/P50/P95 overburden and raw-material volume inside each Delområde
# polygon (sum of thickness percentile x area of each sounding's footprint
# inside the polygon).

# %%
PCT = [5, 50, 95]   # -> low / median / high
CELL_SIZE = 5.0     # m; raster resolution for the per-sounding footprint area
query_overburden = {"metric": {"im": 2, "classes": fine_classes, "thickness_mode": "from_surface",
                               "depth_min": 0.0}, "percentiles": PCT}
query_raw_material = {"metric": {"im": 2, "classes": raw_classes, "thickness_mode": "cumulative",
                                 "depth_min": 0.0}, "percentiles": PCT}

polygon_area = {}
for name, polygon in polygons.items():
    footprint_area = rmu.compute_point_footprint_area(X, Y, polygon, cell_size=CELL_SIZE)
    polygon_area[name] = {'mask': footprint_area > 0, 'cell_area': footprint_area}

xls_labels = ['XLS_EM', 'XLS_BH', 'XLS_EM_BH']
P_raw = {}
pct_overburden = {}
pct_raw_material = {}
prob_results = {}   # prob_results[label][polygon name] = {'overburden': V, 'raw_material': V}
for label in xls_labels:
    P_raw[label], meta_raw = ig.query(f_post[label], query_raw)
    ig.query_plot(P_raw[label], meta_raw, query_text=f"P(råstof), {label}", text_panel=True,
                  hardcopy=f'daugaard_P_raw_{label}{SUFFIX}' if hardcopy else False)
    pct_overburden[label], _ = ig.query(f_post[label], query_overburden)
    pct_raw_material[label], _ = ig.query(f_post[label], query_raw_material)

    prob_results[label] = {}
    for name, area in polygon_area.items():
        prob_results[label][name] = {
            'overburden':   ig.region_volumes(pct_overburden[label], area),
            'raw_material': ig.region_volumes(pct_raw_material[label], area)}
        print("%-10s %-12s raw material PCT%s = %s m^3" % (
            label, name, PCT, np.round(prob_results[label][name]['raw_material']).astype(int)))

# %%
# 9b. Data-driven raw-material areas (region growing)
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Instead of using the hand-drawn Delområde polygons, let an area grow from a seed
# point into neighbouring soundings (Voronoi neighbours) as long as
# ``P_raw >= P_MIN``. Such an area is called a **data-driven area** below:
# its outline follows from the data (``P_raw``), not from a hand-drawn
# polygon. This is done separately for each XLS posterior, so each
# case (EM, BH, EM+BH) gets its own areas, from its own ``P_raw`` map. Soundings
# on the sparse rim of the survey (huge, badly constrained Voronoi cells)
# are dropped first. The volume of each data-driven area is computed as above, from
# the same posterior. If ``P_raw`` at a seed is below ``P_MIN``, the area is
# just the seed's own cell.

# %%
POS_CENTER = [(543039.3, 6175796.0),
              (543930.0, 6175738.0),
              (544810.0, 6175500.0)]
P_MIN = 0.05          # keep growing while the next sounding has P_raw >= this
#P_MIN = 0.1          # keep growing while the next sounding has P_raw >= this
MAX_AREA_M2 = None   # optional hard cap on the area [m^2]
AREA_NAMES = ['Datadrevet område %d' % (i + 1) for i in range(len(POS_CENTER))]   # seed i lies in Delområde i+1

AREA_LIST = {}            # AREA_LIST[label] = data-driven areas, one per seed in POS_CENTER
V_area_raw_material = {}  # V_area_raw_material[label] = P5/P50/P95 volume, one per area
for label in xls_labels:
    AREA_LIST[label] = []
    V_area_raw_material[label] = []
    for name, (X_center, Y_center) in zip(AREA_NAMES, POS_CENTER):
        AREA = ig.find_coherent_area(X, Y, P_raw[label], P_MIN, max_area_m2=MAX_AREA_M2,
                                     X_center=X_center, Y_center=Y_center,
                                     hull_ratio=0.10, edge_buffer=None,
                                     cell_area_k=6.0, elong_max=4.0)
        V_raw = ig.region_volumes(pct_raw_material[label], AREA)
        AREA_LIST[label].append(AREA)
        V_area_raw_material[label].append(V_raw)
        print("%-10s %-8s area = %.0f m^2, raw material PCT%s = %s m^3" % (
            label, name, AREA['area'], PCT, np.round(V_raw).astype(int)))

    # Voronoi cells coloured by P_raw (grey hatch = edge-affected, dropped)
    # with the Delområde polygons (blue). Saved twice: BEFORE the data-driven areas are
    # drawn (P_raw map only; does not depend on P_MIN), and AFTER, with the
    # data-driven areas (black/dark grey outline, open circle = seed).
    fig, ax, mappable = ig.plot_voronoi_cells(AREA_LIST[label][0], P=P_raw[label], vmin=0, vmax=1)
    for name, polygon in polygons.items():
        ax.plot(*polygon.exterior.xy, 'b-', lw=1, label=name)
    ax.set_xlabel('UTM X (m)')
    ax.set_ylabel('UTM Y (m)')
    ax.set_title(f"P(råstof) ({label}) og delområde 1-3 (råstofundersøgelsen)")
    fig.colorbar(mappable, ax=ax, label='P(råstof)')
    ax.legend(fontsize=8, loc='best')
    if hardcopy:   # BEFORE
        fig.savefig(f'daugaard_voronoi_P_raw_vs_wsp_{label}{SUFFIX}.png', dpi=200, bbox_inches='tight')

    for i, (name, AREA) in enumerate(zip(AREA_NAMES, AREA_LIST[label])):
        shade = str(0.35 * i / max(len(AREA_LIST[label]) - 1, 1))   # 0 = black ... 0.35 = dark grey
        ax.plot(*AREA['polygon'].exterior.xy, color=shade, lw=3, label=name)
        ax.plot(AREA['X_center'], AREA['Y_center'], 'o', ms=12, mfc='none', mec=shade, mew=2.5)   # open circle
    ax.set_title(f"P(råstof) ({label}): datadrevne områder (P_MIN = {P_MIN:g}) og delområde 1-3 (råstofundersøgelsen)")
    ax.legend(fontsize=8, loc='best')
    if hardcopy:   # AFTER
        fig.savefig(f'daugaard_voronoi_areas_vs_wsp_{label}{SUFFIX}_Pmin{P_MIN:g}.png', dpi=200, bbox_inches='tight')
    plt.show()

# %%
# 10. Comparison with the råstofundersøgelse
# ------------------------------------------
#
# The råstofundersøgelse's deterministic single-number estimates per
# Delområde polygon, against
# the probabilistic P5/P50/P95 estimates from the three XLS posteriors.

# %%
DAUGAARD_REFERENCE = {   # keys must match the polygon names in DAUGAARD_AREA_ID_MAP
    # 'coarser' (gravel only) is not compared: this workflow only separates
    # raw material (sand+gravel) from overburden.
    'Delområde 1': {'overburden': 865_000, 'raw_material': 4_500_000, 'coarser': 1_700_000},
    'Delområde 2': {'overburden': 566_000, 'raw_material': 1_700_000, 'coarser': 1_000_000},
    'Delområde 3': {'overburden': 452_000, 'raw_material': 3_300_000, 'coarser': 2_200_000},
}

for label in xls_labels:
    print(f"=== {label} ===")
    rmu.compare_to_reference(prob_results[label], DAUGAARD_REFERENCE,
                             quantities=('overburden', 'raw_material'), hardcopy=hardcopy,
                             reference_label=REFERENCE_LABEL,
                             f_name=f'daugaard_rawmaterial_comparison_{label}{SUFFIX}')

# %%
# Raw-material volume per target polygon: one bar per XLS posterior
# (bar = P50, whiskers = P5-P95) next to the råstofundersøgelse's estimate, and on the right
# the data-driven areas from 9b, one hatched bar per XLS posterior (each posterior's
# own area).

# %%
names = list(polygons)
width = 0.2
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(names))
for k, label in enumerate(xls_labels):
    V = np.array([prob_results[label][n]['raw_material'] for n in names])
    ax.bar(x + (k - 1.5) * width, V[:, 1], width, yerr=[V[:, 1] - V[:, 0], V[:, 2] - V[:, 1]],
           capsize=4, color='C%d' % k, label=label)
ax.bar(x + 1.5 * width, [DAUGAARD_REFERENCE[n]['raw_material'] for n in names], width,
       color='0.5', label=REFERENCE_LABEL)
xa = len(names) + np.arange(len(AREA_NAMES))
for k, label in enumerate(xls_labels):
    V = np.vstack(V_area_raw_material[label])
    ax.bar(xa + (k - 1) * width, V[:, 1], width, yerr=[V[:, 1] - V[:, 0], V[:, 2] - V[:, 1]],
           capsize=4, color='C%d' % k, hatch='//', label=f'datadrevne områder ({label})')
ax.set_xticks(np.concatenate((x, xa)))
ax.set_xticklabels([f'{n} (polygon)' for n in names] + AREA_NAMES, rotation=30, ha='right')
ax.set_ylabel('Råstofvolumen (mio. m$^3$)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%g' % (v / 1e6)))
ax.set_title('Råstofvolumen (søjle = P50, streger = P5-P95)')
ax.grid(True, axis='y', ls='--', alpha=0.4)
ax.legend(fontsize=8)
if hardcopy:
    fig.savefig(f'daugaard_rawmat_volume{SUFFIX}_Pmin{P_MIN:g}.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 11. 1D -> 3D posterior realizations
# -----------------------------------
#
# The posterior realizations in ``/i_use`` are independent from sounding to
# sounding. ``integrate_jointsim`` (joint sequential simulation, in development
# in ~/PROGRAMMING/PROJECT_IDEAS/INTEGRATE_POST_3D/code) picks, for each of
# ``N_SIM`` 3D realizations, one of each sounding's posterior realizations, such
# that neighbouring soundings are horizontally correlated. The indices are
# written to ``/i_use_3d``, shape (Nsoundings, N_SIM), and the posterior
# statistics are then computed from ``/i_use_3d`` instead of ``/i_use``.

# %%
import sys

sys.path.append(os.path.expanduser('~/PROGRAMMING/PROJECT_IDEAS/INTEGRATE_POST_3D/code'))
try:
    from jointsim import integrate_jointsim
except ImportError as e:
    raise SystemExit('jointsim is not installed: the rest of this example (3D realizations) '
                     'is skipped. Everything above is complete.') from e

os.environ["JOINTSIM_BACKEND"] = "jax"

N_SIM = 500   # number of 3D realizations
range_h = 200.0   # m; horizontal correlation range for the 3D realizations
i_use_key='i_use_3d'

f_post_h5_org = f_post['XLS_EM_BH']
f_post_h5_3D = f_post_h5_org.replace('.h5', 'N%d_3D.h5' % (N_SIM))
if compute(f_post_h5_3D):
    # 11a. Copy the joint (tTEM + borehole) posterior file
    ig.copy_hdf5_file(f_post_h5_org, f_post_h5_3D)
    # 11b. Simulate N_SIM 3D realizations -> f_post_h5_3D:/i_use_3d
    # backend='jax': simulate on the GPU; parallel=True: compute the paths/neighbours/kriging
    # weights of the realizations on all CPU cores, so the GPU is not left waiting
    integrate_jointsim(f_post_h5_3D, n_sim=N_SIM, range_h=range_h, i_use_key=i_use_key,
                       backend='jax', parallel=True)
    # 11c. Posterior statistics from /i_use_3d instead of /i_use
    ig.integrate_posterior_stats(f_post_h5_3D, i_use_key=i_use_key, showInfo=1)

# %%
# 11c-2. Volumes from the 3D realizations with ``ig.query_volume``
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# By default the output of ``ig.integrate_rejection`` is 1D: the columns of
# ``/i_use`` are independent from sounding to sounding. So the P5/P50/P95
# volumes in 9 and 9b were found by adding up the P5 (P50, P95) of each
# sounding, as if all soundings were at their P5 at the same time.
#
# ``ig.query_volume`` adds up a query (here the raw-material thickness,
# ``query_raw_material``) times the Voronoi cell area over a set of soundings.
# It can do this in two ways:
#
# - ``method='sounding'`` (default): the percentiles of each sounding are
#   summed. This is the same as 9/9b and should give **the same numbers** as
#   ``V_area_raw_material`` (data-driven areas) and ``prob_results`` (Delområde
#   polygons). Both are checked below.
# - ``method='realization'``: one total volume per realization (a column of
#   ``/<i_use_key>``), and then the percentiles of those totals. With
#   ``i_use_key='i_use_3d'`` every column is one 3D realization from
#   jointsim, so this gives the 3D volumetric statistics. With ``'i_use'``
#   (1D) it is shown for comparison only: there, the spread is too narrow.
#
# On ``/i_use`` both methods give the same mean. The 3D mean is only the same
# if jointsim keeps each sounding's own posterior distribution, so comparing
# the printed means is also a check of the 3D realizations.

# %%
label_3d = 'XLS_EM_BH'   # the posterior that f_post_h5_3D is made from
V_qv_snd, V_qv_1d, V_qv_3d = [], [], []   # per data-driven area: P5/P50/P95, and V per 1D / 3D realization
print(f"\nRaw-material volume with ig.query_volume [1000 m^3], P{PCT}, data-driven areas ({label_3d})")
for ia, area in enumerate(AREA_LIST[label_3d]):
    V_snd, meta_snd = ig.query_volume(f_post_h5_3D, query_raw_material, area=area, showInfo=0)
    V_1d, meta_1d = ig.query_volume(f_post_h5_3D, query_raw_material, area=area,
                                    method='realization', showInfo=0)
    V_3dr, meta_3d = ig.query_volume(f_post_h5_3D, query_raw_material, area=area,
                                     method='realization', i_use_key=i_use_key, showInfo=0)
    V_qv_snd.append(V_snd)
    V_qv_1d.append(meta_1d['V_real'])
    V_qv_3d.append(meta_3d['V_real'])
    print("%-8s sounding %s (same as 9b: %s) | 1D realization %s | 3D realization %s | mean %.0f / %.0f / %.0f" % (
        AREA_NAMES[ia], np.round(V_snd / 1000).astype(int),
        np.allclose(V_snd, V_area_raw_material[label_3d][ia]),
        np.round(V_1d / 1000).astype(int), np.round(V_3dr / 1000).astype(int),
        meta_snd['mean'] / 1000, meta_1d['mean'] / 1000, meta_3d['mean'] / 1000))
V_qv_3d = np.array(V_qv_3d)   # (n_area, N_SIM) [m^3]

# Delområde polygons: method='sounding' should reproduce prob_results from 9
for name, area in polygon_area.items():
    V_snd, _ = ig.query_volume(f_post_h5_3D, query_raw_material, area=area, showInfo=0)
    print("%-12s polygon: sounding %s, same as 9: %s" % (
        name, np.round(V_snd / 1000).astype(int),
        np.allclose(V_snd, prob_results[label_3d][name]['raw_material'])))

# Total over the three data-driven areas, per 3D realization
print(f"Total, data-driven areas, 3D realizations: P{PCT} = {np.round(np.percentile(V_qv_3d.sum(axis=0), PCT) / 1000).astype(int)} (1000 m^3)")

# %%
# 11d. Posterior statistics from the 1D and the 3D realizations, side by side.

# %% Plot profiles of a) PRIOR relaization, b) 1D POSTERIOR realization, c) 3D POSTERIOR realization



# %%
for label, f_post_h5 in [('1D', f_post_h5_org), ('3D', f_post_h5_3D)]:
    ig.plot_profile(f_post_h5, im=1, panels=['harmonicmean', 'std'], txt=label, **profile_kw, **bhole_kw)
    ig.plot_profile(f_post_h5, im=2, txt=label, **profile_kw, **bhole_kw)
    ig.plot_feature_2d(f_post_h5, im=2, key='Mode', elevation=20, s=2, hardcopy=hardcopy)
    plt.show()

# %%
# 11e. Actual realizations of the lithology. ``/i_use_3d`` and ``/i_use`` have
# the same format, (Nsoundings, Nrealizations), and are plotted the same way:
# column ``i_real`` is realization ``i_real``. ``/i_use_3d`` holds the 3D
# realizations, ``/i_use`` the 1D realizations (no horizontal correlation).

# %%
for i_real in range(5):
    for txt, key in [('_3D', i_use_key), ('_1D', 'i_use')]:
        real_kw = {'i_use_key': key, 'i_realization': i_real, 'txt': txt}   # txt is added to the PNG names
        ig.plot_profile(f_post_h5_3D, im=2, panels=['realization'], **real_kw, **profile_kw, **bhole_kw)
        ig.plot_feature_2d(f_post_h5_3D, im=2, key='realization', elevation=40, s=2, hardcopy=hardcopy, **real_kw)
        plt.show()

# %%
# 11f. Resistivity along the profile: a) prior realization, b) 1D posterior
# realization, c) 3D posterior realization, d) 1D posterior harmonic mean,
# e) 3D posterior harmonic mean.

# %% REALS/POST M1
for i_real in range(5):   # realization number is in the PNG name, e.g. _a_prior_real2
    ig.plot_profile(f_post_h5_3D, im=1, panels=['realization'], plot_prior=True, seed=i_real, txt='_a_prior_real%d' % i_real, **profile_kw)
    ig.plot_profile(f_post_h5_3D, im=1, panels=['realization'], i_use_key='i_use', i_realization=i_real, txt='_b_post_real_1D_real%d' % i_real, **profile_kw)
    ig.plot_profile(f_post_h5_3D, im=1, panels=['realization'], i_use_key=i_use_key, i_realization=i_real, txt='_c_post_real_3D_real%d' % i_real, **profile_kw)
    plt.show()
ig.plot_profile(f_post_h5_org, im=1, panels=['harmonicmean'], txt='_d_post_hmean_1D', **profile_kw)
ig.plot_profile(f_post_h5_3D, im=1, panels=['harmonicmean'], txt='_e_post_hmean_3D', **profile_kw)
plt.show()


# %% REALS/POST M2
for i_real in range(5):   # realization number is in the PNG name, e.g. _a_prior_real2
    ig.plot_profile(f_post_h5_3D, im=2, panels=['realization'], plot_prior=True, seed=i_real, txt='_a_prior_real%d' % i_real, **profile_kw)
    ig.plot_profile(f_post_h5_3D, im=2, panels=['realization'], i_use_key='i_use', i_realization=i_real, txt='_b_post_real_1D_real%d' % i_real, **profile_kw)
    ig.plot_profile(f_post_h5_3D, im=2, panels=['realization'], i_use_key=i_use_key, i_realization=i_real, txt='_c_post_real_3D_real%d' % i_real, **profile_kw)
    plt.show()
ig.plot_profile(f_post_h5_org, im=2, panels=['Mode'], txt='_d_post_mode_1D', **profile_kw)
ig.plot_profile(f_post_h5_3D, im=2, panels=['Mode'], txt='_e_post_mode_3D', **profile_kw)
plt.show()

# PROFILE OF PROB(LITHHOLOGY=RAW) ALONG THE PROFILE
# P(class 5 = coarse sand/gravel/stone) along the W-E profile, for the three
# XLS posteriors (panel 'prob' of ig.plot_profile; prob_class=[4, 5] would sum classes).

# %% plot prob(raw) for different types of used data
for label in xls_labels:
    ig.plot_profile(f_post[label], im=2, panels=['prob', 'entropy'], prob_class=5,
                    txt=label, **profile_kw, **bhole_kw)


#%%  Same for the tTEM + borehole posterior from the 1D and the 3D realizations
for label, f_post_h5 in [('1D', f_post_h5_org), ('3D', f_post_h5_3D)]:
    ig.plot_profile(f_post_h5, im=2, panels=['prob', 'entropy'], prob_class=5,
                    txt='_' + label, **profile_kw, **bhole_kw)



# %%
# 12. Raw-material volume from the 3D realizations
# ------------------------------------------------
#
# For each of the ``N_SIM`` 3D realizations and each data-driven area from 9b
# (XLS_EM_BH): start in the seed sounding at the centre of its thickest
# raw-material run, and grow the connected 3D body of raw-material voxels
# (vertical neighbours, and Voronoi neighbours at the same depth), limited to
# the data-driven area. Its volume is one sample of the raw-material volume, so the
# N_SIM volumes give the volume distribution directly. Seed without raw
# material -> volume 0.

# %%
label_3d = 'XLS_EM_BH'   # the posterior that f_post_h5_3D is made from
V_3d, bodies_3d = rmu.connected_volume_3d(f_post_h5_3D, AREA_LIST[label_3d], raw_classes=raw_classes,
                                          i_use_key=i_use_key, return_bodies=True)   # V_3d: (n_area, N_SIM) [m^3]

# %%
# Compare with ``ig.query_volume`` from 11c-2, realization by realization.
# Both use the same 3D realizations (``/i_use_3d``), the same data-driven areas and
# the same cell areas. ``connected_volume_3d`` counts only the raw material
# connected to the seed, while ``ig.query_volume`` counts all raw material in
# the area. So ``V_3d <= V_qv_3d``, and the two are the same only when all raw
# material in the area is connected to the seed. (One small difference: here
# the deepest depth cell is also counted, while ``ig.query_volume`` counts the
# layers between the depth nodes.)

# %%
for ia, name in enumerate(SUBAREA_NAMES):
    frac = V_3d[ia] / np.where(V_qv_3d[ia] > 0, V_qv_3d[ia], np.nan)
    print("%-8s 3D P%s [1000 m^3]: connected %s | all (query_volume) %s | connected/all median %.2f" % (
        name, PCT, np.round(np.percentile(V_3d[ia], PCT) / 1000).astype(int),
        np.round(np.percentile(V_qv_3d[ia], PCT) / 1000).astype(int), np.nanmedian(frac)))

# %%
# Compare per area: the råstofundersøgelse (single number), 1D probabilistic in the Delområde polygon,
# 1D probabilistic in the data-driven area, and the 3D realizations in the data-driven area
# (P5/P50/P95; the 3D volumes are also shown one dot per realization).

# %%
print(f"\nRaw-material volume [1000 m^3], P5 / P50 / P95 ({label_3d}, P_MIN = {P_MIN:g})")
print("%-12s %10s %22s %22s %22s" % ('area', 'reference', '1D Delområde polygon', '1D data-driven', '3D data-driven'))
for ia, name in enumerate(SUBAREA_NAMES):
    V_1d_pol = prob_results[label_3d][name]['raw_material'] / 1000
    V_1d_area = V_area_raw_material[label_3d][ia] / 1000
    V_3d_pct = np.percentile(V_3d[ia], PCT) / 1000
    print("%-12s %10.0f %22s %22s %22s" % (name, DAUGAARD_REFERENCE[name]['raw_material'] / 1000,
          '{:.0f} / {:.0f} / {:.0f}'.format(*tuple(V_1d_pol)), '{:.0f} / {:.0f} / {:.0f}'.format(*tuple(V_1d_area)),
          '{:.0f} / {:.0f} / {:.0f}'.format(*tuple(V_3d_pct))))

fig, axs = plt.subplots(1, len(SUBAREA_NAMES), figsize=(13, 4.5))
methods = ['1D\nrealisationer', '1D\ndatadrevet\nområde', '3D\ndatadrevet\nområde\n(sammenhængende)']
for ia, (ax, name) in enumerate(zip(axs, SUBAREA_NAMES)):
    V_all = [prob_results[label_3d][name]['raw_material'],
             V_area_raw_material[label_3d][ia],
             np.percentile(V_3d[ia], PCT)]
    for k, V in enumerate(V_all):
        ax.errorbar(k, V[1], yerr=[[V[1] - V[0]], [V[2] - V[1]]], fmt='o', ms=8, capsize=6,
                    color='C%d' % k, lw=2)
    ax.plot(2 + 0.15 * np.random.default_rng(ia).uniform(-1, 1, N_SIM), V_3d[ia], '.',
            color='C2', alpha=0.4, label='3D-realisationer')
    ax.axhline(DAUGAARD_REFERENCE[name]['raw_material'], color='k', ls='--', label=REFERENCE_LABEL)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods)
    ax.set_xlim(-0.5, len(methods) - 0.5)
    ax.set_title(name)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%g' % (v / 1e6)))
    ax.grid(True, axis='y', ls='--', alpha=0.4)
    ax.legend(fontsize=8)
axs[0].set_ylabel('Råstofvolumen (mio. m$^3$)')
fig.suptitle(f'Råstofvolumen ({label_3d}): prik = P50, streger = P5-P95')
fig.tight_layout()
if hardcopy:
    fig.savefig(f'daugaard_rawmat_volume_3D{SUFFIX}_Pmin{P_MIN:g}.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# Total raw-material volume over all areas, per method: bars stacked by area
# (P50), whiskers = P5-P95 of the total. For 3D the total is summed per
# realization, so its P5-P95 is the true range of the total. For 1D the P5
# (P95) values are simply added, as if all soundings were at P5 (P95) at once,
# so that range is too wide.
#
# Two figures, both with the råstofundersøgelse's deterministic estimate:
#
# - in the Delområde polygons: 1D and 3D. The 3D volume is all raw material in the
#   polygon, per 3D realization (``ig.query_volume``, as for 1D).
# - in the data-driven areas: 1D and 3D. The 3D volume is the
#   raw-material body connected to the seed (``connected_volume_3d`` above).

# %%
# 3D realizations, Delområde polygons: one total volume per 3D realization
V_pol_3d = np.array([ig.query_volume(f_post_h5_3D, query_raw_material, area=polygon_area[n],
                                     method='realization', i_use_key=i_use_key, showInfo=0)[1]['V_real']
                     for n in SUBAREA_NAMES])   # (n_area, N_SIM) [m^3]

# Per area, as the figure above, but in the Delområde polygons: the
# råstofundersøgelse (single number), 1D probabilistic and the 3D realizations
# (all raw material in the polygon; P5/P50/P95, and one dot per realization).
print(f"\nRaw-material volume [1000 m^3], P5 / P50 / P95, Delområde polygons ({label_3d})")
print("%-12s %10s %22s %22s" % ('area', 'reference', '1D Delområde polygon', '3D Delområde polygon'))
for ia, name in enumerate(SUBAREA_NAMES):
    print("%-12s %10.0f %22s %22s" % (name, DAUGAARD_REFERENCE[name]['raw_material'] / 1000,
          '{:.0f} / {:.0f} / {:.0f}'.format(*(prob_results[label_3d][name]['raw_material'] / 1000)),
          '{:.0f} / {:.0f} / {:.0f}'.format(*(np.percentile(V_pol_3d[ia], PCT) / 1000))))

fig, axs = plt.subplots(1, len(SUBAREA_NAMES), figsize=(10, 4.5))
methods = ['1D\nrealisationer', '3D\nrealisationer']
for ia, (ax, name) in enumerate(zip(axs, SUBAREA_NAMES)):
    V_all = [prob_results[label_3d][name]['raw_material'], np.percentile(V_pol_3d[ia], PCT)]
    for k, V in enumerate(V_all):
        ax.errorbar(k, V[1], yerr=[[V[1] - V[0]], [V[2] - V[1]]], fmt='o', ms=9, capsize=6,
                    color='C%d' % k, mfc='C%d' % k, lw=2, mec='k', zorder=3)
    ax.plot(1 + 0.15 * np.random.default_rng(ia).uniform(-1, 1, N_SIM), V_pol_3d[ia], '.',
            color='C1', alpha=0.3, zorder=2, label='3D-realisationer')
    ax.axhline(DAUGAARD_REFERENCE[name]['raw_material'], color='k', ls='--', label=REFERENCE_LABEL)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods)
    ax.set_xlim(-0.5, len(methods) - 0.5)
    ax.set_title(name)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%g' % (v / 1e6)))
    ax.grid(True, axis='y', ls='--', alpha=0.4)
axs[0].set_ylabel('Råstofvolumen (mio. m$^3$)')
fig.suptitle(f'Råstofvolumen i delområde 1-3 ({label_3d}): prik = P50, streger = P5-P95')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
if hardcopy:
    fig.savefig(f'daugaard_rawmat_volume_3D_polygon{SUFFIX}.png', dpi=200, bbox_inches='tight')
plt.show()

V_ref = [DAUGAARD_REFERENCE[n]['raw_material'] * np.ones(3) for n in SUBAREA_NAMES]
V_tot_polygon = {REFERENCE_TICK: V_ref,
                 '1D\nrealisationer': [prob_results[label_3d][n]['raw_material'] for n in SUBAREA_NAMES],
                 '3D\nrealisationer': V_pol_3d}
V_tot_datadriven = {REFERENCE_TICK: V_ref,
                    '1D\ndatadrevet\nområde': [V_area_raw_material[label_3d][ia] for ia in range(len(SUBAREA_NAMES))],
                    '3D\ndatadrevet\nområde\n(sammenhængende)': V_3d}


def total_volume(V):
    """V: list of P5/P50/P95 per area (1D, deterministic), or an (n_area, N_SIM) array of
    volumes per 3D realization. Returns P (n_area, 3) = P5/P50/P95 per area, and lo, hi =
    P5, P95 of the total: per realization for 3D, the sum of the P5 (P95) values for 1D."""
    if isinstance(V, np.ndarray):   # 3D realizations
        return (np.percentile(V, PCT, axis=1).T,) + tuple(np.percentile(V.sum(axis=0), [PCT[0], PCT[2]]))
    P = np.vstack(V)
    return P, P[:, 0].sum(), P[:, 2].sum()


def plot_total_volume(V_tot, title, f_png, ymax=None, figsize=(6.5, 5)):
    """Stacked bars (P50 per area) of the total raw-material volume, whiskers = P5-P95 of the
    total (see total_volume). V_tot = {method: V}."""
    fig, ax = plt.subplots(figsize=figsize)
    for k, (method, V) in enumerate(V_tot.items()):
        P, lo, hi = total_volume(V)
        bottom = 0
        for ia, name in enumerate(SUBAREA_NAMES):
            ax.bar(k, P[ia, 1], bottom=bottom, color='C%d' % ia, edgecolor='k', label=name if k == 0 else None)
            bottom += P[ia, 1]
        if method != REFERENCE_TICK:
            ax.errorbar(k, bottom, yerr=[[bottom - lo], [hi - bottom]], color='k', capsize=8, lw=2)
            rmu.annotate_bar(ax, k, bottom, lo, hi)   # P50 at the bar top, P5/P95 at the whisker ends
        else:
            rmu.annotate_bar(ax, k, bottom)
        print("%-32s total raw material P50 = %.0f m^3, P5-P95 = %.0f - %.0f m^3" % (
            method.replace('\n', ' '), bottom, lo, hi))
    ax.set_xticks(range(len(V_tot)))
    ax.set_xticklabels(list(V_tot))
    ax.set_ylabel('Samlet råstofvolumen (mio. m$^3$)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%g' % (v / 1e6)))
    ax.set_title(title)
    if ymax is not None:
        ax.set_ylim(0, ymax)
    ax.grid(True, axis='y', ls='--', alpha=0.4)
    ax.legend()
    if hardcopy:
        fig.savefig(f_png, dpi=200, bbox_inches='tight')
    plt.show()


# Same y-axis in both figures, so they can be compared side by side
ymax = 1.12 * max(max(total_volume(V)[0][:, 1].sum(), total_volume(V)[2])
                  for V in list(V_tot_polygon.values()) + list(V_tot_datadriven.values()))
print(f"\nTotal raw material, Delområde polygons ({label_3d})")
plot_total_volume(V_tot_polygon, f"Samlet råstofvolumen, delområde 1-3 ({label_3d})",
                  f'daugaard_rawmat_volume_total_wsp_polygon{SUFFIX}.png', ymax=ymax)
print(f"\nTotal raw material, data-driven areas ({label_3d}, P_MIN = {P_MIN:g})")
plot_total_volume(V_tot_datadriven, f'Samlet råstofvolumen, datadrevne områder 1-3 ({label_3d})',
                  f'daugaard_rawmat_volume_total_datadriven{SUFFIX}_Pmin{P_MIN:g}.png', ymax=ymax)

# %%
# Both in one figure: the råstofundersøgelse's deterministic estimate, then 1D
# and 3D in the Delområde polygons, then 1D and 3D in the data-driven areas (3D = the raw-material body
# connected to the seed).

# %%
V_tot_all = {REFERENCE_TICK: V_ref,
             '1D\nrealisationer': V_tot_polygon['1D\nrealisationer'],
             '3D\nrealisationer': V_tot_polygon['3D\nrealisationer'],
             '1D\ndatadrevet\nområde': V_tot_datadriven['1D\ndatadrevet\nområde'],
             '3D\ndatadrevet\nområde\n(sammenhængende)': V_tot_datadriven['3D\ndatadrevet\nområde\n(sammenhængende)']}
print(f"\nTotal raw material, Delområde polygons and data-driven areas ({label_3d}, P_MIN = {P_MIN:g})")
plot_total_volume(V_tot_all, f'Samlet råstofvolumen, delområde 1-3 og datadrevne områder ({label_3d})',
                  f'daugaard_rawmat_volume_total{SUFFIX}_Pmin{P_MIN:g}.png', ymax=ymax, figsize=(9, 5))

# %%
# 13. Movie of the 3D raw-material bodies
# ---------------------------------------
#
# One frame per 3D realization, with a fixed camera, so the frames differ only
# by the bodies (``rmu.make_body_movie``). The frames are written to a folder
# ``<f_post_h5_3D without .h5>_bodies_...`` (``frame_###.png``) and, if ffmpeg
# is installed, assembled into ``<folder>.mp4`` (0.5 s per frame).
#
# 13a. Data-driven areas: the connected raw-material bodies of the three areas
# (from section 12), with the data-driven-area outlines drawn at the surface.

# %%
d_movie = f_post_h5_3D.replace('.h5', f'_bodies_Pmin{P_MIN:g}')   # one movie per 3D posterior and P_MIN
rmu.make_body_movie(f_post_h5_3D, bodies_3d, V_3d, SUBAREA_NAMES,
                    [area['polygon'] for area in AREA_LIST[label_3d]], X, Y, ELEVATION,
                    f'Daugård: sammenhængende råstoflegemer (klasse 5) i datadrevne områder, {label_3d}, '
                    '3D-realisationer (10x vertikal overhøjning)', d_movie)

# %%
# 13b. Delområde 1-3 (the råstofundersøgelse's polygons): all raw material
# inside each polygon (not only the body connected to a seed), with the
# polygon outlines drawn at the surface. Each sounding counts with its
# footprint inside the polygon, as in section 9, so the volume of each frame
# is the 3D polygon volume of section 12 (``V_pol_3d``, ``ig.query_volume``;
# here the deepest depth cell is also counted).

# %%
V_pol_body, bodies_pol = rmu.raw_bodies_3d(f_post_h5_3D, [polygon_area[n] for n in SUBAREA_NAMES],
                                           raw_classes=raw_classes, i_use_key=i_use_key)
for k, n in enumerate(SUBAREA_NAMES):
    print("%-12s 3D raw material P50 [1000 m^3]: voxels in the movie %.0f | ig.query_volume %.0f" % (
        n, np.median(V_pol_body[k]) / 1000, np.median(V_pol_3d[k]) / 1000))
d_movie_pol = f_post_h5_3D.replace('.h5', '_bodies_polygons')
rmu.make_body_movie(f_post_h5_3D, bodies_pol, V_pol_body, SUBAREA_NAMES,
                    [polygons[n] for n in SUBAREA_NAMES], X, Y, ELEVATION,
                    f'Daugård: råstof (klasse 5) i delområde 1-3 (råstofundersøgelsens polygoner), {label_3d}, '
                    '3D-realisationer (10x vertikal overhøjning)', d_movie_pol)

# %%
# Discussion
# ^^^^^^^^^^
#
# The probabilistic estimates come with a P5-P95 range instead of a single
# number, so a decision-maker can see how confident the raw-material volume
# estimate is, sub-area by sub-area, and how much the boreholes and the tTEM
# data each contribute (BH vs. EM vs. EM+BH).
#
# The råstofundersøgelse's deterministic estimate was capped at the depth documented by the
# raw-material boreholes, even where the tTEM inversion suggested raw
# material could extend deeper. The probabilistic estimate is not capped
# this way, so a larger estimate is expected -- a methodological difference,
# not an error in either approach. Whether deep units in ``raw_classes``
# (e.g. Miocene sand) count as producible raw material is a geological
# judgement that should be reviewed (see the class list from
# ``ig.prior_describe`` in step 4).

# %%
# Computation times: prior models and prior data (stored as attributes on each
# /M and /D array), and the inversions (stored as ``inv_time`` in each posterior).
for f_prior_data_h5 in f_prior_data_h5_list:
    ig.get_prior_timing(f_prior_data_h5)
for label, f_post_h5 in f_post.items():
    with h5py.File(f_post_h5, 'r') as f:
        print("Inversion %-10s: %.1f s" % (label, f.attrs.get('inv_time', np.nan)))
print("Inversion times [s] (this run): %s" % {k: round(v, 1) for k, v in t_inversion.items()})
print("Total running time: %.1f s" % (time.time() - t_start))

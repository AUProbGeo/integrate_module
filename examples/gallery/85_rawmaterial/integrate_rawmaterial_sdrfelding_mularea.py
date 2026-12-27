"""
Sdr. Felding (all GEX files): probabilistic raw-material assessment
===================================================================

Same workflow as ``integrate_rawmaterial_sdrfelding.py``, but using **all**
the tTEM data. The Sdr. Felding survey was driven on several dates with six
different GEX (system calibration) files; three of them have 40 instead of
39 gates, and each has its own system description. Here, the
data of each GEX file are therefore kept as a separate data set ("group"):

1. Load the tTEM data: one data file per GEX file (with that GEX file's XYZ
   files), and the boreholes.
2. Set up the lithology prior **once** with ``geoprior1d`` from
   ``sdr_felding_rostof_201126.xlsx``.
3. Compute prior data for each GEX file (the same prior realizations,
   forward modelled with that GEX file), and (unless ``skip_boreholes``)
   borehole data.
4. Check prior data against the observed data, per GEX file.
5. Invert each data set with its own prior data, and merge the posteriors of
   all GEX files into one posterior covering all soundings.
6. Plot the merged posteriors.
7. Estimate the overburden and raw-material volumes in the delområde
   polygon and compare them with the deterministic estimate.
8. Simulate 3D posterior realizations (horizontally correlated) from the
   merged posterior with ``integrate_jointsim``, as in the Daugaard example.
9. Compute the volumes from the 3D realizations: in the delområde polygon,
   and the connected raw-material body in a data-driven area (grown from a
   seed where the raw-material probability is high enough), and
   compare them with the 1D volumes and the deterministic estimate.

The merge relies on all prior-data files holding the same prior realizations
(``/M1``, ``/M2``, ... copied from one prior file, checked below), so that a
posterior sample index means the same model in every group. The merged
posterior refers to the prior-data file of the first group; the posterior
statistics (``/M1/Median``, ...) are copied from each group's posterior.
Anything that needs the forward response of a sounding (data fit plots) is
done per group, with that group's own posterior and prior data.

See ``integrate_rawmaterial_sdrfelding.py`` for ``skip_boreholes`` and the
class choices.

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

import time

import h5py
import integrate_rawmaterial_utils as rmu
import matplotlib.pyplot as plt
import numpy as np

import integrate as ig

hardcopy = True

N = 10_000           # number of prior realizations (small, for a quick test run)
N = 100_000
N = 2_000_000       # production-quality run

inflateNoise = 2     # multiply the tTEM data std by this (0 = use as-is)
reuse_h5 = False     # True: reuse existing HDF5 files; False: delete them and recompute everything

# Boreholes: SdrFelding_raastof.json holds the 14 boreholes in the delområde
# (the 7 raw-material boreholes FEL_02/03/04/05/10/11/12 and 7 older ones),
# classified with the 8 classes of the rostof prior (only classes 3, 4 and 5
# occur). The older SdrFelding_boreholes.json uses other class codes and must
# not be used with this prior. Set skip_boreholes = True for a tTEM-only run.
skip_boreholes = False
F_BOREHOLES = 'SdrFelding_raastof.json'
if not skip_boreholes and not os.path.exists(F_BOREHOLES):
    raise FileNotFoundError(F_BOREHOLES + ' is missing. It is not part of the case data: '
                            'ask the authors for it, or set skip_boreholes = True')
F_PRIOR_XLSX = 'sdr_felding_rostof_201126.xlsx'

# Lithology classes of the rostof prior (see ig.prior_describe below):
#   1 Organic rich, 2 Meltwater clay, 3 Tills/Clayey deposits, 4 Fine sand,
#   5 Coarse sand/Gravel/Stone, 6 Miocene sand, 7 Miocene clay, 8 Paleogene clay
#
# In SdrFelding_raastof.json, class 5 is the raw material of the
# råstofundersøgelse (sand and gravel fit for use): its mean thickness in the
# 14 boreholes is 15.1 m, against 15.6 m in the deterministic estimate.
# Class 4 (fine sand) is not counted as raw material. The "coarser" raw
# material of the deterministic estimate has no class of its own, so it is
# not compared.
RAW_CLASSES = [5]                      # raw material: sand and gravel
FINE_CLASSES = [1, 2, 3, 4, 6, 7, 8]   # everything else: overburden / not raw material
VOLUME_DEPTH_MAX = 25.0                # m; count volumes only above this depth (None = full model depth),
                                       # 25 m ~ the depth of the raw-material boreholes (15-25 m)

# Appended to every generated file name, so a different N / inflateNoise
# writes to its own set of files.
SUFFIX = '_N%d_iN%d' % (N, inflateNoise)
PREFIX = 'SDR_FELDING_MUL'   # all generated HDF5 files start with this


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
# One data set per GEX file, from the XYZ files measured with it (see
# ``README_SOENDER_FELDING``). Each is converted to HDF5 and copied with the
# data std inflated by ``inflateNoise``. The borehole data are later added to
# these copies.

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
n_group = len(gex_xyz_groups)
GROUPS = ['G%d' % (k + 1) for k in range(n_group)]   # short group names, used in file names
file_gex_list = [gex for gex, _ in gex_xyz_groups]

f_data_list = []   # one (noise-inflated) data file per GEX file
for k, (gex, file_xyz) in enumerate(gex_xyz_groups):
    f_data_org_h5 = f'{PREFIX}_{GROUPS[k]}_{os.path.splitext(gex)[0]}.h5'
    if compute(f_data_org_h5):
        ig.xyz_to_h5(file_xyz, gex, f_data_h5=f_data_org_h5, showInfo=-1)
    f_data_h5 = f'{PREFIX}_{GROUPS[k]}_DATA_gf{inflateNoise:g}{SUFFIX}.h5'
    if compute(f_data_h5):
        ig.copy_hdf5_file(f_data_org_h5, f_data_h5)
        if inflateNoise != 0:
            D = ig.load_data(f_data_org_h5)
            ig.save_data_gaussian(D['d_obs'][0], D_std=D['d_std'][0] * inflateNoise,
                                  f_data_h5=f_data_h5, f_gex=gex)
    f_data_list.append(f_data_h5)

# Geometry of all soundings (groups stacked in order), and the soundings of each group
geom = [ig.get_geometry(f) for f in f_data_list]
n_sounding = np.array([len(g[0]) for g in geom])
offset = np.concatenate(([0], np.cumsum(n_sounding)))
ii_group = [np.arange(offset[k], offset[k + 1]) for k in range(n_group)]
X, Y, LINE, ELEVATION = (np.concatenate([g[j] for g in geom]) for j in range(4))
n_gate = [ig.load_data(f, showInfo=-1)['d_obs'][0].shape[1] for f in f_data_list]
for k in range(n_group):
    print("%s: %6d soundings, %d gates, %s" % (GROUPS[k], n_sounding[k], n_gate[k], file_gex_list[k]))
print("All groups: %d soundings" % len(X))


def to_group(i):
    """Index i in the merged sounding list -> (group k, index within group k)."""
    k = int(np.searchsorted(offset, i, side='right') - 1)
    return k, int(i - offset[k])


for f_data_h5 in f_data_list:
    ig.plot_data(f_data_h5, uselog=0, hardcopy=hardcopy)
plt.show()

# Map of the soundings of each group
fig, ax = plt.subplots(figsize=(10, 7))
for k in range(n_group):
    ax.plot(X[ii_group[k]], Y[ii_group[k]], '.', ms=1, color='C%d' % k,
            label='%s: %s (%d)' % (GROUPS[k], file_gex_list[k], n_sounding[k]))
ax.legend(markerscale=10, fontsize=7, loc='lower right')
ax.set_xlabel('UTM X (m)')
ax.set_ylabel('UTM Y (m)')
ax.set_aspect('equal')
ax.grid(True, ls='--', alpha=0.4)
ax.set_title('Sdr. Felding: tTEM-soundings pr. GEX-fil')
if hardcopy:
    fig.savefig('sdrfelding_mul_groups' + SUFFIX + '.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 2. Load the boreholes
# ---------------------
#
# Some boreholes have no elevation (-9999); use the elevation of the nearest
# tTEM sounding (for plotting only: the borehole data use depths below the
# borehole top). Only boreholes within ``min_dis`` of a tTEM sounding (of
# any group) are kept.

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
# delområde (``id_line``, indices into the soundings of all groups).
# ``pl_data`` are two example soundings used for single-sounding plots.

# %%
BH_PROFILE_NAMES = ['94. 3856', '94. 3857', '94. 3858', '94. 3945', '94. 3944']   # FEL_02/03/04/11/12
bh_profile = sorted([bh for bh in ig.read_borehole(F_BOREHOLES, showInfo=0)
                     if bh['name'].strip() in BH_PROFILE_NAMES],
                    key=lambda bh: bh['X'])   # west -> east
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
fig, ax, sc = ig.plot_xy(ELEVATION, X=X, Y=Y, cmap='jet', colorbar_label='Kote [m]',
                         title='Sdr. Felding (alle GEX-filer): data, boringer, profil og delområde', s=3)
x_sorted_idx = np.argsort(X[id_line])
ax.plot(X[id_line][x_sorted_idx], Y[id_line][x_sorted_idx], 'k-', lw=3, label='profil')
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
for name, polygon in polygons.items():
    ax.plot(*polygon.exterior.xy, 'k-', lw=1.5)
    ax.annotate(name, (polygon.centroid.x, polygon.bounds[3]), xytext=(0, 3),
                textcoords='offset points', color='k', fontsize=10, ha='center', va='bottom')
ax.legend(loc='best')
if hardcopy:
    fig.savefig('sdrfelding_mul_data_map' + SUFFIX + '.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 4. Prior (once)
# ---------------
#
# Built with ``geoprior1d`` (https://github.com/GEUSjesper/geoprior1d) from
# the geological specification ``sdr_felding_rostof_201126.xlsx``. It holds
# resistivity (``/M1``) and lithology (``/M2``). The same realizations are
# used for all GEX files.

# %%
f_prior_xls_h5 = f'{PREFIX}_PRIOR_ROSTOF{SUFFIX}.h5'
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
# 5. Prior data, per GEX file
# ---------------------------
#
# tTEM prior data (``/D1``) for each GEX file, each in its own copy of the
# prior. Unless ``skip_boreholes``, the boreholes are then added as extra
# data types (``/D2``, ``/D3``, ...) in a copy of each tTEM prior-data file,
# and the borehole observations are written into each group's data file.
# All boreholes are added to every group; a group without soundings near a
# borehole gets no (NaN) data for it.

# %% Prior tTEM data
f_prior_data_list = []
for k, gex in enumerate(file_gex_list):
    f_prior_data_h5 = f'{PREFIX}_{GROUPS[k]}_PRIOR_ROSTOF_DATA{SUFFIX}.h5'
    if compute(f_prior_data_h5):
        ig.prior_data_em(f_prior_xls_h5, gex, doMakePriorCopy=True, f_prior_data_h5=f_prior_data_h5)
    f_prior_data_list.append(f_prior_data_h5)

# All groups must hold the same prior realizations, so that a posterior sample
# index means the same model in every group (needed to merge the posteriors).
with h5py.File(f_prior_data_list[0], 'r') as f0:
    M_keys = [k for k in f0 if k[0] == 'M']
    for f_prior_data_h5 in f_prior_data_list[1:]:
        with h5py.File(f_prior_data_h5, 'r') as f:
            for key in M_keys:
                if not np.array_equal(f0[key][:100], f[key][:100], equal_nan=True):
                    raise ValueError(f'{key} in {f_prior_data_h5} differs from {f_prior_data_list[0]}')
print("All %d prior-data files hold the same prior realizations (%s)" % (n_group, M_keys))

# %% Prior borehole data
if skip_boreholes:
    id_borehole_list = []
else:
    f_prior_data_bh_list = []
    for k in range(n_group):
        f_prior_data_bh_h5 = f'{PREFIX}_{GROUPS[k]}_PRIOR_ROSTOF_DATA_BH{SUFFIX}.h5'
        if compute(f_prior_data_bh_h5):
            ig.copy_hdf5_file(f_prior_data_list[k], f_prior_data_bh_h5)
            ig.save_borehole_data(f_prior_data_bh_h5, f_data_list[k], BHOLES,
                                  im_prior=2, range_xyz=100, range_data=1,
                                  doPlot=False, showInfo=0)
        f_prior_data_bh_list.append(f_prior_data_bh_h5)
    f_prior_data_list = f_prior_data_bh_list
    id_borehole_list = list(range(2, 2 + len(BHOLES)))   # /D index of each borehole, the same in all groups

# %%
# 6. Prior data vs. observed data, per GEX file
# ---------------------------------------------

# %%
for f_prior_data_h5, f_data_h5 in zip(f_prior_data_list, f_data_list):
    ig.plot_data_prior(f_prior_data_h5, f_data_h5, nr=1000, id=1, hardcopy=hardcopy)
    plt.show()

# %%
if skip_boreholes:
    # Not classified with the prior's classes: plot the borehole's own class codes
    ig.plot_boreholes(BHOLES, n_per_figure=8, hardcopy=hardcopy)
else:
    ig.plot_boreholes(BHOLES, f_prior_xls_h5, fontsize=17, n_per_figure=8, hardcopy=hardcopy)
plt.show()

# %%
# 7. Inversion, per GEX file, and merge
# -------------------------------------
#
# Each group is inverted with its own data and prior data: tTEM only, and
# (unless ``skip_boreholes``) boreholes only and tTEM + boreholes. Then the
# posteriors of all groups are merged (see ``merge_group_posteriors``) into
# one posterior per inversion, ``f_post[label]``. ``label_main`` is the
# posterior used for the detailed plots and the volume comparison.

# %%
inversions = [('XLS_EM', [1])]   # (label, data types to use)
if not skip_boreholes:
    inversions += [('XLS_BH', id_borehole_list),
                   ('XLS_EM_BH', [1] + id_borehole_list)]
label_main = 'XLS_EM' if skip_boreholes else 'XLS_EM_BH'

# A data file with the soundings of all groups: geometry, and the tTEM data
# padded with NaN to the largest number of gates. The gates of the groups do
# not match (different calibration and number of gates), so use the group
# data files for anything that compares data; this file is for geometry only.
f_data_all_h5 = f'{PREFIX}_ALL_DATA_gf{inflateNoise:g}{SUFFIX}.h5'
if compute(f_data_all_h5):
    n_gate_max = max(n_gate)
    D_obs = np.full((len(X), n_gate_max), np.nan)
    D_std = np.full((len(X), n_gate_max), np.nan)
    for k, f_data_h5 in enumerate(f_data_list):
        D = ig.load_data(f_data_h5, showInfo=-1)
        D_obs[ii_group[k], :n_gate[k]] = D['d_obs'][0]
        D_std[ii_group[k], :n_gate[k]] = D['d_std'][0]
    ig.save_data_gaussian(D_obs, D_std=D_std, f_data_h5=f_data_all_h5,
                          UTMX=X, UTMY=Y, LINE=LINE, ELEVATION=ELEVATION, showInfo=-1)


def merge_group_posteriors(f_post_list, f_post_merged_h5):
    """Merge the posteriors of all groups, sounding by sounding (groups in order).

    Every dataset with one row per sounding (i_use, T, EV, CHI2, M1/Median,
    M2/Mode, ...) is stacked over the groups. The merged posterior refers to
    the prior-data file of the first group (all groups hold the same prior
    realizations, checked above) and to ``f_data_all_h5``.
    """
    with h5py.File(f_post_list[0], 'r') as f0:
        keys = []
        f0.visititems(lambda name, obj: keys.append(name)
                      if isinstance(obj, h5py.Dataset) and obj.shape[:1] == (n_sounding[0],) else None)
        attrs = dict(f0.attrs)
    with h5py.File(f_post_merged_h5, 'w') as fm:
        for key in keys:
            parts = []
            for f_post_h5 in f_post_list:
                with h5py.File(f_post_h5, 'r') as f:
                    parts.append(f[key][:])
            fm.create_dataset(key, data=np.concatenate(parts, axis=0))
        for key, value in attrs.items():
            fm.attrs[key] = value
        fm.attrs['f5_data'] = f_data_all_h5
        fm.attrs['f5_post_files'] = list(f_post_list)
        fm.attrs['inv_time'] = 0.0
        for f_post_h5 in f_post_list:   # total inversion time of all groups
            with h5py.File(f_post_h5, 'r') as f:
                fm.attrs['inv_time'] += f.attrs.get('inv_time', 0.0)
    return f_post_merged_h5


f_post_group = {}   # f_post_group[label] = one posterior per group
f_post = {}         # f_post[label] = merged posterior (all groups)
t_inversion = {}
for label, id_use in inversions:
    f_post_group[label] = []
    t0 = time.time()
    for k in range(n_group):
        f_post_h5 = f'{PREFIX}_{GROUPS[k]}_POST_{label}{SUFFIX}.h5'
        if compute(f_post_h5):
            # Anneal the tTEM data (autoT=1) but not the borehole data (autoT=0, T=1)
            autoT = [1 if i == 1 else 0 for i in id_use]   # data id 1 is tTEM
            ig.integrate_rejection(f_prior_data_list[k], f_data_list[k], f_post_h5=f_post_h5,
                                   N_use=N, id_use=id_use, nr=1000,
                                   T_N_above=50,
                                   T_P_acc_level=0.2,
                                   autoT=autoT, showInfo=1, updatePostStat=True)
        f_post_group[label].append(f_post_h5)
    t_inversion[label] = time.time() - t0

    f_post[label] = f'{PREFIX}_ALL_POST_{label}{SUFFIX}.h5'
    if compute(f_post[label]):
        merge_group_posteriors(f_post_group[label], f_post[label])

for label, t in t_inversion.items():
    print(f'Inversion {label} (all {n_group} groups): {t:.1f} s')

for f_post_h5 in f_post.values():
    ig.plot_T_EV(f_post_h5, pl='CHI2', plotPoints=True, hardcopy=hardcopy)

# %%
# 7b. tTEM data fit
# -----------------
#
# Prior, posterior and observed tTEM data at the example soundings, using
# the posterior of the group each sounding belongs to.

# %%
for i_plot in pl_data:
    k, i_local = to_group(i_plot)
    print("Sounding %d is sounding %d of group %s (%s)" % (i_plot, i_local, GROUPS[k], file_gex_list[k]))
    for label in f_post:
        ig.plot_data_prior_post(f_post_group[label][k], i_plot=i_local, id=1, hardcopy=hardcopy)

# %%
# 8. Posterior profiles
# ---------------------
#
# Resistivity (harmonic mean and std) and lithology along the W-E profile for
# all merged posteriors. The boreholes are overlaid as lithology columns when
# they are used in the inversion.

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
    # probability of raw material (coarse sand/gravel) along the profile
    ig.plot_profile(f_post_h5, im=2, panels=['prob', 'entropy'], prob_class=RAW_CLASSES[0],
                    txt=label, **profile_kw, **bhole_kw)

# %%
# Details for the main posterior (``label_main``): posterior models at the
# two example soundings, and depth-slice maps.

# %%
f_post_h5 = f_post[label_main]
for i_plot in pl_data:
    ig.plot_post_stats(f_post_h5, i_plot=i_plot, im=1, hardcopy=hardcopy)
    ig.plot_post_stats(f_post_h5, i_plot=i_plot, im=2, hardcopy=hardcopy)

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
# For each merged posterior: the raw-material probability map ``P_raw``, and
# the P5/P50/P95 overburden and raw-material volume inside the delområde
# polygon (sum of thickness percentile x area of each sounding's footprint
# inside the polygon), above ``VOLUME_DEPTH_MAX``. Overburden is counted as in
# the Daugaard example: the thickness of the non-raw classes (including fine
# sand) from the surface down to the first raw material.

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
                  'raw_material': thickness_query(RAW_CLASSES)}

polygon_area = {}
for name, polygon in polygons.items():
    footprint_area = rmu.compute_point_footprint_area(X, Y, polygon, cell_size=CELL_SIZE)
    polygon_area[name] = {'mask': footprint_area > 0, 'cell_area': footprint_area}
    print("%s: %d soundings, footprint area %.0f m^2 (polygon area %.0f m^2)" % (
        name, polygon_area[name]['mask'].sum(), footprint_area.sum(), polygon.area))
    for k in range(n_group):
        print("  %s: %5d soundings in the polygon" % (GROUPS[k], polygon_area[name]['mask'][ii_group[k]].sum()))

P_raw = {}
pct_thickness = {}   # pct_thickness[label][quantity] = (N_sounding, len(PCT)) thickness percentiles
prob_results = {}    # prob_results[label][polygon name][quantity] = P5/P50/P95 volume
for label, f_post_h5 in f_post.items():
    P_raw[label], meta_raw = ig.query(f_post_h5, query_raw)
    ig.query_plot(P_raw[label], meta_raw, query_text=f"P(råstof), {label}", text_panel=True,
                  hardcopy=f'sdrfelding_mul_P_raw_{label}{SUFFIX}' if hardcopy else False)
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
           colorbar_label='Råstoftykkelse, P50 [m]',
           title=f'Råstoftykkelse (P50), {label_main}, alle GEX-filer', s=2)
for name, polygon in polygons.items():
    plt.plot(*polygon.exterior.xy, 'k-', lw=1.5)
if hardcopy:
    plt.savefig(f'sdrfelding_mul_raw_thickness_P50_{label_main}{SUFFIX}.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 10. Comparison with the deterministic estimate
# ----------------------------------------------
#
# From the råstofundersøgelse (slide 13 of the BLOK 2 presentation), for the
# 389 ha delområde: 60.7 mio. m^3 raw material (15.6 m on average) and an
# average overburden of 2.8 m (2.8 m x 389 ha = ca. 10.9 mio. m^3). The 16
# mio. m^3 of coarser raw material is not compared (no class of its own).
#
# The deterministic estimate was limited to the depth documented by the
# raw-material boreholes (15-25 m), so the probabilistic volumes are counted
# above ``VOLUME_DEPTH_MAX`` (25 m). The overburden is the non-raw
# material (including fine sand, class 4) above the first raw material.

# %%
REFERENCE_LABEL = 'Råstofkortlægning'
SDRFELDING_REFERENCE = {   # keys must match the polygon names
    'Delområde': {'overburden': 10_900_000, 'raw_material': 60_700_000},
}

for label in f_post:
    print(f"=== {label} ===")
    rmu.compare_to_reference(prob_results[label], SDRFELDING_REFERENCE,
                             quantities=('overburden', 'raw_material'), hardcopy=hardcopy,
                             reference_label=REFERENCE_LABEL,
                             f_name=f'sdrfelding_mul_rawmaterial_comparison_{label}{SUFFIX}')

# %%
# All volumes in the delområde in one figure: one bar per posterior
# (bar = P50, whiskers = P5-P95) next to the deterministic estimate.

# %%
name = 'Delområde'
quantities = ['overburden', 'raw_material']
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
ax.set_xticklabels(['Overjord', 'Råstof (mellem-groft sand, grus, sten)'])
ax.set_ylabel('Volumen (mio. m$^3$)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%g' % (v / 1e6)))
ax.set_title(f'Sdr. Felding (alle GEX-filer), {name}: volumener (søjle = P50, streger = P5-P95)')
ax.grid(True, axis='y', ls='--', alpha=0.4)
ax.legend(fontsize=8)
if hardcopy:
    fig.savefig(f'sdrfelding_mul_volumes{SUFFIX}.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 11. 1D -> 3D posterior realizations
# -----------------------------------
#
# As in the Daugaard example. The posterior realizations in ``/i_use`` are
# independent from sounding to sounding, so the P5/P95 volumes above are
# sums of per-sounding percentiles. ``integrate_jointsim`` (joint sequential
# simulation, in development in ~/PROGRAMMING/PROJECT_IDEAS/INTEGRATE_POST_3D/code)
# picks, for each of ``N_SIM`` 3D realizations, one of each sounding's
# posterior realizations, such that neighbouring soundings are horizontally
# correlated. The indices are written to ``/i_use_3d``, shape
# (Nsoundings, N_SIM), and the posterior statistics are then computed from
# ``/i_use_3d`` instead of ``/i_use``.
#
# jointsim is run on the merged posterior of ``label_main`` (all GEX files):
# its ``/i_use`` holds indices into the same prior realizations in every
# group (checked in step 5), and its data file ``f_data_all_h5`` holds the
# coordinates of all soundings, so soundings from different GEX files are
# correlated where they are close to each other.

# %%
import sys

sys.path.append(os.path.expanduser('~/PROGRAMMING/PROJECT_IDEAS/INTEGRATE_POST_3D/code'))
try:
    from jointsim import integrate_jointsim
except ImportError as e:
    raise SystemExit('jointsim is not installed: the rest of this example (3D realizations) '
                     'is skipped. Everything above is complete.') from e

os.environ["JOINTSIM_BACKEND"] = "jax"

N_SIM = 500        # number of 3D realizations
range_h = 200.0    # m; horizontal correlation range for the 3D realizations
i_use_key = 'i_use_3d'
label_3d = label_main   # the merged posterior that the 3D realizations are made from

f_post_h5_org = f_post[label_3d]
f_post_h5_3D = f_post_h5_org.replace('.h5', '_N%d_3D.h5' % N_SIM)
t_jointsim = 0.0
if compute(f_post_h5_3D):
    t0 = time.time()
    # 11a. Copy the merged posterior file
    ig.copy_hdf5_file(f_post_h5_org, f_post_h5_3D)
    # 11b. Simulate N_SIM 3D realizations -> f_post_h5_3D:/i_use_3d
    # backend='jax': simulate on the GPU; parallel=True: compute the paths/neighbours/kriging
    # weights of the realizations on all CPU cores, so the GPU is not left waiting
    integrate_jointsim(f_post_h5_3D, n_sim=N_SIM, range_h=range_h, i_use_key=i_use_key,
                       backend='jax', parallel=True)
    # 11c. Posterior statistics from /i_use_3d instead of /i_use
    ig.integrate_posterior_stats(f_post_h5_3D, i_use_key=i_use_key, showInfo=1)
    t_jointsim = time.time() - t0

# %%
# 11d. Posterior statistics from the 1D and the 3D realizations, side by side
# (lithology mode and P(raw material) along the profile), and a few actual
# lithology realizations: column ``i_real`` of ``/i_use_3d`` (3D) and of
# ``/i_use`` (1D, no horizontal correlation).

# %%
for txt, f_post_h5 in [('1D', f_post_h5_org), ('3D', f_post_h5_3D)]:
    ig.plot_profile(f_post_h5, im=2, txt='_' + txt, **profile_kw, **bhole_kw)
    ig.plot_profile(f_post_h5, im=2, panels=['prob', 'entropy'], prob_class=RAW_CLASSES[0],
                    txt='_' + txt, **profile_kw, **bhole_kw)
    plt.show()

for i_real in range(3):
    for txt, key in [('_3D', i_use_key), ('_1D', 'i_use')]:
        real_kw = {'i_use_key': key, 'i_realization': i_real, 'txt': '%s_real%d' % (txt, i_real)}
        ig.plot_profile(f_post_h5_3D, im=2, panels=['realization'], **real_kw, **profile_kw, **bhole_kw)
        ig.plot_feature_2d(f_post_h5_3D, im=2, key='realization', elevation=20, s=2,
                           hardcopy=hardcopy, **real_kw)
        plt.show()

# %%
# 12. Volumes from the 3D realizations
# ------------------------------------
#
# 12a. In the delområde polygon, with ``ig.query_volume`` (as in 11c-2 of the
# Daugaard example), for the overburden and the raw material (the same
# queries as in step 9, above ``VOLUME_DEPTH_MAX``):
#
# - ``method='sounding'``: the percentiles of each sounding are summed. This
#   is the same as step 9 and must give **the same numbers** as
#   ``prob_results`` (checked below).
# - ``method='realization'``: one total volume per realization (a column of
#   ``/<i_use_key>``), and then the percentiles of those totals. With
#   ``i_use_key='i_use_3d'`` every column is one 3D realization, so this
#   gives the 3D volume statistics. With ``'i_use'`` (1D) it is shown for
#   comparison only: there, the spread is too narrow.
#
# All three give the same mean if jointsim keeps each sounding's own
# posterior distribution, so comparing the printed means is also a check of
# the 3D realizations.

# %%
name = 'Delområde'
V_pol = {}   # V_pol[quantity] = {'sounding': P5/P50/P95, '1D': V per 1D realization, '3D': V per 3D realization}
print(f"\nVolume in the {name} [1000 m^3], P{PCT} ({label_3d}, N_SIM = {N_SIM})")
for q, query in volume_queries.items():
    V_snd, meta_snd = ig.query_volume(f_post_h5_3D, query, area=polygon_area[name], showInfo=0)
    _, meta_1d = ig.query_volume(f_post_h5_3D, query, area=polygon_area[name],
                                 method='realization', showInfo=0)
    _, meta_3d = ig.query_volume(f_post_h5_3D, query, area=polygon_area[name],
                                 method='realization', i_use_key=i_use_key, showInfo=0)
    V_pol[q] = {'sounding': V_snd, '1D': meta_1d['V_real'], '3D': meta_3d['V_real']}
    print("%-13s sounding %s (same as step 9: %s) | 1D realization %s | 3D realization %s | mean %.0f / %.0f / %.0f" % (
        q, np.round(V_snd / 1000).astype(int), np.allclose(V_snd, prob_results[label_3d][name][q]),
        np.round(np.percentile(meta_1d['V_real'], PCT) / 1000).astype(int),
        np.round(np.percentile(meta_3d['V_real'], PCT) / 1000).astype(int),
        meta_snd['mean'] / 1000, meta_1d['mean'] / 1000, meta_3d['mean'] / 1000))

# %%
# 12b. Connected raw-material body in a data-driven area (as in 9b and 12 of
# the Daugaard example). An area is grown from a seed sounding into
# neighbouring soundings (Voronoi neighbours) as long as ``P_raw >= P_MIN``.
# Its outline follows from the data (``P_raw``), not from a hand-drawn
# polygon, hence "data-driven area".
# With ``GROW_INSIDE_POLYGON`` the area cannot leave the delområde, and the
# soundings get the same areas (footprint inside the polygon) as in 12a, so
# the connected volume is part of the 3D polygon volume from 12a. Without it,
# the area may grow outside the delområde, as in the Daugaard example.
#
# Then, for each 3D realization: start in the seed sounding at the centre of
# its thickest raw-material run, and grow the connected 3D body of
# raw-material voxels (vertical neighbours, and Voronoi neighbours at the
# same depth) inside the data-driven area, above ``VOLUME_DEPTH_MAX``. Its volume
# is one sample of the raw-material volume. Seed without raw material ->
# volume 0.
#
# The seed is ``POS_CENTER``, or if None, the sounding in the delområde with
# the largest ``P_raw`` (the one nearest the polygon centroid, if several).

# %%
P_MIN = 0.05                  # keep growing while the next sounding has P_raw >= this
POS_CENTER = None             # (X, Y) of the seed, or None (see above)
GROW_INSIDE_POLYGON = True    # True: the data-driven area stays inside the delområde

P_raw_3d = np.ravel(P_raw[label_3d])
in_polygon = polygon_area[name]['mask']
if POS_CENTER is None:
    cand = np.where(in_polygon)[0]
    c = polygons[name].centroid
    d2 = (X[cand] - c.x) ** 2 + (Y[cand] - c.y) ** 2
    i_seed = cand[np.lexsort((d2, -np.nan_to_num(P_raw_3d[cand], nan=-1.0)))[0]]
    POS_CENTER = (X[i_seed], Y[i_seed])

P_grow = np.where(in_polygon, P_raw_3d, 0.0) if GROW_INSIDE_POLYGON else P_raw_3d
AREA = ig.find_coherent_area(X, Y, P_grow, P_MIN, X_center=POS_CENTER[0], Y_center=POS_CENTER[1],
                             hull_ratio=0.10, edge_buffer=None, cell_area_k=6.0, elong_max=4.0)
if GROW_INSIDE_POLYGON:
    AREA['cell_area'] = polygon_area[name]['cell_area']   # footprint inside the polygon, as in 12a
    AREA['area'] = float(AREA['cell_area'][AREA['mask']].sum())
print("Data-driven area: seed sounding %d (P_raw = %.2f), %d soundings, %.0f m^2 (delområde footprint %.0f m^2)" % (
    AREA['seed'], P_raw_3d[AREA['seed']], AREA['mask'].sum(), AREA['area'],
    polygon_area[name]['cell_area'].sum()))

# 1D: sum of per-sounding percentiles in the data-driven area (as in 9b of the Daugaard example)
V_area_1d = ig.region_volumes(pct_thickness[label_3d]['raw_material'], AREA)
# 3D: all raw material in the data-driven area, and the body connected to the seed, per 3D realization
V_area_all_3d = ig.query_volume(f_post_h5_3D, volume_queries['raw_material'], area=AREA,
                                method='realization', i_use_key=i_use_key, showInfo=0)[1]['V_real']
t0 = time.time()
V_area_3d = rmu.connected_volume_3d(f_post_h5_3D, [AREA], raw_classes=RAW_CLASSES,
                                    i_use_key=i_use_key, depth_max=VOLUME_DEPTH_MAX)[0]   # (N_SIM,) [m^3]
t_connected = time.time() - t0

frac = V_area_3d / np.where(V_area_all_3d > 0, V_area_all_3d, np.nan)
print("Data-driven area, raw material [1000 m^3], P%s: 1D %s | 3D all (query_volume) %s | 3D connected %s | connected/all median %.2f" % (
    PCT, np.round(V_area_1d / 1000).astype(int),
    np.round(np.percentile(V_area_all_3d, PCT) / 1000).astype(int),
    np.round(np.percentile(V_area_3d, PCT) / 1000).astype(int), np.nanmedian(frac)))

# P_raw on the Voronoi cells, with the delområde (blue) and the data-driven area (black, open circle = seed)
fig, ax, mappable = ig.plot_voronoi_cells(AREA, P=P_raw_3d, vmin=0, vmax=1)
ax.plot(*polygons[name].exterior.xy, 'b-', lw=1.5, label=name)
ax.plot(*AREA['polygon'].exterior.xy, 'k-', lw=3, label='datadrevet område')
ax.plot(AREA['X_center'], AREA['Y_center'], 'o', ms=12, mfc='none', mec='k', mew=2.5)
ax.set_xlabel('UTM X (m)')
ax.set_ylabel('UTM Y (m)')
ax.set_title(f'P(råstof) ({label_3d}): datadrevet område (P_MIN = {P_MIN:g}) og {name.lower()}')
fig.colorbar(mappable, ax=ax, label='P(råstof)')
ax.legend(fontsize=8, loc='best')
if hardcopy:
    fig.savefig(f'sdrfelding_mul_voronoi_area_{label_3d}{SUFFIX}_Pmin{P_MIN:g}.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 12c. Comparison: the deterministic estimate (single number), and P5/P50/P95
# from the 1D posterior (sum of per-sounding percentiles) and from the 3D
# realizations (one total per realization, also shown as one dot per
# realization). For 3D, P5-P95 is the true range of the total volume; for
# 1D it is too wide. The data-driven area is smaller than the delområde, so its
# volume is not directly comparable with the deterministic estimate.

# %%
print(f"\nVolume [1000 m^3], P5 / P50 / P95 ({label_3d}, N_SIM = {N_SIM}, above {VOLUME_DEPTH_MAX} m)")
print("%-13s %14s %22s %22s %22s %22s" % ('', 'reference', '1D Delområde', '3D Delområde',
                                         '1D data-driven area', '3D data-driven (connected)'))
def fmt(V):
    """P5/P50/P95 [m^3] -> '1 / 2 / 3' [1000 m^3]."""
    return '{:.0f} / {:.0f} / {:.0f}'.format(*tuple(np.asarray(V) / 1000))


for q in volume_queries:
    datadriven = (fmt(V_area_1d), fmt(np.percentile(V_area_3d, PCT))) if q == 'raw_material' else ('', '')
    print("%-13s %14.0f %22s %22s %22s %22s" % (q, SDRFELDING_REFERENCE[name][q] / 1000,
          fmt(V_pol[q]['sounding']), fmt(np.percentile(V_pol[q]['3D'], PCT)), *datadriven))

panels = {   # quantity -> [(method, P5/P50/P95 or None, volume per 3D realization or None)]
    'overburden': [('1D\nrealisationer', V_pol['overburden']['sounding'], None),
                   ('3D\nrealisationer', None, V_pol['overburden']['3D'])],
    'raw_material': [('1D\nrealisationer', V_pol['raw_material']['sounding'], None),
                     ('3D\nrealisationer', None, V_pol['raw_material']['3D']),
                     ('1D\ndatadrevet\nområde', V_area_1d, None),
                     ('3D\ndatadrevet\nområde\n(sammenhængende)', None, V_area_3d)],
}
fig, axs = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [2, 4]})
rng = np.random.default_rng(0)
for ax, (q, methods) in zip(axs, panels.items()):
    for k, (method, V, V_real) in enumerate(methods):
        if V_real is not None:
            V = np.percentile(V_real, PCT)
            ax.plot(k + 0.15 * rng.uniform(-1, 1, len(V_real)), V_real, '.', color='C%d' % k, alpha=0.3,
                    label='3D-realisationer' if k == 1 else None)
        ax.errorbar(k, V[1], yerr=[[V[1] - V[0]], [V[2] - V[1]]], fmt='o', ms=8, capsize=6,
                    color='C%d' % k, lw=2, mec='k')
    ax.axhline(SDRFELDING_REFERENCE[name][q], color='k', ls='--', label=REFERENCE_LABEL)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m for m, _, _ in methods])
    ax.set_xlim(-0.5, len(methods) - 0.5)
    ax.set_title({'overburden': 'Overjord', 'raw_material': 'Råstof (mellem-groft sand, grus, sten)'}[q])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%g' % (v / 1e6)))
    ax.grid(True, axis='y', ls='--', alpha=0.4)
    ax.legend(fontsize=8)
axs[0].set_ylabel('Volumen (mio. m$^3$)')
fig.suptitle(f'Sdr. Felding (alle GEX-filer), {label_3d}: 1D- og 3D-volumener (prik = P50, streger = P5-P95)')
fig.tight_layout()
if hardcopy:
    fig.savefig(f'sdrfelding_mul_volume_3D_{label_3d}{SUFFIX}_Pmin{P_MIN:g}.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 12d. Total volume in the delområde as bars (as the total-volume figures of
# the Daugaard example): the deterministic estimate, and the 1D and 3D
# probabilistic estimates (bar = P50, whiskers = P5-P95). For 1D the P5
# (P95) is the sum of the per-sounding P5 (P95), as if all soundings were at
# P5 (P95) at once, so that range is too wide. For 3D the total is summed per
# 3D realization, so its P5-P95 is the range of the total itself.

# %%
REFERENCE_TICK = 'Traditionel\nkortlægning'   # REFERENCE_LABEL as a short bar label


def plot_volume_bars(q, q_name, f_png, ymax=None):
    """Bars of the deterministic, 1D and 3D volume of quantity q in the delområde."""
    bars = [(REFERENCE_TICK, np.full(3, float(SDRFELDING_REFERENCE[name][q])), '0.6'),
            ('1D\nrealisationer', V_pol[q]['sounding'], 'C0'),
            ('3D\nrealisationer', np.percentile(V_pol[q]['3D'], PCT), 'C1')]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k, (label, V, color) in enumerate(bars):
        ax.bar(k, V[1], color=color, edgecolor='k')
        if label != REFERENCE_TICK:
            ax.errorbar(k, V[1], yerr=[[V[1] - V[0]], [V[2] - V[1]]], color='k', capsize=8, lw=2)
            rmu.annotate_bar(ax, k, V[1], V[0], V[2])   # P50 at the bar top, P5/P95 at the whisker ends
        else:
            rmu.annotate_bar(ax, k, V[1])
        print("%-35s %s P50 = %.0f m^3, P5-P95 = %.0f - %.0f m^3" % (
            label.replace('\n', ' '), q_name.lower(), V[1], V[0], V[2]))
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylabel(f'{q_name}, volumen (mio. m$^3$)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%g' % (v / 1e6)))
    ax.set_title(f'{q_name}, {name.lower()} ({label_3d})\nsøjle = P50, streger = P5-P95')
    if ymax is not None:
        ax.set_ylim(0, ymax)
    ax.grid(True, axis='y', ls='--', alpha=0.4)
    if hardcopy:
        fig.savefig(f_png, dpi=200, bbox_inches='tight')
    plt.show()


# Same y-axis in both figures
ymax = 1.12 * max(max(SDRFELDING_REFERENCE[name][q], V_pol[q]['sounding'][2],
                      np.percentile(V_pol[q]['3D'], PCT[2])) for q in volume_queries)
print(f"\nTotal volume in the {name} ({label_3d}, N_SIM = {N_SIM})")
plot_volume_bars('raw_material', 'Råstof', f'sdrfelding_mul_rawmat_volume_total_{label_3d}{SUFFIX}.png', ymax=ymax)
plot_volume_bars('overburden', 'Overjord', f'sdrfelding_mul_overburden_volume_total_{label_3d}{SUFFIX}.png', ymax=ymax)

# %%
# Discussion
# ^^^^^^^^^^
#
# The probabilistic estimates come with a P5-P95 range instead of a single
# number. In steps 9-10 the P5/P95 volumes are sums of per-sounding
# percentiles (as if all soundings were at their P5 at the same time), so the
# range is wider than the true range of the total. The 3D realizations of
# step 11 give one total volume per realization, so their P5-P95 (step 12)
# is the range of the total itself. How wide it is depends on the horizontal
# correlation range ``range_h`` used by jointsim.
#
# The deterministic estimate was capped at the depth documented by the
# raw-material boreholes, even where the tTEM inversion suggested raw
# material could extend deeper; the probabilistic estimate is capped the same
# way by ``VOLUME_DEPTH_MAX`` (set it to None to count the full model depth).
# Which classes count as raw material (``RAW_CLASSES``; here coarse
# sand/gravel only, not fine sand or Miocene sand) is a geological judgement
# that should be reviewed.

# %%
# Computation times: prior models and prior data (stored as attributes on each
# /M and /D array), and the inversions (stored as ``inv_time`` in each posterior).
for f_prior_data_h5 in f_prior_data_list:
    ig.get_prior_timing(f_prior_data_h5)
for label, f_post_h5 in f_post.items():
    with h5py.File(f_post_h5, 'r') as f:
        print("Inversion %-10s (all groups): %.1f s" % (label, f.attrs.get('inv_time', np.nan)))
print("Inversion times [s] (this run): %s" % {k: round(v, 1) for k, v in t_inversion.items()})
print("jointsim + 3D posterior statistics (this run): %.1f s" % t_jointsim)
print("Connected 3D raw-material body: %.1f s" % t_connected)
print("Total running time: %.1f s" % (time.time() - t_start))

# %%

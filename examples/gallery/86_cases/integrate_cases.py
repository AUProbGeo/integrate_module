"""
All case studies with one generic prior
=======================================

This example runs any of the case studies served by ``ig.get_case_data`` through
the same workflow, with the same generic prior and the same plots:

0. Choose the case
1. Case settings: the GEX file(s) and the data file(s) of the case
2. Data: one data file per GEX file, merged into one data file
3. A generic prior model, the same for all cases
4. Prior data, one data set per GEX file, for the same prior models
5. Sampling the posterior (one inversion for all soundings)
6. The same plots for all cases

Some surveys were measured with different system calibrations, i.e. with more
than one GEX file, and sometimes with a different number of gates. Then the data
of each GEX file are kept as their own data type in the merged data file
(``/D1``, ``/D2``, ...), and the prior gets one prior data set per GEX file
(``/D1``, ``/D2``, ...) computed from the same prior models. Each sounding is
then inverted with its own data and the matching prior data, in one inversion.

To use your own data, add a block to section 1 that defines ``data_groups``:
a list of ``(GEX file, [data files])``, one entry per GEX file. The data files
can be HDF5 files or XYZ files. ``Xl``, ``Yl`` set the start and end point (UTM)
of the resistivity profile.

The case is chosen in section 0, or from outside the script: from the command
line (``python integrate_cases.py HALD``) or with the environment variable
``CASE`` (``CASE=HALD python integrate_cases.py``). The environment variable
``N_PRIOR`` sets the number of prior realizations.

The data are the averaged data ('AVG', default) or the raw data ('RAW'), set in
section 0, as the second command-line argument (``python integrate_cases.py
HALD RAW``) or with the environment variable ``DATA_TYPE``. RAW data are not
available for ESBJERG, GRUSGRAV and SOENDER_FELDING. The data type is part of
the names of the data and posterior files (and of the figures made from them).
The prior and prior data do not depend on it, so AVG and RAW runs share them.

``NDATA_min`` (default None: all soundings) inverts only the soundings with at
least ``NDATA_min`` data (gates with data, all data types together). Set it in
section 0, as the third command-line argument (``python integrate_cases.py
HALD RAW 20``) or with the environment variable ``NDATA_MIN``. The selected
soundings are written to their own data file, and ``NDATA<NDATA_min>`` is added
to the names of the data and posterior files.

``NOISE_INFLATE`` (default None or 1: the noise of the data as it is) multiplies the
standard deviation of the noise of the data by this factor, ``std = std_org * NOISE_INFLATE``
(a full covariance matrix ``Cd`` by its square). Set it in section 0, as the fourth
command-line argument (``python integrate_cases.py HALD RAW 20 2``) or with the
environment variable ``NOISE_INFLATE``. The data are written to their own data file,
and ``NOISE<NOISE_INFLATE>`` is added to the names of the data and posterior files.

To run all cases, or some of them, use ``run_all_cases.py`` in this folder::

    python run_all_cases.py                     # all cases
    python run_all_cases.py HALD OERUM --N 50000
    python run_all_cases.py HALD OERUM --data RAW
    python run_all_cases.py HALD OERUM --data RAW --ndata_min 20
    python run_all_cases.py HALD OERUM --noise_inflate 2

Each case is run in its own folder ``CASE_<case>``.
"""

# %% Check if we are on google colab and install integrate if needed
try:
    import google.colab
    IN_COLAB = True
except:
    IN_COLAB = False

if IN_COLAB:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "integrate_module", "--upgrade"])

# %%
import os
import shutil
import sys
import time
#os.environ["EM_FORWARD_METHOD"] = "gaaem"
#os.environ["EM_FORWARD_METHOD"] = "anemone"
#os.environ["EM_FORWARD_DEVICE"] = "cuda"
#os.environ["REJECTION_BACKEND"] = "jax"

import h5py
import numpy as np
import matplotlib.pyplot as plt
import integrate as ig
hardcopy = True
t_start = time.time()  # the compute time of the run is written to f_timing at the end

# %% [markdown]
# 0\. Choose the case
# -------------------
#
# The cases available through ``ig.get_case_data``:
# 'DAUGAARD', 'ESBJERG', 'GRUSGRAV', 'FANGEL', 'HALD', 'OERUM', 'HJOELLUND',
# 'HADERUP' and 'SOENDER_FELDING'.
# A case given with the environment variable ``CASE``, or on the command line
# (``python integrate_cases.py HALD``), is used instead. ``run_all_cases.py`` uses ``CASE``.

# %%
case = 'DAUGAARD'
case = os.environ.get('CASE', case)
if len(sys.argv) > 1 and not sys.argv[1].startswith('-'):
    case = sys.argv[1]

N = 2_000_000  # number of prior realizations (use e.g. 50_000 for a quick run)
N = int(os.environ.get('N_PRIOR', N))  # set by e.g. run_all_cases.py --N 50000

data_type = 'AVG'  # 'AVG' (averaged data) or 'RAW' (raw data)
data_type = os.environ.get('DATA_TYPE', data_type)  # set by e.g. run_all_cases.py --data RAW
if len(sys.argv) > 2 and not sys.argv[2].startswith('-'):
    data_type = sys.argv[2]
data_type = data_type.upper()
if data_type not in ('AVG', 'RAW'):
    raise ValueError("The data type must be 'AVG' or 'RAW', not %r" % data_type)
if data_type == 'RAW' and case in ['ESBJERG', 'GRUSGRAV', 'SOENDER_FELDING']:
    raise ValueError('No RAW data are available for %s; use AVG' % case)

NDATA_min = None  # None: all soundings; e.g. 20: only the soundings with at least 20 data
NDATA_min = os.environ.get('NDATA_MIN', NDATA_min)  # set by e.g. run_all_cases.py --ndata_min 20
if len(sys.argv) > 3 and not sys.argv[3].startswith('-'):
    NDATA_min = sys.argv[3]
if NDATA_min is not None:
    NDATA_min = int(NDATA_min)

NOISE_INFLATE = None  # None or 1: the noise as it is; e.g. 2: the noise std is 2 times the std of the data
NOISE_INFLATE = os.environ.get('NOISE_INFLATE', NOISE_INFLATE)  # set by e.g. run_all_cases.py --noise_inflate 2
if len(sys.argv) > 4 and not sys.argv[4].startswith('-'):
    NOISE_INFLATE = sys.argv[4]
if NOISE_INFLATE is not None:
    NOISE_INFLATE = float(NOISE_INFLATE)
    if NOISE_INFLATE <= 0:
        raise ValueError('NOISE_INFLATE must be positive, not %g' % NOISE_INFLATE)
    if NOISE_INFLATE == 1:
        NOISE_INFLATE = None

# The data type, and NDATA_min and NOISE_INFLATE if set, are part of the names of the
# data and posterior files
data_label = data_type
if NDATA_min is not None:
    data_label += '_NDATA%d' % NDATA_min
if NOISE_INFLATE is not None:
    data_label += '_NOISE%g' % NOISE_INFLATE

# Compute times of all runs are added to this file, in the folder the run starts in
f_timing = os.path.abspath('TIMING_integrate_cases.csv')

# Work in a folder of its own, as several cases use GEX files with the same name
os.makedirs('CASE_%s' % case, exist_ok=True)
os.chdir('CASE_%s' % case)
print('Case: %s, %s data, NDATA_min=%s, NOISE_INFLATE=%s' % (case, data_type, NDATA_min, NOISE_INFLATE))

# %% [markdown]
# 1\. Case settings
# -----------------
#
# ``ig.get_case_data`` downloads the files of the case. ``data_groups`` lists,
# for each GEX file, the data files measured with it (AVG or RAW). ``Xl``, ``Yl`` are the start
# and end point of the resistivity profile plotted in section 6.

# %%
if case == 'DAUGAARD':
    files = ig.get_case_data(case=case)
    data_groups = [
        ('TX07_20231016_2x4_RC20-33.gex', ['DAUGAARD_%s.h5' % data_type]),
    ]
    Xl, Yl = [542930, 545200], [6176420, 6174580]  # start and end point of the profile (UTM)

elif case == 'ESBJERG':
    # 8 surveys with 4 GEX files; the data of each GEX file are already merged.
    # The last GEX file has 39 gates, the others 40.
    files = ig.get_case_data(case=case, loadType='gex')
    data_groups = [
        ('TX07_20230906_2x4_RC20-33.gex', ['TX07_20230906_2x4_RC20-33_merged.h5']),
        ('TX07_20231016_2x4_RC20-33.gex', ['TX07_20231016_2x4_RC20-33_merged.h5']),
        ('TX07_20231127_2x4x1_RC20_33.gex', ['TX07_20231127_2x4x1_RC20_33_merged.h5']),
        ('TX07_20240125_2x4_RC20-33.gex', ['TX07_20240125_2x4_RC20-33_merged.h5']),
    ]
    Xl, Yl = [471460, 474530], [6155240, 6154420]  # start and end point of the profile (UTM)

elif case == 'GRUSGRAV':
    files = ig.get_case_data(case=case)
    data_groups = [
        ('TX07_20230425_2x4_RC20_33.gex', ['GRUSGRAV_AVG.h5']),
    ]
    Xl, Yl = [606490, 606960], [6239940, 6239420]  # start and end point of the profile (UTM)

elif case == 'FANGEL':
    files = ig.get_case_data(case=case)
    data_groups = [
        ('TX07_20230828_2x4_RC20-33.gex', ['FANGEL_%s.h5' % data_type]),
    ]
    Xl, Yl = [581170, 582990], [6127400, 6130960]  # start and end point of the profile (UTM)

elif case == 'HALD':
    files = ig.get_case_data(case=case)
    data_groups = [
        ('TX07_20230731_2x4_RC20-33.gex', ['HALD_%s.h5' % data_type]),
    ]
    Xl, Yl = [565690, 567720], [6268940, 6272080]  # start and end point of the profile (UTM)

elif case == 'OERUM':
    files = ig.get_case_data(case=case)
    data_groups = [
        ('TX07_20240802_2x4_RC20-39.gex', ['OERUM_%s.h5' % data_type]),
    ]
    Xl, Yl = [532760, 536160], [6258410, 6258050]  # start and end point of the profile (UTM)

elif case == 'HJOELLUND':
    files = ig.get_case_data(case=case)
    data_groups = [
        ('TX07_20241014_2x4_RC20_33_and_57_EksternGPS.gex', ['HJOELLUND_%s.h5' % data_type]),
    ]
    Xl, Yl = [520770, 521170], [6210910, 6213430]  # start and end point of the profile (UTM)

elif case == 'HADERUP':
    # 2 surveys with each their own GEX file (39 and 40 gates)
    files = ig.get_case_data(case=case, loadType='gex')
    data_groups = [
        ('TX07_20240802_2x4_RC20-39.gex', ['HADERUP_TX07_20240802_2x4_RC20-39_%s.h5' % data_type]),
        ('TX07_20241202_2x4_RC20_57.gex', ['HADERUP_TX07_20241202_2x4_RC20_57_%s.h5' % data_type]),
    ]
    Xl, Yl = [497330, 500130], [6249150, 6251180]  # start and end point of the profile (UTM)

elif case == 'SOENDER_FELDING':
    # XYZ files from 12 survey days with 6 GEX files (see README_SOENDER_FELDING)
    files = ig.get_case_data(case=case)
    data_groups = [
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
    Xl, Yl = [483590, 488620], [6200670, 6202910]  # start and end point of the profile (UTM)

else:
    raise ValueError('Unknown case %s' % case)

# Download the data files that are not downloaded yet (e.g. the RAW data)
ig.get_case_data(case=case, filelist=[f for file_gex, f_data_files in data_groups
                                      for f in f_data_files])

# %% [markdown]
# 2\. Data
# --------
#
# First one data file per GEX file: XYZ files are converted with ``ig.xyz_to_h5``,
# HDF5 files are merged with ``ig.merge_data`` (which also stores the GEX file in
# the data file). Then these are merged into one data file, in which the data of
# GEX file k are data type ``/Dk``. A case with one GEX file gets one data type.

# %%
f_data_groups = []
for file_gex, f_data_files in data_groups:
    f_data_group_h5 = '%s_%s_%s_data.h5' % (case, data_type, os.path.splitext(file_gex)[0])
    if f_data_files[0].lower().endswith('.xyz'):
        ig.xyz_to_h5(f_data_files, file_gex, f_data_h5=f_data_group_h5, showInfo=-1)
    else:
        ig.merge_data(f_data_files, file_gex, f_data_merged_h5=f_data_group_h5)
    f_data_groups.append(f_data_group_h5)

f_data_h5 = ig.merge_data(f_data_groups, data_type_per_file=True,
                          f_data_merged_h5='DATA_%s_%s.h5' % (case, data_type), showInfo=1)

# %% [markdown]
# If ``NDATA_min`` is set, only the soundings with at least ``NDATA_min`` data are
# used. They are copied to a data file of their own: every dataset with one row per
# sounding (d_obs, d_std, i_use, UTMX, ...) keeps the selected rows, and the rest
# (e.g. the gate indices and the GEX file) is copied as it is.

# %%
if NDATA_min is not None:
    n_data = np.sum(ig.get_number_of_data(f_data_h5), axis=0)  # data per sounding, all data types
    ii_use = np.where(n_data >= NDATA_min)[0]
    print('%d of %d soundings have at least %d data' % (len(ii_use), len(n_data), NDATA_min))
    if len(ii_use) == 0:
        raise ValueError('No sounding has %d data or more (at most %d); use a smaller NDATA_min'
                         % (NDATA_min, np.max(n_data)))

    f_data_all_h5 = f_data_h5
    f_data_h5 = 'DATA_%s_%s.h5' % (case, data_label)
    with h5py.File(f_data_all_h5, 'r') as f_in, h5py.File(f_data_h5, 'w') as f_out:
        def copy_selected(name, obj):
            if isinstance(obj, h5py.Group):
                f_out.create_group(name)
            elif obj.ndim > 0 and obj.shape[0] == len(n_data) and not name.endswith(('i_lm', 'i_hm')):
                f_out.create_dataset(name, data=obj[:][ii_use])  # one row per sounding
            else:
                f_out.create_dataset(name, data=obj[()])
            f_out[name].attrs.update(obj.attrs)
        f_in.visititems(copy_selected)
        f_out.attrs.update(f_in.attrs)

# %% [markdown]
# If ``NOISE_INFLATE`` is set, the standard deviation of the noise is scaled,
# ``std = std_org * NOISE_INFLATE``, in a data file of its own (a covariance
# matrix ``Cd`` is scaled by ``NOISE_INFLATE**2``). The original data are not changed.

# %%
if NOISE_INFLATE is not None:
    f_data_inflated_h5 = 'DATA_%s_%s.h5' % (case, data_label)
    if f_data_h5 != f_data_inflated_h5:  # not already a file of its own, from NDATA_min
        shutil.copyfile(f_data_h5, f_data_inflated_h5)
        f_data_h5 = f_data_inflated_h5
    with h5py.File(f_data_h5, 'r+') as f:
        for name in f:
            if name.startswith('D') and name[1:].isdigit():
                if 'd_std' in f[name]:
                    f[name]['d_std'][...] = f[name]['d_std'][...] * NOISE_INFLATE
                if 'Cd' in f[name]:
                    f[name]['Cd'][...] = f[name]['Cd'][...] * NOISE_INFLATE**2
    print('The noise std of %s is %g times the std of the data' % (f_data_h5, NOISE_INFLATE))

# The soundings of each data type
DATA = ig.load_data(f_data_h5)
ii_groups = [np.where(i_use[:, 0] == 1)[0] for i_use in DATA['i_use']]
X, Y, LINE, ELEVATION = ig.get_geometry(f_data_h5)
print('%d soundings, %d data type(s)' % (len(X), len(ii_groups)))

# %%
ig.plot_geometry(f_data_h5, pl='LINE', hardcopy=hardcopy)
ig.plot_geometry(f_data_h5, pl='ELEVATION', hardcopy=hardcopy)
for id, ii in enumerate(ii_groups, start=1):
    ig.plot_data(f_data_h5, id=id, i_plot=ii, hardcopy=hardcopy)

# %% [markdown]
# 3\. Generic prior model
# -----------------------
#
# The same prior for all cases: 1 to 8 layers (uniform), with a log-uniform
# resistivity between 1 and 3000 Ohm-m, down to 90 m depth.

# %%
NLAY_max = 8
f_prior_h5 = 'PRIOR_UNIFORM_NL_1-%d_log-uniform_N%d.h5' % (NLAY_max, N)
t0 = time.time()
prior_reused = os.path.exists(f_prior_h5)
if not prior_reused:
    ig.prior_model_layered(N=N, lay_dist='uniform', NLAY_min=1, NLAY_max=NLAY_max,
                           RHO_min=1, RHO_max=3000, f_prior_h5=f_prior_h5, showInfo=1)
t_prior = time.time() - t0
ig.plot_prior_stats(f_prior_h5, hardcopy=hardcopy)

# %% [markdown]
# 4\. Prior data, one data set per GEX file
# -----------------------------------------
#
# The prior models are copied to ``f_prior_data_h5`` once, and the prior data of
# GEX file k are computed from the same models into ``/Dk``. Data that already
# exist are reused.

# %%
f_prior_data_h5 = 'PRIOR_DATA_%s_N%d.h5' % (case, N)
t0 = time.time()
prior_data_reused = True
for id, (file_gex, f_data_files) in enumerate(data_groups, start=1):
    if os.path.exists(f_prior_data_h5):
        with h5py.File(f_prior_data_h5, 'r') as f:
            if 'D%d' % id in f:
                print('Using existing /D%d in %s' % (id, f_prior_data_h5))
                continue
    prior_data_reused = False
    if id == 1:
        ig.prior_data_em(f_prior_h5, file_gex, id=1, doMakePriorCopy=True,
                         f_prior_data_h5=f_prior_data_h5, showInfo=1)
    else:
        ig.prior_data_em(f_prior_data_h5, file_gex, id=id, doMakePriorCopy=False, showInfo=1)
t_prior_data = time.time() - t0

# %%
# Compare the prior data to the observed data of each GEX file
for id in range(1, len(data_groups) + 1):
    ig.plot_data_prior(f_prior_data_h5, f_data_h5, id=id, nr=1000, hardcopy=hardcopy)

# %% [markdown]
# 5\. Sample the posterior
# ------------------------
#
# One inversion for all soundings: each sounding uses only its own data type.

# %%
t0 = time.time()
f_post_h5 = ig.integrate_rejection(f_prior_data_h5, f_data_h5,
                                   f_post_h5='POST_%s_%s_N%d.h5' % (case, data_label, N),
                                   autoT=1, showInfo=0)
t_inversion = time.time() - t0

# %% [markdown]
# 6\. Plots
# ---------
#
# **Temperature, evidence and data fit**

# %%
ig.plot_T_EV(f_post_h5, pl='T', hardcopy=hardcopy)
ig.plot_T_EV(f_post_h5, pl='EV', hardcopy=hardcopy)
ig.plot_T_EV(f_post_h5, pl='CHI2', hardcopy=hardcopy)

# %%
# Prior, posterior and observed data for the first, middle and last sounding of each GEX file
for id, ii in enumerate(ii_groups, start=1):
    for i_plot in [ii[0], ii[len(ii)//2], ii[-1]]:
        ig.plot_data_prior_post(f_post_h5, i_plot=i_plot, id=id, hardcopy=hardcopy)

# %% [markdown]
# **Resistivity profile** along the straight line from (Xl[0], Yl[0]) to (Xl[1], Yl[1])
# set in section 1, through the soundings at most 15 m from the line

# %%
i_line, _, _ = ig.find_points_along_line_segments(X, Y, Xl, Yl, tolerance=15)
xaxis = 'x' if np.ptp(Xl) > np.ptp(Yl) else 'y'
i_line = i_line[np.argsort(X[i_line] if xaxis == 'x' else Y[i_line])]  # in order along the line
# Location of the profile (in color) among all soundings (in gray)
ig.plot_geometry(f_data_h5, ii=i_line, pl='LINE', s=4, hardcopy=hardcopy)
plt.show()
ig.plot_profile(f_post_h5, ii=i_line, im=1, xaxis=xaxis, gap_threshold=50, hardcopy=hardcopy)

# %% [markdown]
# **Maps**: median resistivity at depths and elevations, and the number of layers

# %%
for iz in [5, 30, 50]:
    ig.plot_feature_2d(f_post_h5, im=1, iz=iz, key='Median', uselog=1, cmap='jet', s=2,
                       clim=[1, 2000], hardcopy=hardcopy)
    plt.show()

# Elevations 10, 30 and 50 m below the median terrain elevation of the survey
for elevation in np.round(np.median(ELEVATION)) - np.array([10, 30, 50]):
    ig.plot_feature_2d(f_post_h5, im=1, elevation=elevation, key='Median', uselog=1, cmap='jet',
                       s=2, clim=[1, 2000], hardcopy=hardcopy)
    plt.show()

ig.plot_feature_2d(f_post_h5, im=3, key='Median', uselog=0, cmap='jet', s=2,
                   clim=[1, NLAY_max], hardcopy=hardcopy)
plt.show()

# %% [markdown]
# 7\. Compute time
# ----------------
#
# The total compute time of the run (data, prior, inversion and plots) and the time
# of a) the prior models, b) the prior data and c) the inversion. Each run adds a
# line to ``f_timing``. A step that reused an existing file is marked 'reused'.

# %%
t_total = time.time() - t_start
print('Compute time for %s (%s data, NDATA_min=%s, NOISE_INFLATE=%s), N=%d:' % (
    case, data_type, NDATA_min, NOISE_INFLATE, N))
print('  a) prior models : %8.1f s%s' % (t_prior, ' (reused)' if prior_reused else ''))
print('  b) prior data   : %8.1f s%s' % (t_prior_data, ' (reused)' if prior_data_reused else ''))
print('  c) inversion    : %8.1f s' % t_inversion)
print('  total           : %8.1f s' % t_total)

if os.path.exists(f_timing):
    # Add the column noise_inflate to a file from before NOISE_INFLATE existed
    with open(f_timing) as f:
        lines = f.read().splitlines()
    if lines and 'noise_inflate' not in lines[0].split(','):
        lines = [lines[0] + ',noise_inflate'] + [line + ',' for line in lines[1:]]
        with open(f_timing, 'w') as f:
            f.write('\n'.join(lines) + '\n')
write_header = not os.path.exists(f_timing)
with open(f_timing, 'a') as f:
    if write_header:
        f.write('date,case,N,n_soundings,n_gex,EM_FORWARD_METHOD,EM_FORWARD_DEVICE,REJECTION_BACKEND,'
                't_prior,t_prior_data,t_inversion,t_total,prior_reused,prior_data_reused,data_type,ndata_min,noise_inflate\n')
    f.write('%s,%s,%d,%d,%d,%s,%s,%s,%.1f,%.1f,%.1f,%.1f,%d,%d,%s,%s,%s\n' % (
        time.strftime('%Y-%m-%d %H:%M:%S'), case, N, len(X), len(data_groups),
        os.environ.get('EM_FORWARD_METHOD', 'default'), os.environ.get('EM_FORWARD_DEVICE', 'default'),
        os.environ.get('REJECTION_BACKEND', 'numpy'),
        t_prior, t_prior_data, t_inversion, t_total, prior_reused, prior_data_reused, data_type,
        '' if NDATA_min is None else NDATA_min, '' if NOISE_INFLATE is None else '%g' % NOISE_INFLATE))
print('Compute time added to %s' % f_timing)

"""
Using the right GEX file: DAUGAARD tTEM
=======================================

The DAUGAARD tTEM data were measured on 5 days, with 4 different GEX files.
README_DAUGAARD lists the GEX file of each day (for 2023-11-09, which the
README does not list, TX07_20231016 is used: its gate times match the
AarhusInv response of those soundings). The GEX files differ in the gate
times (``GateTimeShift``), by 0.05 to 0.25 us.

What happens if all data are inverted with one GEX file? This example
inverts the same data, with the same prior models, in two ways:

* **correct GEX**: the soundings of each day with the GEX file of that day
* **one GEX**: all soundings with TX07_20231016

and compares 1) the forward response of the GEX files and 2) the two
posteriors.
"""
# %%
import os
import h5py
import integrate as ig
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
hardcopy = True

N = 1_000_000  # number of prior realizations
N = int(os.environ.get('N_PRIOR', N))

# The forward model used for the prior data
forward = dict(method='anemone', gate_integration='boxcar')

# %%
# 1. Data
# -------
#
# The data of each day, with the GEX file of that day (README_DAUGAARD). The
# first GEX file is the one used for all data in the "one GEX" inversion.
groups = [('TX07_20231016_2x4_RC20-33.gex', ['tTEM_20231109_AVG_export.xyz']),
          ('TX07_20230731_2x4_RC20-33.gex', ['tTEM_20230727_AVG_export.xyz',
                                             'tTEM_20230814_AVG_export.xyz']),
          ('TX07_20230828_2x4_RC20-33.gex', ['tTEM_20230829_AVG_export.xyz']),
          ('TX07_20230906_2x4_RC20-33.gex', ['tTEM_20230913_AVG_export.xyz'])]
file_gex_one = groups[0][0]
ig.get_case_data(case='DAUGAARD', loadType='xyz')

# Correct GEX: one data type per GEX file, /D1 ... /D4
f_data_groups = []
for k, (file_gex, files_xyz) in enumerate(groups, start=1):
    ig.xyz_to_h5(files_xyz, file_gex, f_data_h5='DATA_GEX%d.h5' % k, showInfo=-1)
    f_data_groups.append('DATA_GEX%d.h5' % k)
f_data_correct = ig.merge_data(f_data_groups, data_type_per_file=True,
                               f_data_merged_h5='DATA_correct_gex.h5')

# One GEX: all soundings, in the same order, as one data type, /D1
files_xyz_all = [f for file_gex, files_xyz in groups for f in files_xyz]
ig.xyz_to_h5(files_xyz_all, file_gex_one, f_data_h5='DATA_one_gex.h5', showInfo=-1)
f_data_one = 'DATA_one_gex.h5'

# The soundings of each GEX file
DATA = ig.load_data(f_data_correct)
ii_groups = [np.where(i_use[:, 0] == 1)[0] for i_use in DATA['i_use']]
X, Y, LINE, ELEVATION = ig.get_geometry(f_data_correct)
assert np.allclose(X, ig.get_geometry(f_data_one)[0]), 'the soundings are not in the same order'

# %%
# Where each GEX file was used
fig, ax = plt.subplots(figsize=(7, 6))
for k, ii in enumerate(ii_groups):
    ax.plot(X[ii], Y[ii], '.', ms=2, label='%s (%d soundings)' % (groups[k][0][:13], len(ii)))
ax.set_aspect('equal')
ax.set_xlabel('X [m]')
ax.set_ylabel('Y [m]')
ax.legend(markerscale=6, fontsize=8)
ax.set_title('DAUGAARD: GEX file of each sounding')
if hardcopy:
    fig.savefig('DAUGAARD_GEX_map.png', dpi=140)
plt.show()

# %%
# 2. Prior and prior data
# -----------------------
#
# The same prior models, forwarded with each GEX file: prior data /D1 ... /D4.
# The prior data take long to compute, so they are reused if they all exist
# (a run that was stopped can leave the file without them).
f_prior_h5 = 'PRIOR_UNIFORM_NL_1-8_log-uniform_N%d.h5' % N
f_prior_data_h5 = 'PRIOR_DATA_GEX_N%d.h5' % N
prior_data_done = False
if os.path.exists(f_prior_data_h5):
    with h5py.File(f_prior_data_h5, 'r') as f:
        prior_data_done = all('D%d' % k in f for k in range(1, len(groups) + 1))
if not prior_data_done:
    ig.prior_model_layered(N=N, lay_dist='uniform', NLAY_min=1, NLAY_max=8,
                           RHO_min=1, RHO_max=3000, f_prior_h5=f_prior_h5, showInfo=0)
    for k, (file_gex, files_xyz) in enumerate(groups, start=1):
        ig.prior_data_em(f_prior_h5 if k == 1 else f_prior_data_h5, file_gex, id=k,
                         doMakePriorCopy=(k == 1), f_prior_data_h5=f_prior_data_h5,
                         showInfo=1, **forward)

# %%
# 3. How different are the forward responses?
# -------------------------------------------
#
# The relative difference of the response of each GEX file to the response of
# TX07_20231016, for the first 10000 prior models, compared to the relative
# uncertainty of the observed data.
D = ig.load_prior_data(f_prior_data_h5, id_use=[1, 2, 3, 4], showInfo=0)[0]
D = [d[:10000] for d in D]
t_gate = np.concatenate([m['gate_centre'] for m in ig.gex_to_em_system(file_gex_one)['moments']])
DATA_one = ig.load_data(f_data_one, showInfo=0)
d_obs, d_std = DATA_one['d_obs'][0], DATA_one['d_std'][0]

table_forward = pd.DataFrame({'moment': ['LM'] * 14 + ['HM'] * 26, 'time [us]': 1e6 * t_gate})
for k in range(1, len(groups)):
    diff = 100 * np.abs(D[k] - D[0]) / np.abs(D[0])
    table_forward[groups[k][0][:13]] = np.median(diff, axis=0)
table_forward['data std [%]'] = 100 * np.nanmedian(d_std / np.abs(d_obs), axis=0)
table_forward = table_forward.round(2)
print('Median |difference| to %s [%%], and the median relative data std:' % file_gex_one[:13])
print(table_forward.to_string(index=False))

# TX07_20230828 and TX07_20230906 have the same gate times, so the same response
fig, ax = plt.subplots(figsize=(8, 5))
for k, style in zip(range(1, len(groups)), ['o-', 's-', 'x--']):
    name = groups[k][0][:13]
    ax.semilogy(table_forward[name].values, style, label=name)
ax.semilogy(table_forward['data std [%]'].values, 'k--', label='data std')
ax.axvline(13.5, color='gray', lw=0.6)
ax.set_xlabel('Gate index (LM 0-13, HM 14-39)')
ax.set_ylabel('Median |difference| to %s [%%]' % file_gex_one[:13])
ax.set_title('Forward response of the GEX files')
ax.grid(True, which='both', alpha=0.3)
ax.legend(fontsize=8)
if hardcopy:
    fig.savefig('DAUGAARD_GEX_forward.png', dpi=140)
plt.show()

# %%
# 4. Invert with the correct GEX and with one GEX
# -----------------------------------------------
#
# "correct GEX": each sounding is compared to the prior data of its GEX file.
# "one GEX": all soundings are compared to the prior data of TX07_20231016 (/D1).
f_post_correct = ig.integrate_rejection(f_prior_data_h5, f_data_correct, autoT=1, showInfo=0,
                                        f_post_h5='POST_correct_gex_N%d.h5' % N)
f_post_one = ig.integrate_rejection(f_prior_data_h5, f_data_one, autoT=1, showInfo=0,
                                    f_post_h5='POST_one_gex_N%d.h5' % N)

# %%
# 5. Compare the posteriors
# -------------------------
#
# Per GEX file: the median data misfit (CHI2, per datum), the median annealing
# temperature T, and the median difference in the posterior median
# resistivity (all depths).
POST = {}
for name, f_post_h5 in (('correct', f_post_correct), ('one', f_post_one)):
    with h5py.File(f_post_h5, 'r') as f:
        POST[name] = {'CHI2': f['CHI2'][:], 'T': f['T'][:], 'rho': f['M1/Median'][:]}
drho = 100 * np.abs(POST['one']['rho'] - POST['correct']['rho']) / POST['correct']['rho']

rows = []
for k, ii in enumerate(ii_groups):
    rows.append({'GEX file': groups[k][0][:13],
                 'soundings': len(ii),
                 'CHI2 correct': np.median(POST['correct']['CHI2'][ii]),
                 'CHI2 one': np.median(POST['one']['CHI2'][ii]),
                 'T correct': np.median(POST['correct']['T'][ii]),
                 'T one': np.median(POST['one']['T'][ii]),
                 'median |d rho| [%]': np.median(drho[ii])})
table_post = pd.DataFrame(rows).set_index('GEX file').round(2)
print(table_post.to_string())

if hardcopy:
    table_forward.to_csv('DAUGAARD_GEX_forward.csv', index=False)
    table_post.to_csv('DAUGAARD_GEX_posterior.csv')

# %%
# Difference in the posterior median resistivity, averaged over depth, for
# each sounding. The soundings of TX07_20231016 use the same GEX file in both
# inversions, so they differ only by the randomness of the sampling.
fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(X, Y, c=np.mean(drho, axis=1), s=2, cmap='viridis', vmin=0,
                vmax=np.percentile(np.mean(drho, axis=1), 99))
plt.colorbar(sc, ax=ax, label='Mean |difference| in median resistivity [%]')
ax.set_aspect('equal')
ax.set_xlabel('X [m]')
ax.set_ylabel('Y [m]')
ax.set_title('Correct GEX vs one GEX')
if hardcopy:
    fig.savefig('DAUGAARD_GEX_posterior_map.png', dpi=140)
plt.show()

# %%
# Resistivity profile along a line through several survey days, with the
# correct GEX (top) and with one GEX (bottom).
Xl, Yl = [542930, 545200], [6176420, 6174580]
i_line, _, _ = ig.find_points_along_line_segments(X, Y, Xl, Yl, tolerance=15)
i_line = i_line[np.argsort(X[i_line])]
for f_post_h5 in (f_post_correct, f_post_one):
    ig.plot_profile(f_post_h5, ii=i_line, im=1, xaxis='x', gap_threshold=50, hardcopy=hardcopy)
    plt.show()

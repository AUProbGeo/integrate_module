"""
Forward model accuracy: tTEM
============================

How close are the EM forward models in INTEGRATE to AarhusInv, the forward
code of HGG Workbench?

The test uses a Workbench inversion of tTEM data: the inversion models
(``*_inv.xyz``) and the AarhusInv forward response of those models
(``*_syn.xyz``). This example forwards the same models with each available
forward model and compares the result, gate by gate, to AarhusInv.

Two sources of the same data can be used (``data`` below):

* ``'TTEM_REF'`` (default): 20 soundings of one day, anonymized, in a small
  reference data set (like SKYTEM_REF and DIAMOND_REF).
* ``'DAUGAARD'``: the full Workbench XYZ files of the DAUGAARD case (about
  70 MB), from which ``n_soundings`` soundings of the same day are used.
"""
# %%
import integrate as ig
import importlib.metadata
import libaarhusxyz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
hardcopy = True

# Data to test: 'TTEM_REF' (20 soundings) or 'DAUGAARD' (full XYZ files)
data = 'TTEM_REF'
# Number of soundings to test, for data = 'DAUGAARD'
n_soundings = 50

# %%
# 1. Which forward models are available?
# --------------------------------------
#
# Each forward model is tested if ``ig.em_forward_available`` finds it can
# be used, and the version of its package is printed. (Do not skip this
# check: if a backend is not available, ``ig.forward_em`` uses another
# backend instead, with only a warning.)
#
# ``anemone`` is tested twice, with the two ways it can compute a gate value:
#
# * default (``gate_integration='centre'``): dB/dt at the gate centre time.
# * ``gate_integration='boxcar'``: dB/dt averaged over the gate, from gate
#   open to gate close. AarhusInv, GA-AEM and SimPEG (by default) do the same.
forward_models = {'anemone':          dict(method='anemone'),
                  'anemone (boxcar)': dict(method='anemone', gate_integration='boxcar'),
                  'ga-aem':           dict(method='ga-aem'),
                  'simpeg':           dict(method='simpeg')}
package = {'anemone': 'anemone-core', 'ga-aem': 'gatdaem1d', 'simpeg': 'simpeg'}

for method in package:
    if ig.em_forward_available(method):
        print('%-8s %-13s version %s' % (method, package[method],
                                         importlib.metadata.version(package[method])))
    else:
        print('%-8s not available, skipped' % method)
        forward_models = {name: kw for name, kw in forward_models.items()
                          if kw['method'] != method}
print('Forward models tested: %s' % ', '.join(forward_models))

# %%
# 2. Load the models and the AarhusInv response
# ---------------------------------------------
#
# The DAUGAARD data were measured on several days, and not all with the same
# GEX file (gate times differ slightly). README_DAUGAARD lists which GEX file
# belongs to which day. Only the soundings measured on 2023-08-14 are used,
# together with the GEX file of that day, so the forward models and AarhusInv
# use the same system, and the same gates. TTEM_REF holds 20 random
# soundings of that day, with that GEX file.
date = '2023-08-14'
if data == 'TTEM_REF':
    file_gex = 'TTEM_REF.gex'
    file_inv = 'TTEM_REF_inv.xyz'
    file_syn = 'TTEM_REF_syn.xyz'
    ig.get_case_data(case='TTEM_REF')
else:
    file_gex = 'TX07_20230731_2x4_RC20-33.gex'  # GEX of 2023-08-14, README_DAUGAARD
    file_inv = 'SCI7_40_ml_sharp2_I02_MOD_inv.xyz'
    file_syn = 'SCI7_40_ml_sharp2_I02_MOD_syn.xyz'
    ig.get_case_data(case='DAUGAARD', filelist=[file_gex, file_inv, file_syn])

inv = libaarhusxyz.XYZ(file_inv)  # inversion models, one row per sounding
syn = libaarhusxyz.XYZ(file_syn)  # AarhusInv response, one row per sounding and moment

if data == 'TTEM_REF':
    i_use = np.arange(len(inv.flightlines))  # all soundings
else:
    # n_soundings soundings, evenly spread over the day
    i_day = np.where(inv.flightlines['date'] == date)[0]
    i_use = i_day[np.linspace(0, len(i_day) - 1, n_soundings).astype(int)]
n_soundings = len(i_use)

# Resistivity models; all soundings share one depth grid
rho = inv.layer_data['rho'].values[i_use]
thickness = np.diff(inv.layer_data['dep_top'].values[0])

# Gate times of the forward models: [LM gates | HM gates]
system = ig.gex_to_em_system(file_gex)
t_lm = system['moments'][0]['gate_centre']
t_hm = system['moments'][1]['gate_centre']
t_gate = np.r_[t_lm, t_hm]
i_lm = np.arange(len(t_lm))
i_hm = len(t_lm) + np.arange(len(t_hm))

# %%
# Put the AarhusInv response on the same gates. Workbench removes some gates
# (mostly early ones), so those data are NaN.
t_syn = np.array(syn.model_info['gate times (s)'])
d_syn = syn.layer_data['data'].values
dummy = syn.model_info['dummy']
row = {(l, r, s): i for i, (l, r, s) in enumerate(zip(
    syn.flightlines['line_no'], syn.flightlines['record'], syn.flightlines['segments']))}

D_aarhusinv = np.full((n_soundings, len(t_gate)), np.nan)
for j, i in enumerate(i_use):
    line, record = inv.flightlines['line_no'][i], inv.flightlines['record'][i]
    for segment, i_gates in ((1, i_lm), (2, i_hm)):  # segment 1 = LM, 2 = HM
        if (line, record, segment) not in row:
            continue
        d = d_syn[row[(line, record, segment)]]
        for t, value in zip(t_syn[d != dummy], d[d != dummy]):
            k = i_gates[np.argmin(np.abs(t_gate[i_gates] - t))]
            assert np.isclose(t_gate[k], t, rtol=1e-3), 'gate time not in the GEX'
            D_aarhusinv[j, k] = value

# Only test the gates that AarhusInv has for some sounding
has_data = ~np.all(np.isnan(D_aarhusinv), axis=0)
i_lm = i_lm[has_data[i_lm]]
i_hm = i_hm[has_data[i_hm]]
i_test = np.r_[i_lm, i_hm]

print('%d soundings, %d gates tested, %d AarhusInv data' %
      (n_soundings, len(i_test), np.sum(~np.isnan(D_aarhusinv))))

# %%
# 3. Forward the models
# ---------------------
#
# The wall time of each forward model is recorded. It includes the setup
# (e.g. reading the GEX file, and starting the GPU for anemone), which counts
# for much with only a few soundings. See the run time example
# (integrate_forward_backends_runtime.py) for timing on many prior models.
D = {}
wall_time = {}
for name, kwargs in forward_models.items():
    t0 = time.time()
    D[name] = ig.forward_em(rho, thickness, file_gex=file_gex, **kwargs)
    wall_time[name] = time.time() - t0
    print('%-17s %6.1f s, %6.1f ms per sounding' %
          (name, wall_time[name], 1000 * wall_time[name] / n_soundings))

# Relative error to AarhusInv, (d - d_aarhusinv) / d_aarhusinv, in percent
err = {name: 100 * (D[name] - D_aarhusinv) / D_aarhusinv for name in D}

# %%
# 4. Overall error
# ----------------
#
# Statistics over all gates of all soundings. ``bias`` is the median of the
# signed error; the other columns use the absolute error.
rows = []
for name, e in err.items():
    e = e[~np.isnan(e)]
    rows.append({'forward model': name,
                 'n data': e.size,
                 'bias [%]': np.median(e),
                 'median |err| [%]': np.median(np.abs(e)),
                 '90th pct |err| [%]': np.percentile(np.abs(e), 90),
                 'max |err| [%]': np.max(np.abs(e)),
                 'within 1 % [%]': 100 * np.mean(np.abs(e) < 1),
                 'wall time [s]': wall_time[name],
                 'ms per sounding': 1000 * wall_time[name] / n_soundings})
table_overall = pd.DataFrame(rows).set_index('forward model').round(2)
print(table_overall.to_string())

# %%
# 5. Error per gate
# -----------------
#
# Median absolute error of each gate.
table_gate = pd.DataFrame({'moment': ['LM'] * len(i_lm) + ['HM'] * len(i_hm),
                           'time [us]': 1e6 * t_gate[i_test]})
for name, e in err.items():
    table_gate[name] = np.nanmedian(np.abs(e[:, i_test]), axis=0)
table_gate = table_gate.round(2)
print(table_gate.to_string(index=False))

if hardcopy:
    table_overall.to_csv('TTEM_forward_test_overall.csv')
    table_gate.to_csv('TTEM_forward_test_gate.csv', index=False)

# %%
# 6. Figures
# ----------
#
# Left: the response of one sounding, with AarhusInv as black dots.
# Middle: the error of every gate against gate time; the line is the median
# per gate. Right: the distribution of the error.
fig, axs = plt.subplots(1, 3, figsize=(17, 5))

j = np.argmax(np.sum(~np.isnan(D_aarhusinv), axis=1))  # sounding with most AarhusInv data
for c, name in enumerate(D):
    axs[0].loglog(t_gate[i_lm], D[name][j, i_lm], '-', color='C%d' % c, label=name)
    axs[0].loglog(t_gate[i_hm], D[name][j, i_hm], '-', color='C%d' % c)
axs[0].loglog(t_gate, D_aarhusinv[j], 'ok', ms=4, label='AarhusInv')
axs[0].set_xlabel('Time [s]')
axs[0].set_ylabel('dB/dt [V/Am$^4$]')
axs[0].set_title('Sounding %d' % i_use[j])
axs[0].legend(fontsize=8)

for c, (name, e) in enumerate(err.items()):
    for i_gates in (i_lm, i_hm):
        t = np.repeat(t_gate[i_gates][None, :], n_soundings, axis=0)
        axs[1].semilogx(t, e[:, i_gates], '.', ms=2, color='C%d' % c)
        axs[1].semilogx(t_gate[i_gates], np.nanmedian(e[:, i_gates], axis=0), '-', color='C%d' % c)
    axs[1].plot([], [], '.-', color='C%d' % c, label=name)
axs[1].axhline(0, color='k', lw=0.6)
axs[1].set_xlabel('Time [s]')
axs[1].set_ylabel('Error relative to AarhusInv [%]')
axs[1].set_title('Error per gate, LM and HM')
axs[1].legend(fontsize=8)

bins = np.linspace(-4, 4, 81)
for c, (name, e) in enumerate(err.items()):
    axs[2].hist(e[~np.isnan(e)], bins=bins, histtype='step', lw=1.5, color='C%d' % c, label=name)
axs[2].axvline(0, color='k', lw=0.6)
axs[2].set_xlabel('Error relative to AarhusInv [%]')
axs[2].set_ylabel('Number of data')
axs[2].set_title('%d soundings, %s' % (n_soundings, data))
axs[2].legend(fontsize=8)

for ax in axs:
    ax.grid(True, which='both', alpha=0.3)
fig.suptitle('tTEM: forward models compared to AarhusInv')
fig.tight_layout()
if hardcopy:
    fig.savefig('TTEM_forward_test.png', dpi=140)
plt.show()

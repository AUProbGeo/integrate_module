"""
Forward model accuracy: Diamond
===============================

How close are the EM forward models in INTEGRATE to AarhusInv, the forward
code of HGG Workbench, for the airborne Diamond system?

The DIAMOND_REF case holds 20 soundings from a Workbench inversion of
single-moment Diamond data: the inversion models (``DIAMOND_REF_inv.xyz``),
the AarhusInv forward response of those models (``DIAMOND_REF_syn.xyz``), the
GEX file and the system response (``DIAMOND_REF.sr2``). The data are
anonymized: the soundings are in random order on one fictitious line. This
example forwards the same models with each available forward model and
compares the result, gate by gate, to AarhusInv.

The GEX waveform of this system is a placeholder: the GEX sets
``SystemResponseConvolution=1``, and the waveform and filters come from the
SR2 file next to it. ``ig.forward_em`` finds it as ``<gex stem>.sr2`` for every
forward model: anemone reads it directly, and for GA-AEM and SimPEG it is
folded into a combined GEX (``DIAMOND_REF_sr.gex``).

Each sounding has its own flight height (the inverted altitude, 9-42 m),
which is passed to every forward model. See
diamond_variable_flight_height.py for how the flight height affects the
result.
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
#
# anemone and SimPEG round the flight height to bins of
# ``altitude_bin_width`` (default 1 m) to save time. Here
# ``altitude_bin_width=0`` makes them use each sounding's exact height, as
# AarhusInv and GA-AEM do.
#
# anemone (boxcar) is also run with ``rescale_height=True``: one setup at the
# lowest height, rescaled to each sounding's height, instead of one setup per
# height (``rescale_height=False``, the default). It is much faster.
#
# Diamond repeats its pulse at 375 Hz, so the decay of the previous pulse is
# still measurable at the late gates. anemone models one pulse by default
# (``n_previous_pulses=0``); here every anemone run adds one earlier pulse of
# opposite sign (``n_previous_pulses=1``), and the last anemone run shows the
# error without it. GA-AEM models a periodic waveform anyway; SimPEG models
# one pulse.
anemone = dict(method='anemone', n_previous_pulses=1)
boxcar = dict(anemone, gate_integration='boxcar')
forward_models = {'anemone':          dict(anemone, altitude_bin_width=0,
                                           rescale_height=False),
                  'anemone (boxcar)': dict(boxcar, altitude_bin_width=0,
                                           rescale_height=False),
                  'anemone (boxcar, rescale_height=True)':
                                      dict(boxcar, rescale_height=True),
                  'anemone (boxcar, rescale_height=True, no previous pulse)':
                                      dict(boxcar, rescale_height=True,
                                           n_previous_pulses=0),
                  'ga-aem':           dict(method='ga-aem'),
                  'simpeg':           dict(method='simpeg', altitude_bin_width=0)}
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
case = 'DIAMOND_REF'
file_gex = 'DIAMOND_REF.gex'  # uses DIAMOND_REF.sr2
file_inv = 'DIAMOND_REF_inv.xyz'
file_syn = 'DIAMOND_REF_syn.xyz'
ig.get_case_data(case=case)

inv = libaarhusxyz.XYZ(file_inv)  # inversion models, one row per sounding
syn = libaarhusxyz.XYZ(file_syn)  # AarhusInv response, one row per sounding

# Resistivity models and flight height; all soundings share one depth grid
rho = inv.layer_data['rho'].values
thickness = np.diff(inv.layer_data['dep_top'].values[0])
tx_height = inv.flightlines['altitude_[m]'].values
n_soundings = len(rho)
print('%d soundings, flight height %.1f-%.1f m' % (n_soundings, tx_height.min(), tx_height.max()))

# Gate times of the forward models (one moment)
system = ig.gex_to_em_system(file_gex)
t_gate = system['moments'][0]['gate_centre']

# %%
# Put the AarhusInv response on the same gates. Workbench removes some gates
# (mostly early ones), so those data are NaN.
t_syn = np.array(syn.model_info['gate times (s)'])
d_syn = syn.layer_data['data'].values
dummy = syn.model_info['dummy']
row = {(l, r): i for i, (l, r) in enumerate(zip(
    syn.flightlines['line_no'], syn.flightlines['record']))}

D_aarhusinv = np.full((n_soundings, len(t_gate)), np.nan)
for j in range(n_soundings):
    d = d_syn[row[(inv.flightlines['line_no'][j], inv.flightlines['record'][j])]]
    for t, value in zip(t_syn[d != dummy], d[d != dummy]):
        k = np.argmin(np.abs(t_gate - t))
        assert np.isclose(t_gate[k], t, rtol=1e-3, atol=0.5e-6), 'gate time not in the GEX'
        D_aarhusinv[j, k] = value

# Only test the gates that AarhusInv has for some sounding
i_test = np.where(~np.all(np.isnan(D_aarhusinv), axis=0))[0]

print('%d soundings, %d gates tested, %d AarhusInv data' %
      (n_soundings, len(i_test), np.sum(~np.isnan(D_aarhusinv))))

# %%
# 3. Forward the models
# ---------------------
#
# The wall time of each forward model is recorded. It includes the setup
# (e.g. reading the GEX file, and for anemone and SimPEG one setup per
# flight height), which counts for much with only a few soundings. See the
# run time example (integrate_forward_backends_runtime.py) for timing on many
# prior models.
D = {}
wall_time = {}
for name, kwargs in forward_models.items():
    t0 = time.time()
    D[name] = ig.forward_em(rho, thickness, file_gex=file_gex, tx_height=tx_height, **kwargs)
    wall_time[name] = time.time() - t0
    print('%-56s %6.1f s, %6.1f ms per sounding' %
          (name, wall_time[name], 1000 * wall_time[name] / n_soundings))

# Relative error to AarhusInv, (d - d_aarhusinv) / d_aarhusinv, in percent
err = {name: 100 * (D[name] - D_aarhusinv) / D_aarhusinv for name in D}

# %%
# 4. Overall error
# ----------------
#
# Statistics over all gates of all soundings. ``bias`` is the median of the
# signed error; the other columns use the absolute error.
#
# All forward models agree with AarhusInv to about 1 % (median); anemone with
# boxcar gates agrees best. The largest errors are at the first gate (0.9 us),
# right after the turn-off. Two settings matter for this system:
#
# * the previous pulse: without it, anemone (and SimPEG, which models one
#   pulse) is off by 2-9 % at the gates after about 0.3 ms, see the per-gate
#   table below;
# * the primary field: the GEX sets ``PrimaryFieldDampingFactor=1e-6``, which
#   AarhusInv and anemone apply. Without it, anemone's early gates would be
#   off by up to a few thousand percent.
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
table_gate = pd.DataFrame({'time [us]': 1e6 * t_gate[i_test]})
for name, e in err.items():
    table_gate[name] = np.nanmedian(np.abs(e[:, i_test]), axis=0)
table_gate = table_gate.round(2)
print(table_gate.to_string(index=False))

if hardcopy:
    table_overall.to_csv('DIAMOND_forward_test_overall.csv')
    table_gate.to_csv('DIAMOND_forward_test_gate.csv', index=False)

# %%
# 6. Figures
# ----------
#
# Left: the response of one sounding, with AarhusInv as black dots.
# Middle: the error of every gate against gate time; the line is the median
# per gate. The axis is clipped at +-5 %. Right: the distribution of the error.
fig, axs = plt.subplots(1, 3, figsize=(17, 5))

j = np.argmax(np.sum(~np.isnan(D_aarhusinv), axis=1))  # sounding with most AarhusInv data
for c, name in enumerate(D):
    axs[0].loglog(t_gate[i_test], D[name][j, i_test], '-', color='C%d' % c, label=name)
axs[0].loglog(t_gate, D_aarhusinv[j], 'ok', ms=4, label='AarhusInv')
axs[0].set_xlabel('Time [s]')
axs[0].set_ylabel('dB/dt [V/Am$^4$]')
axs[0].set_title('Sounding %d, height %.1f m' % (j + 1, tx_height[j]))
axs[0].legend(fontsize=8)

for c, (name, e) in enumerate(err.items()):
    t = np.repeat(t_gate[i_test][None, :], n_soundings, axis=0)
    axs[1].semilogx(t, e[:, i_test], '.', ms=2, color='C%d' % c)
    axs[1].semilogx(t_gate[i_test], np.nanmedian(e[:, i_test], axis=0), '-', color='C%d' % c,
                    label=name)
axs[1].axhline(0, color='k', lw=0.6)
axs[1].set_ylim(-5, 5)
axs[1].set_xlabel('Time [s]')
axs[1].set_ylabel('Error relative to AarhusInv [%]')
axs[1].set_title('Error per gate')
axs[1].legend(fontsize=8)

bins = np.linspace(-4, 4, 81)
for c, (name, e) in enumerate(err.items()):
    axs[2].hist(e[~np.isnan(e)], bins=bins, histtype='step', lw=1.5, color='C%d' % c, label=name)
axs[2].axvline(0, color='k', lw=0.6)
axs[2].set_xlabel('Error relative to AarhusInv [%]')
axs[2].set_ylabel('Number of data')
axs[2].set_title('%d soundings' % n_soundings)
axs[2].legend(fontsize=8)

for ax in axs:
    ax.grid(True, which='both', alpha=0.3)
fig.suptitle('Diamond: forward models compared to AarhusInv')
fig.tight_layout()
if hardcopy:
    fig.savefig('DIAMOND_forward_test.png', dpi=140)
plt.show()

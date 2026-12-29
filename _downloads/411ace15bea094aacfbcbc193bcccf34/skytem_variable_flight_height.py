"""
Variable flight height: anemone, GA-AEM and SimPEG
==================================================

An airborne EM system flies at a different height above ground at every
sounding, and the flight height has a large effect on the early gates. This
example compares how the forward models in INTEGRATE handle a varying flight
height, using AarhusInv (the forward code of HGG Workbench) as reference.

The SKYTEM_REF case holds 20 SkyTEM soundings from a Workbench inversion,
chosen to cover flight heights from 26 to 92 m: the inversion models, the
inverted flight height of each sounding, and the AarhusInv response
(anonymized: the soundings are in random order on one fictitious line).

The example shows

* the error of each forward model when it gets each sounding's height,
* the shortcuts that anemone and SimPEG take to save time with many
  different heights (height bins, and for anemone height rescaling), and
* how large the error is when the height is wrong: rounded to 1 m, 1 m off,
  or one height for all soundings.

See skytem_forward_test.py for the error gate by gate.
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
# anemone and SimPEG make one setup per flight height (about 1-8 s for
# anemone), so with many heights they round the height to bins of
# ``altitude_bin_width`` (default 1 m) and make one setup per bin.
# ``altitude_bin_width=0`` uses each exact height.
#
# anemone is run both ways with respect to ``rescale_height``:
#
# * ``rescale_height=False`` (default): one setup per height (or height bin).
# * ``rescale_height=True``: a single setup, at the lowest height, rescaled
#   to each sounding's height. Much faster. Its accuracy depends on the
#   lowest height: for airborne heights it matches exact heights (section 7).
#   ``rescale_check=True`` checks it against exact setups at three heights.
#
# GA-AEM always uses the exact height.
#
# anemone is used with ``gate_integration='boxcar'``, which averages dB/dt
# over each gate as the other forward models do.
anemone = dict(method='anemone', gate_integration='boxcar')
forward_models = {'anemone, exact height': dict(anemone, rescale_height=False,
                                                altitude_bin_width=0),
                  'anemone, 1 m bins':     dict(anemone, rescale_height=False,
                                                altitude_bin_width=1),
                  'anemone, rescale_height=True': dict(anemone, rescale_height=True),
                  'ga-aem':                dict(method='ga-aem'),
                  'simpeg, exact height':  dict(method='simpeg', altitude_bin_width=0),
                  'simpeg, 1 m bins':      dict(method='simpeg', altitude_bin_width=1)}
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
# 2. Load the models, the flight heights and the AarhusInv response
# -----------------------------------------------------------------
case = 'SKYTEM_REF'
file_gex = 'SKYTEM_REF.gex'
file_inv = 'SKYTEM_REF_inv.xyz'
file_syn = 'SKYTEM_REF_syn.xyz'
ig.get_case_data(case=case)

inv = libaarhusxyz.XYZ(file_inv)  # inversion models, one row per sounding
syn = libaarhusxyz.XYZ(file_syn)  # AarhusInv response, one row per sounding and moment

rho = inv.layer_data['rho'].values
thickness = np.diff(inv.layer_data['dep_top'].values[0])
tx_height = inv.flightlines['altitude_[m]'].values  # inverted flight height [m]
n_soundings = len(rho)
print('%d soundings, flight height %.1f-%.1f m' % (n_soundings, tx_height.min(), tx_height.max()))

# Gate times of the forward models: [LM gates | HM gates]
system = ig.gex_to_em_system(file_gex)
t_lm = system['moments'][0]['gate_centre']
t_hm = system['moments'][1]['gate_centre']
t_gate = np.r_[t_lm, t_hm]
i_lm = np.arange(len(t_lm))
i_hm = len(t_lm) + np.arange(len(t_hm))

# %%
# Put the AarhusInv response on the same gates. The XYZ files list the gate
# times without the ``GateTimeShift`` of the GEX file (0.3 us for LM), so a
# gate time may differ by up to 0.5 us. Gates removed in Workbench are NaN.
t_syn = np.array(syn.model_info['gate times (s)'])
d_syn = syn.layer_data['data'].values
dummy = syn.model_info['dummy']
row = {(l, r, s): i for i, (l, r, s) in enumerate(zip(
    syn.flightlines['line_no'], syn.flightlines['record'], syn.flightlines['segments']))}

D_aarhusinv = np.full((n_soundings, len(t_gate)), np.nan)
for j in range(n_soundings):
    line, record = inv.flightlines['line_no'][j], inv.flightlines['record'][j]
    for segment, i_gates in ((1, i_lm), (2, i_hm)):  # segment 1 = LM, 2 = HM
        if (line, record, segment) not in row:
            continue
        d = d_syn[row[(line, record, segment)]]
        for t, value in zip(t_syn[d != dummy], d[d != dummy]):
            k = i_gates[np.argmin(np.abs(t_gate[i_gates] - t))]
            assert np.isclose(t_gate[k], t, rtol=1e-3, atol=0.5e-6), 'gate time not in the GEX'
            D_aarhusinv[j, k] = value

# The first LM gate (10 us, just after the LM turn-off) is left out: there
# every forward model is off by about 4-5 %, which would hide the effect of the
# flight height (see skytem_forward_test.py).
D_aarhusinv[:, i_lm[0]] = np.nan


def error(D):
    """Error relative to AarhusInv [%], and its median |.| per sounding."""
    e = 100 * (D - D_aarhusinv) / D_aarhusinv
    return e, np.nanmedian(np.abs(e), axis=1)


# %%
# 3. Forward with each sounding's flight height
# ---------------------------------------------
D = {}
wall_time = {}
for name, kwargs in forward_models.items():
    t0 = time.time()
    D[name] = ig.forward_em(rho, thickness, file_gex=file_gex, tx_height=tx_height, **kwargs)
    wall_time[name] = time.time() - t0
    print('%-22s %6.1f s, %6.1f ms per sounding' %
          (name, wall_time[name], 1000 * wall_time[name] / n_soundings))

# %%
# 4. What if the flight height is wrong?
# --------------------------------------
#
# GA-AEM (fast, exact height) is run again with a wrong flight height:
#
# * rounded to 1 m, which is what 1 m height bins do,
# * 1 m too high, e.g. an altimeter error, and
# * one height for all soundings (the mean), i.e. the height ignored.
wrong_height = {'height rounded to 1 m': np.round(tx_height),
                'height +1 m': tx_height + 1,
                'mean height (%.0f m)' % np.mean(tx_height): np.full(n_soundings, np.mean(tx_height))}
D_wrong = {}
if 'ga-aem' in D:
    for name, h in wrong_height.items():
        D_wrong[name] = ig.forward_em(rho, thickness, file_gex=file_gex, method='ga-aem', tx_height=h)

# %%
# 5. Error against flight height
# ------------------------------
#
# Overall statistics over all gates of all soundings, then the median
# absolute error of each sounding, sorted by flight height.
#
# With each sounding's exact height, the forward models agree with AarhusInv
# about equally well at all heights. Rounding the height to 1 m bins about
# doubles the error, as rounding does for GA-AEM. anemone with
# ``rescale_height=True`` has the same error as with exact heights, in a
# fraction of the time (section 7 compares the two directly). A 1 m height
# error, or
# ignoring the height, gives a much larger error than any of the forward
# models.
rows = []
for name, d in list(D.items()) + list(D_wrong.items()):
    e = error(d)[0]
    e = e[~np.isnan(e)]
    rows.append({'forward model': name,
                 'bias [%]': np.median(e),
                 'median |err| [%]': np.median(np.abs(e)),
                 '90th pct |err| [%]': np.percentile(np.abs(e), 90),
                 'max |err| [%]': np.max(np.abs(e)),
                 'wall time [s]': wall_time.get(name, np.nan)})
table_overall = pd.DataFrame(rows).set_index('forward model').round(2)
print(table_overall.to_string())

i_sort = np.argsort(tx_height)
table_height = pd.DataFrame({'height [m]': tx_height[i_sort]})
for name, d in list(D.items()) + list(D_wrong.items()):
    table_height[name] = error(d)[1][i_sort]
table_height = table_height.round(2)
print(table_height.to_string(index=False))

if hardcopy:
    table_overall.to_csv('SKYTEM_flight_height_overall.csv')
    table_height.to_csv('SKYTEM_flight_height_per_sounding.csv', index=False)

# %%
# 6. Figures
# ----------
#
# Left: the response at the lowest and the highest flight height, with
# AarhusInv as black dots; dashed: GA-AEM at the mean height.
# Middle: median absolute error of each sounding against its flight height,
# for each forward model. Right: the same for GA-AEM with a wrong height.
fig, axs = plt.subplots(1, 3, figsize=(17, 5))

name_ref = 'ga-aem' if 'ga-aem' in D else list(D)[0]
name_mean = list(wrong_height)[-1]
for c, j in enumerate((i_sort[0], i_sort[-1])):
    for i_gates in (i_lm, i_hm):
        label = '%s, %.0f m' % (name_ref, tx_height[j]) if i_gates is i_lm else None
        axs[0].loglog(t_gate[i_gates], D[name_ref][j, i_gates], '-', color='C%d' % c, label=label)
        if name_mean in D_wrong:
            label = '%s, %s' % (name_ref, name_mean) if (i_gates is i_lm and c == 0) else None
            axs[0].loglog(t_gate[i_gates], D_wrong[name_mean][j, i_gates], '--', color='C%d' % c,
                          label=label)
    axs[0].loglog(t_gate, D_aarhusinv[j], 'ok', ms=3, label='AarhusInv' if c == 0 else None)
axs[0].set_xlabel('Time [s]')
axs[0].set_ylabel('dB/dt [V/Am$^4$]')
axs[0].set_title('Lowest and highest sounding')
axs[0].legend(fontsize=8)

markers = 'osD^vx'
for c, name in enumerate(D):
    axs[1].plot(tx_height, error(D[name])[1], markers[c % len(markers)], ms=5, mfc='none',
                color='C%d' % c, label='%s (%.0f s)' % (name, wall_time[name]))
axs[1].set_xlabel('Flight height [m]')
axs[1].set_ylabel('Median |error| relative to AarhusInv [%]')
axs[1].set_title('Forward models, height of each sounding')
axs[1].legend(fontsize=8)

if 'ga-aem' in D:
    axs[2].semilogy(tx_height[i_sort], error(D['ga-aem'])[1][i_sort], '-o', ms=4, color='k',
                    label='ga-aem, exact height')
for c, (name, d) in enumerate(D_wrong.items()):
    axs[2].semilogy(tx_height[i_sort], error(d)[1][i_sort], '-o', ms=4, color='C%d' % (c + 6),
                    label='ga-aem, %s' % name)
axs[2].set_xlabel('Flight height [m]')
axs[2].set_ylabel('Median |error| relative to AarhusInv [%]')
axs[2].set_title('Wrong flight height')
axs[2].legend(fontsize=8)

for ax in axs:
    ax.grid(True, which='both', alpha=0.3)
fig.suptitle('SkyTEM, variable flight height: forward models compared to AarhusInv')
fig.tight_layout()
if hardcopy:
    fig.savefig('SKYTEM_flight_height.png', dpi=140)
plt.show()


# %%
# 7. ``rescale_height=True`` against exact heights
# ------------------------------------------------
#
# The comparison with AarhusInv above cannot show a small rescaling error:
# every anemone run already differs from AarhusInv by about 0.5 %. Here
# ``rescale_height=True`` is compared directly with anemone using each
# sounding's exact height (``rescale_height=False``), on all gates. The single
# setup is made at the lowest height, so a rescaling error would grow with
# the height above the lowest sounding, ``dh``.
#
# It does not. The difference is at most a few thousandths of a percent and
# is as large at ``dh = 0``, where nothing is rescaled, as at ``dh = 67 m``. It
# comes from anemone's kernel pruning (``tolerance``): the rescaled run builds
# its single setup with a 10 times smaller tolerance, so it keeps more kernel
# terms than the exact-height runs. Rescaling itself adds no visible error.
#
# This holds when the lowest height is airborne (here 26 m). With the lowest
# height at the ground (0 m), rescaling is off by up to about 1 % of the peak
# 5-10 m above it (tTEM system file); ``rescale_check=True`` warns in that
# case.
name_exact, name_rescaled = 'anemone, exact height', 'anemone, rescale_height=True'
if name_exact in D and name_rescaled in D:
    rel = 100 * np.abs(D[name_rescaled] - D[name_exact]) / np.abs(D[name_exact])
    dh = tx_height - tx_height.min()
    table_rescale = pd.DataFrame({'height [m]': tx_height,
                                  'dh [m]': dh,
                                  'median |diff| [%]': np.median(rel, axis=1),
                                  'max |diff| [%]': np.max(rel, axis=1)}).iloc[i_sort]
    print(table_rescale.to_string(index=False, formatters={
        'height [m]': '{:.1f}'.format, 'dh [m]': '{:.1f}'.format,
        'median |diff| [%]': '{:.1e}'.format, 'max |diff| [%]': '{:.1e}'.format}))
    print('rescale_height=True vs exact height, all soundings and gates: '
          'median |diff| %.2e %%, max |diff| %.2e %%' % (np.median(rel), np.max(rel)))
    if hardcopy:
        table_rescale.to_csv('SKYTEM_flight_height_rescale.csv', index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(dh[i_sort], np.max(rel, axis=1)[i_sort], '-o', ms=4, label='max over gates')
    ax.semilogy(dh[i_sort], np.median(rel, axis=1)[i_sort], '-s', ms=4, label='median over gates')
    ax.set_xlabel('Height above the lowest sounding, dh [m]')
    ax.set_ylabel('|rescaled - exact| / |exact| [%]')
    ax.set_title('anemone: rescale_height=True vs exact height')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if hardcopy:
        fig.savefig('SKYTEM_flight_height_rescale.png', dpi=140)
    plt.show()

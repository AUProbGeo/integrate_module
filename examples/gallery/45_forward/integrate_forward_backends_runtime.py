"""
Run time of the EM forward models
=================================

This example computes prior EM data for the same set of prior models with
each of the available EM forward backends, and compares them:

* ``ga-aem`` (CPU)
* ``simpeg`` (CPU)
* ``anemone`` (CPU and CUDA GPU)

It prints the run time for each backend and plots the forward response of
the first 9 prior realizations, with all backends overlaid in each panel.

Backends that are not installed, and CUDA if there is no GPU, are skipped.
"""
# %%
import integrate as ig
import time

# %%
case = 'DAUGAARD'
files = ig.get_case_data(case=case, showInfo=2)
f_data_h5 = files[0]
file_gex= files[1]

print("Using data file: %s" % f_data_h5)
print("Using GEX file: %s" % file_gex)


# %%
# Select how many prior model realizations (N) should be generated
N=2_000_000
#N=1_000_000
N=10_000

f_prior_h5 = ig.prior_model_layered(N=N,lay_dist='uniform', NLAY_min=8, NLAY_max=8, RHO_min=1, RHO_max=3000, f_prior_h5='PRIOR_N%d.h5' % N, 
                                    showInfo=0)
#print('%s is used to hold prior realizations' % (f_prior_h5))

# %% FORWARD - PRIOR DATA
# prior data

method = ['ga-aem','simpeg','anemone','anemone']
device = ['cpu','cpu','cpu','cuda']

def available(m, d):
    if not ig.em_forward_available(m):
        return False
    if d == 'cuda':
        import torch
        return torch.cuda.is_available()
    return True

# A missing backend would otherwise be replaced by another one, with only a warning
use = [available(m, d) for m, d in zip(method, device)]
for m, d, u in zip(method, device, use):
    if not u:
        print('%s (%s) is not available: skipped' % (m, d))
method = [m for m, u in zip(method, use) if u]
device = [d for d, u in zip(device, use) if u]

t_run = []
D_all = []

for i in range(len(method)):
    t0=time.time()
    # Each backend writes its own data set, /D1, /D2, ..., to the prior file
    # (force_replace so a re-run never reads data left over from an earlier run)
    f_prior_data_h5 = ig.prior_data_em(f_prior_h5, file_gex, doMakePriorCopy=False, id=i+1,
                                        method=method[i], device=device[i],
                                        force_replace=True, showInfo=1)
#    f_prior_data_h5 = ig.prior_data_em(f_prior_h5, file_gex, doMakePriorCopy=True, 
#                                       f_prior_data_h5='PRIOR_DATA_N%d.h5_%s_%s' % (N, method[i],device[i]), 
#                                       method=method[i], device=device[i], showInfo=0)
    D = ig.load_prior_data(f_prior_data_h5, id_use=[i+1], showInfo=0)[0][0]
    D_all.append(D)
    t_run.append(time.time()-t0)

# %% TIMING
print('\nForward timing, N=%d' % N)
print('%-10s %-6s %10s %14s' % ('method', 'device', 'time [s]', 'ms/sounding'))
for i in range(len(method)):
    print('%-10s %-6s %10.1f %14.3f' % (method[i], device[i], t_run[i], 1000*t_run[i]/N))

# %% COMPARE FORWARD RESPONSES (first 9 soundings)

import matplotlib.pyplot as plt
import numpy as np

# The responses nearly coincide, so the first backend is drawn thickest and each
# following one thinner on top of it, keeping all of them visible.
lw = np.linspace(4, 1, len(method))
ls = ['-', '-', '-', '-']
fig, axs = plt.subplots(3, 3, figsize=(12, 10), sharex=True)
for k, ax in enumerate(axs.flat):
    for i in range(len(method)):
        ax.semilogy(np.abs(D_all[i][k]), linestyle=ls[i % len(ls)], linewidth=lw[i],
                    label='%s (%s)' % (method[i], device[i]))
    ax.set_title('Prior data #%d' % k)
    ax.grid(True, which='both', alpha=0.3)
for ax in axs[-1, :]:
    ax.set_xlabel('Gate index')
for ax in axs[:, 0]:
    ax.set_ylabel('|d|')
axs.flat[0].legend(fontsize=8)
fig.suptitle('Forward response comparison, N=%d' % N)
fig.tight_layout()
plt.savefig('tiny_forward_compare_N%d.png' % N)
plt.show()

# %%
# Relative difference to ga-aem (or the first backend, if ga-aem is not
# available), (d - d_ref) / d_ref, for the same 9 prior realizations.
i_ref = method.index('ga-aem') if 'ga-aem' in method else 0
fig, axs = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)
for k, ax in enumerate(axs.flat):
    d_ref = D_all[i_ref][k]
    for i in range(len(method)):
        if i == i_ref:
            continue
        ax.plot(100 * (D_all[i][k] - d_ref) / d_ref, linestyle=ls[i % len(ls)],
                linewidth=lw[i], color='C%d' % i,
                label='%s (%s)' % (method[i], device[i]))
    ax.axhline(0, color='C%d' % i_ref, lw=1)
    ax.set_title('Prior data #%d' % k)
    ax.grid(True, alpha=0.3)
for ax in axs[-1, :]:
    ax.set_xlabel('Gate index')
for ax in axs[:, 0]:
    ax.set_ylabel('Difference to %s [%%]' % method[i_ref])
axs.flat[0].legend(fontsize=8)
fig.suptitle('Relative difference to %s, N=%d' % (method[i_ref], N))
fig.tight_layout()
plt.savefig('tiny_forward_compare_diff_N%d.png' % N)
plt.show()

"""
Getting started with INTEGRATE - lithological prior
===================================================

The same workflow as "Getting started with INTEGRATE", but with a prior
built from lithologies instead of resistivities: layers of meltwater sand and
clay till over Paleogene clay. The resistivity of each layer is drawn from the
lithology-resistivity relations of the Danish resistivity atlas
(Barfod et al., 2016).

The workflow follows these main steps:

0. Load electromagnetic data (DAUGAARD.h5)
1a. Set up a lithological prior model with ``ig.prior_model_layered_lithology``
1b. Update the prior model with forward-modeled data
2. Perform probabilistic inversion using integrate_rejection, creating POST_LITH.h5
3. Plot and analyze the results, both resistivity and lithology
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
#os.environ["EM_FORWARD_METHOD"] = "gaaem"
#os.environ["EM_FORWARD_METHOD"] = "simpeg"
#os.environ["EM_FORWARD_METHOD"] = "anemone"
#os.environ["EM_FORWARD_DEVICE"] = "cuda"
#os.environ["REJECTION_BACKEND"] = "jax"

import integrate as ig
hardcopy = True
import matplotlib.pyplot as plt
import numpy as np

# %% [markdown]
# 0\. Get TTEM data
# -----------------
#
# The code below downloads the file DAUGAARD_AVG.h5 that contains
# TTEM (time-domain electromagnetic) soundings from Daugaard, Denmark,
# and the GEX file with the TTEM system configuration.

# %%
case = 'DAUGAARD'
files = ig.get_case_data(case=case, showInfo=2)
f_data_h5 = files[0]
file_gex = ig.get_gex_file_from_data(f_data_h5)

print(f"Using data file: {f_data_h5}")
print(f"Using GEX file: {file_gex}")

# update name, label, unit
ig.data_set(f_data_h5, id=1, name='dBdT', label='dB/dt', unit='V/Am^4')

# %%
ig.plot_geometry(f_data_h5, pl='ELEVATION')

# %% [markdown]
# Use all soundings in the inversion, and define a profile line for plotting.

# %%
X, Y, LINE, ELEVATION = ig.get_geometry(f_data_h5)
Xl = np.array([544000, 543550])
Yl = np.array([6174500, 6176500])
buffer = 10.0
i_line, distances, segment_ids = ig.find_points_along_line_segments(
    X, Y, Xl, Yl, tolerance=buffer
)
i_use = np.arange(len(X))

# %% [markdown]
# 1\. Set up the prior model ($\rho(\mathbf{m},\mathbf{d})$)
# ----------------------------------------------------------
#
# **1a. Generate prior model parameters**
#
# ``ig.prior_model_layered_lithology`` describes the prior as lithological
# units, and generates the realizations with
# `geoprior1d <https://github.com/GEUSjesper/geoprior1d>`_.
#
# Two options control the prior:
#
# - ``lith_prior`` selects the stratigraphy: 'sand_clay',
#   'sand_clay_paleogene', 'sand_clay_chalk' or 'sand_clay_paleogene_chalk'.
#   Daugaard lies in eastern Jutland, where Paleogene clay is found below the
#   Quaternary deposits, so we use 'sand_clay_paleogene': 2-6 layers of
#   meltwater sand and clay till over Paleogene clay.
# - ``res_model`` selects the lithology-resistivity relation. The
#   'barfod2016*' relations are taken from the Danish resistivity atlas
#   (Barfod et al., 2016); here the one for eastern Jutland, with wider sand.
#
# The relations can be listed with ``ig.lithology_resistivity_models()``.
#
# The sand relation from Barfod et al. (2016), Fig. 8b (median 90 Ohm-m,
# factor 4.9, i.e. about 31-260 Ohm-m within two standard deviations) is
# narrow. Cell medians of sand range from ~35 to ~500 Ohm-m across Denmark, and
# TEM is not very sensitive to resistive layers. We therefore let sand be
# higher and more variable: median 150 Ohm-m and factor 10 (about 32-700
# Ohm-m within two standard deviations). A dict with the key ``'base'``
# changes single lithologies of a built-in relation:
#
# The depth to the top of the Paleogene clay is the thickness of the sand/clay
# unit above it, drawn uniformly between ``THK_top_min`` and ``THK_top_max``.
# With ``THK_top_max=z_max`` the top of the Paleogene clay can lie anywhere from
# 10 m down to the base of the model. With ``THK_top_max > z_max``, some
# realizations have no Paleogene clay within the model.

# %%
res_model = {'base': 'barfod2016_east_jutland', 'meltwater_sand': (150, 10)}
ig.lithology_resistivity_models(res_model)

# %% [markdown]
# This creates N realizations of 4 types of model parameters:
#
# - ``PRIOR:/M1``: 1D resistivity values in 1m thick layers down to 90m depth
# - ``PRIOR:/M2``: 1D lithology (discrete) in 1m thick layers down to 90m depth
# - ``PRIOR:/M3``: depth to the water table (0: no water table is modelled)
# - ``PRIOR:/M4``: the number of layers in each model realization
#
# The prior is also written to an Excel file (same name as the prior file, with
# extension .xlsx) that can be opened and edited in the GeoPrior1D app.

# %%
# Select how many prior model realizations (N) should be generated
N=3_000_000 
#N=100_000
z_max = 90  # depth of the model [m]

f_prior_h5 = ig.prior_model_layered_lithology(N=N, z_max=z_max,
                                              lith_prior='sand_clay_paleogene',
                                              res_model=res_model,
                                              NLAY_min=2, NLAY_max=6,
                                              THK_top_min=10, THK_top_max=z_max,
                                              f_prior_h5=f'PRIOR_LITH_N{N}.h5',
                                              showInfo=1)

# %%
# Plot summary statistics of the prior model for quality control of the prior choice
ig.plot_prior_stats(f_prior_h5, hardcopy=hardcopy)

# %% [markdown]
# **1b. Generate corresponding prior data**
#
# For each prior model realization, compute the electromagnetic response
# from the resistivity model ``/M1``.

# %%
f_prior_data_h5 = f'{f_prior_h5[:-3]}_{file_gex[:-4]}_Nh280_Nf12.h5' # type: ignore
if not os.path.exists(f_prior_data_h5):
    f_prior_data_h5 = ig.prior_data_em(f_prior_h5, file_gex, doMakePriorCopy=True, f_prior_data_h5=f_prior_data_h5)
else:
    print(f'Using existing prior data file: {f_prior_data_h5}')

# %% [markdown]
# Compare the prior data to the observed data before inversion.
# The observed data (red) should fall within the range of the prior data.

# %%
ig.plot_data_prior(f_prior_data_h5,f_data_h5,nr=1000,hardcopy=hardcopy)

# %% [markdown]
# 2\. Sample the posterior distribution $\sigma(\mathbf{m})$
# ----------------------------------------------------------

# %%
f_post_h5 = ig.integrate_rejection(f_prior_data_h5, # type: ignore
                                   f_data_h5,
                                   f_post_h5 = 'POST_LITH.h5',
                                   N_use = N,
                                   autoT = 1,
                                   T_base = 1,
                                   showInfo=0,
                                   ip_range=i_use)

# %% [markdown]
# 3\. Plot statistics from the posterior $\sigma(\mathbf{m})$
# -----------------------------------------------------------
#
# **Compare prior and posterior data**

# %%
ig.plot_data_prior_post(f_post_h5, i_plot=100,hardcopy=hardcopy)
ig.plot_data_prior_post(f_post_h5, i_plot=i_line[0],hardcopy=hardcopy)

# %% [markdown]
# **Evidence and annealing temperature**

# %%
ig.plot_T_EV(f_post_h5, pl='T',hardcopy=hardcopy)
ig.plot_T_EV(f_post_h5, pl='EV',hardcopy=hardcopy)
ig.plot_T_EV(f_post_h5, pl='CHI2',hardcopy=hardcopy)

# %% [markdown]
# **Posterior models at one sounding**
#
# The posterior of resistivity (M1) and of lithology (M2) at one sounding.

# %%
ig.plot_post_stats(f_post_h5, i_plot=i_line[0], im=1, hardcopy=hardcopy)
ig.plot_post_stats(f_post_h5, i_plot=i_line[0], im=2, hardcopy=hardcopy)

# %% [markdown]
# **Resistivity profiles**

# %%
ig.plot_profile(f_post_h5, im=1, key='HarmonicMean', hardcopy=hardcopy)
ig.plot_profile(f_post_h5, ii=i_line, im=1, hardcopy=hardcopy, xaxis='x', gap_threshold=10)

# %% [markdown]
# **Lithology profiles**
#
# The most probable lithology (mode) and its entropy along the profile line.
# The colors are faded where the entropy is large, i.e. where the lithology
# is poorly resolved. The last plot shows the probability of clay till.

# %%
ig.plot_profile(f_post_h5, ii=i_line, im=2, hardcopy=hardcopy, xaxis='x', gap_threshold=10)
ig.plot_profile(f_post_h5, ii=i_line, im=2, hardcopy=hardcopy, xaxis='x', gap_threshold=10,
                alpha=0.95, entropy_min=0.1, entropy_max=1.0, txt='alpha')
ig.plot_profile(f_post_h5, ii=i_line, im=2, hardcopy=hardcopy, xaxis='x', gap_threshold=10,
                panels=['prob', 'entropy'], prob_class=2)

# %% [markdown]
# Plot a random realization of lithology, from the posterior and from the prior.

# %%
ig.plot_profile(f_post_h5, ii=i_line, im=2, hardcopy=hardcopy,
                xaxis='x', gap_threshold=5, panels=['realization'],
                seed=0, title='Posterior realization', f_png='post_lith_0.png')
ig.plot_profile(f_post_h5, ii=i_line, im=2, hardcopy=hardcopy,
                xaxis='x', gap_threshold=5, panels=['realization'],
                seed=0, plot_prior=True, title='Prior realization', f_png='prior_lith_0.png')

# %% [markdown]
# **Plot 2D spatial features**
#
# Median resistivity and the most probable lithology at different elevations,
# and the number of layers.

# %%
for ele in [40, 20, 0, -20]:
    ig.plot_feature_2d(f_post_h5, im=1, elevation=ele, key='Median', uselog=1, clim=[1,2000], s=2, hardcopy=hardcopy)
    plt.show()
    ig.plot_feature_2d(f_post_h5, im=2, elevation=ele, key='Mode', s=2, hardcopy=hardcopy)
    plt.show()

# %%
# Number of layers (M4)
ig.plot_feature_2d(f_post_h5, im=4, iz=0, key='Median', uselog=0, clim=[1,8], cmap='jet', s=2, hardcopy=hardcopy)
plt.show()

# %% [markdown]
# Export results to CSV format
# ----------------------------

# %%
f_csv, f_point_csv = ig.post_to_csv(f_post_h5)

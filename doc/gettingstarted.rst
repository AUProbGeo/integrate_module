===============
Getting started
===============

The runnable version of this tutorial is the :doc:`getting started example <auto_examples/10_getting_started/integrate_getting_started>`.

.. code-block:: python

    import integrate as ig
    import matplotlib.pyplot as plt

1. Download and inspect TTEM data
=================================

Download the Daugaard TTEM dataset (``DAUGAARD_AVG.h5``, the case study in
[HANSEN2027]_) and its GEX system file via :func:`integrate.integrate_io.get_case_data`,
then plot geometry and observed data:

.. code-block:: python

    files = ig.get_case_data(case='DAUGAARD', showInfo=2)
    f_data_h5 = files[0]
    file_gex = ig.get_gex_file_from_data(f_data_h5)

    ig.plot_geometry(f_data_h5, pl='LINE')
    ig.plot_geometry(f_data_h5, pl='ELEVATION')
    ig.plot_data(f_data_h5, hardcopy=True)

2. Generate a prior model
=========================

Generate ``N`` realizations of a layered resistivity prior (writes ``/M1``–``/M3``
into ``PRIOR.h5``; see :doc:`prior` for all five prior generators) and inspect
summary statistics:

.. code-block:: python

    N = 100000
    f_prior_h5 = ig.prior_model_layered(
        N=N, lay_dist='chi2', NLAY_deg=4,
        RHO_min=1, RHO_max=3000, f_prior_h5='PRIOR.h5',
    )
    ig.plot_prior_stats(f_prior_h5, hardcopy=True)

3. Compute prior data (EM forward modelling)
============================================

Forward-model the prior realizations with :func:`integrate.integrate.prior_data_em`
(uses the default installed backend, ``anemone``; see :doc:`prior_data`) and
check that the observed data fall inside the prior data cloud:

.. code-block:: python

    f_prior_data_h5 = ig.prior_data_em(f_prior_h5, file_gex, doMakePriorCopy=False)
    ig.plot_data_prior(f_prior_data_h5, f_data_h5, nr=1000, hardcopy=True)

4. Sample the posterior
=======================

Run localized rejection sampling (see :doc:`rejection` for options such as
per-data-type ``autoT``/``T_base``, and for when the GPU is used):

.. code-block:: python

    f_post_h5 = ig.integrate_rejection(
        f_prior_data_h5, f_data_h5,
        f_post_h5='POST.h5',
        N_use=N, autoT=1, T_base=1, showInfo=1,
    )

5. Plot posterior results and export
====================================

See :doc:`plotting` for all plot functions and their options.

.. code-block:: python

    # Prior (beige), posterior (black), and observed (red) data at two soundings
    ig.plot_data_prior_post(f_post_h5, i_plot=100, hardcopy=True)
    ig.plot_data_prior_post(f_post_h5, i_plot=0, hardcopy=True)

    # Annealing temperature and log-evidence
    ig.plot_T_EV(f_post_h5, pl='T', hardcopy=True)
    ig.plot_T_EV(f_post_h5, pl='EV', hardcopy=True)

    # Profile of posterior statistics, and single-realization profiles
    ig.plot_profile(f_post_h5, i1=1, i2=2000, im=1, hardcopy=True)
    ig.plot_profile(f_post_h5, i1=1, i2=2000, im=1, panels=['realization'], seed=1)
    ig.plot_profile(f_post_h5, i1=1, i2=2000, im=1, panels=['realization'], seed=1, plot_prior=True)

    # 2D maps: median resistivity at layers 5, 30, 50, and median number of layers (/M3)
    for iz in [5, 30, 50]:
        ig.plot_feature_2d(f_post_h5, im=1, iz=iz, key='Median', uselog=1, cmap='jet', s=10, hardcopy=True)
        plt.show()
    ig.plot_feature_2d(f_post_h5, im=3, iz=0, key='Median', title='Number of layers',
                       uselog=0, clim=[1, 6], cmap='jet', s=12, hardcopy=True)
    plt.show()

    # Export to CSV (per sounding and per sounding/depth)
    f_csv, f_point_csv = ig.post_to_csv(f_post_h5)

Examples
--------

* :doc:`Full chain, from data to posterior <auto_examples/10_getting_started/integrate_getting_started>`
* :doc:`Same analysis without forward modelling <auto_examples/10_getting_started/integrate_getting_started_no_forward>`
* :doc:`Analysis of an existing posterior <auto_examples/10_getting_started/integrate_getting_started_posterior_only>`
* :doc:`Complete workflow in one script <auto_examples/20_workflow/integrate_workflow>`
* :doc:`Profile plots in detail <auto_examples/80_plotting/integrate_profiles>`
* :doc:`All getting-started examples <auto_examples/10_getting_started/index>`

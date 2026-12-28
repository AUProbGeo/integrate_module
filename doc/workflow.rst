=========
Workflows
=========

An INTEGRATE inversion has five stages ([HANSEN2027]_). Each stage reads and
writes HDF5 files (layout in :doc:`format`).

1. **Prior models** (``/M1``, ``/M2``, ...): generate realizations with
   ``prior_model_layered``, ``prior_model_smooth``, ``prior_model_blocky`` or
   ``prior_model_sharp`` (resistivity), or ``prior_model_layered_lithology``
   (lithology and resistivity). See :doc:`prior`.
2. **Prior data** (``/D<id>``): forward-model the prior with ``prior_data_em``,
   or use identity or borehole data. See :doc:`prior_data`.
3. **Observed data**: store the data and its uncertainty in ``DATA.h5``. See
   :doc:`format`. Optionally, ``filter_data`` writes a new data file without
   outliers (``outlier_std``) and without soundings with few data
   (``Ndata_min``), and with a larger noise level (``noise_inflate``).
   ``id_use`` selects the data types these apply to, e.g. only the EM data.
4. **Rejection sampling and posterior statistics**: ``integrate_rejection``
   writes ``POST.h5`` and adds the posterior statistics
   (``integrate_posterior_stats``; skip it with ``updatePostStat=False``). See
   :doc:`rejection`.
5. **Plots**: see :doc:`plotting`.

For the step-by-step tutorial with code, see :doc:`gettingstarted`.

Examples
--------

Runnable versions of this workflow are in the example gallery:

* :doc:`Complete workflow <auto_examples/20_workflow/integrate_workflow>`
* :doc:`Getting started <auto_examples/10_getting_started/integrate_getting_started>`
* :doc:`Synthetic case with a known true model <auto_examples/70_synthetic/integrate_synthetic_case>`
* :doc:`Merging several survey files <auto_examples/90_other/integrate_merge_data>`

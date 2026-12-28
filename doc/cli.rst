Command-line tools
==================

INTEGRATE installs three commands. Run any of them with ``--help`` for the full options.

integrate_rejection
-------------------

Run rejection sampling from the command line. Run
``integrate_rejection --help`` for all flags, and see :doc:`rejection` for
backends, per-data-type temperatures, and CLI-vs-Python default differences.

::

    integrate_rejection --prior PRIOR.h5 --data DATA.h5 --output POST.h5 --samples 1000000

hdf5_info
---------

Print the structure of INTEGRATE HDF5 files (datasets, attributes and shapes).

::

    hdf5_info PRIOR.h5 POST.h5
    hdf5_info -d PRIOR.h5      # also load the data

Options: ``-d``/``--load-data`` loads the data arrays, ``-q``/``--quiet`` reduces the output.

integrate_timing
----------------

Benchmark the INTEGRATE workflow, or plot saved benchmark results.

::

    integrate_timing time small --backend numpy --forward ga-aem
    integrate_timing plot timing_results.npz

- ``time SIZE`` runs the benchmark for ``small``, ``medium`` or ``large``.
  Options include ``--backend numpy|jax`` (default ``numpy``),
  ``--forward ga-aem|anemone|simpeg`` (default ``ga-aem``), ``--device``,
  ``--Ncpu`` and ``--N``.
- ``plot FILE`` plots the results in an ``.npz`` file. ``--all`` plots everything,
  ``--no-summary`` skips the summary.

Examples
--------

The gallery example for ``integrate_timing``:

* :doc:`Timing benchmark in the gallery <auto_examples/90_other/integrate_timing_example>`

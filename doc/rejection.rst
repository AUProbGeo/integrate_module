.. _rejection:

Rejection Sampling
===================

Overview
--------

``integrate_rejection`` performs probabilistic inversion by rejection
sampling: prior samples (and their pre-computed forward-modelled data,
stored in a prior HDF5 file) are compared against observed data (stored in
a data HDF5 file), and samples inconsistent with the observation -- within
a temperature-controlled tolerance -- are rejected. What remains is a
posterior ensemble of ``nr`` samples per data point, written to a posterior
HDF5 file.

It can be run either from Python, via :func:`integrate.integrate_rejection.integrate_rejection`, or
from the command line, via the ``integrate_rejection`` script installed
with the package.

Running from Python
--------------------

Minimal call, using all defaults (``numpy`` backend, automatic temperature
estimation, one posterior file per prior file)::

    import integrate as ig

    f_post_h5 = ig.integrate_rejection('prior.h5', 'data.h5')

A more complete call::

    f_post_h5 = ig.integrate_rejection(
        f_prior_h5='prior.h5',
        f_data_h5='data.h5',
        f_post_h5='posterior.h5',
        N_use=1_000_000,          # max number of prior samples to use
        id_use=[1, 2],            # which /D<id> data sets to invert
        nr=1000,                  # posterior samples retained per data point
        autoT=1,                  # automatic temperature estimation
        Ncpu=4,                   # CPU cores (0 = auto-detect)
        parallel=True,
        backend='numpy',          # 'numpy' (default) or 'jax'
        showInfo=1,
    )

See the ``Parameters`` section of :func:`integrate.integrate_rejection.integrate_rejection` (or
``help(ig.integrate_rejection)``) for the full, current list of keyword
arguments -- including less commonly used ones such as ``id_prior``,
``use_N_best``, ``T_N_above``/``T_P_acc_level``, and ``progress_callback``
for GUI integration.

Annealing temperature per data type
------------------------------------

By default (scalar ``autoT`` and ``T_base``) one temperature T is used for
the summed log-likelihood of all data types. With ``autoT=1``, T is
estimated automatically at each data point; with ``autoT=0``, T is set to
``T_base``.

``autoT`` and ``T_base`` can also be given per data type, either as a list
in the order of ``id_use`` or as a dict ``{data_id: value}``. Data ids not
in the dict get the default value 1. Each data type i is then tempered
with its own temperature T_i:

* ``autoT[i]=1``: T_i is estimated from the likelihood of data type i alone.
* ``autoT[i]=0``: T_i is ``T_base[i]``.

The tempered log-likelihood is the sum of L_i / T_i. This makes it
possible, for example, to anneal EM data but not borehole data. With
tTEM as ``/D1`` and two boreholes as ``/D2`` and ``/D3``::

    # automatic T for tTEM, no annealing (T=1) for the boreholes
    f_post_h5 = ig.integrate_rejection(f_prior_h5, f_data_h5, id_use=[1, 2, 3],
                                       autoT=[1, 0, 0], T_base=[1, 1, 1])

    # the same, as a dict (ids not listed default to autoT=1, T_base=1)
    f_post_h5 = ig.integrate_rejection(f_prior_h5, f_data_h5, id_use=[1, 2, 3],
                                       autoT={2: 0, 3: 0})

    # fixed T=4 for tTEM, T=1 for the boreholes
    f_post_h5 = ig.integrate_rejection(f_prior_h5, f_data_h5, id_use=[1, 2, 3],
                                       autoT=0, T_base=[4, 1, 1])

The temperature, evidence and reduced χ² are stored both combined and per data
type (see the POST.h5 section of :doc:`format`):

* ``/T``, ``/EV``, ``/CHI2``: combined values, shape [Np]. ``/T`` is
  the largest T_i, ``/EV`` the evidence of all data, and ``/CHI2`` the
  χ²/ν weighted by the number of data in each type.
* ``/T_all``, ``/EV_all``, ``/CHI2_all``: per data type, shape [Np, Nd],
  with columns in ``id_use`` order (also stored as a file attribute).
  NaN marks data types without data at a location.

::

    import h5py
    with h5py.File(f_post_h5, 'r') as f:
        T_tTEM = f['T_all'][:, 0]     # temperature used for /D1
        chi2_bh1 = f['CHI2_all'][:, 1]  # reduced chi2 of /D2

When no output name is given, the default posterior file name carries the
``autoT`` setting, e.g. ``..._aT1.h5`` or ``..._aT1-0-0.h5``.

The same settings from the command line (see below)::

    integrate_rejection -p prior.h5 -d data.h5 --id-use 1,2,3 --auto-temp 1,0,0
    integrate_rejection -p prior.h5 -d data.h5 --id-use 1,2,3 --auto-temp 2:0,3:0
    integrate_rejection -p prior.h5 -d data.h5 --id-use 1,2,3 --temp-base 4,1,1

Running from the command line
-------------------------------

The same functionality is exposed by the ``integrate_rejection`` console
script (installed as part of the package, see ``[project.scripts]`` in
``pyproject.toml``)::

    integrate_rejection --prior prior.h5 --data data.h5 --output post.h5

Common options::

    integrate_rejection --prior prior.h5 --data data.h5 \
        --samples 1000000 \
        --nr 1000 \
        --auto-temp \
        --cpus 4 \
        --backend numpy \
        --verbose

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Option
     - Short
     - Description
   * - ``--prior``
     - ``-p``
     - Path to prior HDF5 file (required)
   * - ``--data``
     - ``-d``
     - Path to observed-data HDF5 file (required)
   * - ``--output``
     - ``-o``
     - Output posterior HDF5 path (auto-generated if omitted)
   * - ``--samples``
     - ``-n``
     - Max number of prior samples to use (default 100000000)
   * - ``--auto-temp``
     - ``-T``
     - Automatic temperature estimation. Without a value: on for all data
       types. Per data type: a list in ``--id-use`` order (``1,0,0``) or
       ``id:value`` pairs (``2:0,3:0``; ids not listed default to 1).
       Off if not given.
   * - ``--temp-base``
     -
     - Base temperature, used where automatic temperature is off. One value
       (default 1), a list in ``--id-use`` order (``4,1,1``) or ``id:value``
       pairs (``1:4``).
   * - ``--nr``
     -
     - Number of posterior samples per data point (default 400; the Python
       function uses 1000)
   * - ``--cpus``
     - ``-c``
     - Number of CPU cores (0 = auto-detect)
   * - ``--no-parallel``
     -
     - Disable parallel processing
   * - ``--chunks``
     -
     - Number of chunks for parallel processing (0 = auto)
   * - ``--id-use``
     -
     - Comma-separated list of data IDs to invert
   * - ``--use-n-best``
     -
     - Restrict to the N best-fitting samples (0 = disabled)
   * - ``--ip-range``
     -
     - Data points to invert (indices from 0), e.g. ``0,1,2`` or ``0-99`` (99
       included), for distributed processing. Default: all
   * - ``--backend``
     -
     - ``numpy`` (default) or ``jax``
   * - ``--verbose``
     - ``-v``
     - Print configuration and full tracebacks on error

Run ``integrate_rejection --help`` for the authoritative, up-to-date list;
``--version`` prints the version.

The defaults differ from those of the Python function: ``--auto-temp`` is off
(``autoT=1``), ``--nr`` is 400 (``nr=1000``) and ``--samples`` is 1e8 (``N_use=1e11``).

Backends: ``numpy`` (default) vs. ``jax`` (experimental)
-----------------------------------------------------------

Choosing the default backend: ``REJECTION_BACKEND``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All environment variables used by INTEGRATE are listed in :doc:`environment`.

Passing ``backend=`` explicitly (Python) or ``--backend`` (CLI) always
wins. If it is *not* given, the backend is taken from the
``REJECTION_BACKEND`` environment variable, and only falls back to
``'numpy'`` if that is unset too. This is useful to switch the default
backend for a whole script, notebook, or shell session without touching
every ``integrate_rejection()`` call::

    import os
    os.environ["REJECTION_BACKEND"] = "jax"   # or "numpy"

    import integrate as ig
    ig.integrate_rejection('prior.h5', 'data.h5')  # uses 'jax'

or from the shell::

    REJECTION_BACKEND=jax integrate_rejection --prior prior.h5 --data data.h5

``numpy`` backend
~~~~~~~~~~~~~~~~~~

The default. Likelihood evaluation and resampling run on the CPU via
NumPy, parallelised across processes with ``multiprocessing`` (see
``--cpus``/``Ncpu`` and ``--chunks``/``Nchunks``). This is the
well-tested, recommended path for routine use and does not require any
GPU or extra dependency.

``jax`` backend (experimental)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Selected with ``backend='jax'`` (Python) or ``--backend jax`` (CLI).
Implemented in :mod:`integrate.integrate_rejection_jax`. Likelihood
evaluation *and* post-processing (temperature estimation, weighted
sampling, evidence, CHI2) run on-device (GPU, if available), and only the
small final result per batch is transferred back to the host -- this
avoids a PCIe bottleneck that otherwise makes a naive GPU path much slower
than the CPU path. Data points are processed in batches; tune the batch
size with ``Nbatch=<int>``, passed through ``**kwargs``. By default it is
chosen from the free memory of the device, at most 64.

JAX for CPU is installed with INTEGRATE. For GPU use, install the
``jax-cuda`` extra (CUDA 13)::

    pip install "integrate_module[jax-cuda]"

It is marked experimental: it is newer and less exercised than the
``numpy`` backend, and its main advantage only materialises on GPU
hardware and/or very large ``N``.

**First-run compile time.** JAX JIT-compiles its likelihood kernel the
first time it sees a given input shape (roughly, the number of prior
samples and features). On GPU this compilation -- in particular for the
large reduction fusions involved (sort/cumsum/searchsorted over
``N`` ~ 1e6 samples) -- can take tens of seconds, and XLA will print a
``slow_operation_alarm`` warning if a single fusion takes unusually long
to compile. A per-shape compiled-kernel cache is already wired up
automatically (``~/.cache/jax_xla_gpu``, configured in
``integrate_rejection_jax.py`` via
``jax.config.update("jax_compilation_cache_dir", ...)``), so repeated
runs with the *same* shape reuse the compiled kernel and skip this cost.
For a new shape, or to speed up the first compile itself, set the
following before importing ``jax`` (i.e. before ``import integrate``)::

    import os
    os.environ["XLA_FLAGS"] = (
        "--xla_gpu_autotune_level=1 "        # skip exhaustive GEMM/conv autotuning
        "--xla_backend_optimization_level=1" # lower LLVM codegen effort for GPU kernels
    )

``xla_gpu_autotune_level=1`` reduces time spent benchmarking GEMM/
convolution algorithm choices; ``xla_backend_optimization_level=1``
reduces the optimization effort XLA's LLVM-based codegen spends per
kernel, which is what actually dominates compile time for the reduction
fusions used here. Both must be set as a single ``XLA_FLAGS`` string
*before* JAX is imported anywhere in the process to take effect.

If compile time is still a bottleneck after this, consider keeping ``N``
(and other shape-determining parameters) constant across runs so the
per-shape cache is reused, rather than lowering optimization further.

Examples
--------

See the example gallery:

* :doc:`Timing of the rejection sampler and backends <auto_examples/90_other/integrate_timing_example>`
* :doc:`Run time of the EM forward models <auto_examples/45_forward/integrate_forward_backends_runtime>`

.. _rejection:

Rejection Sampling
==================

Overview
--------

``integrate_rejection`` performs probabilistic inversion by localized rejection
sampling with temperature annealing ([HANSEN2021]_, [HANSEN2027]_): prior
realizations and their forward-modelled data (``PRIOR.h5``) are compared
against observed data (``DATA.h5``), retaining a posterior ensemble of ``nr``
samples per sounding in ``POST.h5`` (layout in :doc:`format`).

It can be run from Python via
:func:`integrate.integrate_rejection.integrate_rejection` or from the command
line via the ``integrate_rejection`` script (see :doc:`cli`).

Running from Python
-------------------

.. code-block:: python

    import integrate as ig

    # Minimal call (backend chosen automatically, autoT=1, nr=1000)
    f_post_h5 = ig.integrate_rejection('prior.h5', 'data.h5')

    # Full options
    f_post_h5 = ig.integrate_rejection(
        f_prior_h5='prior.h5',
        f_data_h5='data.h5',
        f_post_h5='posterior.h5',
        N_use=1_000_000,          # max prior samples to use
        id_use=[1, 2],            # /D<id> datasets to invert
        nr=1000,                  # posterior samples per sounding
        autoT=1,                  # automatic temperature estimation
        Ncpu=4,                   # CPU cores (0 = auto-detect)
        parallel=True,
        backend='numpy',          # 'auto' (default), 'numpy' or 'jax'
        showInfo=1,
    )

See :func:`integrate.integrate_rejection.integrate_rejection` (or
``help(ig.integrate_rejection)``) for all keyword arguments, including
``id_prior``, ``use_N_best``, ``T_N_above``/``T_P_acc_level``, and
``progress_callback``.

Annealing temperature per data type
-----------------------------------

With scalar ``autoT`` and ``T_base``, a single temperature ``T`` tempers the
summed log-likelihood of all data types (``autoT=1`` estimates ``T``
automatically; ``autoT=0`` uses ``T_base``).

``autoT`` and ``T_base`` can also be specified per data type — as a list in
``id_use`` order or a dict ``{data_id: value}`` (unlisted IDs default to 1) —
giving a tempered log-likelihood ``sum(L_i / T_i)``. For example, to anneal
tTEM (``/D1``) but not boreholes (``/D2``, ``/D3``):

.. code-block:: python

    f_post_h5 = ig.integrate_rejection(f_prior_h5, f_data_h5, id_use=[1, 2, 3],
                                       autoT=[1, 0, 0], T_base=[1, 1, 1])
    # equivalent dict form:
    f_post_h5 = ig.integrate_rejection(f_prior_h5, f_data_h5, id_use=[1, 2, 3],
                                       autoT={2: 0, 3: 0})
    # fixed T=4 for tTEM, T=1 for boreholes:
    f_post_h5 = ig.integrate_rejection(f_prior_h5, f_data_h5, id_use=[1, 2, 3],
                                       autoT=0, T_base=[4, 1, 1])

Combined (``/T``, ``/EV``, ``/CHI2``) and per-data-type (``/T_all``,
``/EV_all``, ``/CHI2_all``) diagnostics are written to ``POST.h5`` (see
:doc:`format` for definitions):

.. code-block:: python

    import h5py
    with h5py.File(f_post_h5, 'r') as f:
        T_tTEM = f['T_all'][:, 0]       # temperature for /D1
        chi2_bh1 = f['CHI2_all'][:, 1]  # reduced chi2 for /D2

When ``f_post_h5`` is omitted, the auto-generated filename encodes ``autoT``
(e.g. ``..._aT1.h5`` or ``..._aT1-0-0.h5``).

Running from the command line
-----------------------------

.. code-block:: bash

    integrate_rejection --prior prior.h5 --data data.h5 --output post.h5 \
        --samples 1000000 --nr 1000 --auto-temp --cpus 4 --backend numpy

    # Per-data-type temperature from CLI
    integrate_rejection -p prior.h5 -d data.h5 --id-use 1,2,3 --auto-temp 1,0,0
    integrate_rejection -p prior.h5 -d data.h5 --id-use 1,2,3 --auto-temp 2:0,3:0
    integrate_rejection -p prior.h5 -d data.h5 --id-use 1,2,3 --temp-base 4,1,1

Run ``integrate_rejection --help`` for the complete list of flags (see also
:doc:`cli`). Note that three CLI defaults differ from the Python function:
``--auto-temp`` is off (Python: ``autoT=1``), ``--nr`` is ``400`` (Python:
``1000``), and ``--samples`` is ``1e8`` (Python: ``1e11``).

Backends: ``auto`` (default), ``numpy`` and ``jax``
---------------------------------------------------

Backend precedence is ``backend=`` / ``--backend`` > ``REJECTION_BACKEND`` env
var (see :doc:`environment`) > ``'auto'``.

* ``auto`` (default): uses ``jax`` if all of the following hold, else
  ``numpy``:

  - JAX can use an NVIDIA GPU (needs the ``jax-cuda`` extra),
  - all data types used are Gaussian with ``d_std`` (no full covariance ``Cd``,
    no multinomial data),
  - at least 100000 prior realizations are used,
  - no option that only ``numpy`` has is set: ``Ncpu``, ``Nchunks``,
    ``parallel=False`` or ``dtype``.

  If the GPU runs out of memory, a warning is given and ``numpy`` is used.
* ``numpy``: CPU evaluation via NumPy with ``multiprocessing``
  (``Ncpu``/``Nchunks``).
* ``jax``: implemented in :mod:`integrate.integrate_rejection_jax`. Runs
  likelihood evaluation and post-processing (temperature, resampling,
  evidence, CHI2) on-device in batches (``Nbatch``, auto-sized from free memory
  up to 64). GPU use requires ``pip install "integrate_module[jax-cuda]"``
  (CUDA 13). Without a GPU it is about as fast as ``numpy``. Full-covariance
  and multinomial likelihoods are computed with NumPy on one core, so for these
  data ``numpy`` is faster, also when there is a GPU.

``showInfo=1`` prints which backend ``auto`` chose and why. The backend and
device used are stored in the attributes ``backend`` and ``device`` of
``POST.h5``.

**Reproducibility:** the temperature and evidence are the same for all backends
(to single precision). The posterior samples are random draws, and a GPU uses
another random generator than the CPU, so with the same ``np.random.seed`` they
differ between computers with and without a GPU. On a GPU they also depend on
``Nbatch``. Pass ``backend='numpy'`` (and ``Ncpu``) to get the same samples
everywhere.

**JAX first-run compile time:** JAX JIT-compiles per input shape and caches
compiled kernels in ``~/.cache/jax_xla_gpu``, so repeated runs with the same
shape skip recompilation. To speed up the first compile of a new shape, set
``XLA_FLAGS`` before importing ``jax`` / ``integrate``:

.. code-block:: python

    import os
    os.environ["XLA_FLAGS"] = (
        "--xla_gpu_autotune_level=1 "        # skip exhaustive GEMM/conv autotuning
        "--xla_backend_optimization_level=1" # lower LLVM codegen effort for reduction fusions
    )

Keeping ``N`` constant across runs lets the per-shape cache eliminate this
compile cost altogether.

Examples
--------

* :doc:`Timing of the rejection sampler and backends <auto_examples/90_other/integrate_timing_example>`
* :doc:`Run time of the EM forward models <auto_examples/45_forward/integrate_forward_backends_runtime>`

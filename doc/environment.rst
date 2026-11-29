=====================
Environment variables
=====================

Several defaults of INTEGRATE can be set once with environment variables,
instead of passing the same keyword to every call. The rule is the same for
all of them:

1. an explicit argument (``method=``, ``backend=``, ``compression=``, ...)
   always wins,
2. otherwise the environment variable is used, if it is set,
3. otherwise the built-in default.

All variables are optional. They are read when the function is called, so
they can be set from the shell before starting Python::

    export REJECTION_BACKEND=jax
    export INTEGRATE_H5_FLOAT_BITS=16

or at the top of a script (best before ``import integrate``, which is required
for the JAX variables)::

    import os
    os.environ["REJECTION_BACKEND"] = "jax"
    os.environ["INTEGRATE_H5_FLOAT_BITS"] = "16"

    import integrate as ig


HDF5 file storage
=================

How arrays in PRIOR, PRIOR_DATA, POST and DATA files are compressed and with
which floating point precision they are stored. Used by every HDF5 writer in
INTEGRATE (``save_prior_model``, ``save_prior_data``, the forward modelling
functions, ``integrate_rejection``, ``integrate_posterior_stats``,
``merge_prior``, ``copy_prior``, ``hdf5_compress``, ...). See
:ref:`hdf5-compression` for details.

.. list-table::
   :header-rows: 1
   :widths: 32 23 45

   * - Variable
     - Values
     - Effect
   * - ``INTEGRATE_H5_COMPRESSION``
     - ``gzip`` (default), ``lzf``, ``none``
     - Compression filter of new datasets.
   * - ``INTEGRATE_H5_COMPRESSION_OPTS``
     - ``0``-``9`` (default ``1``)
     - gzip level; ``9`` gives the smallest files but is much slower to
       write. Ignored for ``lzf`` and ``none``.
   * - ``INTEGRATE_H5_FLOAT_BITS``
     - ``16``, ``32`` (default), ``64``
     - Maximum floating point precision stored. ``16`` is only used for
       arrays whose values fit in float16; others are stored as float32.
       Coordinates, POST diagnostics (T, EV, CHI2) and DATA files keep their
       precision.

Check the settings in effect with ``ig.get_hdf5_settings()``, which returns
``(compression, compression_opts, float_bits)``.


Forward modelling
=================

See :doc:`prior_data`.

.. list-table::
   :header-rows: 1
   :widths: 32 23 45

   * - Variable
     - Values
     - Effect
   * - ``EM_FORWARD_METHOD``
     - ``anemone``, ``ga-aem``, ``simpeg``
     - Forward method used by ``prior_data_em()`` / ``forward_em()`` when
       ``method`` is not given. If unset, the first installed of anemone,
       ga-aem, simpeg is used.
   * - ``EM_FORWARD_DEVICE``
     - ``cpu`` (default), ``cuda``
     - Torch device used by the ``anemone`` forward method when ``device``
       is not given. Ignored by the other methods.


Rejection sampling and JAX / GPU
================================

See :doc:`rejection` and the GPU section of :doc:`install`.

.. list-table::
   :header-rows: 1
   :widths: 32 23 45

   * - Variable
     - Values
     - Effect
   * - ``REJECTION_BACKEND``
     - ``numpy`` (default), ``jax``
     - Backend used by ``integrate_rejection()`` and the
       ``integrate_rejection`` CLI when ``backend`` / ``--backend`` is not
       given.
   * - ``JAX_PLATFORMS``
     - ``cuda``, ``cpu``
     - Standard JAX variable. Forces JAX onto the GPU or CPU; if unset, JAX
       uses the GPU when one is available.
   * - ``XLA_FLAGS``
     - see :doc:`rejection`
     - Standard JAX/XLA variable. Can reduce JAX's first-run compile time.
   * - ``XLA_PYTHON_CLIENT_PREALLOCATE``
     - ``true``, ``false``
     - Standard JAX variable. INTEGRATE sets it to ``false`` (if not already
       set), so JAX does not reserve most of the GPU memory at start-up.
   * - ``CUDA_ROOT``
     - path
     - Normally leave unset: INTEGRATE points it at the pip-installed CUDA
       toolkit automatically. If the first JAX run on GPU takes many minutes
       and lots of RAM, XLA is probably using an old system ``ptxas``; check
       that ``CUDA_ROOT`` is unset or points at a directory containing
       ``bin/ptxas`` from the same CUDA version as JAX.

A full GPU setup::

    export EM_FORWARD_METHOD=anemone
    export EM_FORWARD_DEVICE=cuda
    export REJECTION_BACKEND=jax


Natural-language queries (LLM)
==============================

Used by ``ig.query_from_text()``, see :doc:`format_query`. The API keys are
read by `LiteLLM <https://docs.litellm.ai>`_; any provider it supports can be
used, with the provider's usual variable.

.. list-table::
   :header-rows: 1
   :widths: 32 23 45

   * - Variable
     - Values
     - Effect
   * - ``ANTHROPIC_API_KEY``
     - API key
     - Key for Claude models (``model='anthropic/...'``, the default).
   * - ``OPENAI_API_KEY``, ``GEMINI_API_KEY``, ...
     - API key
     - Keys for other LiteLLM providers.
   * - ``OLLAMA_API_BASE`` or ``OLLAMA_HOST``
     - URL, e.g. ``http://myserver:11434``
     - Ollama server to use for ``model='ollama...'``. Default
       ``http://localhost:11434``.


Web interface (frontend)
========================

Only used by the web interface in ``frontend/`` (see ``frontend/README.md``).

.. list-table::
   :header-rows: 1
   :widths: 32 23 45

   * - Variable
     - Values
     - Effect
   * - ``WB_WORKSPACE``, ``INTEGRATE_WORKSPACE``
     - folder
     - Working folder, when ``--workspace`` is not given (``WB_WORKSPACE``
       first). Default: the current directory.
   * - ``INTEGRATE_LLM_MODEL``
     - LiteLLM model string, e.g. ``anthropic/claude-sonnet-4-6``
     - Server-wide model for the Query page. Shown read-only in the page.
   * - ``ANTHROPIC_API_KEY``, ``OLLAMA_API_KEY``
     - API key
     - If ``INTEGRATE_LLM_MODEL`` is unset, use Claude or Ollama with this
       key on the server.
   * - ``INTEGRATE_CLAUDE_MODEL``, ``INTEGRATE_OLLAMA_MODEL``
     - LiteLLM model string
     - Model used with ``ANTHROPIC_API_KEY`` / ``OLLAMA_API_KEY``
       (defaults ``anthropic/claude-sonnet-4-6`` and
       ``ollama_chat/qwen3:latest``).

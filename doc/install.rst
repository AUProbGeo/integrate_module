============
Installation
============

INTEGRATE requires Python 3.11 or newer. With `uv <https://github.com/astral-sh/uv>`_ (recommended) or ``pip``:

::

    uv pip install integrate_module
    # or: pip install integrate_module

Then replace ``anemone-core`` with its GitHub version (see `anemone: use the GitHub version`_).

JAX, SimPEG and anemone are core dependencies installed by default. ``anemone`` [anemone]_ (`anemone-core <https://pypi.org/project/anemone-core/>`_) is the default EM forward backend. GA-AEM is optional; on Windows, `ga-aem-forward-win <https://pypi.org/project/ga-aem-forward-win/>`_ (GPL v2) is installed automatically, while Linux/macOS users can compile it manually (see `GA-AEM`_).

Optional extras
===============

- ``integrate_module[jax-cuda]``: JAX with CUDA 13 support for GPU rejection sampling (see :doc:`rejection`).
- ``integrate_module[ml]``, ``[examples]``, ``[dev]``, ``[docs]``: optional tooling; see ``pyproject.toml``.

Install extras with e.g. ``uv pip install "integrate_module[jax-cuda]"`` or, from source, ``uv sync --inexact --extra dev``. Note that ``uv sync`` without ``--inexact`` uninstalls extras not listed in that command; for a full local environment with all extras, run ``./uv_sync.sh``.

anemone: use the GitHub version
===============================

.. important::

   Use the current anemone from GitHub
   (https://github.com/hydrogeophysicsgroup/anemone), not the release on PyPI
   (https://pypi.org/project/anemone-core/).

   The PyPI release (``anemone-core`` 0.1.1) has a bug that gives wrong
   data for dual-moment systems (e.g. LM + HM) with
   ``gate_integration='boxcar'`` (see :ref:`gate_integration`). The fix is
   on GitHub but has not been released on PyPI yet. The default
   ``gate_integration='centre'`` is not affected.

- **uv from source** (``uv sync``): nothing to do; ``pyproject.toml`` pins ``anemone-core`` to a GitHub commit with the fix.
- **uv pip, pip, or conda + pip** (PyPI or source): replace the PyPI release after installing INTEGRATE:

  ::

      uv pip install --upgrade "anemone-core @ git+https://github.com/hydrogeophysicsgroup/anemone"
      # or: pip install --upgrade "anemone-core @ git+https://github.com/hydrogeophysicsgroup/anemone"

Environment setup
=================

Using uv (recommended)
----------------------

Install `uv <https://github.com/astral-sh/uv>`_ first if needed (``curl -LsSf https://astral.sh/uv/install.sh | sh`` or ``pip install uv``):

::

    # From PyPI
    uv venv .venv --python 3.13
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    uv pip install integrate_module

    # Or from source (recommended for development; creates .venv and installs pinned anemone)
    cd path/to/integrate_module
    uv sync                        # add e.g. --inexact --extra dev --extra docs as needed
    source .venv/bin/activate

Using pip + venv
----------------

On Ubuntu, install ``sudo apt install python3-venv`` first if needed:

::

    python3 -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install --upgrade pip
    pip install integrate_module   # or from source: pip install -e .  (or -e ".[docs]")

Using Conda + pip
-----------------

::

    conda create --name integrate python=3.13
    conda activate integrate
    conda install -c conda-forge pip
    pip install integrate_module   # or from source: pip install -e .

GA-AEM
======

To use GA-AEM for forward EM modeling, the ``gatdaem1d`` Python module must be installed (see `GeoscienceAustralia/ga-aem <https://github.com/GeoscienceAustralia/ga-aem>`_).

- **Windows**: `ga-aem-forward-win <https://pypi.org/project/ga-aem-forward-win/>`_ is installed automatically with ``integrate_module`` (or manually via ``pip install ga-aem-forward-win``). For manual installation from upstream releases instead, download ``GA-AEM.zip`` from the GA-AEM GitHub releases and ``fftw-3.3.5-dll64.zip`` from https://www.fftw.org/install/windows.html, copy the FFTW3 DLLs into ``GA-AEM/python/gatdaem1d/``, and run ``pip install -e .`` inside ``GA-AEM/python/``.
- **Debian/Ubuntu/Linux** (with your Python environment active):

  ::

      sh scripts/cmake_build_script_DebianUbuntu_gatdaem1d.sh
      cd ga-aem/install-ubuntu/python && pip install .

- **macOS (Homebrew)**:

  ::

      sh ./scripts/cmake_build_script_homebrew_gatdaem1d.sh
      cd ga-aem/install-homebrew/python && pip install .

Running on GPU
==============

Two stages of the workflow can run on a GPU, selected independently:

- **Forward modelling** (``anemone`` backend, PyTorch): install a CUDA build of ``torch`` for your hardware following https://pytorch.org.
- **Rejection sampling** (``jax`` backend): install the ``jax-cuda`` extra (CUDA 13):

  ::

      uv pip install "integrate_module[jax-cuda]"

  It is then used automatically when it suits the data (``backend='auto'``, the default). See :doc:`rejection` for details on the JAX backend, compile times, and ``XLA_FLAGS``.

To select the GPU for forward modelling for a whole session without passing ``method=`` and ``device=`` to every call, set ``EM_FORWARD_METHOD`` and ``EM_FORWARD_DEVICE`` (see :doc:`environment`). Rejection sampling needs no setting. Pass ``showInfo=1`` to ``prior_data_em()`` and ``integrate_rejection()`` to confirm which method, backend and device were selected.

See :doc:`forward model run times <auto_examples/45_forward/integrate_forward_backends_runtime>` and :doc:`timing benchmark <auto_examples/90_other/integrate_timing_example>` in the gallery.

Development
===========

``main`` is the stable branch; ``develop`` contains current development code and may change frequently.

::

    git clone https://github.com/AUProbGeo/integrate_module.git

An optional private ``experimental`` submodule (`integrate_module_experimental <https://github.com/cultpenguin/integrate_module_experimental/>`_) holds extra tests and examples (not needed to use INTEGRATE). With access, fetch it via ``git submodule update --init experimental``.

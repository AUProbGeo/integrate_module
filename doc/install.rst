============
Installation
============

INTEGRATE Python Module
========================

This repository contains the INTEGRATE Python module for localized probabilistic data integration in geophysics.

Assuming you already have Python 3.11 or newer installed, and
`uv <https://github.com/astral-sh/uv>`_ (recommended) or pip:

::

    uv pip install integrate_module
    # or: pip install integrate_module

Then replace anemone by its GitHub version, see `anemone: use the GitHub version`_.

On Windows, this will also install the Python wrapper for GA-AEM (1D EM forward modeling - GPL v2 code): `ga-aem-forward-win <https://pypi.org/project/ga-aem-forward-win/>`_.

GA-AEM is optional: the default EM forward backend is anemone, which is installed with
INTEGRATE. To use GA-AEM on Linux/macOS, install it manually, see `GA-AEM`_.

Optional extras
===============

- ``integrate_module[jax-cuda]``: JAX with CUDA 13 support, for GPU rejection sampling (see :doc:`rejection`),
  e.g. ``uv pip install "integrate_module[jax-cuda]"``, or ``uv sync --extra jax-cuda`` from source.
  ``uv sync`` removes the packages of extras that are not listed, so list all extras you use, or add
  ``--inexact`` to keep what is installed.
- ``integrate_module[ml]``, ``[examples]``, ``[dev]``, ``[docs]``: optional tooling; see ``pyproject.toml``.

JAX, SimPEG and anemone are core dependencies and are installed by default. anemone (PyPI package `anemone-core <https://pypi.org/project/anemone-core/>`_, source on `GitHub <https://github.com/hydrogeophysicsgroup/anemone>`_) is the default EM forward backend.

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

- **uv from source** (``uv sync``): nothing to do. ``pyproject.toml`` makes
  uv install anemone from GitHub at a commit that includes the fix.
- **uv pip, pip, or conda + pip**, from PyPI or from source: these install
  the PyPI release. Replace it with the GitHub version after installing
  INTEGRATE:

  ::

      uv pip install --upgrade "anemone-core @ git+https://github.com/hydrogeophysicsgroup/anemone"
      # or, with pip:
      pip install --upgrade "anemone-core @ git+https://github.com/hydrogeophysicsgroup/anemone"

Once a release with the fix is on PyPI, the plain install is enough.

Using uv (recommended, from PyPI)
==================================

`uv <https://github.com/astral-sh/uv>`_ is a fast Python package manager. Install it first if needed:

::

    # Install uv (Linux/macOS)
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # or: pip install uv

    # Create virtual environment in .venv/ inside the module root
    cd path/to/integrate_module
    uv venv .venv --python 3.13

    # Activate
    source .venv/bin/activate      # Linux/macOS
    .venv\Scripts\activate         # Windows

    # Install integrate module
    uv pip install integrate_module

Using uv (from source)
=======================

::

    # Install uv (Linux/macOS)
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # or: pip install uv

    # Create .venv and install all dependencies in one step (recommended for development)
    cd path/to/integrate_module
    uv sync

    # Activate
    source .venv/bin/activate      # Linux/macOS
    .venv\Scripts\activate         # Windows

Using pip + venv (from PyPI, on Ubuntu)
========================================

::

    # Install python3-venv
    sudo apt install python3-venv

    # Create virtual environment in .venv/ inside the module root
    cd path/to/integrate_module
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip

    # Install integrate module
    pip install integrate_module

Using pip + venv (from source, on Ubuntu)
==========================================

::

    # Install python3-venv
    sudo apt install python3-venv

    # Create virtual environment in .venv/ inside the module root
    cd path/to/integrate_module
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip

    # Install integrate module from source
    pip install -e .

Installing documentation dependencies
======================================

To also install the packages needed to build the Sphinx documentation, use the ``docs`` extra:

::

    # With uv (from source)
    uv sync --extra docs

    # With uv pip (from source)
    uv pip install -e ".[docs]"

    # With pip (from source)
    pip install -e ".[docs]"

Using Conda + pip (from PyPI)
==============================

Create a Conda environment (called integrate) and install the required modules:

::

    conda create --name integrate python=3.13
    conda activate integrate 
    conda install -c conda-forge pip
    pip install integrate_module
    
Using Conda + pip (from source)
================================

Create a Conda environment (called integrate) and install integrate_module from source using pip:

::

    # Download source code, and unzip (if you use a zipped archive)
    cd path/to/integrate_module
    conda create --name integrate python=3.13
    conda activate integrate
    conda install -c conda-forge pip
    pip install -e .

    
GA-AEM
======

In order to use GA-AEM for forward EM modeling, the 'gatdaem1d' Python module must be installed. Follow instructions at `https://github.com/GeoscienceAustralia/ga-aem <https://github.com/GeoscienceAustralia/ga-aem>`_ or use the information below.

PyPI package for Windows
-------------------------

On Windows, the `ga-aem-forward-win <https://pypi.org/project/ga-aem-forward-win/>`_ package will be automatically installed, providing access to the GA-AEM forward code. It can be installed manually using:

::

    pip install ga-aem-forward-win

Pre-compiled Python module for Windows
---------------------------------------

1. Download the pre-compiled version of GA-AEM for Windows from the latest release: https://github.com/GeoscienceAustralia/ga-aem/releases (GA-AEM.zip)

2. Download precompiled FFTW3 Windows DLLs from https://www.fftw.org/install/windows.html (fftw-3.3.5-dll64.zip)

3. Extract both archives:
   - ``unzip GA-AEM.zip`` to get GA-AEM
   - ``unzip fftw-3.3.5-dll64.zip`` to get fftw-3.3.5-dll64

4. Copy FFTW3 DLLs to GA-AEM Python directory:

::

    cp fftw-3.3.5-dll64/*.dll GA-AEM/python/gatdaem1d/

5. Install the Python gatdaem1d module:

::

    cd GA-AEM/python/
    pip install -e .

    # Test the installation
    cd examples
    python skytem_example.py

Compile GA-AEM Python module on Debian/Ubuntu/Linux
---------------------------------------------------

A script that downloads and installs GA-AEM is located in ``scripts/cmake_build_script_DebianUbuntu_gatdaem1d.sh``. This script has been tested and confirmed to work on both Debian and Ubuntu distributions. Be sure to use the appropriate Python environment and then run:

::

    sh scripts/cmake_build_script_DebianUbuntu_gatdaem1d.sh
    cd ga-aem/install-ubuntu/python
    pip install .
    
Compile GA-AEM Python module on macOS/Homebrew
-----------------------------------------------

First install Homebrew, then run:

::

    sh ./scripts/cmake_build_script_homebrew_gatdaem1d.sh
    cd ga-aem/install-homebrew/python
    pip install .


Running on GPU
==============

Two parts of a typical workflow can run on a GPU, and each is selected
independently:

- **Forward modelling** (:func:`integrate.integrate.prior_data_em`,
  :func:`integrate.integrate.forward_em`) with the ``anemone`` backend, which uses
  PyTorch. anemone is installed with ``integrate_module`` (PyPI:
  `anemone-core <https://pypi.org/project/anemone-core/>`_, GitHub:
  https://github.com/hydrogeophysicsgroup/anemone); to use a GPU, install a
  CUDA build of ``torch`` following https://pytorch.org.
- **Rejection sampling** (:func:`integrate.integrate_rejection.integrate_rejection`) with the
  ``jax`` backend. Requires JAX with CUDA support, installed with
  ``uv pip install "integrate_module[jax-cuda]"`` (or ``pip install``). See :doc:`rejection` for details on this
  backend, including compile times and ``XLA_FLAGS``.

Instead of passing ``method=``, ``device=`` and ``backend=`` to every call,
the defaults can be set once with the environment variables
``EM_FORWARD_METHOD``, ``EM_FORWARD_DEVICE`` and ``REJECTION_BACKEND``. An
explicit argument always overrides the environment variable. These, and the
JAX/CUDA variables, are described in :doc:`environment`.

A full GPU setup, from the shell before starting Python::

    export EM_FORWARD_METHOD=anemone
    export EM_FORWARD_DEVICE=cuda
    export REJECTION_BACKEND=jax

or at the top of a script, before ``import integrate``::

    import os
    os.environ["EM_FORWARD_METHOD"] = "anemone"
    os.environ["EM_FORWARD_DEVICE"] = "cuda"
    os.environ["REJECTION_BACKEND"] = "jax"

    import integrate as ig

To check what is used, pass ``showInfo=1``: ``prior_data_em()`` then prints
the forward method and device.


Examples of GPU and timing runs are in the example gallery: :doc:`forward model run times <auto_examples/45_forward/integrate_forward_backends_runtime>` and :doc:`timing benchmark <auto_examples/90_other/integrate_timing_example>`.

Development
===========

The ``main`` branch is the most stable, with less frequent updates but larger changes.

The ``develop`` branch contains the current development code and may be updated frequently. Some functions and examples may be broken.

To get the source code:

::

    git clone https://github.com/AUProbGeo/integrate_module.git

An extra set of tests and examples is in the ``experimental`` submodule, a private repository:
`https://github.com/cultpenguin/integrate_module_experimental/ <https://github.com/cultpenguin/integrate_module_experimental/>`_.
It is not needed to use INTEGRATE. Please ask the developers for access if needed. With access, get it with:

::

    git submodule update --init experimental

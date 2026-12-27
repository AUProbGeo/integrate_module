# INTEGRATE Python Module

[![Build Status](https://github.com/AUProbGeo/integrate_module/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/AUProbGeo/integrate_module/actions/workflows/docs.yml)
[![PyPI](https://badge.fury.io/py/integrate-module.svg)](https://badge.fury.io/py/integrate-module)
[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://auprobgeo.github.io/integrate_module/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AUProbGeo/integrate_module/blob/main/examples/gallery/10_getting_started/integrate_getting_started.ipynb)

This repository contains the INTEGRATE Python module for localized probabilistic data integration in geophysics.


## Installation

Assuming you already have Python 3.11+ installed:

    uv pip install integrate_module
    # or: pip install integrate_module

On Windows, this will also install the Python wrapper for GA-AEM (1D EM forward modeling - GPL v2 code): [ga-aem-forward-win](https://pypi.org/project/ga-aem-forward-win/)

GA-AEM is optional: the default EM forward backend, anemone, is installed with INTEGRATE. To use
GA-AEM on Linux/macOS, install it manually (see below).

**Use the GitHub version of anemone.** The release on PyPI (`anemone-core` 0.1.1) gives wrong data for
dual-moment systems (LM + HM) with `gate_integration='boxcar'` (the default, `'centre'`, is not affected).
`uv sync` from source installs the right version. After any other installation, replace it:

    uv pip install --upgrade "anemone-core @ git+https://github.com/hydrogeophysicsgroup/anemone"

### Using uv (recommended, from PyPI)

[uv](https://github.com/astral-sh/uv) is a fast Python package manager. Install it first if needed:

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

### Using uv (from source)

    # Install uv (Linux/macOS)
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # or: pip install uv

    # Create .venv and install all dependencies in one step (recommended for development)
    cd path/to/integrate_module
    uv sync

    # Activate
    source .venv/bin/activate      # Linux/macOS
    .venv\Scripts\activate         # Windows

### Using pip + venv (from PyPI, on Ubuntu)

    # Install python3-venv
    sudo apt install python3-venv

    # Create virtual environment in .venv/ inside the module root
    cd path/to/integrate_module
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip

    # Install integrate module
    pip install integrate_module

### Using pip + venv (from source, on Ubuntu)

    # Install python3-venv
    sudo apt install python3-venv

    # Create virtual environment in .venv/ inside the module root
    cd path/to/integrate_module
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip

    # Install integrate module from source
    pip install -e .

### Installing documentation dependencies

To also install the packages needed to build the Sphinx documentation, use the `docs` extra:

    # With uv (from source)
    uv sync --extra docs

    # With uv pip (from source)
    uv pip install -e ".[docs]"

    # With pip (from source)
    pip install -e ".[docs]"

### Using Conda + pip (from PyPI)

Create a Conda environment (called integrate) and install the required modules: 

    conda create --name integrate python=3.13
    conda activate integrate
    pip install integrate_module
    
    
### Using Conda + pip (from source)

Create a Conda environment (called integrate) and install the required modules: 

    conda create --name integrate python=3.13
    conda activate integrate
    pip install -e .


## GA-AEM

In order to use GA-AEM for forward EM modeling, the 'gatdaem1d' Python module must be installed. Follow instructions at [https://github.com/GeoscienceAustralia/ga-aem](https://github.com/GeoscienceAustralia/ga-aem) or use the information below.


### PyPI package for Windows

On Windows, the [ga-aem-forward-win](https://pypi.org/project/ga-aem-forward-win/) package will be automatically installed, providing access to the GA-AEM forward code. It can be installed manually using:

    pip install ga-aem-forward-win

### Pre-compiled Python module for Windows

1. Download the pre-compiled version of GA-AEM for Windows from the latest release: https://github.com/GeoscienceAustralia/ga-aem/releases (GA-AEM.zip)

2. Download precompiled FFTW3 Windows DLLs from https://www.fftw.org/install/windows.html (fftw-3.3.5-dll64.zip)

3. Extract both archives:
   - `unzip GA-AEM.zip` to get GA-AEM
   - `unzip fftw-3.3.5-dll64.zip` to get fftw-3.3.5-dll64

4. Copy FFTW3 DLLs to GA-AEM Python directory:

    cp fftw-3.3.5-dll64/*.dll GA-AEM/python/gatdaem1d/

5. Install the Python gatdaem1d module:

```
cd GA-AEM/python/
pip install -e .

# Test the installation
cd examples
python skytem_example.py
```


### Compile GA-AEM Python module on Debian/Ubuntu/Linux

A script that downloads and installs GA-AEM is located in `scripts/cmake_build_script_DebianUbuntu_gatdaem1d.sh`. This script has been tested and confirmed to work on both Debian and Ubuntu distributions. Be sure to use the appropriate Python environment and then run:

    sh scripts/cmake_build_script_DebianUbuntu_gatdaem1d.sh
    cd ga-aem/install-ubuntu/python
    pip install .
    
### Compile GA-AEM Python module on macOS/Homebrew

First install Homebrew, then run: 

    sh ./scripts/cmake_build_script_homebrew_gatdaem1d.sh
    cd ga-aem/install-homebrew/python
    pip install .


## Alternative EM forward backends (anemone, SimPEG)

**anemone** is the default TDEM forward modeller. If it is not installed, INTEGRATE falls
back to GA-AEM and then SimPEG (preference: anemone, GA-AEM, SimPEG). Select a backend with
`method=` in `ig.forward_em()` / `ig.prior_data_em()` (or via the `EM_FORWARD_METHOD`
environment variable):

    ig.prior_data_em(f_prior_h5, file_gex=gex)                     # default: anemone
    ig.prior_data_em(f_prior_h5, file_gex=gex, method='anemone')   # PyTorch, GPU-capable
    ig.prior_data_em(f_prior_h5, file_gex=gex, method='ga-aem')    # GA-AEM
    ig.prior_data_em(f_prior_h5, file_gex=gex, method='simpeg')    # SimPEG 1D layered TDEM

* **anemone** (PyTorch, GPU-capable): installed with `integrate_module` (core dependency
  `anemone-core`, imported as `anemone`). Source: https://github.com/hydrogeophysicsgroup/anemone,
  PyPI: https://pypi.org/project/anemone-core/. For GPU use, install a CUDA build of `torch`
  for your hardware (https://pytorch.org).
* **SimPEG**: installed with `integrate_module` (core dependency, `simpeg>=0.25`).
  Use `ig.forward_simpeg()` / `ig.prior_data_simpeg()`. The `.gex` low-pass filters
  and gate integration are applied by INTEGRATE on top of SimPEG's
  `Simulation1DLayered`; agreement with GA-AEM is ~1 % (LM) / ~0.2 % (HM) on Daugaard tTEM.

## Development

The `main` branch is the most stable, with less frequent updates but larger changes.

The `develop` branch contains the current development code and may be updated frequently. Some functions and examples may be broken.

To get the source code:

    git clone https://github.com/AUProbGeo/integrate_module.git

An extra set of tests and examples is in the `experimental` submodule, a private repository
(https://github.com/cultpenguin/integrate_module_experimental/). It is not needed to use INTEGRATE.
Please ask the developers for access if needed. With access, get it with:

    git submodule update --init experimental


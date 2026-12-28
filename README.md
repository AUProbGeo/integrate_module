# INTEGRATE Python Module

[![Build Status](https://github.com/AUProbGeo/integrate_module/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/AUProbGeo/integrate_module/actions/workflows/docs.yml)
[![PyPI](https://badge.fury.io/py/integrate-module.svg)](https://badge.fury.io/py/integrate-module)
[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://auprobgeo.github.io/integrate_module/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

INTEGRATE is a Python module for fast, localized probabilistic inversion of geophysical data (e.g. electromagnetic / TDEM and borehole data) using informed prior models and HDF5 files (`DATA.h5`, `PRIOR.h5`, `POST.h5`).

## Installation

Requires Python 3.11+:

```bash
uv pip install integrate_module
# or: pip install integrate_module
```

**Note on `anemone-core`:** `anemone` is the default EM forward backend (with GA-AEM and SimPEG as alternatives). The PyPI release (`anemone-core` 0.1.1) has a bug for dual-moment systems with `gate_integration='boxcar'` (the default `'centre'` is unaffected). After installing via `pip` / `uv pip`, replace it with the GitHub version (not needed when using `uv sync` from source):

```bash
uv pip install --upgrade "anemone-core @ git+https://github.com/hydrogeophysicsgroup/anemone"
```

For full installation instructions — including `uv`/`pip`/`conda` environments, optional extras (`[jax-cuda]`, `[dev]`, `[docs]`, `[ml]`, `[examples]`), GPU setup, and GA-AEM — see [doc/install.rst](doc/install.rst) or the [online documentation](https://auprobgeo.github.io/integrate_module/install.html).

## Quickstart

```python
import integrate as ig

files = ig.get_case_data(case='DAUGAARD')
f_data_h5 = files[0]
file_gex = ig.get_gex_file_from_data(f_data_h5)

f_prior_h5 = ig.prior_model_layered(N=100000, lay_dist='chi2', NLAY_deg=4,
                                    RHO_min=1, RHO_max=3000, f_prior_h5='PRIOR.h5')
f_prior_data_h5 = ig.prior_data_em(f_prior_h5, file_gex, doMakePriorCopy=False)
f_post_h5 = ig.integrate_rejection(f_prior_data_h5, f_data_h5, f_post_h5='POST.h5')

ig.plot_profile(f_post_h5, i1=1, i2=2000, im=1)
```

## Documentation

- [Online documentation & example gallery](https://auprobgeo.github.io/integrate_module/)
- [Installation & GPU setup](doc/install.rst)
- [Workflow overview](doc/workflow.rst) and [Getting started](doc/gettingstarted.rst)
- [HDF5 data formats](doc/format.rst), [boreholes](doc/format_wells.rst), and [posterior queries](doc/format_query.rst)

## Development

`main` is the stable branch; `develop` tracks active development.

```bash
git clone https://github.com/AUProbGeo/integrate_module.git
cd integrate_module
uv sync --inexact --extra dev
```

An optional private `experimental` submodule contains extra tests and examples (`git submodule update --init experimental` if you have access).

## Citation

If you use INTEGRATE in your work, please cite:

> Hansen, T. M., Falk, F. A., Jørgensen, F., & Nørgaard, J. (2027). INTEGRATE — a Python package for fast localized probabilistic inversion using informed priors, applied to EM data. *Computers & Geosciences*, 219, 106288. https://doi.org/10.1016/j.cageo.2026.106288

```bibtex
@article{HANSEN2027106288,
  title   = {INTEGRATE — a Python package for fast localized probabilistic inversion using informed priors, applied to EM data},
  author  = {Thomas Mejer Hansen and Frederik Alexander Falk and Flemming Jørgensen and Jesper Nørgaard},
  journal = {Computers & Geosciences},
  volume  = {219},
  pages   = {106288},
  year    = {2027},
  issn    = {0098-3004},
  doi     = {10.1016/j.cageo.2026.106288},
  url     = {https://www.sciencedirect.com/science/article/pii/S0098300426001858}
}
```

## Acknowledgments

This work is part of the [INTEGRATE project](https://integrate.nu/) (https://integrate.nu/), funded by Innovation Fund Denmark, Grant #2081-00009B.

## License

MIT License — see [LICENSE](LICENSE).

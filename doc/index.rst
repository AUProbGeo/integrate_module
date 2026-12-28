==============================================================================
INTEGRATE: Fast Probabilistic inversion of EM data using informed prior models
==============================================================================
Last updated: |today| (version |version|).

INTEGRATE provides a Python module and methods for fast probabilistic inversion of local information (e.g. electromagnetic (EM) data and well-log data) using informed prior models [HANSEN2027]_. If you use INTEGRATE in your work, please cite [HANSEN2027]_.

The module covers the full probabilistic workflow:

Prior modeling
   Generate realizations quantifying subsurface knowledge, such as lithological layers and resistivity-lithology relations (see [MADSEN2023]_, [NORGAARD2026]_, [GEOPRIOR1D]_). Built-in prior generators are described in :doc:`prior`.

Forward modeling
   Forward-model each data type from the prior. For EM data, ``anemone`` [anemone]_ (`PyPI <https://pypi.org/project/anemone-core/>`_) is the default backend, with GA-AEM [GA-AEM]_ [FALK2025]_ and SimPEG [SimPEG]_ as alternatives. See :doc:`prior_data`.

Probabilistic inversion
   1D localized probabilistic inversion using the **Localized Rejection Sampler** [HANSEN2021]_ and **Machine Learning** [HANSENFINLAY2022]_, supporting multiple data types, multiple forward models, and joint inversion. See :doc:`rejection`.

Analysis and querying
   Visualization (1D, 2D profiles/maps, 3D rendering), uncertainty quantification, and posterior probability/percentile/volume queries. See :doc:`plotting` and :doc:`format_query`.

Getting started
===============

- Install the module: :doc:`install`
- Overview of the five-stage workflow: :doc:`workflow`
- Step-by-step tutorial: :doc:`gettingstarted`
- Runnable examples: :doc:`example gallery <auto_examples/index>` (start with :doc:`getting started <auto_examples/10_getting_started/index>`)

About
=====

Developed as part of the `INTEGRATE project <https://integrate.nu/>`_ [HANSEN2025]_ to provide probabilistic support tools for quantifying raw material resources close to where they are utilized. Source code is hosted on `GitHub <https://github.com/AUProbGeo/integrate_module>`_ and released under the `MIT License <https://github.com/AUProbGeo/integrate_module/blob/main/LICENSE>`_.

Contents
========

.. toctree::
   :maxdepth: 3

   install
   environment
   gettingstarted
   format
   format_wells
   format_query
   prior
   prior_data
   rejection
   workflow
   plotting
   cli
   auto_examples/index
   contributions
   references
   modules

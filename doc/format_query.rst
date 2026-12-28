.. _format_query:

Query Tool
==========

Overview
--------

The INTEGRATE query tool evaluates geological queries against a posterior
ensemble, returning either a **probability** or **percentiles** per survey
sounding, or the **total volume or area** over a set of soundings:

* **Probability queries** (``"constraints"``): fraction of realizations
  satisfying condition(s) at each sounding (e.g. *cumulative clay thickness
  > 10 m within 0–30 m*).
* **Percentile queries** (``"metric"``): P5/P50/P95 of a metric at each
  sounding (e.g. *median Sand+Grus thickness above the water table*).
* **Volume / area queries** (:ref:`query_volume`): sums a query over soundings
  weighted by Voronoi cell area (e.g. *total producible raw-material volume*,
  or *area where a probability query holds*).

Queries can be written as Python dicts / JSON files, or translated from plain
English with an LLM via :func:`integrate.integrate_query.query_from_text`.
All query functions read posterior realizations from ``/i_use`` by default
(override with ``i_use_key``, see :ref:`query_i_use_key`).

Key functions (full signatures in :mod:`integrate.integrate_query`):

* ``ig.query()``, ``ig.query_probability()``, ``ig.query_percentile()``,
  ``ig.query_volume()`` — run queries (``ig.query`` dispatches automatically)
* ``ig.query_plot()``, ``ig.query_percentile_plot()`` — visualize results
* ``ig.save_query()``, ``ig.load_query()`` — JSON persistence
* ``ig.prior_describe()``, ``ig.get_prior_model_info()`` — inspect prior models
* ``ig.sounding_cell_area()``, ``ig.find_coherent_area()``,
  ``ig.region_volumes()`` — Voronoi areas and coherent regions
* ``ig.query_from_text()``, ``ig.title_from_json()``, ``ig.query_test_llm()``
  — LLM helpers


Query Dict Format
-----------------

Probability Queries
~~~~~~~~~~~~~~~~~~~

A probability query has a ``"constraints"`` list combined with logical **AND**
(all constraints must hold simultaneously). Unknown keys raise ``ValueError``.

.. list-table::
   :header-rows: 1
   :widths: 22 12 20 20 26

   * - Field
     - Type
     - Required
     - Valid values
     - Description
   * - ``im``
     - int
     - always
     - 1, 2, 3, …
     - Prior model index
   * - ``classes``
     - list[int]
     - DISCRETE only
     - class IDs from model
     - Match any of these class IDs
   * - ``value_comparison``
     - str
     - CONTINUOUS / SCALAR
     - ``"<"``, ``"<="``, ``">"``, ``">="``
     - Compare model value against threshold
   * - ``value_threshold``
     - float
     - CONTINUOUS / SCALAR
     - any float
     - Threshold for the value comparison
   * - ``thickness_mode``
     - str
     - depth models only
     - ``"cumulative"``, ``"first_occurrence"``, ``"from_surface"``
     - How to aggregate thickness of matching layers
   * - ``thickness_comparison``
     - str
     - depth models only
     - ``">"``, ``"<"``, ``">="``, ``"<="``
     - Operator applied to computed thickness
   * - ``thickness_threshold``
     - float
     - depth models only
     - any float [m]
     - Thickness threshold in metres
   * - ``depth_min``, ``depth_max``
     - float
     - optional
     - any float [m]
     - Fixed depth interval bounds
   * - ``depth_min_im``, ``depth_max_im``
     - int
     - optional
     - SCALAR model ``im``
     - Per-realization depth bounds from a scalar model
   * - ``negate``
     - bool
     - optional
     - ``true`` / ``false`` (default ``false``)
     - Invert the constraint result

**``thickness_mode`` values:**

* ``"cumulative"``: sum of all matching layers in the depth interval.
* ``"first_occurrence"``: thickness of the first contiguous matching run at any
  depth in the interval.
* ``"from_surface"``: thickness of the contiguous matching run starting at the
  surface (or ``depth_min``); 0 if the top layer does not match (use this for
  overburden).

**Model types & cross-model bounds:**

* **DISCRETE**: use ``classes`` (not ``value_comparison`` / ``value_threshold``).
* **CONTINUOUS**: use ``value_comparison`` + ``value_threshold`` together with
  thickness fields.
* **SCALAR** *(depth range = 0, e.g. water table)*: use ``value_comparison`` +
  ``value_threshold`` (or ``classes`` for discrete scalars) and **omit all
  thickness and depth fields**.
* **Cross-model bounds**: ``depth_min_im`` / ``depth_max_im`` take a SCALAR
  model ``im`` as a per-realization depth bound (e.g. *above the water table*).
  When combined with fixed ``depth_min`` / ``depth_max``, the tighter bound is
  used.


Percentile & Volume Queries
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A **percentile query** has a ``"metric"`` dict (the same fields as a constraint
minus ``thickness_comparison``, ``thickness_threshold``, ``negate``; only
``im`` is needed for SCALAR models) and an optional ``"percentiles"`` list
(default ``[5, 50, 95]``). It may also include ``"constraints"`` to gate the
metric: the metric is counted only in realizations where all constraints hold,
and is 0 otherwise.

A **volume query** adds ``"query_type": "volume"`` (with ``"metric"``,
``"constraints"``, or both) so ``ig.query()`` routes it to
:func:`integrate.integrate_query.query_volume` (see :ref:`query_volume`).

.. code-block:: python

    # Gated percentile query (raw-material thickness only where overburden < 2 m)
    query = {
        "metric": {"im": 2, "classes": [5], "thickness_mode": "cumulative"},
        "constraints": [
            {"im": 2, "classes": [1, 2, 3, 4], "thickness_mode": "from_surface",
             "thickness_comparison": "<", "thickness_threshold": 2.0}
        ],
        "percentiles": [5, 50, 95],
    }

Save and reload query dicts as JSON with ``ig.save_query(query, 'q.json')`` and
``ig.load_query('q.json')``.


Running Queries
---------------

Discovering Available Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Inspect all models, types, depth ranges, and class IDs in a prior file with:

.. code-block:: python

    import integrate as ig

    ig.prior_describe(f_prior_h5)
    # Or inspect one model programmatically:
    info = ig.get_prior_model_info(f_prior_h5, im=2)


Probability & Percentile Queries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    import numpy as np
    import integrate as ig

    # ig.query() dispatches to query_probability, query_percentile, or query_volume
    P, meta = ig.query(f_post_h5, prob_query)
    print(f"N={meta['N_data']}, mean P={np.nanmean(P):.3f}")

    pct_values, meta = ig.query(f_post_h5, pct_query)
    print(f"Spatial mean P50={np.nanmean(pct_values[:, 1]):.1f} m")

* **Probability returns** ``P`` of shape ``(N_data,)`` in ``[0, 1]`` and
  ``meta`` with keys ``'X'``, ``'Y'``, ``'N_data'``, ``'N_post'``, ``'i_use'``,
  ``'i_use_query'``, ``'i_use_key'``.
* **Percentile returns** ``pct_values`` of shape ``(N_data, n_percentiles)``
  and ``meta`` adding ``'percentiles'``.
* Uninverted soundings are ``NaN`` (see :ref:`query_not_inverted`).


.. _query_i_use_key:

Choosing the Realizations: ``i_use_key``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``i_use_key='i_use_3d'`` (default ``'i_use'``) to any query function to
evaluate against another ``[Np, Nr]`` realization-index dataset in ``POST.h5``
(see :doc:`format`). Missing keys raise a ``KeyError`` listing available 2-D
integer datasets. The columns of ``/i_use`` are independent across soundings,
which does not affect per-sounding queries but does affect spatial totals (see
:ref:`query_volume`).

.. _query_not_inverted:

Soundings that were not inverted
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When only part of a survey was inverted (``ip_range`` in
``ig.integrate_rejection``), uninverted soundings return ``NaN`` in ``ig.query``
and are excluded from ``ig.query_volume`` (their count is reported in
``meta['n_not_inverted']``). Use ``np.nanmean`` for spatial averages. Other
index sets such as ``/i_use_3d`` are used as stored.


.. _query_volume:

Volume and Area Queries
~~~~~~~~~~~~~~~~~~~~~~~

:func:`integrate.integrate_query.query_volume` sums a query over soundings
weighted by each sounding's Voronoi cell area ``A_i`` (clipped to the survey
outline):

.. list-table::
   :header-rows: 1
   :widths: 28 40 32

   * - Query dict has
     - Summed per sounding *i*, realization *r*
     - Result
   * - ``"metric"``
     - ``metric[i,r] * A_i``
     - volume [m³]
   * - ``"constraints"``
     - ``valid[i,r] * A_i``
     - area [m²] where constraints hold
   * - both
     - ``metric[i,r] * valid[i,r] * A_i``
     - gated volume [m³] (e.g. producible volume)

**Two methods for the percentiles of the total** (both give the same mean):

* ``method='sounding'`` *(default)*: sums per-sounding percentiles × ``A_i``
  (equivalent to ``ig.region_volumes(pct_values, area)``). Treats all soundings
  as simultaneously at P5/P95, so the P5–P95 range is too wide.
* ``method='realization'``: sums each realization column *r* across soundings
  to get ``V_r`` and takes percentiles of ``V_r``. Accurate with 3D
  realizations (``i_use_key='i_use_3d'``); with independent 1D ``/i_use``
  columns the range is too narrow.

**Selecting soundings with ``area=``:**

* ``None`` (default): all soundings, Voronoi cells clipped to survey outline.
* dict with ``mask`` and ``cell_area`` (e.g. from ``ig.find_coherent_area``).
* index array (e.g. ``AREA['idx']``) or boolean mask ``(N,)`` (e.g. ``P > 0.5``).
* ``shapely`` polygon: cells clipped to the polygon.

To combine multiple areas, sum ``meta['V_real']`` (with ``method='realization'``)
before taking percentiles.

**Returns** ``V_pct`` ``(n_percentiles,)`` and ``meta`` with keys ``'V_real'``,
``'mean'``, ``'percentiles'``, ``'method'``, ``'i_use_key'``, ``'unit'``
(``'m3'``, ``'m2'``, or ``'value*m2'``), ``'mask'``, ``'cell_area'``,
``'area_m2'``, ``'n_sounding'``, ``'n_not_inverted'``, ``'N_real'``.


Visualising Results
~~~~~~~~~~~~~~~~~~~

``ig.query_plot()`` produces **one figure**: an XY probability map when ``ip``
is omitted, or a single-point detail view when ``ip=<int>`` is given.

.. code-block:: python

    ig.query_plot(P, meta, title='Clay > 10 m', hardcopy='clay_map')
    ig.query_plot(P, meta, ip=1000, query_dict=prob_query, f_post_h5=f_post_h5)
    ig.query_percentile_plot(pct_values, meta, query_text=text,
                             interpretation=interp, text_panel=True)


Examples
--------

1. Discrete Multi-Constraint AND (with ``from_surface`` and ``negate``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Sand+Grus (classes 1, 2) > 20 m within 0–30 m AND at least 3 m at the surface.*

.. code-block:: python

    query = {
        "constraints": [
            {"im": 2, "classes": [1, 2], "thickness_mode": "cumulative",
             "thickness_comparison": ">", "thickness_threshold": 20.0,
             "depth_min": 0.0, "depth_max": 30.0},
            {"im": 2, "classes": [1, 2], "thickness_mode": "from_surface",
             "thickness_comparison": "<", "thickness_threshold": 3.0,
             "depth_min": 0.0, "depth_max": 30.0, "negate": True},
        ]
    }
    P, meta = ig.query(f_post_h5, query)
    ig.query_plot(P, meta)

2. Continuous Model Constraint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Resistivity (im=1) < 100 Ω·m for at least 25 m within 0–50 m.*

.. code-block:: python

    query = {
        "constraints": [
            {"im": 1, "value_comparison": "<", "value_threshold": 100.0,
             "thickness_mode": "cumulative", "thickness_comparison": ">=",
             "thickness_threshold": 25.0, "depth_min": 0.0, "depth_max": 50.0}
        ]
    }
    P, meta = ig.query(f_post_h5, query)

3. Scalar Model Constraint
~~~~~~~~~~~~~~~~~~~~~~~~~~

*Water table (im=3, scalar) shallower than 5 m (omit thickness/depth fields).*

.. code-block:: python

    query = {"constraints": [{"im": 3, "value_comparison": "<", "value_threshold": 5.0}]}
    P, meta = ig.query(f_post_h5, query)

4. Percentile Query with Cross-Model Depth Bound
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*P5/P50/P95 of cumulative Sand+Grus thickness above the water table (im=3).*

.. code-block:: python

    query = {
        "metric": {"im": 2, "classes": [1, 2], "thickness_mode": "cumulative",
                   "depth_min": 0.0, "depth_max_im": 3},
        "percentiles": [5, 50, 95],
    }
    pct_values, meta = ig.query(f_post_h5, query)
    ig.query_percentile_plot(pct_values, meta)

5. Producible Volume in a Grown Area (3D Realizations)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Raw material (class 5) where overburden < 2 m, over a connected high-P area.*

.. code-block:: python

    P_raw, meta = ig.query(f_post_h5, {"constraints": [
        {"im": 2, "classes": [5], "thickness_mode": "cumulative",
         "thickness_comparison": ">", "thickness_threshold": 10.0}]})
    AREA = ig.find_coherent_area(meta['X'], meta['Y'], P_raw,
                                 p_min=0.5, X_center=x0, Y_center=y0)

    vol_query = {
        "metric": {"im": 2, "classes": [5], "thickness_mode": "cumulative"},
        "constraints": [
            {"im": 2, "classes": [1, 2, 3, 4], "thickness_mode": "from_surface",
             "thickness_comparison": "<", "thickness_threshold": 2.0}],
    }
    V_pct, meta_v = ig.query_volume(f_post_h5, vol_query, area=AREA,
                                    method='realization', i_use_key='i_use_3d')


LLM-Powered Query Tools
-----------------------

:func:`integrate.integrate_query.query_from_text` uses
`LiteLLM <https://docs.litellm.ai>`_ (``pip install litellm``) to translate
plain English into a probability, percentile, or volume query dict using the
model metadata from ``f_prior_h5``. Set the provider's API key (e.g.
``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY``, or ``OLLAMA_API_BASE``; see
:doc:`environment`). Any LiteLLM model string works — e.g.
``'anthropic/claude-sonnet-5-6'`` (default), ``'openai/gpt-4o'``, or local
``'ollama_chat/qwen3:latest'``.

Verify connectivity first with ``ig.query_test_llm(model=...)``, then translate,
inspect ``interpretation``, execute, and save for reuse:

.. code-block:: python

    import integrate as ig

    ig.query_test_llm(model='anthropic/claude-sonnet-5-6')

    text = "Probability that sand and gravel above the water table exceed 5 m"
    query_dict, interpretation, system_prompt = ig.query_from_text(
        text, f_prior_h5=f_prior_h5, model='anthropic/claude-sonnet-5-6',
    )
    print("Interpretation:", interpretation)   # always check before running

    P, meta = ig.query(f_post_h5, query_dict)
    ig.query_plot(P, meta, query_text=text, interpretation=interpretation,
                  text_panel=True, hardcopy='sand_above_wl')
    ig.save_query(query_dict, 'sand_above_wl.json')

* Useful options on ``query_from_text``: ``verbose=True`` (print prompt and raw
  response), ``context=`` (extra vocabulary string or file), ``system_prompt=``
  (override prompt), ``max_tokens=16000``.
* For volume queries translated from text, ``area``, ``method``, and
  ``i_use_key`` are passed to ``ig.query(f_post_h5, query_dict, ...)`` (the LLM
  does not know your regions).
* **Unsupported queries**: if a question cannot be expressed in the schema, the
  LLM returns ``UNSUPPORTED: <reason>`` and ``query_from_text`` raises
  ``ValueError``.
* **Titles from existing queries**:
  ``title = ig.title_from_json(query_or_path, f_prior_h5=f_prior_h5)`` generates
  a short plain-English title from a query dict or JSON path. It returns ``''``
  without raising if the LLM is unavailable (control verbosity with
  ``showInfo=0|1|2``).


See Also
--------

* :doc:`format` — General HDF5 data format specifications
* :doc:`format_wells` — Borehole data format and integration workflow
* :doc:`workflow` — Complete inversion workflow

Examples
--------

* :doc:`Query tool in use <auto_examples/60_query/integrate_query>`
* :doc:`Raw-material volumes at Daugaard <auto_examples/85_rawmaterial/integrate_rawmaterial_daugaard>`
* :doc:`Competing priors, compared with the same data <auto_examples/50_hypothesis/integrate_daugaard_multi_prior>`

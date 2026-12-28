.. _format_wells:

Borehole Data Format
====================

Overview
--------

INTEGRATE supports joint inversion of borehole (well-log) lithology
observations with geophysical surveys such as EM data. Logged lithology is
treated as an *uncertain* observation rather than a hard constraint, following
[NORGAARD2026]_.

Key functions (full API in :mod:`integrate.integrate_borehole` and
:mod:`integrate.integrate_io`):

* **High-level**: ``save_borehole_data()`` (one-call wrapper: prior + gridded
  observed data), ``prior_data_borehole()`` (dispatcher to
  ``prior_data_borehole_class_mode()`` / ``prior_data_borehole_class_layer()``).
* **Weighting & low-level**: ``get_weight_from_position()``,
  ``rescale_P_obs_temperature()``, ``Pobs_to_datagrid()``,
  ``compute_P_obs_discrete()``, ``welllog_compute_P_obs_class_mode()``.
* **I/O & plotting**: ``write_borehole()``, ``read_borehole()``,
  ``plot_boreholes()``.


Borehole Data Structure
-----------------------

A borehole is represented as a Python dictionary:

.. code-block:: python

    BH = {
        'depth_top':    [0, 8, 12, 16, 34],        # Top depths [m], strictly increasing
        'depth_bottom': [8, 12, 16, 28, 36],       # Bottom depths [m], same length
        'class_obs':    [1, 2, 1, 5, 4],           # Lithology class IDs (matching prior /M2)
        'class_prob':   [0.9, 0.9, 0.9, 0.9, 0.9], # Confidence 0-1 (scalar or array; default 0.8)
        'X': 498832.5,                             # UTM Easting [m]
        'Y': 6250843.1,                            # UTM Northing [m]
        'name': '65.795',                          # Optional identifier
        'method': 'mode_probability',              # 'mode_probability' (default) or 'layer_probability'
        'elevation': 42.5,                         # Optional ground elevation [m a.s.l.] (plotting only)
    }

Optional per-borehole weighting keys (used by ``save_borehole_data`` when the
corresponding keyword argument is not passed; negative values are treated as
unset):

* ``range_xyz`` *(default 300 m)*: spatial distance scale [m].
* ``range_data`` *(default 1,000,000 — effectively no cutoff)*: dimensionless
  EM data-misfit scale.
* ``range_data_nan_freq`` *(default 0.8)*: minimum fraction of non-NaN soundings
  required for automatic gate selection in data-distance computation (ignored if
  ``range_data_i_use`` is set).
* ``range_data_i_use``: explicit list of gate indices (e.g. ``[0, 1, 2, 3]``)
  for data-distance computation.

When ``elevation`` is set and non-zero, :func:`integrate.integrate_plot.plot_boreholes`
switches its shared Y-axis from depth to absolute elevation (m a.s.l.); it has
no effect on inversion.

JSON I/O and Plotting
~~~~~~~~~~~~~~~~~~~~~

``ig.write_borehole()`` and ``ig.read_borehole()`` save and load either a single
borehole dict (JSON object) or a list of dicts (JSON array), automatically
converting NumPy arrays to plain Python lists:

.. code-block:: python

    import integrate as ig

    ig.write_borehole([BH1, BH2], 'all_boreholes.json', showInfo=1)
    BHOLES = ig.read_borehole('all_boreholes.json', showInfo=1)

    # Plot lithology sticks (accepts dicts, list of dicts, or JSON path)
    ig.plot_boreholes(BHOLES, f_prior_h5='PRIOR.h5')


HDF5 Storage
------------

Borehole data follows the general ``PRIOR.h5`` / ``DATA.h5`` conventions in
:doc:`format`:

* In ``PRIOR.h5``: ``/M2`` holds the discrete lithology prior (with ``x``,
  ``class_id``, ``class_name``, ``cmap`` attributes), and each borehole adds a
  ``/D<id>`` dataset of shape ``(N_realizations, N_intervals)`` storing the
  extracted lithology class per borehole interval (with a ``class_id``
  attribute).
* In ``DATA.h5``: each borehole adds a ``/D<id>`` group with
  ``noise_model='multinomial'``, ``d_obs`` of shape ``(Np, Nclass, Nm)`` (class
  probabilities per survey point and interval), ``i_use`` ``(Np, 1)``, and
  ``id_prior`` pointing to the matching ``/D<id>`` in ``PRIOR.h5``.


Workflow
--------

Use ``ig.save_borehole_data()`` in a loop (one call per borehole) and pass the
returned data IDs to ``ig.integrate_rejection()``:

.. note::

   ``save_borehole_data`` writes into the prior file you pass to it. Pass the
   same file that ``integrate_rejection`` will use (e.g. ``f_prior_data_h5`` if
   ``prior_data_em`` made a copy, or call ``prior_data_em(..., doMakePriorCopy=False)``).

.. code-block:: python

    import integrate as ig

    BHOLES = ig.read_borehole('all_boreholes.json')
    id_borehole_list = []

    for BH in BHOLES:
        id_prior, id_out = ig.save_borehole_data(
            f_prior_data_h5, f_data_h5, BH,
            im_prior=2,          # lithology model /M2
            range_data=2,        # data-misfit scale (overrides BH['range_data'])
            range_xyz=300,       # distance scale [m] (overrides BH['range_xyz'])
            showInfo=1,
        )
        id_borehole_list.append(id_out)

    # Joint inversion: EM (/D1) + all boreholes
    f_post_h5 = ig.integrate_rejection(
        f_prior_data_h5, f_data_h5,
        id_use=[1] + id_borehole_list,
        parallel=True,
    )

Internally, ``save_borehole_data()`` runs three steps: (1) ``prior_data_borehole()``
to extract prior borehole data into ``f_prior_data_h5``, (2) ``Pobs_to_datagrid()``
to extrapolate the observation across the survey grid with distance weighting,
and (3) ``save_data_multinomial()`` to write the gridded probabilities to
``f_data_h5``. It returns ``(id_prior, id_out)``.

Parameter precedence for ``range_data``, ``range_xyz``,
``range_data_nan_freq``, and ``range_data_i_use`` is: explicit keyword argument
> non-negative key in ``BH`` > built-in default.

**Integration methods** (``BH['method']``):

* ``'mode_probability'`` *(recommended)*: extracts the mode lithology of each
  prior realization within each observed depth interval
  (``prior_data_borehole_class_mode``).
* ``'layer_probability'``: converts intervals directly to layer probabilities
  via ``prior_data_identity`` without mode extraction
  (``prior_data_borehole_class_layer``).

**Overlapping influence zones & performance**: multiple boreholes with
overlapping ``range_xyz`` are combined automatically as independent multinomial
constraints. Class extraction is vectorized in a single process (``parallel``
and ``Ncpu`` are accepted for compatibility but have no effect); smaller
``range_xyz`` reduces the number of affected soundings.


Distance-Based Weighting
------------------------

Each borehole observation is extrapolated to survey points using the product of
a spatial Gaussian weight ``w_dis`` and an EM data-similarity weight ``w_data``,
converted into an annealing temperature ``T`` via
:func:`integrate.integrate_borehole.rescale_P_obs_temperature`:

.. math::

    w_{data} = \exp\left(-\frac{\sum_g |\Delta d_g|^2}{range_{data}^2}\right),
    \qquad
    w_{dis} = \exp\left(-\frac{d^2}{range_{xyz}^2}\right),
    \qquad
    T = \frac{1}{w_{data}\, w_{dis}}

* At the borehole with matching EM data, ``T ≈ 1`` (full confidence).
* As distance ``d`` or EM data misfit ``Δd_g`` (over the gates selected by
  ``range_data_nan_freq`` / ``range_data_i_use``) grows, ``T`` increases and
  flattens the class probabilities toward uniform.
* ``T`` is capped at 100; points with ``T >= 100`` are ignored (``i_use = 0``,
  data set to ``NaN``).

Note that :func:`integrate.integrate_borehole.get_weight_from_position` defaults
to ``range_xyz=400, range_data=2``, whereas
:func:`integrate.integrate_borehole.save_borehole_data` defaults to
``range_xyz=300, range_data=1e6`` — pass both explicitly when needed.

Compute and plot the weight map directly with:

.. code-block:: python

    w_combined, w_dis, w_data, i_ref = ig.get_weight_from_position(
        f_data_h5, x_well=BH['X'], y_well=BH['Y'],
        range_xyz=300, range_data=2, doPlot=True,
    )


See Also
--------

* :doc:`format` — General HDF5 data format specifications
* :doc:`prior_data` — Prior data generation (EM, borehole, identity)
* :doc:`workflow` — Complete inversion workflow

Examples
--------

* :doc:`Borehole data representation and integration <auto_examples/30_data/integrate_boreholes>`
* :doc:`Complete workflow with boreholes <auto_examples/20_workflow/integrate_workflow>`
* :doc:`Raw-material assessment with borehole data (Daugaard) <auto_examples/85_rawmaterial/integrate_rawmaterial_daugaard>`

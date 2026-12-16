.. _format_wells:

Borehole Data Format
====================

Overview
--------

INTEGRATE supports integration of borehole (well log) data with geophysical surveys such as electromagnetic (EM) data. Boreholes provide direct observations of subsurface lithology at discrete depth intervals, which can be combined with spatially extensive geophysical data to improve characterization across the entire survey area.

The approach used here -- treating logged lithology as an *uncertain* observation rather than a hard constraint -- follows [NORGAARD2026]_.

This document describes:

1. How borehole data is structured and stored
2. The workflow for incorporating boreholes into probabilistic inversion
3. Distance-based weighting for spatial extrapolation
4. File formats and data structures

Core Functionality
------------------

Borehole handling is implemented in the ``integrate_borehole`` module with the following key functions:

* ``prior_data_borehole()``: Compute and save prior borehole data (dispatcher — recommended entry point)
* ``prior_data_borehole_class_mode()``: Prior data using mode class extraction from prior realizations
* ``prior_data_borehole_class_layer()``: Prior data using direct layer-probability approach
* ``save_borehole_data()``: **One-call wrapper** — compute and save both prior and observed data for a borehole
* ``compute_P_obs_discrete()``: Low-level: compute observation probability from discrete lithology intervals
* ``rescale_P_obs_temperature()``: Apply temperature annealing for distance-based weighting
* ``Pobs_to_datagrid()``: Extrapolate point observations to survey grid with distance weighting
* ``get_weight_from_position()``: Calculate spatial and data-similarity weights
* ``welllog_compute_P_obs_class_mode()``: Observation probabilities from a well log, using mode class extraction

Borehole Data Structure
-----------------------

Borehole Dictionary Format
~~~~~~~~~~~~~~~~~~~~~~~~~~

Boreholes are represented as Python dictionaries containing lithology observations and spatial coordinates:

.. code-block:: python

    BH = {
        'depth_top':    [0, 8, 12, 16, 34],           # Top depths (m)
        'depth_bottom': [8, 12, 16, 28, 36],           # Bottom depths (m)
        'class_obs':    [1, 2, 1, 5, 4],               # Lithology class IDs
        'class_prob':   [0.9, 0.9, 0.9, 0.9, 0.9],    # Confidence (0-1)
        'X': 498832.5,                                  # UTM Easting
        'Y': 6250843.1,                                 # UTM Northing
        'name': '65.795',                               # Borehole identifier
        'method': 'mode_probability',                   # Integration method
        'elevation': 42.5                               # Ground-surface elevation (m a.s.l.) — optional
    }

**Field Descriptions:**

``depth_top``
    Array of top depths for each lithology interval (meters below surface). Must be strictly increasing.

``depth_bottom``
    Array of bottom depths for each lithology interval (meters below surface). Must match length of ``depth_top``.

``class_obs``
    Array of observed lithology class IDs corresponding to each depth interval. Values must match ``class_id`` defined in prior model.

``class_prob``
    Confidence level (0-1) for each observation. Can be:

    * Scalar: applies same confidence to all intervals
    * Array: per-interval confidence specification
    * Default: 0.8 (used when ``class_prob`` is not given)

``X``, ``Y``
    Spatial coordinates in UTM projection (meters). Used for distance-based weighting.

``name``
    Optional string identifier for the borehole.

``method``
    Integration method. Options: ``'mode_probability'`` (recommended), ``'layer_probability'``.

``elevation``
    **Optional.** Ground-surface elevation of the borehole in metres above sea level (m a.s.l.).
    When set to a non-zero value, :func:`integrate.integrate_plot.plot_boreholes` switches to elevation mode: the shared
    Y-axis shows absolute elevation instead of depth, and each borehole is vertically positioned
    at its surface elevation.  Boreholes without this key (or with ``elevation=0``) are placed at
    elevation 0 m a.s.l. in the plot.  This field has **no effect on inversion**.

``range_data``
    **Optional.** Data-space similarity radius used when calling
    :func:`integrate.integrate_borehole.save_borehole_data` without an explicit ``range_data`` argument.
    Survey points whose EM data response is similar to the borehole location
    receive higher weight; more dissimilar points are down-weighted.
    Only used if present and non-negative; a negative value is treated as unset.
    Default: 1,000,000 (effectively no data-similarity cutoff).

``range_xyz``
    **Optional.** Distance scale [m] used when calling
    :func:`integrate.integrate_borehole.save_borehole_data` without an explicit ``range_xyz`` argument.
    Survey points further than this distance from the borehole location
    are effectively unaffected by the borehole observation.
    Only used if present and non-negative; a negative value is treated as unset.
    Default: 300 m.

``range_data_nan_freq``
    **Optional.** NaN-frequency threshold (0–1) for automatic data-gate selection
    when computing data-space similarity inside :func:`integrate.integrate_borehole.get_weight_from_position`.
    Gates where fewer than this fraction of soundings have non-NaN values are
    excluded from the data-distance computation.
    Default: 0.8. Ignored when ``range_data_i_use`` is also set.

``range_data_i_use``
    **Optional.** Explicit list of gate/channel indices (integers) to use for the
    data-distance computation, e.g. ``[0, 1, 2, 3]``. When provided, overrides the
    ``range_data_nan_freq`` automatic gate selection entirely. A NaN check at the reference
    sounding is still applied. Default: not set (use ``range_data_nan_freq``).

JSON File Format
~~~~~~~~~~~~~~~~

Borehole dictionaries can be saved to and loaded from human-readable JSON files
using ``ig.write_borehole()`` and ``ig.read_borehole()``. A JSON file may contain
either a **single borehole** (JSON object) or **many boreholes** (JSON array).

Single borehole file (``borehole_65.795.json``):

.. code-block:: json

    {
      "name": "65.795",
      "X": 498832.5,
      "Y": 6250843.1,
      "depth_top":    [0, 8, 12, 16, 34],
      "depth_bottom": [8, 12, 16, 28, 36],
      "class_obs":    [1, 2, 1, 5, 4],
      "class_prob":   [0.9, 0.9, 0.9, 0.9, 0.9],
      "method": "mode_probability",
      "elevation": 42.5
    }

Multi-borehole file (``all_boreholes.json``):

.. code-block:: json

    [
      {
        "name": "65.795",
        "X": 498832.5,
        "Y": 6250843.1,
        "depth_top":    [0, 8, 12, 16, 34],
        "depth_bottom": [8, 12, 16, 28, 36],
        "class_obs":    [1, 2, 1, 5, 4],
        "class_prob":   [0.9, 0.9, 0.9, 0.9, 0.9],
        "method": "mode_probability",
        "elevation": 42.5
      },
      {
        "name": "65.732",
        "X": 499100.0,
        "Y": 6251200.0,
        "depth_top":    [0, 5, 15, 25],
        "depth_bottom": [5, 15, 25, 40],
        "class_obs":    [2, 1, 3, 2],
        "class_prob":   [0.8, 0.8, 0.8, 0.8],
        "method": "mode_probability",
        "elevation": 38.1
      }
    ]

Borehole with explicit distance-weighting radii (``borehole_65.795_local.json``):

.. code-block:: json

    {
      "name": "65.795",
      "X": 498832.5,
      "Y": 6250843.1,
      "depth_top":    [0, 8, 12, 16, 34],
      "depth_bottom": [8, 12, 16, 28, 36],
      "class_obs":    [1, 2, 1, 5, 4],
      "class_prob":   [0.9, 0.9, 0.9, 0.9, 0.9],
      "method": "mode_probability",
      "elevation": 42.5,
      "range_data": 4,
      "range_xyz": 150,
      "range_data_nan_freq": 0.7,
      "range_data_i_use": [0, 1, 2, 3]
    }

``ig.read_borehole()`` automatically detects the format: it returns a single dict
for a single-borehole file, or a list of dicts for a multi-borehole file.

numpy arrays stored in the dict are automatically converted to plain Python lists
when writing, so the file is fully human-readable and editable in any text editor.

Writing and reading boreholes:

.. code-block:: python

    import integrate as ig

    # Write a single borehole
    ig.write_borehole(BH, 'borehole_65.795.json', showInfo=1)

    # Write a list of boreholes (all in one file)
    ig.write_borehole([BH1, BH2, BH3], 'all_boreholes.json', showInfo=1)

    # Read back a single borehole
    BH = ig.read_borehole('borehole_65.795.json', showInfo=1)

    # Read back all boreholes
    BHOLES = ig.read_borehole('all_boreholes.json', showInfo=1)
    for BH in BHOLES:
        print(BH['name'], BH['X'], BH['Y'])

Visualising boreholes:

.. code-block:: python

    # Plot lithology sticks (one subplot per borehole) — depth mode (default)
    ig.plot_boreholes(BHOLES)

    # With class names and colours from the prior HDF5 file
    ig.plot_boreholes(BHOLES, f_prior_h5='PRIOR.h5')

    # Load directly from a JSON file
    ig.plot_boreholes('all_boreholes.json', f_prior_h5='PRIOR.h5')

    # Elevation mode: set BH['elevation'] on any borehole to switch the shared
    # Y-axis from depth to absolute elevation (m a.s.l.)
    BHOLES[0]['elevation'] = 42.5   # ground-surface elevation of first borehole
    BHOLES[1]['elevation'] = 38.1   # ground-surface elevation of second borehole
    ig.plot_boreholes(BHOLES)       # Y-axis now shows elevation; wells positioned correctly

HDF5 File Structure
-------------------

Prior File (``f_prior_h5``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The prior file contains lithology models and their spatial discretization:

.. code-block:: none

    f_prior_h5
    ├── /M1                           # Dense parameters (e.g., resistivity)
    ├── /M2                           # Lithology models (discrete)
    │   ├── shape: (N_realizations, N_depth_points)
    │   └── attributes:
    │       ├── 'x'          → depth array [m]
    │       ├── 'class_id'   → [0, 1, 2, ...] lithology identifiers
    │       ├── 'class_name' → ['sand', 'clay', 'gravel', ...]
    │       └── 'cmap'       → colormap for visualization
    ├── /D1, /D2, ...                 # Forward modeled data (e.g., tTEM)
    └── /D3, /D4, ...                 # Borehole lithology prior data
        ├── shape: (N_realizations, N_intervals)
        ├── stores mode lithology for each borehole interval
        └── attributes:
            └── 'class_id'   → class of each row of the observed probabilities

**Key Points:**

* ``/M2`` contains the lithology models sampled from the prior distribution
* ``M2.attrs['x']`` provides the depth discretization (uniform spacing)
* ``M2.attrs['class_id']`` defines valid lithology class identifiers
* ``/D3, /D4, ...`` store extracted lithology mode for each borehole

Data File (``f_data_h5``)
~~~~~~~~~~~~~~~~~~~~~~~~~~

The data file contains observed borehole data and survey geometry:

.. code-block:: none

    f_data_h5
    ├── /D1                           # tTEM observed data
    │   ├── d_obs                     # Observed data values
    │   ├── d_std                     # Data uncertainties
    │   └── id_prior                  # Reference to /D1 in prior file
    ├── /D2, /D3, ...                 # Borehole observations
    │   ├── d_obs                     # Probability matrix (nd × nclass × nm)
    │   ├── i_use                     # Binary mask (nd × 1)
    │   ├── id_prior                  # Reference to /D{id} in prior file
    │   └── noise_model               # 'multinomial'
    ├── /UTMX                         # Survey Easting coordinates
    ├── /UTMY                         # Survey Northing coordinates
    ├── /LINE                         # Survey line identifiers
    └── /ELEVATION                    # Ground surface elevation

**Data Array Dimensions:**

* ``d_obs``: shape (nd, nclass, nm) where:
    * nd = number of survey data points
    * nclass = number of lithology classes
    * nm = number of depth intervals per borehole
* ``i_use``: shape (nd, 1), binary mask (1 = use, 0 = ignore)
* ``id_prior``: scalar or array, references which prior data to compare against

Workflow
--------

Complete Workflow Example
~~~~~~~~~~~~~~~~~~~~~~~~~~

The recommended workflow uses ``ig.save_borehole_data()`` to handle all borehole
processing in a single call per borehole:

.. note::

   ``save_borehole_data`` writes the borehole data into the prior file you pass
   to it. Pass the same file that ``integrate_rejection`` will use. If
   ``prior_data_em`` made a copy of the prior file (its default), pass the copy
   (``f_prior_data_h5``) here too, or call ``prior_data_em`` with
   ``doMakePriorCopy=False``.

.. code-block:: python

    import integrate as ig

    # 1. Define boreholes
    BH1 = {
        'depth_top':    [0, 8, 12, 16, 34],
        'depth_bottom': [8, 12, 16, 28, 36],
        'class_obs':    [1, 2, 1, 5, 4],
        'class_prob':   0.9,
        'X': 498832.5,
        'Y': 6250843.1,
        'name': 'BH_1',
        'method': 'mode_probability'
    }
    BH2 = {
        'depth_top':    [0, 5, 15, 25],
        'depth_bottom': [5, 15, 25, 40],
        'class_obs':    [2, 1, 3, 2],
        'class_prob':   0.8,
        'X': 499100.0,
        'Y': 6251200.0,
        'name': 'BH_2',
        'method': 'mode_probability'
    }
    BHOLES = [BH1, BH2]

    # 2. Process all boreholes — one call per borehole
    im_prior   = 2     # index of lithology model parameter (M2)
    range_data = 2     # data-misfit scale (dimensionless)
    range_xyz  = 300   # distance scale (m)

    id_borehole_list = []
    for BH in BHOLES:
        id_prior, id_out = ig.save_borehole_data(
            f_prior_data_h5, f_data_h5, BH,
            im_prior=im_prior, range_data=range_data, range_xyz=range_xyz,
            parallel=False, showInfo=1)
        id_borehole_list.append(id_out)

    # 3. Run joint inversion (tTEM + boreholes)
    f_post_h5 = ig.integrate_rejection(
        f_prior_data_h5,
        f_data_h5,
        id_use=[1] + id_borehole_list,  # e.g. [1, 2, 3]
        parallel=True
    )

``save_borehole_data`` internally performs these three steps automatically:

1. **Compute prior borehole data** — calls ``prior_data_borehole()`` which extracts
   mode lithology from prior realizations and saves it to ``f_prior_h5``
2. **Extrapolate to survey grid** — calls ``Pobs_to_datagrid()`` to spatially
   distribute the point observation with distance-based weighting
3. **Save observed data** — calls ``save_data_multinomial()`` to write the gridded
   observations to ``f_data_h5``

``save_borehole_data`` Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``range_data`` and ``range_xyz`` are resolved in this priority order:

1. Explicit keyword argument passed to ``save_borehole_data()`` *(highest priority)*
2. ``BH['range_data']`` / ``BH['range_xyz']`` from the borehole dict, if present and non-negative
3. Built-in defaults: ``range_data = 1,000,000``, ``range_xyz = 300`` *(lowest priority)*

A negative value in the borehole dict (e.g. ``BH['range_data'] = -1``) is treated
the same as the key being absent, and the default is used instead.

.. code-block:: python

    id_prior, id_out = ig.save_borehole_data(
        f_prior_data_h5,     # Prior HDF5 file with /M2 (the file used for inversion)
        f_data_h5,           # Path to observed-data HDF5 file
        BH,                  # Borehole dictionary (may include range_data / range_xyz)
        im_prior=2,          # Model parameter index (e.g. 2 → /M2)
        parallel=False,      # Parallel mode extraction
        range_data=2,        # Data-misfit scale, dimensionless (overrides BH['range_data'])
        range_xyz=300,       # Distance scale [m] (overrides BH['range_xyz'])
        range_data_nan_freq=0.8, # NaN-freq threshold for gate selection (overrides BH['range_data_nan_freq'])
        range_data_i_use=None,   # Explicit gate indices (overrides range_data_nan_freq and BH['range_data_i_use'])
        doPlot=False,        # Plot distance-weight maps
        showInfo=1           # Verbosity (0=silent, 1=summary line)
    )

**Returns:**

``id_prior``
    Dataset index of the new ``/D`` entry added to ``f_prior_h5``.

``id_out``
    Dataset index of the new ``/D`` entry added to ``f_data_h5``.
    Append to ``id_borehole_list`` for use in ``id_use`` during inversion.

Integration Methods
~~~~~~~~~~~~~~~~~~~~

``BH['method']`` controls how lithology observations are converted to probabilities:

``'mode_probability'`` (recommended)
    Extracts the mode lithology from prior realizations within each observed
    depth interval, providing realistic probability distributions that account
    for prior model variability. Uses ``prior_data_borehole_class_mode()``
    internally.

``'layer_probability'``
    Converts depth-interval observations directly to a probability matrix
    without querying the prior ensemble. Faster but less prior-aware. Uses
    ``prior_data_borehole_class_layer()`` internally.

Distance-Based Weighting
-------------------------

Spatial Weighting
~~~~~~~~~~~~~~~~~

Borehole observations influence survey points based on distance:

**Weight Calculation:**

.. code-block:: python

    w_combined, w_dis, w_data, i_ref = ig.get_weight_from_position(
        f_data_h5,
        x_well=BH['X'],
        y_well=BH['Y'],
        range_xyz=300,
        range_data=2,
        doPlot=True
    )

**Weight Components:**

``w_dis``
    Distance-based weight (spatial proximity)

``w_data``
    Data-similarity weight (optional, requires reference data)

``w_combined``
    Combined weight: w_dis × w_data

**Temperature Annealing:**

Distance converts to temperature for probability scaling:

.. code-block:: python

    P_obs_scaled = ig.rescale_P_obs_temperature(P_obs, T=temperature)

* T = 1.0: No scaling (full confidence)
* T > 1.0: Flattens distribution (less confident)
* T >> 1.0: Approaches uniform distribution (observation ignored)

**Weighting:**

Two Gaussian weights are multiplied, and the product sets the temperature:

.. math::

    w_{data} = \exp\left(-\frac{\sum_g |\Delta d_g|^2}{range_{data}^2}\right),
    \qquad
    w_{dis} = \exp\left(-\frac{d^2}{range_{xyz}^2}\right)

.. math::

    T = \frac{1}{w_{data}\, w_{dis}}

- ``w_dis`` is 1 at the borehole and falls off with distance ``d`` (metres).
  ``range_xyz`` is the distance scale.
- ``w_data`` compares the EM data at each survey point with the data at the
  borehole, summed over the selected gates (``range_data_nan_freq`` or
  ``range_data_i_use``). ``range_data`` is a dimensionless misfit scale.
- ``T`` is capped at 100. Points with ``T >= 100`` are not used
  (``i_use = 0``, data set to NaN).

**Behavior:**

* Close to the borehole, and similar in data, ``T`` is about 1 and the full
  observation is used.
* As the distance or data misfit grows, ``T`` increases and the observation is
  flattened towards uniform.
* At ``T >= 100`` the observation is dropped.

The defaults of :func:`integrate.integrate_borehole.get_weight_from_position` are
``range_xyz=400`` and ``range_data=2``. The defaults of
:func:`integrate.integrate_borehole.save_borehole_data` are ``range_xyz=300``
and ``range_data=1e6``. Set both explicitly if you need a specific value.

Visualization
~~~~~~~~~~~~~

Visualize weight distribution:

.. code-block:: python

    w, _, _, _ = ig.get_weight_from_position(
        f_data_h5,
        x_well=BH['X'],
        y_well=BH['Y'],
        range_xyz=300,
        doPlot=True
    )

This creates a map showing how borehole influence decreases with distance across the survey area.

Multiple Boreholes
------------------

Processing Multiple Boreholes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``save_borehole_data()`` in a loop — one call per borehole:

.. code-block:: python

    BHOLES = [BH1, BH2, BH3]
    id_borehole_list = []

    for BH in BHOLES:
        id_prior, id_out = ig.save_borehole_data(
            f_prior_data_h5, f_data_h5, BH,
            im_prior=2, range_data=2, range_xyz=300,
            showInfo=1)
        id_borehole_list.append(id_out)

    # Joint inversion: tTEM (D1) + all boreholes
    f_post_h5 = ig.integrate_rejection(
        f_prior_data_h5,
        f_data_h5,
        id_use=[1] + id_borehole_list,
        parallel=True
    )

Overlapping Influence Zones
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When multiple boreholes have overlapping influence zones (range_xyz), the inversion automatically handles this through the multinomial noise model. Each borehole observation is treated as an independent constraint, and the posterior distribution reflects the combined information from all boreholes and geophysical data.

Performance Considerations
--------------------------

Parallel Processing
~~~~~~~~~~~~~~~~~~~

For large prior ensembles (N > 100,000), enable parallel processing in ``save_borehole_data``:

.. code-block:: python

    id_prior, id_out = ig.save_borehole_data(
        f_prior_data_h5, f_data_h5, BH,
        parallel=True   # Parallel mode class extraction
    )

**Speedup (mode_probability method):**

* 1 core: baseline
* 4 cores: ~3-4× faster
* 8 cores: ~6-8× faster

Memory usage scales with number of processes.

Optimization Tips
~~~~~~~~~~~~~~~~~

**Adjust Distance Parameters:**

Smaller ``range_xyz`` reduces the area influenced by each borehole:

* Faster processing (fewer survey points affected)
* Less memory required
* More localized borehole influence

Examples
--------

Complete Example: Workflow Script
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

See the complete working example in ``examples/gallery/20_workflow/integrate_workflow.py``, which demonstrates:

* Defining borehole dictionaries
* Processing boreholes with ``ig.save_borehole_data()``
* Running joint inversion (tTEM + boreholes)
* Visualizing results

Key code section:

.. code-block:: python

    im_prior   = 2     # lithology model index (M2)
    range_data = 2     # data-misfit scale (dimensionless)
    range_xyz  = 300   # distance scale (m)

    id_borehole_list = []
    for BH in BHOLES:
        id_prior, id_out = ig.save_borehole_data(
            f_prior_data_h5, f_data_h5, BH,
            im_prior=im_prior, range_data=range_data, range_xyz=range_xyz,
            parallel=parallel, showInfo=1)
        id_borehole_list.append(id_out)

    f_post_h5 = ig.integrate_rejection(
        f_prior_data_h5, f_data_h5,
        id_use=[1] + id_borehole_list,
        parallel=True)

API Reference
-------------

Quick Reference
~~~~~~~~~~~~~~~

**High-level Functions (recommended):**

.. code-block:: python

    from integrate import (
        save_borehole_data,              # One-call: prior + observed data for a borehole
        prior_data_borehole,             # Dispatcher: compute and save prior borehole data
        prior_data_borehole_class_mode,  # Prior data via mode extraction from ensemble
        prior_data_borehole_class_layer, # Prior data via direct layer probability
    )

**Low-level / utility functions:**

.. code-block:: python

    from integrate import (
        compute_P_obs_discrete,          # Direct probability from observations
        rescale_P_obs_temperature,       # Temperature-based scaling
        Pobs_to_datagrid,                # Extrapolate to survey grid
        get_weight_from_position,        # Calculate spatial weights
        save_prior_data,                 # Save data to prior file
        save_data_multinomial,           # Save discrete observations to data file
        write_borehole,                  # Write borehole dict(s) to JSON
        read_borehole,                   # Read borehole dict(s) from JSON
        plot_boreholes,                  # Plot lithology sticks
    )

See Also
--------

* :doc:`format` - General data format specifications
* :doc:`workflow` - Complete inversion workflow
* :doc:`auto_examples/index` - worked examples

References
----------

For more information on the theoretical background:

* [HANSEN2021]_: Localized rejection sampling for Bayesian inversion
* [MADSEN2023]_: Probabilistic lithology modeling

Examples
--------

Runnable examples using borehole data:

* :doc:`Borehole data representation and integration <auto_examples/30_data/integrate_boreholes>`
* :doc:`Complete workflow with boreholes <auto_examples/20_workflow/integrate_workflow>`
* :doc:`Raw-material assessment with borehole data (Daugaard) <auto_examples/85_rawmaterial/integrate_rawmaterial_daugaard>`

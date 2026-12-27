=============
Data format
=============

The HDF5_ file format is used as a container for all data in INTEGRATE. 
Each HDF5 file can contain multiple data sets (typically arranged in matrix format) with associated attributes that describe the data. `HDF View`_ is useful to inspect the content of HDF5 files.

.. _HDF View: https://www.hdfgroup.org/downloads/hdfview/
.. _HDF5: https://www.hdfgroup.org/solutions/hdf5/


The following HDF files are used for any INTEGRATE project 

**DATA.h5** : Stores observed data, and its associated geometry.

**PRIOR.h5**: Stores realizations of the prior model, and corresponding forward response

**POST.h5**: stores index of posterior realizations, as well as posterior statistics 


DATA.h5
=======
DATA.h5 contains observed data, and its associated geometry.
The observed data can be of many types, such as TEM data and well-log data

A DATA.h5 file can be created from an AarhusInv-style XYZ data file and its
corresponding GEX system file using :func:`integrate.integrate_io.xyz_to_h5`, which reads
both formats with the ``libaarhusxyz`` library [libaarhusxyz]_.

``xyz_to_h5`` also reads the data of a Workbench inversion node, i.e. the
``*_dat.xyz`` (observed data used in the inversion) and ``*_syn.xyz`` (forward
response of the inverted models) exports. These hold the gates of all moments
in one merged block; the gates are mapped onto the used gates of the GEX file by
gate time, and soundings processed with another GEX file are dropped. See
:doc:`auto_examples/45_forward/ttem_forward_test`.


By default, observed data in ``/D1`` is compared with prior data in ``/D1``, ``/D2`` with ``/D2``, etc.
To compare observed data with a different prior dataset, set the ``/D1/id_prior`` field.
For example, setting ``/D1/id_prior=2`` will compare observed ``/D1`` with prior ``/D2``.

.. note::
   When ``save_data_multinomial()`` is called without an explicit ``id=``, it
   auto-assigns the next free ``/D{id}`` slot by scanning ids 1 through 99. A
   DATA.h5 file can therefore currently hold at most 99 auto-numbered
   ``/D{id}`` datasets — once ``/D1``-``/D99`` all exist, further calls
   without an explicit ``id=`` will silently overwrite ``/D99`` instead of
   creating a new dataset. If you need more than 99 data types in one file,
   pass an explicit ``id=`` (e.g. ``id=100``), which has no such limit.


Dimensions used in the tables below:

- ``Np``: number of data locations (typically one set of data per unique X-Y location)
- ``Ndi``: number of data points ``Nd`` per data type ``i`` per location
- ``Nclass``: number of classes

The datasets ``UTMX``, ``UTMY``, ``ELEVATION``, and ``LINE`` are mandatory for most plotting routines in INTEGRATE, 
but are not used in the inversion itself.

The attribute ``D1/noise_model`` is mandatory for all data types, and describes the noise model used for the data.

.. _name_label_unit:

All data sets (``/Dn`` in DATA.h5 and PRIOR.h5, and ``/Mn`` in PRIOR.h5) can have the optional attributes
``name``, ``label`` and ``unit``, which are used by the plotting routines:

* ``name``: short human-readable name, used in **titles** (e.g. ``'Resistivity'``, ``'dBdT'``).
* ``label``: text used on **axes and colorbars**. If not set, ``name`` is used.
* ``unit``: unit of the quantity (e.g. ``'ohm-m'``, ``'V/Am^4'``). Axes are labelled ``"LABEL (UNIT)"``,
  or ``"LABEL"`` if no unit is set. A trailing ``^n`` in the unit is shown as a superscript;
  LaTeX math (``$...$``) can also be used.

They can be given when saving (e.g. ``ig.save_data_gaussian(..., label='dB/dt', unit='V/Am^4')``),
and set, changed or removed later with ``ig.data_set(f_h5, id=1, ...)`` for ``/Dn`` (DATA.h5 or PRIOR.h5)
and ``ig.prior_set(f_prior_h5, im=1, ...)`` for ``/Mn``.

If none of them are set, axes are labelled with the name of the group: ``M1`` for a model ``/M1``,
``D3`` for prior data ``/D3``, and ``D1_obs`` (``D1_std``) for observed data ``/D1`` in DATA.h5.

.. list-table:: Data and attributes for DATA.h5
   :widths: 10 10 5 5 70 
   :header-rows: 1

   * - Dataset
     - Format
     - Attribute
     - Mandatory
     - Description
   * - /UTMX
     - [Np,1]
     - 
     - (*)
     - X - location of data points

   * - /UTMY
     - [Np,1]
     - 
     - (*)
     - Y - location of data points    
   * - /ELEVATION
     - [Np,1]
     - 
     - (*)
     - Elevation at data points    
   * - /LINE
     - [Np,1]
     - 
     - (*)
     - Linenumber at data points    
   * - /D1/noise_model
     - [string]
     - *
     - *
     - A string describing the noise model used for the data. 
   * - /D1/id_prior
     - [integer]
     -
     -
     - The prior dataset ID to compare against. Observed data in /D1 will be compared with prior data in /D{id_prior} during inversion. If not set, defaults to the same ID as the observed data (D1→D1, D2→D2, etc.)
   * - /D1/name
     - [string]
     - *
     -
     - Optional name of this dataset (e.g. ``'dBdT'``), used in titles (e.g. ``"D1: dBdT"``).
       See :ref:`name, label and unit <name_label_unit>`.
   * - /D1/label
     - [string]
     - *
     -
     - Optional axis/colorbar label of the data (e.g. ``'dB/dt'``). Defaults to ``name``.
       Used by :func:`integrate.integrate_plot.plot_data`, :func:`integrate.integrate_plot.plot_data_prior` and
       :func:`integrate.integrate_plot.plot_data_prior_post`.
   * - /D1/unit
     - [string]
     - *
     -
     - Optional unit of the data (e.g. ``'V/Am^4'``). Axes are labelled ``"LABEL (UNIT)"``,
       or ``"LABEL"`` if no unit is set.
   * - /D1/i_use
     - [NP,1] int [0/1]
     - 
     - 
     - Determines whether a data point should be used or not. All data are used by default

The format of the observed data, and the associate uncertainty, depends on the type of data, and the choice of noise model.

See the function :func:`integrate.integrate_io.load_data` for an example of how to read DATA.h5 files.

"""""""""""""""""""""""""""""""""
Gaussian noise  - continuous data
"""""""""""""""""""""""""""""""""

For continuous data and the multivariate Gaussian noise model can be chosen by setting the attribute ``D1/noise_model=gaussian`` 

.. list-table:: Data and attributes in DATA.h5 for continuous data and multivariate Gaussian noise model
   :widths: 10 10 5 5 70 
   :header-rows: 1

   * - Dataset
     - Format
     - Attribute
     - Mandatory
     - Description
   * - /D1/noise_model
     - [string]='gaussian'
     - *
     - *
     - A string describing the noise model used for the data. Here ``'gaussian'`` to represent a multivariate Gaussian noise model.
   * - /D1/d_obs
     - [Np,Nd1]
     - 
     - *
     - Observed data (#1)
   * - /D1/d_std
     - [Np,Nd1]
     - 
     - *
     - Standard deviation of observed data (db/dT). Mandatory unless ``/D1/Cd`` is given. If the size is [1,Nd1], the same ``d_std`` is used for all data.
   * - /D1/Cd
     - [Nd1,Nd1] or [Np,Nd1,Nd1]
     - 
     - 
     - Correlated noise matrix. Shared by all data when [Nd1,Nd1]; each data observation has its own when [Np,Nd1,Nd1].
   * - /D1/i_lm
     - [Nlm]
     - 
     - 
     - 0-indexed gate numbers used for the low moment (written by ``xyz_to_h5``).
   * - /D1/i_hm
     - [Nhm]
     - 
     - 
     - 0-indexed gate numbers used for the high moment (written by ``xyz_to_h5``).
   * - /D1 attribute ``gex``
     - string
     - 
     - 
     - Path of the GEX system file that was used to read the data.
   * - /D1 attribute ``is_log``
     - [0/1]
     - 
     - 
     - 1 if ``d_obs`` holds log10 values. Information only.
   * - --
     - 
     - 
     - 
     - 

"""""""""""""""""""""""""""""""""
Multinomial noise - discrete data
"""""""""""""""""""""""""""""""""

For discrete data the multinomial distribution can be used as likelihood by setting the attribute ``D1/noise_model=multinomial`` 

.. list-table:: Data and attributes in DATA.h5 for data and multinomial noise model
   :widths: 10 10 5 5 70 
   :header-rows: 1

   * - Dataset
     - Format
     - Attribute
     - Mandatory
     - Description
   * - /D2/noise_model
     - [string]='multinomial'
     - *
     - *
     - The multinomial distribution is used as likelihood model for the data.
   * - /D2/d_obs
     - [Np,Nclass,Nm]
     - 
     - *
     - Observed data (class probabilities)
   * - /D2/i_use
     - [Np,1]
     - 
     - 
     - Binary indicator of whether a data point should be used or not



PRIOR.h5 
========

PRIOR.h5 contains ``N`` realizations of a prior model (represented as potentially multiple types of model parameters, such as resistivity, lithology, grainsize,....), and corresponding data (consisting of potentially multiple types of data, such as tTEM, SkyTEM, WellData,..)

``N``: Number of realizations of the prior model

``Nm1``: Number of model parameters of type 1

``Nm2``: Number of model parameters of type 2

``NmX``: Number of model parameters of type X


.. list-table:: PRIOR model realizations in PRIOR.h5
   :widths: 10 10 5 5 70 
   :header-rows: 1

   * - Dataset
     - Format
     - attribute
     - Mandatory
     - Description
   * - /M1
     - [N,Nm1]
     - 
     - *
     - N realizations of model parameter 1, 
       each consisting of Nm1 model parameters
   * - /M1/x
     - [nm]
     - *
     - *
     - Array of values describing each value in M1 (e.g. depth to top of layer)
   * - /M1/name
     - [string]
     - *
     - 
     - Name of model parameter /M1, used in titles
   * - /M1/label
     - [string]
     - *
     - 
     - Axis/colorbar label of /M1 (default: ``name``)
   * - /M1/unit
     - [string]
     - *
     - 
     - Unit of /M1 (e.g. ``'ohm-m'``). Axes are labelled ``"LABEL (UNIT)"``, or ``"LABEL"`` if no unit is set.
   * - /M1/is_discrete
     - [nm]
     - *
     - *
     - [0/1] described whether /M1 is a discrete or continuous parameter
   * - /M1/class_id
     - [1,n_class]
     - *
     - 
     - A list of  ``n_class`` class id; only when case /M1/is_discrete=1.
   * - /M1/class_name
     - [1,n_class]
     - *
     - 
     - A list of ``n_class`` strings describing each class; only when case /M1/is_discrete=1.
   * - /M1/clim
     - [1,2]
     - *
     - 
     - Min and maximum value for colorbar
   * - /M1/cmap
     - [3,nlev]
     - *
     - 
     - Colormap with ``nlev`` levels.
   * - /M2
     -  [N,Nm2]
     - 
     - 
     - N realizations of model parameter 2, 
       each consisting of Nm2 model parameters
   * - /Mx
     -  [N,NmX]
     - 
     - 
     - N realizations of model parameter X, 
       each consisting of NmX model parameters



.. list-table:: prior data realizations in PRIOR.h5
   :widths: 10 10 5 5 70 
   :header-rows: 1

   * - Dataset
     - Format
     - attribute
     - Mandatory
     - Description
   * - /D1
     - [N,Nd1]
     - 
     - *
     - N realizations of data number 1, 
       each consisting of ``Nd`` model parameters
   * - /D1/name, /D1/label, /D1/unit
     - [string]
     - *
     - 
     - Optional, as for DATA.h5 (see :ref:`name, label and unit <name_label_unit>`).
   * - /D1/f5_forward
     - [string]
     - *
     - 
     - Set to ``'none'`` by ``prior_data_identity``. The EM backends do not write it; see the attributes listed below.
   * - /D1/with_noise
     - [1]
     - *
     - 
     - Indicates whether noise was added to the data[1] or not[0].
   * - /D1/class_id
     - [Nclass]
     - *
     - 
     - For discrete data compared with multinomial observed data: the class id of each row of ``d_obs``. Written by ``prior_data_borehole`` and ``prior_data_identity``. If missing, it is taken from the discrete model with the same number of classes.
   * - /D2
     -  [N,Nd2]
     - 
     - 
     - N realizations of data number 2, 
       each consisting of ``Nd2`` model parameters
     

``/D1`` is only mandatory when PRIOR.h5 is used for inversion

All the mandatory attributes specified for ``/M1`` are also mandatory for other attributes, i.e.  ``/M1``,  ``/M2``, ... . 


"""""""""""""""""""""""""""""""""""""""
Forward model attributes on ``/D<id>``
"""""""""""""""""""""""""""""""""""""""

The EM forward backends (see :func:`integrate.integrate.prior_data_em`) record
how the data were computed as attributes of each ``/D<id>`` dataset:

.. list-table:: Attributes of ``/D<id>`` written by the EM backends
   :widths: 20 15 65
   :header-rows: 1

   * - Attribute
     - Value
     - Meaning
   * - ``type``
     - ``'TDEM'``
     - Time-domain EM data.
   * - ``method``
     - ``'ga-aem'``, ``'anemone'``, ``'simpeg'``
     - Forward backend that computed the data (see :doc:`prior_data`).
   * - ``im``, ``id``
     - integer
     - Model and data index.
   * - ``is_log``
     - bool
     - Whether the data are stored as log10 values.
   * - ``compute_time``, ``compute_date``, ``compute_call``
     - float, string, string
     - Run time in seconds, time of the run, and the function that was called.
   * - ``device`` (anemone), ``batch_size`` (anemone)
     - string, integer
     - Torch device and batch size used.
   * - ``Nhank``, ``Nfreq`` (ga-aem)
     - integer
     - Hankel and frequency sampling of the GA-AEM run.

Identity data written by :func:`integrate.integrate.prior_data_identity` have
no ``method`` attribute. Their ``/D<id>`` carries ``f5_forward='none'`` and
``with_noise=0`` instead.

.. note::

   The ``method`` values ``'tdem'`` and ``'log'`` that appeared in earlier
   versions of this page do not exist. The forward model is selected by the
   ``method=`` keyword of ``prior_data_em``, not read from a FORWARD.h5 file.


POST.h5
=======

At the very minimum POST.h5 needs to contain the index (in PRIOR.h5) of realizations from the posterior.
Statistics are written by :func:`integrate.integrate.integrate_posterior_stats`.

By default the statistics are computed from ``/i_use``. POST.h5 can hold other
index datasets with the same format ``[Np, Nr]`` (e.g. ``/i_use_3d`` with 3D
realizations: column ``i`` is one realization of all data locations). Pass the
name as ``i_use_key`` to compute the statistics from that dataset instead, e.g.
``integrate_posterior_stats(f_post_h5, i_use_key='i_use_3d')``.

``Np``: Number of data locations.

``Nr``: Number of posterior realizations per location.

``Nm``: Number of model parameters (e.g. depth layers) for a given model type.

``Nclass``: Number of discrete classes for a given model type.

.. list-table:: Core data and attributes in POST.h5
   :widths: 15 10 5 5 55
   :header-rows: 1

   * - Dataset
     - Format
     - Attribute
     - Mandatory
     - Description
   * - /i_use
     - [Np, Nr]
     -
     - *
     - Indices (into PRIOR.h5) of posterior realizations for each data location.
   * - /T
     - [Np]
     -
     - *
     - Annealing temperature used during inversion. With per-data-type temperatures (see :ref:`rejection`) this is the largest of the per-type temperatures in ``/T_all``.
   * - /T_all
     - [Np, Nd]
     -
     -
     - Annealing temperature used for each data type. Columns follow the ``id_use`` attribute. NaN where a data type has no data at that location. With a single common temperature all columns equal ``/T``.
   * - /EV
     - [Np]
     -
     - *
     - Log-evidence of all data types combined, at each data location (computed from the untempered likelihood).
   * - /EV_all
     - [Np, Nd]
     -
     -
     - Log-evidence of each data type alone. Columns follow ``id_use``; NaN where a data type has no data.
   * - /CHI2
     - [Np]
     -
     -
     - Combined reduced chi-squared (χ²/ν) of all data types: the mean of the per-type values in ``/CHI2_all``, weighted by the number of data in each type. The number of data is the number of channels with both an observation and a noise level (Gaussian), or of observed features (multinomial). Values near 1 indicate good fit; >1 underfit; <1 overfit. POST files written by older versions store the per-type values here as [Np, Nd] and have no ``/CHI2_all``.
   * - /CHI2_all
     - [Np, Nd]
     -
     -
     - Reduced chi-squared (χ²/ν) per data type. Columns follow ``id_use``; NaN where a data type has no data.
   * - /N_UNIQUE
     - [Np]
     -
     -
     - Number of unique prior realizations used at each data location. Written by :func:`integrate.integrate.integrate_posterior_stats`.
   * - /UTMX
     - [Np]
     -
     -
     - X-coordinate, copied from DATA.h5 (written when ``updateGeometryFromData=True``).
   * - /UTMY
     - [Np]
     -
     -
     - Y-coordinate, copied from DATA.h5.
   * - /ELEVATION
     - [Np]
     -
     -
     - Elevation, copied from DATA.h5.
   * - /LINE
     - [Np]
     -
     -
     - Line number, copied from DATA.h5.


The file-level attributes of POST.h5 record the inputs of the run:

.. list-table:: Attributes of POST.h5
   :widths: 20 80
   :header-rows: 1

   * - Attribute
     - Meaning
   * - ``f5_prior``
     - Path of the PRIOR HDF5 file used.
   * - ``f5_data``
     - Path of the DATA HDF5 file used.
   * - ``N_use``
     - Number of prior realizations used.
   * - ``date_start``, ``date_end``, ``inv_time``
     - Start and end time, and elapsed time of the rejection run.
   * - ``id_use``
     - Data ids (``/D<id>``) used in the inversion. This is the column order of ``/T_all``, ``/EV_all`` and ``/CHI2_all``.
   * - ``autoT``, ``T_base``
     - Temperature settings, one value per entry of ``id_use`` (a scalar input is repeated).
   * - ``per_type_T``
     - 1 if each data type was tempered with its own temperature, 0 if one common temperature was used.
   * - ``shared_prior``, ``f5_prior_files``
     - Written by :func:`integrate.integrate_io.merge_posterior`: 1 if the merged files used the same prior, and the prior files.
   * - ``height_edges``, ``im_height``, ``id_height``, ``id_em``, ``f5_prior_data_bin``, ``f5_post_bin``
     - Written by :func:`integrate.integrate_rejection.integrate_rejection_em_height`: the height intervals, the model and data numbers used, and the files of each interval.

"""""""""""""""""""""
Continuous parameters
"""""""""""""""""""""

Written for each continuous model parameter ``/Mx`` (``is_discrete=0``) by
:func:`integrate.integrate.integrate_posterior_stats`.

.. list-table:: Statistics for continuous model parameters in POST.h5
   :widths: 15 10 10 65
   :header-rows: 1

   * - Dataset
     - Format
     - Written
     - Description
   * - /Mx/Mean
     - [Np, Nm]
     - always
     - Arithmetic mean of the posterior realizations at each location and depth.
   * - /Mx/LogMean
     - [Np, Nm]
     - always
     - Geometric mean: exp(mean(log(values))). Appropriate for log-normally distributed parameters such as resistivity.
   * - /Mx/Median
     - [Np, Nm]
     - always
     - Median of the posterior realizations. Like the other statistics it is NaN where any realization is NaN (e.g. the unused layers of the sparse layer parameters in /M2).
   * - /Mx/Std
     - [Np, Nm]
     - always
     - Standard deviation of the posterior realizations in linear (parameter) space. Units match the parameter (e.g. Ohm-m for resistivity).
   * - /Mx/LogStd
     - [Np, Nm]
     - always
     - Standard deviation of log10(posterior). Dimensionless measure of spread on the logarithmic scale. Use this for visualisation of uncertainty in log-normally distributed parameters such as resistivity.
   * - /Mx/HarmonicMean
     - [Np, Nm]
     - always
     - Trimmed harmonic mean: posterior samples are converted to conductivity (1/resistivity), trimmed 10% from each tail, averaged, then inverted back to resistivity. More robust to high-resistivity outliers than the arithmetic mean.
   * - /Mx/KL
     - [Np, Nm]
     - ``computeKL_continuous=True``
     - KL divergence D_KL(posterior ∥ prior) in bits (log base 2), estimated from log10-space histograms (50 bins). No fixed upper bound for continuous parameters.


"""""""""""""""""""
Discrete parameters
"""""""""""""""""""

Written for each discrete model parameter ``/Mx`` (``is_discrete=1``) by
:func:`integrate.integrate.integrate_posterior_stats`.

.. list-table:: Statistics for discrete model parameters in POST.h5
   :widths: 15 10 10 65
   :header-rows: 1

   * - Dataset
     - Format
     - Written
     - Description
   * - /Mx/Mode
     - [Np, Nm]
     - always
     - Most probable class (class_id value) at each location and depth.
   * - /Mx/Entropy
     - [Np, Nm]
     - always
     - Shannon entropy of the posterior class probabilities, normalised by log(Nclass). Range [0, 1]: 0 = certain, 1 = maximally uncertain.
   * - /Mx/P
     - [Np, Nclass, Nm]
     - always
     - Posterior probability of each class at each location and depth.
   * - /Mx/KL
     - [Np, Nm]
     - ``computeKL_discrete=True``
     - KL divergence D_KL(posterior ∥ prior) with log base Nclass (read from ``class_name`` attribute if available, otherwise from ``class_id``). 0 = posterior equals prior. For a uniform prior the largest value is 1 (completely certain about one class); for other priors it can be larger.


.. _hdf5-compression:

Compression and precision in HDF5 files
=======================================

All HDF5 files written by INTEGRATE (PRIOR, PRIOR_DATA, POST and DATA) are
stored the same way, decided in one place (``ig.write_hdf5_dataset``):

- **Compression**: ``gzip`` level 1 by default.
- **Floating point precision**: at most 32 bit (float32) by default. Arrays are
  never upcast, and wide integer arrays (e.g. ``i_use``) are stored as int32
  when the values fit (lossless).
- **Kept at full precision**: map coordinates (``UTMX``, ``UTMY``,
  ``ELEVATION``, ``LINE``) and the per-sounding POST diagnostics (``T``,
  ``EV``, ``CHI2``, ...). The precision of DATA files is never reduced.

Each setting is taken from, in order of precedence:

1. the argument of the function call (``compression``, ``compression_opts``,
   ``float_bits``),
2. an environment variable,
3. the module default in ``integrate_io.py``.

""""""""""""""""""""""""""""""
Environment variables
""""""""""""""""""""""""""""""

``INTEGRATE_H5_COMPRESSION`` (``gzip``, ``lzf``, ``none``),
``INTEGRATE_H5_COMPRESSION_OPTS`` (gzip level ``0``-``9``) and
``INTEGRATE_H5_FLOAT_BITS`` (``16``, ``32``, ``64``) change how all files are
written, without changing any code. They are listed with all other
environment variables in :doc:`environment`.

For example, in a shell::

    export INTEGRATE_H5_COMPRESSION_OPTS=9   # strongest gzip
    export INTEGRATE_H5_FLOAT_BITS=16        # half precision where possible

or in Python, before writing files::

    import os
    os.environ['INTEGRATE_H5_FLOAT_BITS'] = '16'

    ig.get_hdf5_settings()   # ('gzip', 1, 16): the settings now in effect

``float_bits=16`` (about 3 significant digits) is only used for arrays whose
values all fit in float16 (``|x| <= 65504``, nonzero ``|x| >= 6.1e-5``), such as
resistivities and log10 data. Other arrays, such as EM data in linear units
(1e-12 V/Am^4), are stored as float32, with a warning.

"""""""""""""""""""""""""""
Per-call configuration
"""""""""""""""""""""""""""

Example usage::

    import integrate as ig

    # Default (gzip level 1, float32)
    ig.prior_model_layered(N=50000)

    # Stronger compression and half precision
    ig.prior_model_layered(N=50000, compression_opts=9, float_bits=16)

    # Fast LZF compression, or no compression for temporary files
    ig.prior_model_layered(N=50000, compression='lzf')
    ig.prior_model_layered(N=50000, compression=False)

    # Same parameters for the other writers
    ig.save_prior_data(f_prior_h5, D, compression_opts=4)
    ig.save_data_gaussian(D_obs, compression='gzip', compression_opts=9)

""""""""""""""""""""""""""""""""""""
Compressing existing files
""""""""""""""""""""""""""""""""""""

``ig.hdf5_compress`` rewrites an existing PRIOR, PRIOR_DATA, POST or DATA file
(the type is detected with ``ig.hdf5_file_type``) with the settings above.
Use it on files written by older versions or other tools, or to compress
more strongly::

    ig.hdf5_compress('PRIOR_DATA.h5')                     # in place, defaults
    ig.hdf5_compress('PRIOR_DATA.h5', 'PRIOR_DATA_small.h5',
                     compression_opts=9, float_bits=16)

""""""""""""""""""""""""""""""""""""
Compression performance
""""""""""""""""""""""""""""""""""""

A PRIOR_DATA file with N=2,000,000 realizations (``M1``, ``M2``: 90 values,
``D1``: 40 values), originally stored as uncompressed float64 (3520 MB):

+-------------------------------------------+-----------+------------+-------------+
| Setting                                   | File size | Write time | Read D1+M1  |
+===========================================+===========+============+=============+
| uncompressed float64 (original)           | 3520 MB   |            | 0.2 s       |
+-------------------------------------------+-----------+------------+-------------+
| **default**: gzip 1, float32              | 810 MB    | 20 s       | 3.8 s       |
+-------------------------------------------+-----------+------------+-------------+
| ``compression_opts=9``                    | 738 MB    | 278 s      | 3.7 s       |
+-------------------------------------------+-----------+------------+-------------+
| ``compression_opts=9, float_bits=16``     | 573 MB    | 190 s      | 2.9 s       |
+-------------------------------------------+-----------+------------+-------------+

The read time of the uncompressed file is from the operating system's file
cache. gzip level 9 is much slower to write and only slightly smaller than
level 1; most of the reduction comes from float32 and gzip level 1.

"""""""""""""""""""""""""""""""""
Functions using these settings
"""""""""""""""""""""""""""""""""

- ``save_prior_model()``, ``save_prior_data()``: model and forward data arrays
- ``prior_data_gaaem()``, ``prior_data_anemone()``, ``prior_data_simpeg()``,
  ``prior_data_identity()``: forward data, through ``save_prior_data()``
- ``prior_model_layered()`` and the other prior generators, through ``save_prior_model()``
- ``copy_hdf5_file()``, ``copy_prior()``, ``merge_prior()``
- ``integrate_rejection()``, ``integrate_posterior_stats()``, ``merge_posterior()``: POST files
- ``save_data_gaussian()``, ``save_data_multinomial()``: DATA files (compression only)
- ``hdf5_compress()``: existing files



Examples
========

Examples that write and read these files:

* :doc:`Getting started (DATA.h5, PRIOR.h5, POST.h5 in practice) <auto_examples/10_getting_started/integrate_getting_started>`
* :doc:`Noise models and their storage in DATA.h5 <auto_examples/40_noise/integrate_gaussian_noise>`
* :doc:`Data in linear or log space <auto_examples/90_other/integrate_linear_logspace>`
* :doc:`Several data types in one file (/D1, /D2) <auto_examples/30_data/integrate_dual_data>`
* :doc:`Merging data files from one survey <auto_examples/90_other/integrate_merge_data>`

.. _prior_data:

Prior Data Generation
=====================

Overview
--------

Before running :doc:`rejection sampling <rejection>`, each prior realization
in ``PRIOR.h5`` (``/M<im>``; see :doc:`format`) needs a matching ``/D<id>``
dataset of simulated data. Three functions create ``/D<id>``:

* :func:`integrate.integrate.prior_data_em` — forward-model TDEM data from
  resistivity (``/M1`` -> ``/D<id>``). Writes to a copy of the prior file by
  default (``doMakePriorCopy=False`` modifies in place); returns
  ``f_prior_data_h5``.
* :func:`integrate.integrate_borehole.prior_data_borehole` — turn a borehole
  log into class-probability prior data from a discrete model (e.g. ``/M2`` ->
  ``/D<id>``); returns ``(P_obs, id_prior)``.
* :func:`integrate.integrate.prior_data_identity` — copy ``/M<im>`` into
  ``/D<id>`` unchanged; returns ``(f_prior_data_h5, id)``.

The resulting data IDs feed into ``id_use`` / ``id_prior`` of
:func:`integrate.integrate_rejection.integrate_rejection`.


``prior_data_em`` -- EM forward modelling
-----------------------------------------

.. code-block:: python

    import integrate as ig

    f_prior_data_h5 = ig.prior_data_em(f_prior_h5, file_gex='system.gex')

``prior_data_em`` dispatches ``/M<im>`` to one of three EM backends and writes
``/D<id>``. :func:`integrate.integrate.forward_em` (in-memory forward response)
uses the exact same backend and device selection.

Backends, selection, and fallback
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``'anemone'`` — **default.** PyTorch-based, GPU-capable [anemone]_ (:mod:`integrate.anemone_forward`).
* ``'ga-aem'`` — GA-AEM [GA-AEM]_ [FALK2025]_ (``gatdaem1d``, :mod:`integrate.gaaem_forward`).
* ``'simpeg'`` — SimPEG [SimPEG]_ ``Simulation1DLayered`` (:mod:`integrate.simpeg_forward`; newer and less battle-tested than ``anemone`` and ``ga-aem``).

Backend precedence is ``method=`` kwarg > ``EM_FORWARD_METHOD`` env var (see
:doc:`environment`) > first installed backend in order ``'anemone'`` ->
``'ga-aem'`` -> ``'simpeg'``. Check availability programmatically with
``ig.em_forward_available(method)`` or pass ``showInfo=1`` to print the chosen
backend.

* An unknown ``method`` raises ``ValueError``.
* If the requested backend is not installed, a ``RuntimeWarning`` is issued and
  the first installed backend is used instead (check warnings in production
  runs).
* If no backend is installed, ``ImportError`` is raised.

.. code-block:: python

    ig.prior_data_em(f_prior_h5, file_gex='system.gex')                    # auto: anemone -> ga-aem -> simpeg
    ig.prior_data_em(f_prior_h5, file_gex='system.gex', method='ga-aem')   # explicit backend
    ig.prior_data_em(f_prior_h5, file_gex='system.gex', method='simpeg')

Choosing the device (anemone only)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For ``method='anemone'``, device precedence is ``device=`` kwarg >
``EM_FORWARD_DEVICE`` env var (see :doc:`environment`) > auto-detection:
``'cuda'`` (requires a CUDA-enabled ``torch`` build + NVIDIA GPU) -> ``'mps'``
(Apple Silicon, only if float64 is supported; currently falls through to CPU)
-> ``'cpu'``. An unusable requested device emits a ``RuntimeWarning`` and falls
back to ``'cpu'``. ``device`` is ignored by ``'ga-aem'`` and ``'simpeg'``, and
is saved as the ``device`` attribute on ``/D<id>``.

.. code-block:: python

    ig.prior_data_em(f_prior_h5, file_gex='system.gex', method='anemone', device='cuda')
    ig.prior_data_em(f_prior_h5, file_gex='system.gex', method='anemone', device='cpu')

Varying flight height and GPU memory (anemone only)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With varying flight height (``im_height`` pointing to ``/M<im_height>``),
``anemone`` bins heights by ``altitude_bin_width`` (default 1 m; 10× narrower
below 5 m) and caches one setup per bin (a few seconds and ~50 MB GPU RAM each
for dual-moment SkyTEM). The GPU cache evicts least-recently-used setups to
keep at least 1 GB or 15% of GPU memory free; if forwarding a batch still hits
GPU OOM, lower ``batch_size``.

To avoid per-bin setup time and cache churn, pass ``rescale_height=True`` to
reuse a single setup rescaled to each height (accurate to < 1e-6 of peak for
airborne heights ≥ 20 m; up to ~1% near the ground; pass ``rescale_check=True``
to verify and warn above 1e-3):

.. code-block:: python

    ig.prior_data_em(f_prior_h5, file_gex='system.gex', method='anemone',
                     device='cuda', im_height=2, rescale_height=True)

.. _gate_integration:

Gate integration: ``'centre'`` or ``'boxcar'`` (anemone only)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``gate_integration`` controls how ``anemone`` evaluates each gate:

* ``'centre'`` *(default)* — dB/dt at gate centre time (fast; ~0.8–0.9% median
  diff vs AarhusInv on Daugaard tTEM).
* ``'boxcar'`` — mean of dB/dt from gate open to close (~0.2% median diff vs
  AarhusInv; requires gate open/close times in the GEX).

.. warning::

   PyPI ``anemone-core`` 0.1.1 gives wrong data for dual-moment systems with
   ``gate_integration='boxcar'`` (``'centre'`` is unaffected). Install the
   GitHub version of ``anemone-core`` — see :doc:`install`.

.. code-block:: python

    ig.prior_data_em(f_prior_h5, file_gex='system.gex', method='anemone',
                     gate_integration='boxcar')

GA-AEM always integrates over the gate. SimPEG has its own ``gate_integration``
values (``'bfield'``, ``'gl'``, ``'centre'``; see
:func:`integrate.simpeg_forward.forward_simpeg`).

.. _system_response:

System-response (SR2) files
^^^^^^^^^^^^^^^^^^^^^^^^^^^

For some systems the waveform and filters are given by a system-response file
(``.sr2``), and the waveform in the GEX is only a placeholder. All backends use
the SR2 file, both in ``prior_data_em`` and ``forward_em``. It is found from:

1. ``file_sr2='system.sr2'``, if given;
2. otherwise ``<gex stem>.sr2`` next to the GEX file, if the GEX sets
   ``SystemResponseConvolution=1``. A missing file raises
   ``FileNotFoundError``.

``anemone`` reads the SR2 file directly. For ``'ga-aem'`` and ``'simpeg'`` it is
folded into the waveform of a new GEX file, ``<gex stem>_sr.gex``, written next
to the original (see :func:`integrate.sr2_gex.gex_apply_sr2`).

.. code-block:: python

    ig.prior_data_em(f_prior_h5, file_gex='system.gex', file_sr2='system.sr2')

Primary field (anemone only)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``anemone`` adds the primary field to the response. As in AarhusInv, it is
multiplied by the ``PrimaryFieldDampingFactor`` of each GEX channel. Most
Workbench GEX files set 1e-6, which in effect removes the primary field. Without
the factor in the GEX, the full primary field is included.

.. versionchanged:: 1.0.6
   Earlier versions ignored the factor and always added the full primary field,
   which gives wrong early gates for GEX files that set it (60-90 % at the first
   SkyTEM low-moment gate, and more for Diamond). Recompute prior data made with
   ``anemone`` and such a GEX file.


``prior_data_borehole`` -- well-log conditioning
------------------------------------------------

.. code-block:: python

    P_obs, id_prior = ig.prior_data_borehole(f_prior_h5, im_prior=2, BH=BH)

Dispatches on ``BH['method']``: ``'mode_probability'`` *(default, recommended)*
or ``'layer_probability'`` ([NORGAARD2026]_). See :doc:`format_wells` for the ``BH`` dictionary
format, distance-weighted extrapolation, and the one-call
:func:`integrate.integrate_borehole.save_borehole_data` wrapper.


``prior_data_identity`` -- identity mapping
-------------------------------------------

.. code-block:: python

    f_prior_data_h5, id = ig.prior_data_identity(f_prior_h5, im=1)

Copies ``/M<im>`` into ``/D<id>`` unchanged (no forward modelling) to condition
directly on model parameter values. Key options:

* ``id=0`` *(default)* auto-assigns the next free ``/D<id>`` slot.
* ``doMakePriorCopy=True`` or ``f_prior_data_h5='NAME.h5'`` writes to a copy
  (optionally taking a random subset of ``N`` realizations). An existing file
  with that name is replaced.
* ``forceDeleteExisting=True`` *(default)* overwrites an existing ``/D<id>``;
  pass ``False`` to keep it and return early.


Examples
--------

* :doc:`Run time of the EM forward backends <auto_examples/45_forward/integrate_forward_backends_runtime>`
* :doc:`Accuracy against AarhusInv (HGG Workbench), tTEM <auto_examples/45_forward/ttem_forward_test>`,
  :doc:`SkyTEM <auto_examples/45_forward/skytem_forward_test>` and
  :doc:`Diamond, with an SR2 file <auto_examples/45_forward/diamond_forward_test>`
* Varying flight height:
  :doc:`SkyTEM <auto_examples/45_forward/skytem_variable_flight_height>` and
  :doc:`Diamond <auto_examples/45_forward/diamond_variable_flight_height>`
* :doc:`Data measured with several GEX files <auto_examples/45_forward/ttem_gex_test>`
* :doc:`Effect of the forward model on the posterior <auto_examples/45_forward/integrate_forward_effect_on_posterior>`
* :doc:`Borehole data with prior conditioning <auto_examples/30_data/integrate_boreholes>`
* :doc:`Generic prior model generation <auto_examples/90_other/integrate_priors>`
* :doc:`Merging priors <auto_examples/90_other/integrate_merge_prior>`

See also
--------

* :doc:`format` — ``PRIOR.h5`` layout and forward-model attributes
* :doc:`format_wells` — Borehole ``BH`` format and workflow
* :doc:`rejection` — Running rejection sampling on ``/D<id>``

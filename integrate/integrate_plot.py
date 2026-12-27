"""
INTEGRATE Plotting Module - Visualization and Analysis Tools

This module provides comprehensive visualization capabilities for the INTEGRATE
geophysical data integration package. It creates publication-quality plots for
data analysis, prior/posterior visualization, and results interpretation.

Key Features:
    - 1D profile plots for layered earth models
    - 2D spatial mapping and interpolation
    - Data-model comparison visualizations
    - Statistical plots (uncertainty, probability maps)
    - Geometry and survey layout visualization
    - Customizable plotting styles and colormaps

Main Function Categories:
    - plot_profile_*(): 1D vertical profile plotting
    - plot_data_*(): Observational data visualization
    - plot_geometry(): Survey geometry and layout
    - plot_feature_2d(): 2D spatial parameter mapping
    - plot_T_EV(): Temperature and evidence visualization
    - plot_*_stats(): Statistical analysis plots

Plot Types:
    - Discrete categorical models (geological units)
    - Continuous parameter models (resistivity, conductivity)
    - Uncertainty and probability distributions
    - Data fit and residual analysis
    - Cumulative thickness and property maps

Output Formats:
    - Interactive matplotlib figures
    - High-resolution PNG/PDF export
    - Customizable figure sizing and DPI

Author: Thomas Mejer Hansen
Email: tmeha@geo.au.dk
"""


def setup_matplotlib_backend():
    """
    Configure matplotlib to use an interactive backend if available.

    This function automatically detects the environment and configures matplotlib
    to use an appropriate backend for displaying plots:

    - In Jupyter notebooks: Does nothing (notebooks handle backend automatically)
    - In regular Python scripts: Tries to use TkAgg, Qt5Agg, or GTK3Agg
    - Falls back to Agg if no GUI backend available

    Safe to call in both scripts and notebooks. Specifically designed for WSL
    with WSLg support where GUI applications work but matplotlib may default
    to non-interactive backends.

    Examples
    --------
    >>> import integrate as ig
    >>> ig.setup_matplotlib_backend()  # Call before importing matplotlib.pyplot
    >>> import matplotlib.pyplot as plt

    Notes
    -----
    Call this function before importing matplotlib.pyplot to ensure the backend
    is configured correctly. If called in a Jupyter notebook, it will detect this
    and do nothing, allowing the notebook to use its built-in backends.

    If no interactive backend is available (e.g., tkinter not installed), the
    function will print a warning and fall back to the Agg backend (file-only).
    To install tkinter on Ubuntu/Debian: sudo apt-get install python3-tk
    """
    import matplotlib
    import sys

    # Check if we're in a notebook
    try:
        get_ipython()
        # In notebook - don't override, notebooks handle backend
        return
    except NameError:
        # Not in notebook, proceed with backend setup
        pass

    # Don't override if backend already explicitly set (not 'agg')
    current_backend = matplotlib.get_backend().lower()
    if current_backend != 'agg':
        return

    # Try interactive backends in order of preference for WSLg/Linux
    backends_to_try = ['TkAgg', 'Qt5Agg', 'GTK3Agg']

    for backend in backends_to_try:
        try:
            matplotlib.use(backend)
            # Test if it actually works
            import matplotlib.pyplot as plt
            fig = plt.figure()
            plt.close(fig)
            if sys.stdout.isatty():  # Only print if in terminal
                print(f"Using matplotlib backend: {backend}")
            return
        except (ImportError, RuntimeError):
            continue

    # If we get here, fall back to Agg
    if sys.stdout.isatty():
        print("Warning: No interactive matplotlib backend available, using Agg (file-only)")
        print("To fix: sudo apt-get install python3-tk")
    matplotlib.use('Agg')

import functools
import os
import re
import numpy as np
import h5py
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from integrate.integrate import integrate_posterior_stats
from integrate.integrate_io import get_geometry, get_number_of_data, _not_inverted
from integrate.integrate import posterior_cumulative_thickness


def get_colormap_and_limits(cmap_type='default', custom_clim=None):
    """
    Return colormap and associated limits for different visualization types.

    Creates various colormaps and their associated color limits for different
    geophysical data visualization needs, with a focus on resistivity and
    electromagnetic data plotting.

    Parameters
    ----------
    cmap_type : str, optional
        Type of colormap to return (default is 'default'):

        - 'default': Red-white-blue-black colormap for general use
        - 'resistivity': Log-scale colormap optimized for resistivity data
        - 'entropy': White-black-red colormap for uncertainty visualization
        - 'discrete_data_entropy': Black-red-white colormap where 0 (informative)
          is black and 1 (uninformative) is white
        - 'discrete': Categorical colormap for discrete classifications
        - 'temperature': Hot colormap for temperature/evidence fields
        - 'elevation': Terrain-like colormap for topographic data
        - 'seismic': Blue-white-red colormap for seismic data
    custom_clim : list or tuple, optional
        Custom color limits as [min, max]. If provided, overrides default
        limits for the specified colormap type (default is None).

    Returns
    -------
    cmap : matplotlib.colors.Colormap
        The colormap object ready for use in matplotlib plotting functions.
    clim : list
        Color scale limits as [min, max] values appropriate for the colormap.

    Notes
    -----
    Default colormap creates a smooth transition: red (low) → white (medium)
    → blue (high) → black (very high), which is effective for resistivity
    visualization where extreme values need emphasis.

    Examples
    --------
    >>> cmap, clim = get_colormap_and_limits('default')
    >>> # Use with matplotlib: plt.imshow(data, cmap=cmap, vmin=clim[0], vmax=clim[1])

    >>> cmap, clim = get_colormap_and_limits('resistivity', custom_clim=[10, 1000])
    >>> # Custom limits override defaults for resistivity colormap
    """

    if cmap_type == 'default':
        # Red to white to blue to black colormap
        colors = ['red', 'white', 'blue', 'black']
        n_bins = 256
        cmap = LinearSegmentedColormap.from_list('default', colors, N=n_bins)
        clim = [1, 2600]

    elif cmap_type == 'resistivity':
        # Hardcoded resistivity colormap extracted from Daugaard HDF5 file
        # Original source: daugaard_valley_new_N1000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5
        # Shape: (3, 443) - RGB channels with 443 color entries
        # From GEUS
        resistivity_cmap_array = np.array([
            # Red channel
            [0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.004178, 0.004484, 0.004797, 0.005117, 0.005444, 0.005779, 0.006122, 0.006473, 0.006832, 0.007199, 0.007575, 0.007662, 0.007259, 0.006847, 0.006425, 0.005993, 0.005552, 0.005100, 0.004637, 0.004164, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.017649, 0.105370, 0.195134, 0.286988, 0.380983, 0.477166, 0.575590, 0.614686, 0.644298, 0.674600, 0.705608, 0.737337, 0.769806, 0.803031, 0.830849, 0.848855, 0.867281, 0.886135, 0.905429, 0.925172, 0.945375, 0.966048, 0.987203, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 0.999405, 0.995215, 0.990927, 0.986539, 0.982049, 0.977455, 0.972753, 0.967942, 0.963019, 0.957981, 0.952826, 0.944180, 0.927868, 0.911177, 0.894097, 0.876619, 0.858733, 0.840432, 0.821704, 0.802539, 0.786885, 0.774726, 0.762284, 0.749552, 0.736523, 0.723191, 0.709548, 0.695588, 0.681302, 0.666684, 0.652006, 0.643651, 0.635101, 0.626352, 0.617399, 0.608238, 0.598863, 0.589270, 0.579454, 0.569409, 0.559130, 0.548611, 0.537848, 0.526834, 0.515563, 0.504029, 0.502916, 0.501892, 0.500844, 0.499772, 0.498675, 0.497552, 0.496403, 0.495228, 0.494025, 0.492794, 0.491534, 0.490245, 0.488926, 0.487576, 0.486195, 0.484781, 0.483335, 0.481855, 0.480340, 0.478791, 0.477205, 0.475582, 0.473921, 0.472222, 0.470483, 0.468704, 0.466883, 0.465020, 0.463113, 0.461162, 0.459672, 0.458212, 0.456719, 0.455190, 0.453626, 0.452026, 0.450388, 0.448713, 0.446998, 0.445243, 0.443448, 0.441610, 0.439730, 0.437806, 0.435837, 0.433823, 0.431761, 0.429651, 0.427493, 0.425284, 0.423023, 0.420710, 0.418343, 0.415921, 0.413442, 0.410906, 0.408310, 0.405654, 0.402937, 0.400156, 0.397310, 0.394531, 0.394531, 0.394531, 0.394531, 0.394531, 0.394531, 0.394531, 0.394531, 0.394531, 0.394531, 0.394531, 0.394531],
            # Green channel
            [0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.005996, 0.010486, 0.015081, 0.019783, 0.024595, 0.029518, 0.034556, 0.039712, 0.044988, 0.050386, 0.055911, 0.061564, 0.067348, 0.073268, 0.079325, 0.085524, 0.091866, 0.098357, 0.104999, 0.111795, 0.118750, 0.125866, 0.133149, 0.140601, 0.148227, 0.156030, 0.164015, 0.172186, 0.180548, 0.189104, 0.197859, 0.202732, 0.206970, 0.211307, 0.215745, 0.220286, 0.224933, 0.229688, 0.234554, 0.239534, 0.244629, 0.249843, 0.255178, 0.260638, 0.266225, 0.271942, 0.277792, 0.283779, 0.289905, 0.296173, 0.302588, 0.309152, 0.315869, 0.322743, 0.329776, 0.336973, 0.344338, 0.351875, 0.359086, 0.366018, 0.373112, 0.380371, 0.387799, 0.395400, 0.403178, 0.411137, 0.419281, 0.427615, 0.436144, 0.444871, 0.453801, 0.462939, 0.472291, 0.481860, 0.491651, 0.501671, 0.511925, 0.522417, 0.533154, 0.544140, 0.554678, 0.564420, 0.574389, 0.584590, 0.595029, 0.605711, 0.616642, 0.627827, 0.639273, 0.650986, 0.662971, 0.675236, 0.687786, 0.700629, 0.713770, 0.727218, 0.740979, 0.750365, 0.757228, 0.764251, 0.771438, 0.778792, 0.786318, 0.794018, 0.801898, 0.809962, 0.818214, 0.826657, 0.835298, 0.844139, 0.853187, 0.862445, 0.872810, 0.883504, 0.894447, 0.905645, 0.917104, 0.928830, 0.940829, 0.953107, 0.965672, 0.978529, 0.991685, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 0.987917, 0.957677, 0.926732, 0.895066, 0.862663, 0.829505, 0.795575, 0.760854, 0.725325, 0.694938, 0.667846, 0.640122, 0.611752, 0.582721, 0.553015, 0.522616, 0.491509, 0.459678, 0.422602, 0.383502, 0.343492, 0.302549, 0.260653, 0.217780, 0.173910, 0.129017, 0.083079, 0.036070, 0.006763, 0.015584, 0.024611, 0.033849, 0.043301, 0.052974, 0.062872, 0.073000, 0.083365, 0.093971, 0.104824, 0.118996, 0.143518, 0.168611, 0.194289, 0.220565, 0.247453, 0.274967, 0.303123, 0.331934, 0.361416, 0.391585, 0.413115, 0.378949, 0.343987, 0.308210, 0.271600, 0.234138, 0.195802, 0.156574, 0.116432, 0.075355, 0.033321, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906],
            # Blue channel
            [0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.570312, 0.571016, 0.571970, 0.572948, 0.573947, 0.574971, 0.576018, 0.577089, 0.578185, 0.579307, 0.580455, 0.581630, 0.582832, 0.584063, 0.585321, 0.586609, 0.587928, 0.589276, 0.590657, 0.592069, 0.593514, 0.594993, 0.596507, 0.598055, 0.599640, 0.601262, 0.602921, 0.604619, 0.606357, 0.608135, 0.609955, 0.611817, 0.613722, 0.615671, 0.617667, 0.619708, 0.621797, 0.623935, 0.626123, 0.628361, 0.630652, 0.632996, 0.635394, 0.637849, 0.640360, 0.642931, 0.645561, 0.648252, 0.651006, 0.653824, 0.656708, 0.659659, 0.662678, 0.665768, 0.668930, 0.672166, 0.675477, 0.678865, 0.682332, 0.685880, 0.689510, 0.693225, 0.697027, 0.700917, 0.704898, 0.708703, 0.712295, 0.715971, 0.719733, 0.723582, 0.727521, 0.731551, 0.735676, 0.739896, 0.744215, 0.748635, 0.753157, 0.757785, 0.762521, 0.767366, 0.772325, 0.777399, 0.782592, 0.787905, 0.793342, 0.798906, 0.804599, 0.810425, 0.816387, 0.822488, 0.828730, 0.835118, 0.841655, 0.848344, 0.855189, 0.862194, 0.865477, 0.868126, 0.870836, 0.873610, 0.876448, 0.879353, 0.882325, 0.885366, 0.888478, 0.891663, 0.894921, 0.898256, 0.901668, 0.905160, 0.908733, 0.912390, 0.916131, 0.919960, 0.923878, 0.927887, 0.931990, 0.936188, 0.940484, 0.944880, 0.949378, 0.953981, 0.958691, 0.961661, 0.963047, 0.964466, 0.965918, 0.967403, 0.968924, 0.970479, 0.972071, 0.973700, 0.975367, 0.977073, 0.978818, 0.980604, 0.982432, 0.984302, 0.986216, 0.988174, 0.990178, 0.992229, 0.994327, 0.996474, 0.998672, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 0.984193, 0.941895, 0.898611, 0.854319, 0.808996, 0.762617, 0.715157, 0.666592, 0.616896, 0.555634, 0.480842, 0.404307, 0.325989, 0.245847, 0.163838, 0.079919, 0.007721, 0.007136, 0.006538, 0.005925, 0.005299, 0.004657, 0.004001, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.004054, 0.004454, 0.004863, 0.005282, 0.005711, 0.006150, 0.006599, 0.007058, 0.007528, 0.007649, 0.007241, 0.006822, 0.006394, 0.005957, 0.005509, 0.005050, 0.004581, 0.004101, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.003906, 0.004172, 0.004512, 0.004860, 0.005216, 0.005580, 0.005953, 0.006334, 0.006725, 0.007124, 0.007533, 0.022095, 0.066203, 0.111339, 0.157525, 0.204788, 0.253151, 0.302641, 0.353284, 0.405106, 0.458135, 0.512400, 0.563039, 0.598879, 0.635554, 0.673084, 0.711487, 0.750785, 0.790998, 0.832148, 0.874256, 0.917346, 0.961439, 0.999405, 0.995215, 0.990927, 0.986539, 0.982049, 0.977455, 0.972753, 0.967942, 0.963019, 0.957981, 0.952826, 0.944180, 0.927868, 0.911177, 0.894097, 0.876619, 0.858733, 0.840432, 0.821704, 0.802539, 0.786885, 0.774726, 0.762284, 0.749552, 0.736523, 0.723191, 0.709548, 0.695588, 0.681302, 0.666684, 0.652006, 0.643651, 0.635101, 0.626352, 0.617399, 0.608238, 0.598863, 0.589270, 0.579454, 0.569409, 0.559130, 0.548611, 0.537848, 0.526834, 0.515563, 0.504029, 0.502916, 0.501892, 0.500844, 0.499772, 0.498675, 0.497552, 0.496403, 0.495228, 0.494025, 0.492794, 0.491534, 0.490245, 0.488926, 0.487576, 0.486195, 0.484781, 0.483335, 0.481855, 0.480340, 0.478791, 0.477205, 0.475582, 0.473921, 0.472222, 0.470483, 0.468704, 0.466883, 0.465020, 0.463113, 0.461162, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938, 0.460938]
        ])


        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(resistivity_cmap_array.T)
        clim = [0.1, 2600]

    elif cmap_type == 'entropy':
        # White-black-red colormap for uncertainty/entropy visualization
        colors = ['white', 'black', 'red']
        cmap = LinearSegmentedColormap.from_list('entropy', colors, N=256)
        clim = [0, 1]

    elif cmap_type == 'discrete_data_entropy':
        # Black-red-white colormap: 0 (informative, low entropy) -> black,
        # 1 (uninformative, high entropy) -> white
        colors = ['black', 'red', 'white']
        cmap = LinearSegmentedColormap.from_list('discrete_data_entropy', colors, N=256)
        clim = [0, 1]

    elif cmap_type == 'discrete':
        # Categorical colormap for discrete classifications
        cmap = plt.cm.Set1
        clim = [0.5, 8.5]  # Typical for 8 categories

    elif cmap_type == 'temperature':
        # Hot colormap for temperature/evidence fields
        cmap = plt.cm.hot_r
        clim = [1, 100]

    elif cmap_type == 'elevation':
        # Terrain-like colormap for elevation data
        cmap = plt.cm.terrain
        clim = [0, 100]  # Meters above sea level

    elif cmap_type == 'evidence':
        cmap = plt.cm.magma
        clim = [-60,0]

    elif cmap_type == 'seismic':
        # Blue-white-red for seismic/anomaly data
        colors = ['darkblue', 'blue', 'lightblue', 'white', 'lightcoral', 'red', 'darkred']
        cmap = LinearSegmentedColormap.from_list('seismic', colors, N=256)
        clim = [-1, 1]

    else:
        # Fallback to default if unknown type
        colors = ['red', 'white', 'blue', 'black']
        cmap = LinearSegmentedColormap.from_list('default', colors, N=256)
        clim = [1, 2600]

    # Override with custom limits if provided
    if custom_clim is not None:
        if len(custom_clim) == 2:
            clim = list(custom_clim)
        else:
            raise ValueError("custom_clim must be a list or tuple of length 2 [min, max]")

    return cmap, clim


def plot_xy(values, X=None, Y=None,
            f_data_h5=None, f_post_h5=None,
            im=None, f_prior_h5=None,
            cmap=None, clim=None, norm=None, uselog=False,
            title=None, colorbar=True, colorbar_label=None,
            colorbar_ticks=None, colorbar_ticklabels=None, colorbar_invert=False,
            ax=None, s=5, hardcopy=False, plotPoints=False, plotPoints_color='0.7', plotPoints_marker='.',
            plotPoints_size=None, plotPoints_alpha=0.6, fontsize=None,
            xlabel='X (m)', ylabel='Y (m)', **kwargs):
    """
    Core 2D scatter map: plot any array of values at survey (X, Y) locations.

    This is the backbone for all 2D spatial scatter plots in INTEGRATE.
    X and Y are resolved from keyword arguments in priority order:

    1. ``X`` / ``Y`` passed directly.
    2. ``f_data_h5`` → ``get_geometry(f_data_h5)``.
    3. ``f_post_h5`` → ``get_geometry(f_post_h5)`` (auto-follows ``f5_data`` attr).

    Colormap and color limits are resolved in priority order:

    1. Explicit ``cmap`` / ``clim`` parameters.
    2. ``im`` + ``f_prior_h5`` → read from ``/M{im}`` attributes via
       :func:`h5_get_clim_cmap`.
    3. Fallback: :func:`get_colormap_and_limits` ``('default')`` / matplotlib
       auto-scale.

    Parameters
    ----------
    values : array-like, shape (N,)
        Per-location colour values.
    X : array-like, optional
        UTM-X coordinates (m). Required unless ``f_data_h5`` or ``f_post_h5``
        is provided.
    Y : array-like, optional
        UTM-Y coordinates (m). Required unless ``f_data_h5`` or ``f_post_h5``
        is provided.
    f_data_h5 : str, optional
        Path to DATA.h5; X/Y extracted via :func:`get_geometry`.
    f_post_h5 : str, optional
        Path to POST.h5; X/Y extracted via :func:`get_geometry` (follows the
        ``f5_data`` attribute to the source data file).
    im : int, optional
        Model parameter index (e.g. 1 for ``/M1``). Used together with
        ``f_prior_h5`` to read colormap and limits from the prior model.
    f_prior_h5 : str, optional
        Path to PRIOR.h5. Used together with ``im`` to read ``cmap``/``clim``.
    cmap : colormap, optional
        Matplotlib colormap. Overrides prior-model lookup.
    clim : list [min, max], optional
        Color limits. Overrides prior-model lookup.
    uselog : bool, optional
        Apply ``LogNorm`` normalisation (default ``False``).
    title : str, optional
        Axes title.
    colorbar : bool, optional
        Add a colorbar (default ``True``).
    colorbar_label : str, optional
        Label for the colorbar.
    colorbar_ticks : array-like, optional
        Custom tick positions on the colorbar (useful for discrete data).
    colorbar_ticklabels : array-like, optional
        Custom tick labels matching ``colorbar_ticks``.
    colorbar_invert : bool, optional
        Invert the colorbar y-axis (default ``False``).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If ``None``, a new figure is created sized to the
        aspect ratio of the data extent.
    s : float, optional
        Marker size for scatter (default 5).
    hardcopy : bool or str, optional
        If ``True``, save to an auto-named PNG. If a string, use it as the
        filename (extension added if missing).
    plotPoints : bool, optional
        If ``True``, draw all survey locations as small background dots before
        the coloured scatter, making the full coverage visible and showing
        locations with no valid data (NaN) in a neutral colour (default ``False``).
    plotPoints_color : str or colour, optional
        Colour for the background dots when ``plotPoints=True`` (default ``'0.7'``
        — light grey). Using a neutral grey avoids confusion with class colours.
    plotPoints_marker : str, optional
        Marker style for the background dots when ``plotPoints=True`` (default ``'.'``).
    plotPoints_size : float, optional
        Marker size for the background dots when ``plotPoints=True``
        (default: ``max(0.3, s * 0.4)``).
    plotPoints_alpha : float, optional
        Marker alpha for the background dots when ``plotPoints=True`` (default ``0.6``).
    xlabel, ylabel : str, optional
        Axis labels (default 'X (m)' and 'Y (m)').
    **kwargs
        Forwarded to ``ax.scatter()`` for the main (coloured) scatter.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    sc : matplotlib.collections.PathCollection
        The scatter collection returned by ``ax.scatter()``.

    Examples
    --------
    >>> fig, ax, sc = ig.plot_xy(P, f_post_h5='POST.h5')
    >>> fig, ax, sc = ig.plot_xy(rho[:, 5], f_data_h5='DATA.h5',
    ...                          im=1, f_prior_h5='PRIOR.h5', uselog=True)
    """
    import numpy as np
    from matplotlib.colors import LogNorm
    import matplotlib.pyplot as plt
    import os

    # --- Resolve X, Y ---
    if X is None or Y is None:
        src = f_post_h5 or f_data_h5
        if src is None:
            raise ValueError(
                "X and Y must be provided directly, or supply f_data_h5 or "
                "f_post_h5 so that coordinates can be extracted via get_geometry()."
            )
        X, Y, _, _ = get_geometry(src)
    X = np.asarray(X).ravel()
    Y = np.asarray(Y).ravel()
    values = np.asarray(values).ravel()

    # --- Resolve cmap / clim from prior model ---
    if (cmap is None or clim is None) and (im is not None) and (f_prior_h5 is not None):
        _clim, _cmap = h5_get_clim_cmap(f_prior_h5, '/M%d' % im)
        if cmap is None:
            cmap = _cmap
        if clim is None:
            clim = list(_clim)

    # --- Fallback cmap ---
    if cmap is None:
        cmap, _ = get_colormap_and_limits('default')

    # --- Create figure / axes ---
    if ax is None:
        x_range = float(np.max(X) - np.min(X))
        y_range = float(np.max(Y) - np.min(Y))
        wx = 10
        wy = (y_range / x_range * wx) if (x_range > 0 and y_range > 0) else wx
        fig, ax = plt.subplots(figsize=(wx, wy))
    else:
        fig = ax.get_figure()

    # --- Background points ---
    if plotPoints:
        _plotPoints_size = plotPoints_size if plotPoints_size is not None else max(0.3, s * 0.4)
        ax.scatter(X, Y, color=plotPoints_color, s=_plotPoints_size, marker=plotPoints_marker, alpha=plotPoints_alpha, zorder=1)

    # --- Scatter ---
    vmin = clim[0] if clim is not None else None
    vmax = clim[1] if clim is not None else None
    if norm is not None:
        sc = ax.scatter(X, Y, c=values, cmap=cmap, s=s, norm=norm, **kwargs)
    elif uselog:
        # LogNorm requires strictly positive bounds — derive from data if needed
        pos = values[np.isfinite(values) & (values > 0)]
        if vmin is None or vmin <= 0:
            vmin = float(pos.min()) if pos.size > 0 else 1e-10
        if vmax is None:
            vmax = float(pos.max()) if pos.size > 0 else 1.0
        sc = ax.scatter(X, Y, c=values, cmap=cmap, s=s, norm=LogNorm(vmin=vmin, vmax=vmax), **kwargs)
    else:
        sc = ax.scatter(X, Y, c=values, cmap=cmap, s=s, vmin=vmin, vmax=vmax, **kwargs)

    # --- Colorbar ---
    if colorbar:
        if colorbar_label is None and (f_prior_h5 is not None) and (im is not None):
            try:
                with h5py.File(f_prior_h5, 'r') as f_prior:
                    colorbar_label = _axis_label(f_prior, 'M%d' % im, 'M%d' % im)
            except Exception:
                pass

        from mpl_toolkits.axes_grid1 import make_axes_locatable
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        cbar = fig.colorbar(sc, cax=cax, label=colorbar_label or '')
        if colorbar_ticks is not None:
            cbar.set_ticks(colorbar_ticks)
        if colorbar_ticklabels is not None:
            cbar.set_ticklabels(colorbar_ticklabels)
        if colorbar_invert:
            cbar.ax.invert_yaxis()
        if fontsize is not None:
            cbar.set_label(colorbar_label or '', fontsize=fontsize)
            cbar.ax.tick_params(labelsize=fontsize - 2)
        # append_axes() made the colorbar the current axes; restore the map
        # axes so callers can keep using plt.plot()/plt.title() afterwards.
        plt.sca(ax)

    # --- Decoration ---
    if fontsize is not None:
        ax.set_title(title, fontsize=fontsize + 2) if title else None
        ax.set_xlabel(xlabel, fontsize=fontsize)
        ax.set_ylabel(ylabel, fontsize=fontsize)
        ax.tick_params(labelsize=fontsize - 2)
    else:
        if title:
            ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.5)
    fig.sca(ax)         # plt.plot() after this call draws on the map, not the colorbar

    # --- Hardcopy ---
    if hardcopy:
        fname = hardcopy if isinstance(hardcopy, str) else 'plot_xy.png'
        if '.' not in os.path.basename(fname):
            fname += '.png'
        fig.savefig(fname, dpi=200, bbox_inches='tight')
        print(f"Figure saved to {fname}")

    return fig, ax, sc


def plot_posterior_cumulative_thickness(f_post_h5, im=2, icat=[0], property='median', usePrior=False, **kwargs):
    """
    Plot posterior cumulative thickness for specified categories.

    Creates a scatter plot showing the spatial distribution of cumulative thickness
    statistics (median, mean, standard deviation, or relative standard deviation)
    for selected geological categories from posterior sampling results.

    Parameters
    ----------
    f_post_h5 : str
        Path to the HDF5 file containing posterior sampling results.
    im : int, optional
        Model index for thickness calculation (default is 2).
    icat : int or list of int, optional
        Category index or list of category indices to include in thickness calculation
        (default is [0]).
    property : {'median', 'mean', 'std', 'relstd'}, optional
        Statistical property to plot (default is 'median'):
        - 'median': median thickness
        - 'mean': mean thickness  
        - 'std': standard deviation of thickness
        - 'relstd': relative standard deviation (std/median)
    usePrior : bool, optional
        Whether to use prior data instead of posterior data (default is False).
    **kwargs : dict
        Additional keyword arguments:

        - hardcopy : bool, save plot as PNG file (default False)
        - s : float, scatter point size (default 10)

    Returns
    -------
    matplotlib.figure.Figure
        The matplotlib figure object containing the plot.

    Notes
    -----
    The function calls ig.posterior_cumulative_thickness() to compute thickness
    statistics and creates a 2D scatter plot with equal aspect ratio and colorbar.
    Output files are saved with descriptive names when hardcopy=True.
    """

    if isinstance(icat, int):
        icat = np.array([icat])

    out = posterior_cumulative_thickness(f_post_h5, im=im, icat=icat, usePrior=usePrior, **kwargs)
    if not isinstance(out, tuple):
        # Then output failed
        return

    thick_mean = out[0] 
    thick_median = out[1] 
    thick_std = out[2] 
    class_names = out[3] 
    X = out[4] 
    Y = out[5] 

    # set hardcopy to True as kwarg if not already set
    kwargs.setdefault('hardcopy', False)
    kwargs.setdefault('s', 10)
    s = kwargs['s']

    fig = plt.figure(figsize=(8, 8))
    if property == 'median':
        plt.scatter(X, Y, c=thick_median, cmap='jet', s=s)
    elif property == 'mean':
        plt.scatter(X, Y, c=thick_mean, cmap='jet', s=s)
    elif property == 'std':
        plt.scatter(X, Y, c=thick_std, cmap='jet', s=s)
    elif property == 'relstd':
        thick_std_rel = thick_std / thick_median
        plt.scatter(X, Y, c=thick_std_rel, cmap='gray_r', s=s, vmin=0, vmax=2)

    plt.colorbar().set_label('Relative standard deviation (std/median)' if property == 'relstd' else 'Thickness (m)')
    title_txt = 'Cumulative Thickness - %s - %s ' % (property, class_names)
    if usePrior:
        title_txt = title_txt + ' - Prior'
    plt.title(title_txt)
    plt.grid()
    plt.axis('equal')

    if kwargs['hardcopy']:
        # get filename without extension
        icat_str = '-'.join([str(i) for i in icat])
        f_png = '%s_im%d_ic%s_%s' % (os.path.splitext(f_post_h5)[0], im, icat_str, property)
        if usePrior:
            f_png = f_png + '_prior'
        plt.savefig(f_png + '.png', bbox_inches='tight')

    return fig

def _index_range(i1, i2, nd):
    """
    First and last+1 (0-based) index of the soundings i1..i2, where i1 and i2 are
    1-based, both included, and limited to the ``nd`` soundings there are.
    """
    start = max(int(i1), 1) - 1
    if start >= nd:
        raise ValueError("i1=%d, but there are only %d soundings" % (i1, nd))
    return start, max(min(int(i2), nd), start + 1)


def plot_feature_2d(f_post_h5, key='', i1=1, i2=1e+9, im=1, iz=0, elevation=None, ic=None, uselog=1, title=None, hardcopy=False, cmap=None, clim=None, i_use_key='i_use', i_realization=None, **kwargs):
    """
    Create 2D spatial scatter plot of model parameter features.

    Generates a 2D scatter plot showing the spatial distribution of a specific
    model parameter feature from posterior sampling results. Supports both
    continuous and discrete parameters with appropriate colormaps and scaling.
    For discrete model parameters (e.g., geological units), displays class
    names on the colorbar when plotting Mode or other discrete statistics.

    Parameters
    ----------
    f_post_h5 : str
        Path to the HDF5 file containing posterior sampling results.
    key : str, optional
        Dataset key within the model group to plot. If empty string,
        automatically selects 'Median' for continuous parameters or 'Mode'
        for discrete parameters (default is '').

        **Continuous parameters**: 'Mean', 'Median', 'Std'

        **Discrete parameters**: 'Mode', 'P' (probability), 'Entropy'

        **Both**: 'realization' plots an actual realization instead of a
        statistic, see ``i_use_key`` and ``i_realization``.
    i1 : int, optional
        First data point to plot (1-based, default is 1).
    i2 : float, optional
        Last data point to plot (1-based, included). If larger than data size,
        uses all available data (default is 1e+9).
    im : int, optional
        Model index to plot from (e.g., 1 for M1, 2 for M2, default is 1).
    iz : int, optional
        Feature/layer index within the model parameter array (default is 0).
        Ignored if elevation is specified.
    elevation : float, optional
        Absolute elevation in meters at which to extract and plot the feature.
        If provided, extracts values at this elevation using interpolation
        instead of using layer index iz (default is None).
    ic : int, optional
        Class index for probability extraction when key='P'. Required when
        plotting probabilities at a specific elevation or layer. If not provided,
        defaults to 0 (first class) when needed (default is None).
    uselog : int, optional
        Apply logarithmic normalization to color scale (1=True, 0=False, default is 1).
        Automatically disabled for class ids and for P, Entropy, LogStd and KL.
    title : str, optional
        Custom plot title. If None, auto-generates descriptive title (default is None).
    hardcopy : bool, optional
        Save the plot as a PNG file with auto-generated filename (default is False).
        The name is built from ``f_post_h5``, the data point range, ``im``,
        ``key``, the layer or elevation, and ``txt``. With ``key='realization'``
        the key part is 'realization<i_realization>_<i_use_key>' (or
        'realization_<i_use_key>' for a random draw), e.g.
        ``..._realization0_i_use_3d_elev20_feature.png``.
    cmap : str or None, optional
        Colormap specification (e.g., 'viridis', 'magma_r', 'RdYlBu').
        If None, uses the colormap of the model parameter in the prior file
        (see :func:`h5_get_clim_cmap`), except for P ('hot_r') and for Entropy,
        LogStd and KL ('entropy', as in :func:`plot_profile`).
    clim : list or None, optional
        Color scale limits as [min, max]. If None (default): all class ids for
        Mode and realizations of a discrete parameter, [0, 1] for P, Entropy and
        LogStd, 0 to the 99th percentile for KL, else the limits of the model
        parameter in the prior file. When explicitly provided, disables the
        discrete colorbar with class labels.
    i_use_key : str, optional
        Used with ``key='realization'``. Dataset in f_post_h5 with the prior
        indices of the realizations, shape (nd, nr). Default is 'i_use' (1D
        posterior realizations); use e.g. 'i_use_3d' for 3D realizations.
    i_realization : int or None, optional
        Used with ``key='realization'``. Column of ``i_use_key`` used for all
        data points, i.e. one full realization (e.g. 3D realization 0 with
        ``i_use_key='i_use_3d'``). If None (default), a random column is
        drawn for each data point.
    **kwargs : dict
        Additional keyword arguments:

        - **seed** (int): Seed for the random draw when ``key='realization'``
          and ``i_realization`` is None (default is None, non-reproducible).
        - **plot_prior** (bool): With ``key='realization'``, plot a prior
          realization instead (a random prior model per data point, drawn
          with ``seed``), as in :func:`plot_profile` (default is False).
        - **txt** (str): Additional text appended to the automatic filename
          used with ``hardcopy=True``, e.g. ``txt='_3D'`` (default is '').
        - **plotPoints** (bool): If True, draw small grey dots at each
          data point location, below the values (default is False). Useful for showing data
          coverage.
        - **showInfo** (int): Debug output level (0=none, 1=basic, 2=verbose,
          default is 0).
        - **s** (float): Marker size for scatter plot (default is 1).
        - Other matplotlib scatter() parameters.

    Returns
    -------
    None
        Function creates and displays the plot but does not return a value.

    Notes
    -----
    **Automatic Parameter Type Detection**

    The function automatically detects whether the model parameter is discrete
    (e.g., geological unit classifications) or continuous (e.g., resistivity).

    **Discrete Parameters**:

    - Uses discrete colormap from prior file (unless user provides cmap)
    - Creates colorbar with class names instead of numeric values (unless user provides clim)
    - Applies linear scaling (logarithmic scaling is disabled)
    - Inverts colorbar axis to match standard conventions

    Class information is retrieved from prior file attributes:
    'class_id', 'class_name', and 'cmap'.

    **Continuous Parameters**:

    - Uses standard colormaps (resistivity, viridis, etc.)
    - Logarithmic scaling by default (disable with uselog=0)
    - Continuous colorbar with numeric values

    **Elevation vs Layer Modes**:

    When elevation is specified:

    - Uses extract_feature_at_elevation() to interpolate values at that elevation
    - Works with all keys including 'P' (probability)
    - For key='P', the ic parameter specifies which class probability to plot
    - Title shows elevation (e.g., "M2/Median[elev=40.0m]")

    When iz is specified (and elevation is None):

    - Directly extracts values from layer iz
    - For key='P', plots probability for class ic at layer iz
    - Title shows layer index (e.g., "M1/Median[iz=5]")

    **Colormap and Colorbar Control**:

    - Providing cmap overrides discrete colormap from prior file
    - Providing clim disables discrete colorbar (useful for Entropy)
    - This allows full customization of visualization

    Examples
    --------
    **Continuous Parameters - Using Layer Index (iz)**

    Plot median resistivity at layer 5::

        >>> import integrate as ig
        >>> ig.plot_feature_2d('POST.h5', key='Median', im=1, iz=5)

    Plot standard deviation at layer 3 with custom colormap::

        >>> ig.plot_feature_2d('POST.h5', key='Std', im=1, iz=3,
        ...                     cmap='viridis', uselog=0)

    **Continuous Parameters - Using Elevation**

    Plot median resistivity at 40m elevation::

        >>> ig.plot_feature_2d('POST.h5', key='Median', im=1, elevation=40)

    Plot mean with data point overlay::

        >>> ig.plot_feature_2d('POST.h5', key='Mean', im=1, elevation=25,
        ...                     plotPoints=True, hardcopy=True)

    **Discrete Parameters - Using Layer Index (iz)**

    Plot most probable class (Mode) at layer 3::

        >>> ig.plot_feature_2d('POST.h5', key='Mode', im=2, iz=3)

    Plot probability of class 2 at layer 4::

        >>> ig.plot_feature_2d('POST.h5', key='P', im=2, iz=4, ic=2)

    Plot entropy (uncertainty) at layer 2::

        >>> ig.plot_feature_2d('POST.h5', key='Entropy', im=2, iz=2)

    **Discrete Parameters - Using Elevation**

    Plot Mode at 30m elevation::

        >>> ig.plot_feature_2d('POST.h5', key='Mode', im=2, elevation=30)

    Plot probability of class 7 at -30m elevation with custom colormap::

        >>> ig.plot_feature_2d('POST.h5', key='P', im=2, elevation=-30, ic=7,
        ...                     cmap='magma_r', clim=[0, 1])

    Plot Entropy with continuous colorbar (override discrete)::

        >>> ig.plot_feature_2d('POST.h5', key='Entropy', im=2, elevation=30,
        ...                     clim=[0, 2])

    **Realizations**

    Plot 3D realization 0 (stored in ``/i_use_3d``) of the lithology at 20m elevation::

        >>> ig.plot_feature_2d('POST.h5', key='realization', im=2, elevation=20,
        ...                     i_use_key='i_use_3d', i_realization=0)

    Plot a random 1D posterior realization (from ``/i_use``) at each data point::

        >>> ig.plot_feature_2d('POST.h5', key='realization', im=1, elevation=20, seed=1)

    **Advanced Usage**

    Plot subset of data with custom settings::

        >>> ig.plot_feature_2d('POST.h5', key='Median', im=1, iz=5,
        ...                     i1=100, i2=500, uselog=0, cmap='RdYlBu',
        ...                     clim=[10, 100], plotPoints=True)

    See Also
    --------
    extract_feature_at_elevation : Extract feature values at specific elevation
    get_discrete_classes : Retrieve class IDs and names for discrete parameters
    """

    # Extract parameters that should not be passed to scatter()
    showInfo = kwargs.pop('showInfo', 0)
    seed = kwargs.pop('seed', None)
    plot_prior = kwargs.pop('plot_prior', False)
    txt = kwargs.pop('txt', '')

    # Track if user provided clim and cmap explicitly
    clim_user_provided = (clim is not None)
    cmap_user_provided = (cmap is not None)

    #kwargs.setdefault('hardcopy', False)
    kwargs.setdefault('s', 1)
    dstr = '/M%d' % im
    
    with h5py.File(f_post_h5,'r') as f_post:
        f_prior_h5 = f_post['/'].attrs['f5_prior']
        f_data_h5 = f_post['/'].attrs['f5_data']
    

    # Read prior file metadata including discrete classification info
    with h5py.File(f_prior_h5,'r') as f_prior:
        if 'name' in f_prior[dstr].attrs:
            name = f_prior[dstr].attrs['name']
        else:
            name = dstr
        cbar_label = _axis_label(f_prior, dstr, dstr.lstrip('/'))

        # Check if this is a discrete model parameter
        is_discrete = f_prior[dstr].attrs['is_discrete']

        # Read discrete classification metadata if available
        class_id = None
        class_name = None
        if is_discrete:
            if 'class_id' in f_prior[dstr].attrs.keys():
                class_id = f_prior[dstr].attrs['class_id'][:].flatten()
            if 'class_name' in f_prior[dstr].attrs.keys():
                class_name = [r.decode('utf-8') if isinstance(r, bytes) else str(r)
                              for r in f_prior[dstr].attrs['class_name'][:].flatten()]

    X, Y, LINE, ELEVATION = get_geometry(f_data_h5)

    if showInfo>1:
        print("f_prior_h5 = %s" % f_prior_h5)


    nd = X.shape[0]
    i_start, i2 = _index_range(i1, i2, nd)
    i1 = i_start + 1   # i1 and i2 are used in file names

    if len(key)==0:
        with h5py.File(f_post_h5,'r') as f_post:
            available_keys = list(f_post[dstr].keys())
            # Set default key based on parameter type
            if is_discrete:
                # For discrete parameters, prefer Mode if available
                if 'Mode' in available_keys:
                    key = 'Mode'
                else:
                    key = available_keys[0]
            else:
                # For continuous parameters, prefer Median if available
                if 'Median' in available_keys:
                    key = 'Median'
                else:
                    key = available_keys[0]
        print("No key was given. Using default key for %s parameter: %s" % ('discrete' if is_discrete else 'continuous', key))

    # key='realization': plot an actual realization, M[idx], instead of a statistic.
    # idx has one prior index per data point, from column i_realization of i_use_key
    # (or a random column per data point).
    is_realization = (key.lower() == 'realization')
    key_txt = key   # used in the title and in the file name
    D_real = None
    if is_realization:
        D_real = _profile_realization(f_post_h5, f_prior_h5, dstr, np.arange(nd), seed=seed,
                                      plot_prior=plot_prior, i_use_key=i_use_key,
                                      i_realization=i_realization).T   # (nd, nz)
        if plot_prior:
            key_txt = 'prior_realization'
        else:
            key_txt = 'realization' if i_realization is None else 'realization%d' % i_realization
            key_txt += '_%s' % i_use_key

    if key == 'p':
        key = 'P'
    if key == 'P' and ic is None:
        ic = 0   # first class
        if showInfo>0:
            print("  Using default ic=0 for probability extraction")

    # Color scale. P, Entropy, LogStd and KL have their own, all other statistics use
    # that of the model parameter.
    is_class = bool(is_discrete) and (key == 'Mode' or is_realization)   # values are class ids
    own_scale = {'P': ('hot_r', [0, 1]),
                 'Entropy': (get_colormap_and_limits('entropy')[0], [0, 1]),
                 'LogStd': (get_colormap_and_limits('entropy')[0], [0, 1]),
                 'KL': (get_colormap_and_limits('entropy')[0], None)}
    if key in own_scale:
        uselog = False
        cmap_default, clim_default = own_scale[key]
        if key == 'KL':
            with h5py.File(f_post_h5, 'r') as f_post:
                if '%s/KL' % dstr in f_post:
                    clim_default = _kl_clim(f_post['%s/KL' % dstr][:])
        if key == 'P':
            cbar_label = 'P(%s)' % (class_name[ic] if class_name is not None and ic < len(class_name) else 'class %d' % ic)
        else:
            cbar_label = key
    else:
        clim_default, cmap_default = h5_get_clim_cmap(f_prior_h5, dstr)
        if is_class and class_id is not None:
            # all classes, with half-unit padding
            clim_default = [class_id.min() - 0.5, class_id.max() + 0.5]
    if not cmap_user_provided:
        cmap = cmap_default
    if clim is None and clim_default is not None:
        clim = list(clim_default)

    if showInfo>2:
        print("clim=%s" % str(clim))
        print("cmap=%s" % str(cmap))

    # Extract data based on elevation or iz
    if elevation is not None:
        # Use extract_feature_at_elevation to get values at specified elevation
        if showInfo>0:
            print("Extracting feature at elevation %.1f m from %s/%s" % (elevation, dstr, key))

        # Import extract_feature_at_elevation from integrate_io
        from integrate.integrate_io import extract_feature_at_elevation

        # Handle ic parameter for probability extraction
        if key == 'P':
            D = extract_feature_at_elevation(f_post_h5, elevation=elevation, im=im, key=key, ic=ic)
        else:
            D = extract_feature_at_elevation(f_post_h5, elevation=elevation, im=im, key=key,
                                             feature_data=D_real)

        # Create title that reflects elevation instead of iz
        if title is None:
            if key == 'P' and ic is not None:
                title = "%s/%s[elev=%.1fm, ic=%d] %s" % (dstr, key, elevation, ic, name)
            else:
                title = "%s/%s[elev=%.1fm] %s" % (dstr, key_txt, elevation, name)

    elif is_realization:
        D = D_real[:, iz]
        if title is None:
            title = "%s/%s[%d,:] %s" % (dstr, key_txt, iz, name)

    else:
        # Original behavior: extract from layer iz
        if showInfo>0:
            print("Plotting Feature %d from %s/%s" % (iz, dstr, key))

        with h5py.File(f_post_h5,'r') as f_post:
            if dstr in f_post:
                if key in f_post[dstr].keys():
                    # Handle probability extraction with ic parameter
                    if key == 'P':
                        # P has shape (nd, n_classes, nz)
                        D = f_post[dstr][key][:, ic, iz][:]
                    else:
                        D = f_post[dstr][key][:, iz][:]

                    # Prepare title
                    if title is None:
                        if key == 'P' and ic is not None:
                            title = "%s/%s[iz=%d, ic=%d] %s" % (dstr, key, iz, ic, name)
                        else:
                            title = "%s/%s[%d,:] %s" % (dstr, key, iz, name)
                else:
                    print("ERROR: Key '%s' not found in %s" % (key, dstr))
                    return
            else:
                print("ERROR: Model parameter %s not found in file" % dstr)
                return

    # Plot the data
    plotPoints = kwargs.pop('plotPoints', False)
    plotPoints_color = kwargs.pop('plotPoints_color', '0.7')
    plotPoints_marker = kwargs.pop('marker', '.')   # marker controls background dots
    s_val = kwargs.pop('s', 1)  # keep default s=1 for feature maps

    use_discrete_cbar = (is_class and not clim_user_provided
                         and class_id is not None and class_name is not None)

    fig, ax, sc = plot_xy(
        D[i_start:i2], X=X[i_start:i2], Y=Y[i_start:i2],
        cmap=cmap, clim=clim,
        uselog=(bool(uselog) and not is_class),
        title=title,
        colorbar=not use_discrete_cbar,
        colorbar_label=None if use_discrete_cbar else cbar_label,
        s=s_val,
        plotPoints=plotPoints,
        plotPoints_color=plotPoints_color,
        plotPoints_marker=plotPoints_marker,
        **kwargs,
    )

    # Discrete colorbar with class tick labels
    if use_discrete_cbar:
        fontsize = kwargs.get('fontsize', None)
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        cbar = fig.colorbar(sc, cax=cax)
        cbar.set_ticks(class_id)
        cbar.set_ticklabels(class_name)
        cbar.ax.invert_yaxis()
        if fontsize is not None:
            cbar.ax.tick_params(labelsize=fontsize)
        fig.sca(ax)     # plt.plot() after this call draws on the map, not the colorbar

    print(title)

    if hardcopy:
        if elevation is not None:
            if key == 'P' and ic is not None:
                f_png = '%s_%d_%d_%d_%s_ic%d_elev%.0f_feature%s.png' % (os.path.splitext(f_post_h5)[0], i1, i2, im, key, ic, elevation, txt)
            else:
                f_png = '%s_%d_%d_%d_%s_elev%.0f_feature%s.png' % (os.path.splitext(f_post_h5)[0], i1, i2, im, key_txt, elevation, txt)
        else:
            if key == 'P' and ic is not None:
                f_png = '%s_%d_%d_%d_%s_ic%d_iz%02d_feature%s.png' % (os.path.splitext(f_post_h5)[0], i1, i2, im, key, ic, iz, txt)
            else:
                f_png = '%s_%d_%d_%d_%s%02d_feature%s.png' % (os.path.splitext(f_post_h5)[0], i1, i2, im, key_txt, iz, txt)
        fig.savefig(f_png, bbox_inches='tight')
    return


def plot_T_EV(f_post_h5, i1=1, i2=1e+9, T_min=1, T_max=100, pl='all', hardcopy=False, **kwargs):
    """
    Plot temperature and evidence field values from posterior sampling results.

    Creates 2D spatial scatter plots showing the distribution of temperature (T),
    evidence (EV), and number of data points across the survey area. Temperature
    indicates sampling efficiency while evidence shows data fit quality.

    Parameters
    ----------
    f_post_h5 : str
        Path to the HDF5 file containing posterior sampling results.
    i1 : int, optional
        First data point to plot (1-based, default is 1).
    i2 : float, optional
        Last data point to plot (1-based, included). If larger than data size,
        uses all available data (default is 1e+9).
    T_min : int, optional
        Minimum temperature value for color scale normalization (default is 1).
    T_max : int, optional
        Maximum temperature value for color scale normalization (default is 100).
    pl : {'all', 'T', 'EV', 'ND', 'CHI2', 'N_UNIQUE'}, optional
        Type of plot to generate (default is 'all'):
        - 'all': plot all available types
        - 'T': temperature field only
        - 'EV': evidence field only
        - 'ND': number of data points only
        - 'CHI2': reduced chi-squared (goodness of fit) only
        - 'N_UNIQUE': number of unique realizations per location
    hardcopy : bool, optional
        Save plots as PNG files with descriptive names (default is False).
    **kwargs : dict
        Additional keyword arguments:

        - s : int, marker size (default is 1)
        - plotPoints : bool, plot grey background dots at all data locations
          (default is False). ``plot_data_locations`` is accepted as a
          deprecated alias.
        - EV_min : float, minimum log(EV) color scale value (default is the 1st percentile)
        - EV_max : float, maximum log(EV) color scale value (default is the 99th percentile)
        - CHI2_min : float, minimum CHI2 color scale value (default is 0)
        - CHI2_max : float, maximum CHI2 color scale value (default is 5)
        - N_UNIQUE_min : float, minimum N_UNIQUE color scale value (default is auto)
        - N_UNIQUE_max : float, maximum N_UNIQUE color scale value (default is auto)
        - Other matplotlib scatter parameters

    Returns
    -------
    None
        Function creates and displays plots but does not return values.

    Notes
    -----
    Temperature values are displayed on log10 scale. Evidence values are
    clamped to reasonable ranges (1st to 99th percentile) for better visualization.
    The number of data plot shows non-NaN data count per location.

    CHI2 color scale is fixed to [0, 5] by default for consistent comparison
    across different datasets. Values can be overridden via kwargs.

    N_UNIQUE shows the number of unique realizations accepted at each location.
    This indicates the diversity of accepted models. If N_UNIQUE is not available,
    run integrate_posterior_stats() first to compute it.
    """

    s = kwargs.pop('s', 1)
    plotPoints = kwargs.pop('plotPoints', False)
    if 'plot_data_locations' in kwargs:
        import warnings
        warnings.warn(
            "plot_T_EV: 'plot_data_locations' is deprecated, use 'plotPoints'",
            DeprecationWarning, stacklevel=2)
        plotPoints = kwargs.pop('plot_data_locations')
    EV_min = kwargs.pop('EV_min', None)
    EV_max = kwargs.pop('EV_max', None)
    CHI2_min = kwargs.pop('CHI2_min', 0)
    CHI2_max = kwargs.pop('CHI2_max', 5)
    N_UNIQUE_min = kwargs.pop('N_UNIQUE_min', None)
    N_UNIQUE_max = kwargs.pop('N_UNIQUE_max', None)
    fontsize = kwargs.pop('fontsize', None)

    with h5py.File(f_post_h5,'r') as f_post:
        f_data_h5 = f_post['/'].attrs['f5_data']
    
    X, Y, LINE, ELEVATION = get_geometry(f_data_h5)
    clim=(T_min,T_max)
        


    with h5py.File(f_post_h5,'r') as f_post:
        T=f_post['/T'][:].T
        EV=f_post['/EV'][:].T
        try:
            CHI2=f_post['/CHI2'][:]
        except:
            CHI2=None

        try:
            N_UNIQUE=f_post['/N_UNIQUE'][:]
        except:
            N_UNIQUE=None

    nd = X.shape[0]
    i_start, i2 = _index_range(i1, i2, nd)
    i1 = i_start + 1   # i1 and i2 are used in file names
    
    base = os.path.splitext(f_post_h5)[0]
    shared = dict(X=X[i_start:i2], Y=Y[i_start:i2], s=s, fontsize=fontsize,
                  plotPoints=plotPoints, **kwargs)

    if (pl=='all') or (pl=='T'):
        f_png = '%s_%d_%d_T.png' % (base, i1, i2) if hardcopy else False
        plot_xy(T[i_start:i2], cmap='jet', clim=list(clim), uselog=True,
                colorbar_label='Temperature', title='Temperature',
                hardcopy=f_png, **shared)
        plt.show()

    if (pl=='all') or (pl=='EV'):
        # Colour scale from the plotted values (1st-99th percentile); the
        # normalized evidence is not bounded above by 0
        ev_ok = np.asarray(EV[i_start:i2], dtype=float)
        ev_ok = ev_ok[np.isfinite(ev_ok)]
        if EV_min is None:
            EV_min = np.percentile(ev_ok, 1) if ev_ok.size else 0
        if EV_max is None:
            EV_max = np.percentile(ev_ok, 99) if ev_ok.size else 1
        if EV_max <= EV_min:
            EV_max = EV_min + 1
        cmap_ev, clim_ev = get_colormap_and_limits(cmap_type='evidence', custom_clim=[EV_min, EV_max])
        f_png = '%s_%d_%d_EV.png' % (base, i1, i2) if hardcopy else False
        plot_xy(EV[i_start:i2], cmap=cmap_ev, clim=list(clim_ev),
                colorbar_label='log(EV)', title='log(EV)',
                hardcopy=f_png, **shared)
        plt.show()

    if (pl=='all') or (pl=='ND'):
        with h5py.File(f_data_h5, 'r') as f_data:
            non_nan = np.sum(~np.isnan(f_data['/D1']['d_obs']), axis=1)
        f_png = '%s_%d_%d_ND.png' % (base, i1, i2) if hardcopy else False
        plot_xy(non_nan[i_start:i2], cmap='jet',
                colorbar_label='Number of Data', title='N data',
                hardcopy=f_png, **shared)
        plt.show()

    if (pl=='all') or (pl=='CHI2'):
        if CHI2 is not None:
            from matplotlib.colors import LinearSegmentedColormap, Normalize
            CHI2_plot = np.nansum(CHI2, axis=1) if len(CHI2.shape) == 2 else CHI2
            if CHI2_min >= 1.0:
                chi2_colors = ['white', 'red']
                chi2_positions = [0.0, 1.0]
            elif CHI2_max > 1.0:
                white_pos = (1.0 - CHI2_min) / (CHI2_max - CHI2_min)
                chi2_colors = ['green', 'white', 'red']
                chi2_positions = [0.0, white_pos, 1.0]
            else:
                chi2_colors = ['green', 'white']
                chi2_positions = [0.0, 1.0]
            custom_cmap = LinearSegmentedColormap.from_list(
                'chi2_cmap', list(zip(chi2_positions, chi2_colors)), N=256)
            chi2_norm = Normalize(vmin=CHI2_min, vmax=CHI2_max)
            f_png = '%s_%d_%d_CHI2.png' % (base, i1, i2) if hardcopy else False
            plot_xy(CHI2_plot[i_start:i2], cmap=custom_cmap, norm=chi2_norm,
                    colorbar_label='CHI2 (Reduced χ²)', title='Reduced Chi-Squared (Goodness of Fit)',
                    hardcopy=f_png, **shared)
            plt.show()
        else:
            print('CHI2 data not found in %s' % f_post_h5)

    if (pl=='all') or (pl=='N_UNIQUE'):
        if N_UNIQUE is not None:
            if N_UNIQUE_min is None:
                N_UNIQUE_min = max(np.nanmin(N_UNIQUE[i_start:i2]), 1)
            if N_UNIQUE_max is None:
                N_UNIQUE_max = np.nanmax(N_UNIQUE[i_start:i2])
            N_UNIQUE_plot = np.maximum(N_UNIQUE, N_UNIQUE_min)
            cmap_n_unique, _ = get_colormap_and_limits(cmap_type='evidence',
                                                        custom_clim=[N_UNIQUE_min, N_UNIQUE_max])
            f_png = '%s_%d_%d_N_UNIQUE.png' % (base, i1, i2) if hardcopy else False
            plot_xy(N_UNIQUE_plot[i_start:i2], cmap=cmap_n_unique,
                    clim=[N_UNIQUE_min, N_UNIQUE_max], uselog=True,
                    colorbar_label='N_UNIQUE',
                    title='N_UNIQUE (Number of Unique Realizations, log scale)',
                    hardcopy=f_png, **shared)
            plt.show()
        else:
            print('N_UNIQUE data not found in %s. Run integrate_posterior_stats() first.' % f_post_h5)

    return


def plot_geometry(f_data_h5, i1=0, i2=0, ii=np.array(()), pl='ELEVATION', hardcopy=False, ax=None, **kwargs):
    """
    Plot survey geometry data from INTEGRATE HDF5 files.

    Creates 2D scatter plots showing the spatial distribution of survey lines,
    elevation data, and data point indices. Useful for visualizing survey
    layout and data coverage.

    Parameters
    ----------
    f_data_h5 : str
        Path to the HDF5 file containing geometry data. Can be either a data
        file or posterior file (function automatically detects and uses correct file).
    i1 : int, optional
        Starting index for data points to plot (0-based indexing, default is 0).
    i2 : int, optional
        Ending index for data points to plot, not included. If 0, uses all available
        data (default is 0). Unlike here, ``i1`` and ``i2`` are 1-based in the plots of
        posterior results, such as :func:`plot_profile`.
    ii : numpy.ndarray, optional
        Specific array of indices to plot. If provided, overrides i1 and i2
        (default is empty array).
    pl : {'all', 'LINE', 'ELEVATION', 'id', 'NDATA'}, optional
        Type of geometry plot to generate (default is 'ELEVATION'):
        - 'all': plot all geometry types
        - 'LINE': survey line numbers only
        - 'ELEVATION': elevation data only
        - 'id': data point indices only
        - 'NDATA': number of valid (non-NaN) data points per location
    hardcopy : bool, optional
        Save plots as PNG files with descriptive names (default is False).
    ax : matplotlib.axes.Axes, optional
        Matplotlib axes object to plot on. If None, creates new figures
        (default is None).
    **kwargs : dict
        Additional keyword arguments; others are ignored:

        - s : int, marker size (default is 1)
        - cmap : str or matplotlib.colors.Colormap (default is 'jet')

    Returns
    -------
    None
        Function creates and displays plots but does not return values.

    Notes
    -----
    The function automatically extracts geometry data (X, Y, LINE, ELEVATION)
    and creates equal-aspect plots with appropriate colorbars and grid lines.
    All data points are shown as light gray background with selected points highlighted.
    """

    kwargs.setdefault('s', 1)
    kwargs.setdefault('cmap', 'jet')

    import h5py
    # Test if f_data_h5 is in fact f_post_h5 type file
    with h5py.File(f_data_h5,'r') as f_data:
        if 'f5_prior' in f_data['/'].attrs:
            f_data_h5 = f_data['/'].attrs['f5_data']
    print('f_data_h5=%s' % f_data_h5)        
    X, Y, LINE, ELEVATION = get_geometry(f_data_h5)
    
    wx, wy = _map_figsize(X, Y, 10)
    nd = X.shape[0]

    if len(ii)==0:
        if i1==0:
            i1=0
        if i2==0:
            i2=nd
        if i2<i1:
            i2=i1+1
        if i1<1: 
            i1=0
        if i2>nd-1:
            i2=nd
        ii = np.arange(i1,i2)
    else:
        # used in the file names
        ii = np.asarray(ii)
        i1, i2 = int(np.min(ii)), int(np.max(ii))+1

    kwargs.pop('markersize', .1)


    # When ax is provided, default to showing LINE data if pl='all'
    if ax is not None and pl == 'all':
        pl = 'LINE'
    
    if (pl=='all') or (pl=='LINE'):
        if ax is None:
            plt.figure(figsize=(wx,wy))
            current_ax = plt.gca()
        else:
            current_ax = ax
        
        current_ax.plot(X,Y,'.',color='lightgray', zorder=-1, markersize=1)
        _, _, scatter = plot_xy(LINE[ii], X=X[ii], Y=Y[ii],
                                cmap=kwargs.get('cmap','jet'), s=kwargs.get('s',1),
                                title='LINE', colorbar=(ax is None), colorbar_label='LINE',
                                ax=current_ax,
                                hardcopy='%s_%d_%d_LINE.png' % (os.path.splitext(f_data_h5)[0],i1,i2) if (hardcopy and ax is None) else False)
        if pl == 'all':
            plt.show()

    if ax is None and ((pl=='all') or (pl=='ELEVATION')):
        plt.figure(figsize=(wx,wy))
        current_ax = plt.gca()
            
        _, _, scatter = plot_xy(ELEVATION[ii], X=X[ii], Y=Y[ii],
                                cmap=kwargs.get('cmap','jet'), s=kwargs.get('s',1),
                                title='ELEVATION', colorbar=True, colorbar_label='ELEVATION',
                                ax=current_ax)
        if hardcopy:
            # get filename without extension        
            f_png = '%s_%d_%d_ELEVATION.png' % (os.path.splitext(f_data_h5)[0],i1,i2)
            plt.savefig(f_png, bbox_inches='tight')

        if pl == 'all':
            plt.show()
    

    elif ax is not None and pl == 'ELEVATION':
        plot_xy(ELEVATION[ii], X=X[ii], Y=Y[ii],
                cmap=kwargs.get('cmap','jet'), s=kwargs.get('s',1),
                title='ELEVATION', colorbar=False, ax=ax)

    if ax is None and ((pl=='all') or (pl=='id')):
        plt.figure(figsize=(wx,wy))
        current_ax = plt.gca()
            
        _, _, scatter = plot_xy(ii, X=X[ii], Y=Y[ii],
                                cmap=kwargs.get('cmap','jet'), s=kwargs.get('s',1),
                                title='id', colorbar=True, colorbar_label='id',
                                ax=current_ax,
                                hardcopy='%s_%d_%d_id.png' % (os.path.splitext(f_data_h5)[0],i1,i2) if hardcopy else False)

        if pl == 'all':
            plt.show()

    elif ax is not None and pl == 'id':
        plot_xy(ii, X=X[ii], Y=Y[ii],
                cmap=kwargs.get('cmap','jet'), s=kwargs.get('s',1),
                title='id', colorbar=False, ax=ax)
    if ax is None and ((pl=='all') or (pl=='NDATA')):
        # Get number of data using the new function
        try:
            # Get data counts for all datasets (returns 2D array)
            data_counts = get_number_of_data(f_data_h5, count_nan=False)

            # If multiple datasets, sum across datasets to get total valid data per location
            if data_counts.shape[0] > 1:
                n_data_per_location = np.sum(data_counts, axis=0)
            else:
                n_data_per_location = data_counts[0, :]

            plt.figure(figsize=(wx,wy))
            current_ax = plt.gca()            
            _, _, scatter = plot_xy(n_data_per_location[ii], X=X[ii], Y=Y[ii],
                                    cmap=kwargs.get('cmap','jet'), s=kwargs.get('s',1),
                                    title='Number of Data (non-NaN)',
                                    colorbar=True, colorbar_label='Number of valid data points',
                                    ax=current_ax,
                                    hardcopy='%s_%d_%d_NDATA.png' % (os.path.splitext(f_data_h5)[0],i1,i2) if hardcopy else False)
            plt.show()
        except Exception as e:
            print(f"Warning: Could not plot number of data: {e}")
            print("This requires valid d_obs datasets in the HDF5 file")
        if pl == 'all':
            plt.show()

    elif ax is not None and pl == 'NDATA':
        # Get number of data using the new function
        try:
            # Get data counts for all datasets (returns 2D array)
            data_counts = get_number_of_data(f_data_h5, count_nan=False)

            # If multiple datasets, sum across datasets to get total valid data per location
            if data_counts.shape[0] > 1:
                n_data_per_location = np.sum(data_counts, axis=0)
            else:
                n_data_per_location = data_counts[0, :]

            ax.scatter(X[ii],Y[ii],c=n_data_per_location[ii],**kwargs)
            ax.grid()
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_title('Number of Data (non-NaN)')
            ax.set_aspect('equal')
        except Exception as e:
            print(f"Warning: Could not plot number of data: {e}")
            print("This requires valid d_obs datasets in the HDF5 file")
    return


def _profile_mesh(xaxis, ii, X, Y, ELEVATION, z):
    """
    Cells of a profile plot, for ``pcolormesh``.

    Parameters
    ----------
    xaxis : {'index', 'id', 'x', 'y'}
        Position along the profile: sequential number, sounding index, UTMX or UTMY.
    ii : ndarray of int
        Soundings in the profile.
    X, Y, ELEVATION : ndarray (nd,)
    z : ndarray (nz,)
        Depth of the top of each cell. The last cell is as thick as the one above it.

    Returns
    -------
    x : ndarray (len(ii),)
        Position of each sounding.
    Xc, Zc : ndarray (nz+1, len(ii)+1)
        Position and elevation of the cell corners. A cell starts 0.5 before its sounding
        and ends where the next one starts (the last one 0.5 after its sounding).
    """
    if xaxis == 'index':
        x = np.arange(len(ii))
    elif xaxis == 'x':
        x = X[ii]
    elif xaxis == 'y':
        x = Y[ii]
    else:
        if xaxis != 'id':
            print(f"Warning: Unknown xaxis option '{xaxis}'. Using 'id' instead.")
        x = ii

    z = np.sort(np.atleast_1d(z).astype(float))
    z = np.append(z, z[-1] + (z[-1] - z[-2] if len(z) > 1 else 1.0))
    surface = np.asarray(ELEVATION, dtype=float)[ii]

    x_edges = np.append(x - 0.5, x[-1] + 0.5)
    Xc = np.tile(x_edges, (len(z), 1))
    Zc = np.append(surface, surface[-1])[None, :] - z[:, None]
    return x, Xc, Zc


# Panels of plot_profile_discrete and plot_profile_continuous
_PANELS_DISCRETE = ('mode', 'realization', 'prob', 'entropy', 'stats', 'temperature', 't')
_PANELS_CONTINUOUS = ('value', 'median', 'mean', 'harmonicmean', 'realization', 'std', 'uncertainty',
                      'stats', 'temperature', 't')


def _profile_panels(panels, allowed, Mstr):
    """
    Panel names in lower case. Raises ValueError for a name that no profile plot has, and
    if none of the panels is in ``allowed`` (the panels of this type of model).
    """
    panels = [p.lower() for p in ([panels] if isinstance(panels, str) else panels)]
    unknown = [p for p in panels if p not in _PANELS_DISCRETE + _PANELS_CONTINUOUS]
    if len(unknown) > 0 or not any(p in allowed for p in panels):
        raise ValueError('plot_profile: panels=%s cannot be shown for %s, use: %s'
                         % (unknown if len(unknown) > 0 else panels, Mstr, ', '.join(allowed)))
    return panels


def _draw_stats_panel(ax, x_axis_values, T, CHI2, n_unique, xaxis):
    """Temperature, CHI2 (or None) and number of unique realizations (or None) along a profile."""
    ax.semilogy(x_axis_values,T, 'k.', label='T')
    ax.set_xlim(x_axis_values.min(), x_axis_values.max())

    # Plot number of unique realizations if requested
    if n_unique is not None:
        ax.semilogy(x_axis_values, n_unique, 'b.', label='N_unique', markersize=4)
        # Set y-limits to accommodate both T and n_unique
        y_min = 0.99
        y_max = max(200, np.nanmax(n_unique) * 1.2)
        ax.set_ylim(y_min, y_max)
    else:
        ax.set_ylim(0.99, 200)

    ax.set_ylabel('Temperature', color='k')
    ax.tick_params(axis='y', labelcolor='k')

    if CHI2 is not None:
        # Create second y-axis for CHI2
        ax2_twin = ax.twinx()

        # Compute total CHI2 if multiple data types
        if len(CHI2.shape) == 2:
            CHI2_plot = np.nansum(CHI2, axis=1)
        else:
            CHI2_plot = CHI2

        ax2_twin.plot(x_axis_values, CHI2_plot, 'r.', label='CHI2')
        # Add reference line at CHI2=1 (perfect fit)
        ax2_twin.axhline(y=1.0, color='r', linestyle='--', alpha=0.3, linewidth=1)

        # Set logarithmic scale for CHI2 axis with fixed range
        ax2_twin.set_yscale('log')
        ax2_twin.set_ylim([0.1, 10])

        ax2_twin.set_ylabel('CHI2 (Reduced χ²)', color='r')
        ax2_twin.tick_params(axis='y', labelcolor='r')

        # Combine legends from both axes
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    else:
        ax.legend(loc='upper right')

    ax.set_xlabel({'x': 'X (m)', 'y': 'Y (m)', 'id': 'ID', 'index': 'Index'}.get(xaxis, xaxis))
    plt.grid(True)


def _align_stats_panel(fig, ax):
    """
    Make the stats panel (last axes) as wide as the profile above it, by an invisible
    colorbar like that of the last profile panel with one.
    """
    from matplotlib.collections import QuadMesh
    meshes = [c for a in ax[:-1] for c in a.collections if isinstance(c, QuadMesh)]
    if len(meshes) == 0:
        return
    cbar = fig.colorbar(meshes[-1], ax=ax[-1])
    cbar.solids.set(alpha=0)
    cbar.outline.set_visible(False)
    cbar.ax.set_yticks([])
    cbar.set_label('')


def _class_attributes(f_prior, Mstr):
    """
    ``(class_id, class_name)`` of a discrete model in an open prior file: an array and a
    list of str. Without the attributes: the values in the model, and the ids as names.
    """
    attrs = f_prior[Mstr].attrs
    if 'class_id' in attrs:
        class_id = np.asarray(attrs['class_id']).flatten()
    else:
        class_id = np.unique(f_prior[Mstr][:])
        class_id = class_id[np.isfinite(class_id)]
    class_name = []
    if 'class_name' in attrs:
        class_name = [r.decode('utf-8') if isinstance(r, bytes) else str(r)
                      for r in np.asarray(attrs['class_name']).flatten()]
    if len(class_name) != len(class_id):
        class_name = ['%g' % c for c in class_id]
    return class_id, class_name


def _class_clim(clim, class_id):
    """Color limits ``clim`` (or None), widened to half a class outside the first and last class."""
    lo, hi = float(np.min(class_id)) - 0.5, float(np.max(class_id)) + 0.5
    if clim is None:
        return [lo, hi]
    return [min(float(clim[0]), lo), max(float(clim[1]), hi)]


def _kl_clim(KL):
    """Color limits of the KL divergence of one model: 0 to the 99th percentile."""
    KL = np.asarray(KL, dtype=float)
    top = float(np.percentile(KL[np.isfinite(KL)], 99)) if np.isfinite(KL).any() else 0.0
    return [0.0, top if top > 0 else 1.0]


def _model_depth(f_prior, Mstr):
    """Depth of the model parameters in an open prior file: attribute 'z', else 'x', else the index."""
    dataset = f_prior[Mstr]
    for name in ('z', 'x'):
        if name in dataset.attrs:
            return np.asarray(dataset.attrs[name], dtype=float).flatten()
    return np.arange(dataset.shape[1], dtype=float)


def _value_norm(clim):
    """Logarithmic color scale, or linear if the limits are not positive."""
    from matplotlib.colors import LogNorm
    return LogNorm() if clim[0] > 0 else plt.Normalize()


def _map_figsize(X, Y, wx):
    """Figure size (wx, wy) with the aspect ratio of the survey; square if it is a line or a point."""
    dx, dy = float(np.ptp(X)), float(np.ptp(Y))
    return (wx, wx * dy / dx) if dx > 0 and dy > 0 else (wx, wx)


def _profile_selection(ii, i1, i2, nd, xaxis, X, Y, i_plot_realization=None):
    """
    Soundings of a profile, in the order they are plotted.

    ``ii`` (or, if empty, soundings ``i1`` to ``i2``) without indices outside the survey,
    sorted along the x-axis for ``xaxis`` 'x', 'y' and 'id'. ``i_plot_realization`` with one
    prior index per entry of ``ii`` is filtered and sorted in the same way; with one per
    sounding of the survey (or None) it is returned unchanged, see _profile_realization.

    Returns ``(ii, i_plot_realization)``.
    """
    if len(ii) == 0:
        ii = np.arange(*_index_range(i1, i2, nd))
    ii = np.asarray(ii)
    keep = np.where((ii >= 0) & (ii < nd))[0]
    if xaxis == 'x':
        keep = keep[np.argsort(X[ii[keep]])]
    elif xaxis == 'y':
        keep = keep[np.argsort(Y[ii[keep]])]
    elif xaxis == 'id':
        keep = keep[np.argsort(ii[keep])]
    # For 'index' the order is kept

    if i_plot_realization is not None:
        i_real = np.asarray(i_plot_realization)
        if i_real.ndim > 0 and i_real.size == len(ii) and i_real.size != nd:
            i_plot_realization = i_real.ravel()[keep]
    return ii[keep], i_plot_realization


def _profile_gap_alpha(x, gap_threshold, nz, showInfo=0):
    """
    Mask (nz, len(x)) of a profile: 0 for the columns drawn across a gap, else 1.

    Column i of the profile extends from sounding i to sounding i+1 (see _profile_mesh),
    so only column i spans a gap between these that is wider than ``gap_threshold``.
    Returns None if ``gap_threshold`` is None or there is only one sounding.
    """
    if gap_threshold is None or len(x) < 2:
        return None
    large_gaps = np.diff(x) > gap_threshold
    if showInfo > 0:
        print('Gap transparency: %d gaps larger than %g' % (np.sum(large_gaps), gap_threshold))
    gap_alpha = np.ones((nz, len(x)))
    gap_alpha[:, :-1][:, large_gaps] = 0.0
    return gap_alpha


def _data_std(group):
    """
    Standard deviation of the data in an open HDF5 group (``/D1``), same shape as ``d_obs``.

    From ``d_std``, else from the diagonal of ``Cd`` ([Nd,Nd], or [Np,Nd,Nd] with one
    covariance per sounding). NaN if the group has neither.
    """
    shape = group['d_obs'].shape
    if 'd_std' in group:
        d_std = group['d_std'][:]
    elif 'Cd' in group:
        d_std = np.sqrt(np.diagonal(group['Cd'][:], axis1=-2, axis2=-1))
    else:
        d_std = np.nan
    return np.broadcast_to(d_std, shape)


def _data_keys(f_data):
    """Names of the data sets ('D1', 'D2', ...) in an open data file, in order of their id."""
    return sorted((key for key in f_data.keys() if re.fullmatch(r'D\d+', key)), key=lambda key: int(key[1:]))


def _profile_realization(f_post_h5, f_prior_h5, Mstr, ii, i_plot_realization=None, seed=None,
                         plot_prior=False, i_use_key='i_use', i_realization=None):
    """
    Return one prior realization per plotted location, as an (nz, len(ii)) array.

    Used by the ``'realization'`` panel of plot_profile_continuous/plot_profile_discrete
    and by ``key='realization'`` of plot_feature_2d.
    The prior indices are read from the dataset ``i_use_key`` of f_post_h5, shape (nd, nr):
    ``/i_use`` (default, the accepted prior indices per sounding) or e.g. ``/i_use_3d``.
    If ``i_realization`` is None, a random column is drawn for each location in ``ii``.
    If ``i_realization`` is an int, that column is used for all locations, i.e. one
    full realization (column k of ``/i_use_3d`` is 3D realization k).
    If ``i_plot_realization`` is given, it is used instead of ``i_use_key``: an array of
    prior row indices, one per location, either of length ``nd`` (all soundings, subset
    by ``ii``) or of length ``len(ii)``.
    If ``plot_prior`` is True, the indices are replaced by random prior indices of the same
    shape, so the panel shows prior (not posterior) realizations.

    Soundings that were not inverted are NaN when the indices come from ``/i_use``.
    """
    ii = np.asarray(ii, dtype=int)
    n_loc = len(ii)
    skip = np.zeros(n_loc, dtype=bool)

    if i_plot_realization is None:
        with h5py.File(f_post_h5, 'r') as f_post:
            if i_use_key not in f_post:
                raise KeyError("'%s' has no /%s dataset; run the posterior sampling first "
                               "or pass i_plot_realization" % (f_post_h5, i_use_key))
            i_use = f_post[i_use_key][:]
            if not plot_prior:
                skip = _not_inverted(f_post, i_use_key)[ii]
        nd, nr = i_use.shape
        rng = np.random.default_rng(seed)
        if plot_prior:
            with h5py.File(f_prior_h5, 'r') as f_prior:
                N = f_prior[Mstr].shape[0]
            i_use = rng.integers(0, N, size=(nd, nr))
        if i_realization is None:
            r = rng.integers(0, nr, size=n_loc)      # a random column per location
        elif 0 <= i_realization < nr:
            r = i_realization                        # the same column for all locations
        else:
            raise IndexError("i_realization=%d, but /%s in '%s' has %d realizations (0..%d)"
                             % (i_realization, i_use_key, f_post_h5, nr, nr - 1))
        idx = i_use[ii, r].astype(int)
    else:
        idx = np.asarray(i_plot_realization)
        with h5py.File(f_post_h5, 'r') as f_post:
            nd = f_post['/T'].shape[0]
        if idx.ndim == 0:
            raise ValueError("i_plot_realization must be an array with one prior index per "
                             "location (length %d or %d), not a scalar" % (n_loc, nd))
        idx = idx.ravel().astype(int)
        if len(idx) == nd:
            idx = idx[ii]
        elif len(idx) != n_loc:
            raise ValueError("i_plot_realization has length %d; expected %d (locations in "
                             "profile) or %d (all soundings)" % (len(idx), n_loc, nd))

    # Read only the prior rows needed (h5py fancy indexing needs sorted unique indices)
    u, inv = np.unique(idx, return_inverse=True)
    with h5py.File(f_prior_h5, 'r') as f_prior:
        N = f_prior[Mstr].shape[0]
        if len(u) > 0.25 * N:
            M_u = f_prior[Mstr][:][u, :]
        else:
            M_u = f_prior[Mstr][u, :]
    M = M_u[inv]
    if skip.any():
        M = M.astype(float)
        M[skip] = np.nan
    return M.T


def plot_profile(f_post_h5, i1=1, i2=1e+9, ii=np.array(()), im=0, xaxis='index', gap_threshold=None, panels=None, **kwargs):
    """
    Plot 1D profiles from posterior sampling results.

    This function creates vertical profile plots showing the posterior distribution
    of model parameters as a function of depth or model layer. Automatically
    detects model type (discrete or continuous) and calls appropriate plotting function.

    Parameters
    ----------
    f_post_h5 : str
        Path to the HDF5 file containing posterior sampling results.
    i1 : int, optional
        First data point to plot (1-based, default is 1).
    i2 : float, optional
        Last data point to plot (1-based, included). If larger than data size,
        uses all available data (default is 1e+9).
    ii : numpy.ndarray, optional
        Specific array of indices to plot. If provided, overrides i1 and i2 (default is empty array).
    im : int, optional
        Model identifier to plot. If 0, automatically detects and plots all models (default is 0).
    xaxis : str, optional
        X-axis type for plotting (default is 'index').
        Options:
        - 'index' : Sequential indices (0, 1, 2, ...)
        - 'id' : Data point ID from the file
        - 'x' : X coordinate (easting)
        - 'y' : Y coordinate (northing)
    gap_threshold : float, optional
        Threshold for making large gaps transparent, in the units of ``xaxis``. If the
        distance between consecutive data points exceeds this value, the region becomes
        transparent. Use it with ``xaxis='x'`` or ``'y'``: with 'index' the distance is always 1.
        If None, no gap transparency is applied (default is None).
    panels : list of str or None, optional
        Controls which panels to display. Options depend on model type:

        For continuous models: ['value', 'std', 'stats']
        For discrete models: ['mode', 'entropy', 'stats']

        Both model types also accept 'realization', which replaces the first panel with
        one posterior realization per location (a random entry of ``/i_use`` per sounding,
        or the prior indices given by ``i_plot_realization``).

        See plot_profile_continuous() and plot_profile_discrete() for detailed options (default is None, shows all panels).
    **kwargs : dict
        Additional plotting arguments passed to discrete/continuous plotting functions.
        Both model types support 'alpha' (float, 0.0-1.0) to apply uncertainty-based
        transparency to the main profile panel (first panel for continuous, mode for discrete).
        For the 'realization' panel, ``i_use_key`` (dataset with the prior indices, default
        'i_use', e.g. 'i_use_3d') and ``i_realization`` (int: use that column for all
        locations, i.e. one full realization; None: a random column per location) select
        what is shown. Also ``i_plot_realization`` (array of prior indices, one per
        location), ``seed`` (int, reproducible random draw) and ``plot_prior`` (bool, draw
        from the prior instead of ``/i_use``) are supported.
        ``title`` (str) adds a figure title above all panels.
        With ``hardcopy=True``, ``f_png`` (str) sets the output filename (otherwise it is
        generated automatically, with ``txt`` as an optional suffix).
        Borehole overlay (on the mode/value/realization panel): ``BHOLES`` (borehole dict,
        list of dicts from :func:`read_borehole`, or JSON path), ``bhole_max_dist``
        (default 200), ``bhole_width`` (pixels, default 10), ``bhole_im``, ``bhole_label``
        and ``bhole_alpha``. See plot_profile_discrete() for details.

    Returns
    -------
    None
        Creates matplotlib plots.

    Notes
    -----
    The function automatically computes posterior statistics if not present in the file.
    For discrete models, calls plot_profile_discrete(). For continuous models,
    calls plot_profile_continuous().

    Examples
    --------
    Plot all models with all panels:

    >>> plot_profile(f_post_h5, im=0)

    Plot only the median resistivity for model 1:

    >>> plot_profile(f_post_h5, im=1, panels=['median'])

    Plot mode and stats for discrete model 2:

    >>> plot_profile(f_post_h5, im=2, panels=['mode', 'stats'])

    Plot discrete model with full uncertainty transparency on mode:

    >>> plot_profile(f_post_h5, im=2, alpha=1.0)

    Plot one random posterior realization per location (reproducible with seed):

    >>> plot_profile(f_post_h5, im=1, panels=['realization', 'std', 'stats'], seed=1)

    Plot 3D realization 0, stored in ``/i_use_3d`` (the same column for all locations):

    >>> plot_profile(f_post_h5, im=2, panels=['realization'], i_use_key='i_use_3d', i_realization=0)

    Plot continuous model with partial transparency:

    >>> plot_profile(f_post_h5, im=1, alpha=0.5)

    Plot profile with X coordinates on x-axis:

    >>> plot_profile(f_post_h5, im=1, xaxis='x')

    Plot profile with Y coordinates on x-axis:

    >>> plot_profile(f_post_h5, im=1, xaxis='y')

    Plot profile with data IDs on x-axis:

    >>> plot_profile(f_post_h5, im=1, xaxis='id')

    Overlay boreholes within 150 m of the profile as 12 pixel wide columns:

    >>> BHOLES = ig.read_borehole('boreholes.json')
    >>> plot_profile(f_post_h5, im=2, xaxis='x', BHOLES=BHOLES, bhole_max_dist=150, bhole_width=12)
    """

    with h5py.File(f_post_h5,'r') as f_post:
        f_prior_h5 = f_post['/'].attrs['f5_prior']

    # Check if M1 exist in f_post_h5
    updatePostStat = False
    with h5py.File(f_post_h5,'r') as f_post:
        if '/M1' not in f_post:
            print('No posterior stats found in %s - computing them now' % f_post_h5)
            updatePostStat = True
    if updatePostStat:
            integrate_posterior_stats(f_post_h5)
            
    if (im==0):
        print('Plot profile for all model parameters')

        with h5py.File(f_prior_h5,'r') as f_prior:
            ims = sorted(int(key[1:]) for key in f_prior.keys() if re.fullmatch(r'M\d+', key))
            discrete = {im: bool(f_prior['M%d' % im].attrs['is_discrete']) for im in ims}
        f_png = kwargs.pop('f_png', None)
        names = None
        if panels is not None:
            names = _profile_panels(panels, _PANELS_DISCRETE + _PANELS_CONTINUOUS, 'any model')
        for im in ims:
            allowed = _PANELS_DISCRETE if discrete[im] else _PANELS_CONTINUOUS
            if names is not None and not any(p in allowed for p in names):
                continue        # none of the panels exists for this type of model
            if f_png:
                # one file per model
                kwargs['f_png'] = '%s_M%d%s' % (os.path.splitext(f_png)[0], im, os.path.splitext(f_png)[1])
            try:
                plot_profile(f_post_h5, i1, i2, ii, im=im, xaxis=xaxis, gap_threshold=gap_threshold, panels=panels, **kwargs)
            except Exception as e:
                print('Error in plot_profile for M%d: %s' % (im, str(e)))
                import traceback
                traceback.print_exc()
        return


    Mstr = '/M%d' % im
    with h5py.File(f_prior_h5,'r') as f_prior:
        is_discrete = f_prior[Mstr].attrs['is_discrete']

    if is_discrete:
        plot_profile_discrete(f_post_h5, i1, i2, ii, im, xaxis, gap_threshold, panels, **kwargs)
    elif not is_discrete:
        plot_profile_continuous(f_post_h5, i1, i2, ii, im, xaxis, gap_threshold, panels, **kwargs)


def plot_profile_discrete(f_post_h5, i1=1, i2=1e+9, ii=np.array(()), im=1, xaxis='index', gap_threshold=None, panels=None, **kwargs):
    """
    Create vertical profile plots for discrete categorical model parameters.

    Generates a 3-panel plot showing discrete model parameter distributions
    with depth, including mode, entropy, and temperature and CHI2.
    Designed for geological unit classification results.

    Parameters
    ----------
    f_post_h5 : str
        Path to the HDF5 file containing posterior sampling results.
    i1 : int, optional
        First data point to plot (1-based, default is 1).
    i2 : float, optional
        Last data point to plot (1-based, included). If larger than data size,
        uses all available data (default is 1e+9).
    ii : numpy.ndarray, optional
        Specific array of indices to plot. If provided, overrides i1 and i2 (default is empty array).
    im : int, optional
        Model index to plot (e.g., 1 for M1, 2 for M2, default is 1).
    xaxis : str, optional
        X-axis type for plotting (default is 'index').
        Options:
        - 'index' : Sequential indices (0, 1, 2, ...)
        - 'id' : Data point ID from the file
        - 'x' : X coordinate (easting)
        - 'y' : Y coordinate (northing)
    gap_threshold : float, optional
        Threshold for making large gaps transparent, in the units of ``xaxis``. If the
        distance between consecutive data points exceeds this value, the gap becomes
        completely transparent to indicate missing data. Use it with ``xaxis='x'`` or
        ``'y'``: with 'index' the distance is always 1.
        If None, no gap transparency is applied (default is None).
    panels : list of str or None, optional
        Controls which panels to display. Each panel maintains consistent size regardless of which are shown.
        Options:
        - None (default): Show all panels ['mode', 'entropy', 'stats']
        - ['mode']: Only mode (most probable class)
        - ['entropy']: Only entropy (uncertainty)
        - ['stats']: Only temperature and reduced chi-squared (CHI2)
        - ['realization']: One posterior realization per location instead of mode (see ``i_plot_realization``, ``seed``, ``plot_prior``)
        - ['prob']: Posterior probability of the class(es) in ``prob_class`` instead of mode
        - Any combination of the above (e.g., ['mode', 'stats'])
        Accepted panel names: 'mode', 'realization', 'prob', 'entropy', 'stats', 'temperature', 't'

        Note: The stats panel optionally shows the number of unique realizations
        when show_n_unique=True is passed in kwargs.
    alpha : float, optional
        Transparency scaling factor based on entropy (0.0=no transparency, default;
        1.0=full entropy-based transparency where high-uncertainty regions become transparent).
    i_use_key : str, optional
        Used with the 'realization' panel. Dataset in f_post_h5 with the prior indices of
        the realizations, shape (nd, nr). Default is 'i_use' (1D posterior realizations);
        use e.g. 'i_use_3d' for 3D realizations.
    i_realization : int, optional
        Used with the 'realization' panel. Column of ``i_use_key`` used for all locations,
        i.e. one full realization (e.g. 3D realization 0 with ``i_use_key='i_use_3d'``).
        If None (default), a random column is drawn for each location.
    i_plot_realization : array_like of int, optional
        Used with the 'realization' panel, instead of ``i_use_key``. Prior row indices, one
        per location: length ``len(ii)`` (locations in the profile) or ``nd`` (all
        soundings, subset by ``ii``).
    seed : int, optional
        Seed for the random draw of realizations (default None, non-reproducible).
    plot_prior : bool, optional
        Used with the 'realization' panel. If True, ``/i_use`` is replaced by random
        prior indices of the same shape, so the panel shows a prior (not posterior)
        realization per location (default False).
    prob_class : int or list of int, optional
        Used with the 'prob' panel: class id (as in the prior's ``class_id``) whose
        posterior probability is shown, e.g. ``prob_class=5``. A list of ids shows the
        summed probability, e.g. ``prob_class=[4, 5]``. Required for the 'prob' panel.
    entropy_min : float, optional
        Minimum entropy for transparency scaling; values below are fully opaque.
        Default is ``np.nanmin(Entropy)`` from the data.
    entropy_max : float, optional
        Maximum entropy for transparency scaling; values above reach maximum transparency.
        Default is ``0.6 * np.nanmax(Entropy)``.
    hardcopy : bool, optional
        Save plot as PNG file (default False).
    f_png : str, optional
        Output filename used when ``hardcopy=True``. If not given, a name is built from
        ``f_post_h5``, the index range, model, panels and ``txt``. With ``i_realization``,
        the 'realization' panel is named 'realization<i_realization>_<i_use_key>',
        e.g. ``..._panels_realization0_i_use_3d.png``.
    txt : str, optional
        Additional text appended to the automatic filename (ignored if ``f_png`` is given).
    showInfo : int, optional
        Level of debug output (0=none, >0=verbose).
    show_n_unique : bool, optional
        If True, adds a plot of the number of unique realizations in the stats panel,
        sharing the temperature y-axis (default False).
    clim : list, optional
        Color scale limits for discrete classes.
    plot_kl : bool, optional
        If True, plot KL divergence instead of entropy in the entropy panel.
        KL is plotted only if the ``/Mx/KL`` dataset exists; otherwise entropy
        is used as fallback (default False).
    fontsize : int or float, optional
        Font size applied to all text elements (titles, axis labels, colorbar labels,
        tick labels). If None, matplotlib's current default is used (default None).
    title : str, optional
        Figure title placed above all panels (``fig.suptitle``). Default None (no title).
    BHOLES : dict, list of dict or str, optional
        Boreholes to overlay on the mode/realization panel: a borehole dict, a list of
        dicts (e.g. from :func:`read_borehole`) or a JSON path, as for
        :func:`plot_boreholes`. Each borehole is drawn as a column at the profile
        location nearest to it, colored by class as in :func:`plot_boreholes`.
        The column hangs from the borehole ``elevation`` if valid (not missing, 0 or
        -9999), otherwise from the elevation of the nearest sounding (default None).
    bhole_max_dist : float, optional
        Maximum horizontal distance between a borehole and the nearest plotted
        location for the borehole to be shown. Use ``np.inf`` for no limit (default 200).
    bhole_width : float, optional
        Width of the borehole columns in pixels (default 10).
    bhole_im : int, optional
        Discrete prior model (``/M<bhole_im>``) whose classes and colormap are used for
        the boreholes (default None: the plotted model ``im``).
    bhole_label : bool, optional
        Write the borehole name above each column (default True).
    bhole_alpha : bool, optional
        Set the opacity of each borehole interval to its ``class_prob`` (default False).

    Returns
    -------
    None
        Function creates and displays the plot but does not return values.

    Notes
    -----
    The plot structure uses 3 subplots: ax[0] shows the mode (most probable class,
    optionally with entropy-based transparency), ax[1] shows entropy (0=certain,
    1=maximum uncertainty), and ax[2] shows temperature and CHI2.

    Class names and colors are automatically retrieved from prior file attributes.
    Depth coordinates are computed relative to surface elevation.

    When alpha > 0, the mode panel shows both classification and uncertainty in one
    view: solid colors indicate high certainty, transparent colors indicate high
    uncertainty.
    The alpha value (0.0 to 1.0) controls the strength of this transparency effect.

    Examples
    --------
    Show only mode profile:

    >>> plot_profile_discrete(f_post_h5, panels=['mode'])

    Show mode with full uncertainty transparency (alpha=1.0):

    >>> plot_profile_discrete(f_post_h5, panels=['mode'], alpha=1.0)

    Show mode with partial transparency (alpha=0.5):

    >>> plot_profile_discrete(f_post_h5, panels=['mode'], alpha=0.5)

    Show mode and stats (no entropy):

    >>> plot_profile_discrete(f_post_h5, panels=['mode', 'stats'])

    Show only entropy:

    >>> plot_profile_discrete(f_post_h5, panels=['entropy'])

    Show all panels with transparency on mode:

    >>> plot_profile_discrete(f_post_h5, alpha=1.0)

    Show one random posterior realization per location:

    >>> plot_profile_discrete(f_post_h5, panels=['realization', 'entropy', 'stats'], seed=1)

    Show mode with custom entropy range for transparency:

    >>> plot_profile_discrete(f_post_h5, alpha=0.8, entropy_min=0.1, entropy_max=0.7)

    Probability of class 5 along the profile, with entropy and stats:

    >>> plot_profile_discrete(f_post_h5, im=2, panels=['prob', 'entropy', 'stats'], prob_class=5)

    Overlay boreholes within 150 m of the profile:

    >>> plot_profile_discrete(f_post_h5, im=2, xaxis='x', BHOLES=BHOLES, bhole_max_dist=150)
    """

    kwargs.setdefault('hardcopy', False)
    txt = kwargs.get('txt','')
    showInfo = kwargs.get('showInfo', 0)
    alpha = kwargs.get('alpha', 0.0)  # Transparency scaling factor (0.0 to 1.0)
    entropy_min = kwargs.get('entropy_min', None)  # Will set default after loading Entropy
    entropy_max = kwargs.get('entropy_max', None)  # Will set default after loading Entropy
    show_n_unique = kwargs.get('show_n_unique', False)  # Show number of unique realizations
    plot_kl = kwargs.get('plot_kl', False)  # Plot KL divergence instead of entropy
    fontsize = kwargs.get('fontsize', None)
    i_plot_realization = kwargs.get('i_plot_realization', None)
    i_use_key = kwargs.get('i_use_key', 'i_use')
    i_realization = kwargs.get('i_realization', None)
    seed = kwargs.get('seed', None)
    plot_prior = kwargs.get('plot_prior', False)
    prob_class = kwargs.get('prob_class', None)   # class id(s) for the 'prob' panel
    BHOLES = kwargs.get('BHOLES', None)
    bhole_max_dist = kwargs.get('bhole_max_dist', 200)
    bhole_width = kwargs.get('bhole_width', 10)
    bhole_im = kwargs.get('bhole_im', None)
    bhole_label = kwargs.get('bhole_label', True)
    bhole_alpha = kwargs.get('bhole_alpha', False)

    # Default to showing all panels
    if panels is None:
        panels = ['mode', 'entropy', 'stats']
    panels = _profile_panels(panels, _PANELS_DISCRETE, '/M%d' % im)

    # Determine which panels to show
    show_realization = 'realization' in panels
    show_prob = 'prob' in panels and not show_realization
    show_mode = 'mode' in panels and not show_realization and not show_prob
    if show_prob and prob_class is None:
        raise ValueError("panels=['prob'] needs prob_class: a class id, or a list of class ids (summed)")
    show_entropy = 'entropy' in panels
    show_stats = any(p in panels for p in ['stats', 't', 'temperature'])

    with h5py.File(f_post_h5,'r') as f_post:
        f_prior_h5 = f_post['/'].attrs['f5_prior']
        f_data_h5 = f_post['/'].attrs['f5_data']
    
    X, Y, LINE, ELEVATION = get_geometry(f_data_h5)

    Mstr = '/M%d' % im

    if showInfo>0:
        print("Plotting profile %s from %s" % (Mstr, f_post_h5))

    with h5py.File(f_prior_h5,'r') as f_prior:
        z = _model_depth(f_prior, Mstr)
        is_discrete = f_prior[Mstr].attrs['is_discrete']
        if 'name' in f_prior[Mstr].attrs.keys():
            name = f_prior[Mstr].attrs['name']
            if isinstance(name, bytes):
                name = name.decode('utf-8')
        else:
            name = 'M%d' % im
        cbar_label = _axis_label(f_prior, Mstr.lstrip('/'), name)
        if not is_discrete:
            raise ValueError("%s is a continuous model, use plot_profile_continuous or plot_profile" % Mstr)
        class_id, class_name = _class_attributes(f_prior, Mstr)
    clim, cmap = h5_get_clim_cmap(f_prior_h5, Mstr)
    if kwargs.get('clim', None) is not None:
        clim = _class_clim(kwargs['clim'], class_id)
    if kwargs.get('cmap', None) is not None:
        cmap = kwargs['cmap']

    with h5py.File(f_post_h5,'r') as f_post:
        Mode=f_post[Mstr+'/Mode'][:].T
        Entropy=f_post[Mstr+'/Entropy'][:].T
        P=f_post[Mstr+'/P'][:]
        T=f_post['/T'][:].T
        try:
            CHI2=f_post['/CHI2'][:]
        except:
            CHI2=None

        # Load N_UNIQUE (number of unique realizations per location)
        if show_n_unique:
            try:
                n_unique = f_post['/N_UNIQUE'][:]
            except:
                if showInfo > 0:
                    print("Warning: Could not load N_UNIQUE from file. show_n_unique will be disabled.")
                    print("Run integrate_posterior_stats() first to compute N_UNIQUE.")
                show_n_unique = False
                n_unique = None
        else:
            n_unique = None

        # Load KL divergence if requested
        KL = None
        if plot_kl:
            if Mstr+'/KL' in f_post:
                KL = f_post[Mstr+'/KL'][:].T
            else:
                print(f"Warning: KL divergence not found in {f_post_h5} for {Mstr}. "
                      f"Run integrate_posterior_stats(..., computeKL=True) first. Plotting entropy instead.")
                plot_kl = False

    # Set defaults for entropy_min and entropy_max if not provided
    if entropy_min is None:
        entropy_min = np.nanmin(Entropy)
    if entropy_max is None:
        entropy_max = 0.6 * np.nanmax(Entropy)  # Match std_max default pattern

    # Create alpha matrix with normalization (similar to plot_profile_continuous)
    A = np.ones(Entropy.shape)  # Start with fully opaque (alpha=1)
    if alpha > 0:
        if entropy_max > entropy_min:
            Entropy_normalized = (Entropy - entropy_min) / (entropy_max - entropy_min)
        else:
            Entropy_normalized = np.zeros_like(Entropy)

        # Clamp normalized values to [0, 1]
        Entropy_normalized[Entropy_normalized < 0] = 0
        Entropy_normalized[Entropy_normalized > 1] = 1

        # Apply alpha scaling: higher uncertainty = more transparent
        # (no transparency where there is no uncertainty value)
        A = 1 - alpha * np.nan_to_num(Entropy_normalized, nan=0.0)

    nm = Mode.shape[0]
    if nm<=1:
        print('Only nm=%d, model parameters. no profile will be plot' % (nm))
        return 1

    nd = LINE.shape[0]
    ii, i_plot_realization = _profile_selection(ii, i1, i2, nd, xaxis, X, Y, i_plot_realization)

    x_axis_values, DDc, ZZc = _profile_mesh(xaxis, ii, X, Y, ELEVATION, z)

    gap_alpha = _profile_gap_alpha(x_axis_values, gap_threshold, len(z), showInfo)

    # ii is a numpy array from i1 to i2

    # Create a figure with 3 subplots (always create all to maintain consistent sizing)
    # This matches the structure of plot_profile_continuous()
    fig, ax = plt.subplots(3,1,figsize=(20,10), gridspec_kw={'height_ratios': [3, 3, 1]})

    # Hide panels that are not requested
    if not (show_mode or show_realization or show_prob):
        ax[0].axis('off')
    if not show_entropy:
        ax[1].axis('off')
    if not show_stats:
        ax[2].axis('off')

    # REALIZATION panel (ax[0]) - one posterior realization per location
    if show_realization:
        real_data = _profile_realization(f_post_h5, f_prior_h5, Mstr, ii,
                                         i_plot_realization=i_plot_realization, seed=seed,
                                         plot_prior=plot_prior, i_use_key=i_use_key,
                                         i_realization=i_realization)
        real_label = 'Prior realization' if plot_prior else 'Realization'
        if i_realization is not None and i_plot_realization is None:
            real_label += ' %d (%s)' % (i_realization, i_use_key)
        if gap_alpha is not None:
            real_data = np.ma.masked_where(gap_alpha == 0.0, real_data)

        im1 = ax[0].pcolormesh(DDc, ZZc, real_data,
                cmap=cmap,
                vmin=clim[0],
                vmax=clim[1],
                shading='auto')

        if alpha > 0:
            im1.set_alpha(A[:,ii])
            ax[0].set_title('%s (with uncertainty transparency)' % real_label)
        else:
            ax[0].set_title(real_label)

        cbar1 = fig.colorbar(im1, ax=ax[0], label=cbar_label)
        cbar1.set_ticks(class_id)
        cbar1.set_ticklabels(class_name)
        cbar1.ax.invert_yaxis()
        ax[0].set_ylabel('Elevation (m)')

    # MODE panel (ax[0]) - only if requested
    if show_mode:
        mode_data = Mode[:,ii]
        if gap_alpha is not None:
            # Use masked array to hide transparent regions
            mode_data = np.ma.masked_where(gap_alpha == 0.0, mode_data)

        # Apply pcolormesh
        im1 = ax[0].pcolormesh(DDc, ZZc, mode_data,
                cmap=cmap,
                vmin=clim[0],
                vmax=clim[1],
                shading='auto')

        # Apply entropy-based transparency if alpha > 0
        if alpha > 0:
            # Apply normalized alpha matrix for transparency
            # Lower entropy (certain): more opaque
            # Higher entropy (uncertain): more transparent
            im1.set_alpha(A[:,ii])
            ax[0].set_title('Mode (with uncertainty transparency)')
        else:
            ax[0].set_title('Mode')

        # Set the ticks at the center of each color band (at class_id values)
        cbar1 = fig.colorbar(im1, ax=ax[0], label=cbar_label)
        cbar1.set_ticks(class_id)
        cbar1.set_ticklabels(class_name)
        cbar1.ax.invert_yaxis()
        ax[0].set_ylabel('Elevation (m)')

    # PROBABILITY panel (ax[0]) - P(class in prob_class), summed over the given classes
    if show_prob:
        ids = np.atleast_1d(prob_class)
        ic = [int(np.where(class_id == c)[0][0]) for c in ids]
        prob_data = P[ii][:, ic, :].sum(axis=1).T          # (nz, n_selected)
        if gap_alpha is not None:
            prob_data = np.ma.masked_where(gap_alpha == 0.0, prob_data)
        im1 = ax[0].pcolormesh(DDc, ZZc, prob_data, cmap='hot_r', vmin=0, vmax=1, shading='auto')
        names = [class_name[i] if i < len(class_name) else str(c) for i, c in zip(ic, ids)]
        prob_label = 'P(%s)' % ' or '.join(names)
        ax[0].set_title(prob_label)
        fig.colorbar(im1, ax=ax[0], label=prob_label)
        ax[0].set_ylabel('Elevation (m)')

    # BOREHOLE overlay on the mode/realization/probability panel
    if BHOLES is not None and (show_mode or show_realization or show_prob):
        Mstr_bh = Mstr if bhole_im is None else '/M%d' % bhole_im
        _overlay_boreholes_on_profile(ax[0], BHOLES, ii, X, Y, ELEVATION, x_axis_values,
                                      f_prior_h5, Mstr_bh, max_dist=bhole_max_dist,
                                      width_px=bhole_width, label=bhole_label,
                                      use_prob_alpha=bhole_alpha, showInfo=showInfo)

    # ENTROPY / KL panel (ax[1]) - only if requested
    if show_entropy:
        if plot_kl and KL is not None:
            panel_data = KL[:,ii]
            if gap_alpha is not None:
                panel_data = np.ma.masked_where(gap_alpha == 0.0, panel_data)
            kl_cmap, _ = get_colormap_and_limits('entropy')
            kl_min, kl_max = _kl_clim(KL)
            im2 = ax[1].pcolormesh(DDc, ZZc, panel_data,
                    cmap=kl_cmap,
                    vmin=kl_min, vmax=kl_max,
                    shading='auto')
            ax[1].set_title('KL Divergence')
            ax[1].set_ylabel('Elevation (m)')
            fig.colorbar(im2, ax=ax[1], label='KL Divergence')
        else:
            entropy_data = Entropy[:,ii]
            if gap_alpha is not None:
                entropy_data = np.ma.masked_where(gap_alpha == 0.0, entropy_data)
            entropy_cmap, _ = get_colormap_and_limits('entropy')
            im2 = ax[1].pcolormesh(DDc, ZZc, entropy_data,
                    cmap=entropy_cmap,
                    shading='auto')
            im2.set_clim(0,1)
            ax[1].set_title('Entropy')
            ax[1].set_ylabel('Elevation (m)')
            fig.colorbar(im2, ax=ax[1], label='Entropy')

    ## Remove x-tick labels from non-bottom panels
    if show_mode or show_realization or show_prob:
        ax[0].set_xticks([])
    if show_entropy:
        ax[1].set_xticks([])

    # Plot STATS panel (ax[2]) - only if requested
    if show_stats:
        _draw_stats_panel(ax[2], x_axis_values, T[ii], CHI2[ii] if CHI2 is not None else None,
                          n_unique[ii] if show_n_unique and n_unique is not None else None, xaxis)

    title = kwargs.get('title', None)
    if title:
        fig.suptitle(title)

    if fontsize is not None:
        import matplotlib.text as _mtext
        for _t in fig.findobj(_mtext.Text):
            _t.set_fontsize(fontsize)
        for _ax in fig.get_axes():
            _ax.tick_params(labelsize=fontsize)

    plt.tight_layout()

    if show_stats:
        _align_stats_panel(fig, ax)

    # get filename without extension
    if kwargs['hardcopy']:
        f_png = kwargs.get('f_png', None)
        if not f_png:
            # Add panel information to filename if panels were specified
            if panels is not None and panels != ['mode', 'entropy', 'stats']:
                panel_str = '_panels_' + '-'.join(panels)
                if i_realization is not None and i_plot_realization is None:
                    # e.g. 'realization' -> 'realization0_i_use_3d'
                    panel_str = panel_str.replace('realization', 'realization%d_%s' % (i_realization, i_use_key))
                if show_prob:
                    # e.g. 'prob' -> 'prob5' or 'prob4+5'
                    panel_str = panel_str.replace('prob', 'prob' + '+'.join(str(int(c)) for c in np.atleast_1d(prob_class)))
            else:
                panel_str = ''
            f_png = '%s__%d_%d_profile_%s%s%s.png' % (os.path.splitext(f_post_h5)[0],ii[0],ii[-1],Mstr[1:],panel_str,txt)
        plt.savefig(f_png, bbox_inches='tight')
    plt.show()

    return

def plot_profile_continuous(f_post_h5, i1=1, i2=1e+9, ii=np.array(()), im=1, xaxis='index', gap_threshold=None, panels=None, **kwargs):
    """
    Create vertical profile plots for continuous model parameters.

    Generates a 3-panel plot showing continuous parameter distributions with depth:
    a statistic (the harmonic mean by default), its uncertainty, and temperature and CHI2.
    Supports transparency based on uncertainty for better visualization.

    Parameters
    ----------
    f_post_h5 : str
        Path to the HDF5 file containing posterior sampling results.
    i1 : int, optional
        First data point to plot (1-based, default is 1).
    i2 : float, optional
        Last data point to plot (1-based, included). If larger than data size,
        uses all available data (default is 1e+9).
    ii : numpy.ndarray, optional
        Specific array of indices to plot. If provided, overrides i1 and i2 (default is empty array).
    im : int, optional
        Model index to plot (e.g., 1 for M1, 2 for M2, default is 1).
    xaxis : str, optional
        X-axis type for plotting (default is 'index').
        Options:
        - 'index' : Sequential indices (0, 1, 2, ...)
        - 'id' : Data point ID from the file
        - 'x' : X coordinate (easting)
        - 'y' : Y coordinate (northing)
    gap_threshold : float, optional
        Threshold for making large gaps transparent, in the units of ``xaxis``. If the
        distance between consecutive data points exceeds this value, the gap becomes
        completely transparent to indicate missing data. Use it with ``xaxis='x'`` or
        ``'y'``: with 'index' the distance is always 1.
        If None, no gap transparency is applied (default is None).
    panels : list of str or None, optional
        Controls which panels to display. Each panel maintains consistent size regardless of which are shown.
        Options:
        - None (default): Show all panels ['value', 'std', 'stats']
        - ['value']: Only the statistic given by ``key`` (default the harmonic mean)
        - ['std']: Only the uncertainty (``LogStd``)
        - ['stats']: Only temperature and reduced chi-squared (CHI2)
        - ['realization']: One posterior realization per location instead of a statistic (see ``i_plot_realization``, ``seed``, ``plot_prior``)
        - Any combination of the above (e.g., ['value', 'stats'])
        Accepted panel names: 'value', 'median', 'mean', 'harmonicmean', 'realization', 'std', 'uncertainty', 'stats', 'temperature', 't'
        Using a statistic name (``'median'``, ``'mean'``, ``'harmonicmean'``) as the panel name also
        selects that statistic as the plotted value, overriding the default ``key``.
    i_use_key : str, optional
        Used with the 'realization' panel. Dataset in f_post_h5 with the prior indices of
        the realizations, shape (nd, nr). Default is 'i_use' (1D posterior realizations);
        use e.g. 'i_use_3d' for 3D realizations.
    i_realization : int, optional
        Used with the 'realization' panel. Column of ``i_use_key`` used for all locations,
        i.e. one full realization (e.g. 3D realization 0 with ``i_use_key='i_use_3d'``).
        If None (default), a random column is drawn for each location.
    i_plot_realization : array_like of int, optional
        Used with the 'realization' panel, instead of ``i_use_key``. Prior row indices, one
        per location: length ``len(ii)`` (locations in the profile) or ``nd`` (all
        soundings, subset by ``ii``).
    seed : int, optional
        Seed for the random draw of realizations (default None, non-reproducible).
    plot_prior : bool, optional
        Used with the 'realization' panel. If True, ``/i_use`` is replaced by random
        prior indices of the same shape, so the panel shows a prior (not posterior)
        realization per location (default False).
    hardcopy : bool, optional
        Save plot as PNG file (default False).
    cmap : str or colormap, optional
        Color scheme for plotting (default: the colormap of the model in the prior file,
        else that for resistivity).
    key : str, optional
        Statistic to plot in the value panel: ``'Mean'``, ``'Median'``, or ``'HarmonicMean'`` (default ``'HarmonicMean'``).
    alpha : float, optional
        Transparency scaling factor based on normalized standard deviation (0.0=no
        transparency, default; 1.0=full uncertainty-based transparency).
    f_png : str, optional
        Output filename used when ``hardcopy=True``. If not given, a name is built from
        ``f_post_h5``, the index range, model, panels and ``txt``. With ``i_realization``,
        the 'realization' panel is named 'realization<i_realization>_<i_use_key>',
        e.g. ``..._panels_realization0_i_use_3d.png``.
    txt : str, optional
        Additional text appended to the automatic filename (ignored if ``f_png`` is given).
    showInfo : int, optional
        Level of debug output (0=none, >0=verbose).
    clim : list, optional
        Color scale limits ``[min, max]``.
    logstd_min : float, optional
        Lower bound for transparency normalization, in units of ``LogStd`` (the standard
        deviation of log10 of the values), as shown in the 'std' panel; cells at or below render fully opaque (default ``0.5``).
    logstd_max : float, optional
        Upper bound for transparency normalization, in units of ``LogStd``; cells at or
        above render with maximum transparency (default ``1.0``: a standard deviation of
        a factor of 10).
    std_min : float, optional
        If given (with or instead of ``std_max``), normalization switches to linear
        ``Std`` space instead of ``LogStd``; values below render fully opaque.
        Default in that mode is ``np.nanmin(Std)``.
    std_max : float, optional
        Linear-space upper bound; values above render with maximum transparency.
        Default in that mode is ``0.6 * np.nanmax(Std)``.
    show_n_unique : bool, optional
        If True, adds a plot of unique realizations in the stats panel (default False).
    plot_kl : bool, optional
        If True, plot KL divergence instead of standard deviation in the std panel.
        Falls back to Std if ``/Mx/KL`` does not exist (default False).
    fontsize : int or float, optional
        Font size applied to all text elements (titles, axis labels, colorbar labels,
        tick labels). If None, matplotlib's current default is used (default None).
    title : str, optional
        Figure title placed above all panels (``fig.suptitle``). Default None (no title).
    BHOLES : dict, list of dict or str, optional
        Boreholes to overlay on the value/realization panel: a borehole dict, a list of
        dicts (e.g. from :func:`read_borehole`) or a JSON path, as for
        :func:`plot_boreholes`. Each borehole is drawn as a column at the profile
        location nearest to it, colored by the classes of a discrete prior model (see
        ``bhole_im``). The column hangs from the borehole ``elevation`` if valid (not
        missing, 0 or -9999), otherwise from the elevation of the nearest sounding
        (default None).
    bhole_max_dist : float, optional
        Maximum horizontal distance between a borehole and the nearest plotted
        location for the borehole to be shown. Use ``np.inf`` for no limit (default 200).
    bhole_width : float, optional
        Width of the borehole columns in pixels (default 10).
    bhole_im : int, optional
        Discrete prior model (``/M<bhole_im>``) whose classes and colormap are used for
        the boreholes (default None: the first discrete model in the prior).
    bhole_label : bool, optional
        Write the borehole name above each column (default True).
    bhole_alpha : bool, optional
        Set the opacity of each borehole interval to its ``class_prob`` (default False).

    Returns
    -------
    None
        Function creates and displays the plot but does not return values.

    Notes
    -----
    The plot structure uses 3 subplots: ax[0] shows mean or median values
    (or a line plot with confidence bounds for single-parameter models), ax[1]
    shows standard deviation or KL divergence (hidden for single-parameter models),
    and ax[2] shows temperature and CHI2.

    Transparency can be applied based on uncertainty levels when alpha > 0.
    Depth coordinates are computed relative to surface elevation.

    Examples
    --------
    Show only median resistivity profile:

    >>> plot_profile_continuous(f_post_h5, panels=['value'])

    Show median with full uncertainty transparency (alpha=1.0):

    >>> plot_profile_continuous(f_post_h5, panels=['value'], alpha=1.0)

    Show median with partial transparency (alpha=0.5):

    >>> plot_profile_continuous(f_post_h5, panels=['value'], alpha=0.5)

    Show median and stats (no std):

    >>> plot_profile_continuous(f_post_h5, panels=['value', 'stats'])

    Show only standard deviation:

    >>> plot_profile_continuous(f_post_h5, panels=['std'])

    Show one random posterior realization per location:

    >>> plot_profile_continuous(f_post_h5, panels=['realization', 'std', 'stats'], seed=1)

    Overlay boreholes (colored by the lithology model M2) on the median panel:

    >>> plot_profile_continuous(f_post_h5, im=1, panels=['median', 'std', 'stats'], BHOLES=BHOLES, bhole_im=2)
    """

    kwargs.setdefault('hardcopy', False)
    kwargs.setdefault('cmap', None)
    kwargs.setdefault('clim', None)

    alpha = kwargs.get('alpha',0.0)
    key = kwargs.get('key','HarmonicMean')
    txt = kwargs.get('txt','')
    showInfo = kwargs.get('showInfo', 0)
    show_n_unique = kwargs.get('show_n_unique', False)  # Show number of unique realizations
    plot_kl = kwargs.get('plot_kl', False)  # Plot KL divergence instead of Std
    fontsize = kwargs.get('fontsize', None)
    i_plot_realization = kwargs.get('i_plot_realization', None)
    i_use_key = kwargs.get('i_use_key', 'i_use')
    i_realization = kwargs.get('i_realization', None)
    seed = kwargs.get('seed', None)
    plot_prior = kwargs.get('plot_prior', False)
    BHOLES = kwargs.get('BHOLES', None)
    bhole_max_dist = kwargs.get('bhole_max_dist', 200)
    bhole_width = kwargs.get('bhole_width', 10)
    bhole_im = kwargs.get('bhole_im', None)
    bhole_label = kwargs.get('bhole_label', True)
    bhole_alpha = kwargs.get('bhole_alpha', False)

    # Default to showing all panels
    if panels is None:
        panels = ['value', 'std', 'stats']
    panels = _profile_panels(panels, _PANELS_CONTINUOUS, '/M%d' % im)

    # Infer key from panel name if not explicitly provided
    if 'key' not in kwargs:
        if 'median' in panels:
            key = 'Median'
        elif 'mean' in panels:
            key = 'Mean'
        elif 'harmonicmean' in panels:
            key = 'HarmonicMean'
    keys = {'mean': 'Mean', 'median': 'Median', 'harmonicmean': 'HarmonicMean'}
    if str(key).lower() not in keys:
        raise ValueError("plot_profile: unknown key %r, use 'Mean', 'Median' or 'HarmonicMean'" % (key,))
    key = keys[key.lower()]

    # Determine which panels to show
    show_realization = 'realization' in panels
    show_value = (any(p in panels for p in ['value', 'median', 'mean', 'harmonicmean'])
                  and not show_realization)
    show_std = any(p in panels for p in ['std', 'uncertainty'])
    show_stats = any(p in panels for p in ['stats', 't', 'temperature'])
    
    with h5py.File(f_post_h5,'r') as f_post:
        f_prior_h5 = f_post['/'].attrs['f5_prior']
        f_data_h5 = f_post['/'].attrs['f5_data']
    with h5py.File(f_prior_h5,'r') as f_prior:
        if 'name' in f_prior['/M%d' % im].attrs:
            name = f_prior['/M%d' % im].attrs['name']
        else:
            name='M%d' % im
        name_label = _axis_label(f_prior, 'M%d' % im, 'M%d' % im)

    X, Y, LINE, ELEVATION = get_geometry(f_data_h5)

    Mstr = '/M%d' % im
    
    if showInfo>0:
        print("Plotting profile %s from %s" % (Mstr, f_post_h5))

    with h5py.File(f_prior_h5,'r') as f_prior:
        z = _model_depth(f_prior, Mstr)
        is_discrete = f_prior[Mstr].attrs['is_discrete']


    if is_discrete:
        raise ValueError("%s is a discrete model, use plot_profile_discrete or plot_profile" % Mstr)
    clim, cmap = h5_get_clim_cmap(f_prior_h5, Mstr)
    if kwargs['clim'] is not None:
        clim = kwargs['clim']
    if kwargs['cmap'] is not None:
        cmap = kwargs['cmap']


    with h5py.File(f_post_h5,'r') as f_post:
        Mean=f_post[Mstr+'/Mean'][:].T
        Median=f_post[Mstr+'/Median'][:].T
        try:
            HarmonicMean=f_post[Mstr+'/HarmonicMean'][:].T
        except KeyError:
            HarmonicMean=None
        Std=f_post[Mstr+'/Std'][:].T
        try:
            LogStd=f_post[Mstr+'/LogStd'][:].T
        except KeyError:
            LogStd=None
        T=f_post['/T'][:].T
        try:
            CHI2=f_post['/CHI2'][:]
        except:
            CHI2=None

        # Load N_UNIQUE (number of unique realizations per location)
        if show_n_unique:
            try:
                n_unique = f_post['/N_UNIQUE'][:]
            except:
                if showInfo > 0:
                    print("Warning: Could not load N_UNIQUE from file. show_n_unique will be disabled.")
                    print("Run integrate_posterior_stats() first to compute N_UNIQUE.")
                show_n_unique = False
                n_unique = None
        else:
            n_unique = None

        # Load KL divergence if requested
        KL = None
        if plot_kl:
            if Mstr+'/KL' in f_post:
                KL = f_post[Mstr+'/KL'][:].T
            else:
                print(f"Warning: KL divergence not found in {f_post_h5} for {Mstr}. "
                      f"Run integrate_posterior_stats(..., computeKL=True) first. Plotting Std instead.")
                plot_kl = False

    # Compute alpha matrix 'A' for transparency based on uncertainty
    # Normalize Std to [0, 1] range based on its own min/max values
    # Then apply alpha scaling: alpha * normalized_Std
    A = np.ones(Std.shape)  # Start with fully opaque (alpha=1)
    if alpha > 0:
        std_min = kwargs.get('std_min', None)
        std_max = kwargs.get('std_max', None)

        if std_min is not None or std_max is not None:
            # Normalise in linear Std space (only when std_min/std_max given explicitly)
            lo = std_min if std_min is not None else np.nanmin(Std)
            hi = std_max if std_max is not None else 0.6 * np.nanmax(Std)
            Std_normalized = (Std - lo) / (hi - lo) if hi > lo else np.zeros_like(Std)
        else:
            # Default: normalise in the same log10(std) space shown in the 'std' panel
            # (files without LogStd: its first-order approximation from Std and Mean)
            if LogStd is not None:
                _log_std = LogStd
            else:
                _log_std = Std / (np.where(Mean > 0, Mean, np.nan) * np.log(10))
            lo = kwargs.get('logstd_min', 0.5)
            hi = kwargs.get('logstd_max', 1.0)
            Std_normalized = (_log_std - lo) / (hi - lo) if hi > lo else np.zeros_like(_log_std)

        Std_normalized = np.clip(Std_normalized, 0, 1)

        # Apply alpha scaling: higher uncertainty = more transparent
        # (no transparency where there is no uncertainty value)
        A = 1 - alpha * np.nan_to_num(Std_normalized, nan=0.0)

    nm = Mean.shape[0]
    if nm<=1:
        pass

    nd = LINE.shape[0]
    
    if nm>=1:
        ii, i_plot_realization = _profile_selection(ii, i1, i2, nd, xaxis, X, Y, i_plot_realization)

        x_axis_values, DDc, ZZc = _profile_mesh(xaxis, ii, X, Y, ELEVATION, z)

        gap_alpha = _profile_gap_alpha(x_axis_values, gap_threshold, len(z), showInfo)

    # Create a figure with 3 subplots (always create all to maintain consistent sizing)
    fig, ax = plt.subplots(3,1,figsize=(20,10), gridspec_kw={'height_ratios': [3, 3, 1]})

    # Hide panels that are not requested
    if not (show_value or show_realization):
        ax[0].axis('off')
    if not show_std:
        ax[1].axis('off')
    if not show_stats:
        ax[2].axis('off')

    if show_realization and (nm>1):
        isp=0
        # REALIZATION: one posterior realization per location
        real_data = _profile_realization(f_post_h5, f_prior_h5, Mstr, ii,
                                         i_plot_realization=i_plot_realization, seed=seed,
                                         plot_prior=plot_prior, i_use_key=i_use_key,
                                         i_realization=i_realization)
        real_label = 'Prior realization' if plot_prior else 'Realization'
        if i_realization is not None and i_plot_realization is None:
            real_label += ' %d (%s)' % (i_realization, i_use_key)
        if gap_alpha is not None:
            real_data = np.ma.masked_where(gap_alpha == 0.0, real_data)

        im_r = ax[isp].pcolormesh(DDc, ZZc, real_data,
                cmap=cmap,
                shading='auto',
                norm=_value_norm(clim))
        im_r.set_clim(clim[0],clim[1])
        if alpha>0:
            im_r.set_alpha(A[:,ii])
        ax[isp].set_title('%s %s' % (real_label, name))
        ax[isp].set_ylabel('Elevation (m)')
        fig.colorbar(im_r, ax=ax[isp], label=name_label)

    if show_value and (nm>1) and (key=='Mean'):
        isp=0
        # MEAN
        mean_data = Mean[:,ii]
        if gap_alpha is not None:
            # Use masked array to hide gap regions completely
            mean_data = np.ma.masked_where(gap_alpha == 0.0, mean_data)

        im1 = ax[isp].pcolormesh(DDc, ZZc, mean_data,
                cmap=cmap,
                shading='auto',
                norm=_value_norm(clim))
        im1.set_clim(clim[0],clim[1])
        # Apply uncertainty-based transparency if enabled
        if alpha>0:
            im1.set_alpha(A[:,ii])
        ax[isp].set_title('Mean %s' % name)
        ax[isp].set_ylabel('Elevation (m)')
        fig.colorbar(im1, ax=ax[isp], label=name_label)

    if show_value and (nm>1) and (key=='Median'):
        isp=0
        # MEDIAN
        median_data = Median[:,ii]
        if gap_alpha is not None:
            # Use masked array to hide gap regions completely
            median_data = np.ma.masked_where(gap_alpha == 0.0, median_data)

        im2 = ax[isp].pcolormesh(DDc, ZZc, median_data,
                cmap=cmap,
                shading='auto',
                norm=_value_norm(clim))
        im2.set_clim(clim[0],clim[1])
        # Apply uncertainty-based transparency if enabled
        if alpha>0:
            im2.set_alpha(A[:,ii])
        ax[isp].set_title('Median %s' % name)
        ax[isp].set_ylabel('Elevation (m)')
        fig.colorbar(im2, ax=ax[isp], label=name_label)

    if show_value and (nm>1) and (key=='HarmonicMean'):
        isp=0
        if HarmonicMean is None:
            print("Warning: HarmonicMean not found in file. Run integrate_posterior_stats() first.")
        else:
            hm_data = HarmonicMean[:,ii]
            if gap_alpha is not None:
                hm_data = np.ma.masked_where(gap_alpha == 0.0, hm_data)
            im_hm = ax[isp].pcolormesh(DDc, ZZc, hm_data,
                    cmap=cmap,
                    shading='auto',
                    norm=_value_norm(clim))
            im_hm.set_clim(clim[0],clim[1])
            if alpha>0:
                im_hm.set_alpha(A[:,ii])
            ax[isp].set_title('HarmonicMean %s' % name)
            ax[isp].set_ylabel('Elevation (m)')
            fig.colorbar(im_hm, ax=ax[isp], label=name_label)

    # BOREHOLE overlay on the value/realization panel, colored by a discrete prior model
    if BHOLES is not None and (show_value or show_realization) and nm>1:
        Mstr_bh = _first_discrete_model(f_prior_h5) if bhole_im is None else '/M%d' % bhole_im
        if Mstr_bh is None:
            print('plot_profile: no discrete model in %s to color boreholes; '
                  'set bhole_im. Borehole overlay skipped.' % f_prior_h5)
        else:
            _overlay_boreholes_on_profile(ax[0], BHOLES, ii, X, Y, ELEVATION, x_axis_values,
                                          f_prior_h5, Mstr_bh, max_dist=bhole_max_dist,
                                          width_px=bhole_width, label=bhole_label,
                                          use_prob_alpha=bhole_alpha, showInfo=showInfo)

    if show_std and nm>1:
        isp=1
        if plot_kl and KL is not None:
            # KL DIVERGENCE
            kl_data = KL[:,ii]
            if gap_alpha is not None:
                kl_data = np.ma.masked_where(gap_alpha == 0.0, kl_data)
            kl_min, kl_max = _kl_clim(KL)
            kl_cmap, _ = get_colormap_and_limits('entropy')
            im3 = ax[isp].pcolormesh(DDc, ZZc, kl_data,
                        cmap=kl_cmap,
                        vmin=kl_min, vmax=kl_max,
                        shading='auto')
            ax[isp].set_title('KL Divergence %s' % name)
            ax[isp].set_ylabel('Elevation (m)')
            fig.colorbar(im3, ax=ax[isp], label='KL Divergence')
        else:
            # STD
            std_src = LogStd if LogStd is not None else Std
            std_data = std_src[:,ii]
            if gap_alpha is not None:
                std_data = np.ma.masked_where(gap_alpha == 0.0, std_data)
            std_cmap, _ = get_colormap_and_limits('entropy')
            im3 = ax[isp].pcolormesh(DDc, ZZc, std_data,
                        cmap=std_cmap,
                        shading='auto')
            if LogStd is not None:
                im3.set_clim(0,1)
                std_label = 'LogStd'
            else:
                std_label = 'Std'     # file without LogStd: colour limits from the data
            ax[isp].set_title('%s %s' % (std_label, name))
            ax[isp].set_ylabel('Elevation (m)')
            fig.colorbar(im3, ax=ax[isp], label=std_label)

    # Handle single parameter case (nm <= 1)
    if show_value and nm<=1:
        isp=1

        # Dots, not lines, against the same x-axis as the stats panel: neighbours
        # along the x-axis need not be neighbouring soundings (e.g. across flight lines)
        im3 = ax[1].plot(x_axis_values,Mean[:,ii].T, 'k.', markersize=2, label='Mean')
        ax[1].plot(x_axis_values,Mean[:,ii].T+2*Std[:,ii].T, '.', color='0.6', markersize=1, label='P97.5')
        ax[1].plot(x_axis_values,Mean[:,ii].T-2*Std[:,ii].T, '.', color='0.6', markersize=1, label='P2.5')

        ax[1].plot(x_axis_values,Median[:,ii].T, 'r.', markersize=2, label='Median')
        # add legend
        ax[1].legend(loc='upper right', markerscale=4)
        # add grd on
        ax[1].grid(True)

        # set axis limits
        ax[1].set_xlim(x_axis_values.min(), x_axis_values.max())
        ax[1].set_title(name)
        ax[1].set_ylabel(name)
        ax[0].axis('off')
        ax[1].axis('on')

    if show_realization and nm<=1:
        real_data = _profile_realization(f_post_h5, f_prior_h5, Mstr, ii,
                                         i_plot_realization=i_plot_realization, seed=seed,
                                         plot_prior=plot_prior, i_use_key=i_use_key,
                                         i_realization=i_realization)
        ax[1].plot(x_axis_values, np.ravel(real_data), 'k.', markersize=2)
        ax[1].grid(True)
        ax[1].set_xlim(x_axis_values.min(), x_axis_values.max())
        ax[1].set_title('%s %s' % ('Prior realization' if plot_prior else 'Realization', name))
        ax[1].set_ylabel(name)
        ax[0].axis('off')
        ax[1].axis('on')

    ## Remove x-tick labels from non-bottom panels
    if show_value or show_realization:
        ax[0].set_xticks([])
    if show_std:
        ax[1].set_xticks([])

    # Plot STATS panel (ax[2]) - only if requested
    if show_stats:
        _draw_stats_panel(ax[2], x_axis_values, T[ii], CHI2[ii] if CHI2 is not None else None,
                          n_unique[ii] if show_n_unique and n_unique is not None else None, xaxis)

    title = kwargs.get('title', None)
    if title:
        fig.suptitle(title)

    if fontsize is not None:
        import matplotlib.text as _mtext
        for _t in fig.findobj(_mtext.Text):
            _t.set_fontsize(fontsize)
        for _ax in fig.get_axes():
            _ax.tick_params(labelsize=fontsize)

    plt.tight_layout()

    if show_stats:
        _align_stats_panel(fig, ax)

    # get filename without extension
    if kwargs['hardcopy']:
        f_png = kwargs.get('f_png', None)
        if not f_png:
            # Add panel information to filename if panels were specified
            if panels is not None and panels != ['value', 'std', 'stats']:
                panel_str = '_panels_' + '-'.join(panels)
                if i_realization is not None and i_plot_realization is None:
                    # e.g. 'realization' -> 'realization0_i_use_3d'
                    panel_str = panel_str.replace('realization', 'realization%d_%s' % (i_realization, i_use_key))
            else:
                panel_str = ''
            f_png = '%s__%d_%d_profile_%s%s%s.png' % (os.path.splitext(f_post_h5)[0],ii[0],ii[-1],Mstr[1:],panel_str,txt)
        plt.savefig(f_png, bbox_inches='tight')
    plt.show()

    return

def _axis_label(f_h5, key, default):
    """Axis/colorbar label for a dataset or group from its optional attributes.

    ``key`` is e.g. 'D1' or 'M1' in an open HDF5 file. Returns 'LABEL (UNIT)', or
    'LABEL' if no unit is set. If no 'label' is set, 'name' is used instead; if
    neither is set, ``default`` is used (with ' (UNIT)' appended if a unit is set).
    Matplotlib mathtext ($...$) may be used in label and unit; in the unit, '^4' /
    '^{-2}' is converted to a superscript automatically.
    """
    attrs = f_h5['/' + key.lstrip('/')].attrs

    def _attr(k):
        val = attrs.get(k, None)
        if isinstance(val, bytes):
            val = val.decode('utf-8')
        val = None if val is None else str(val).strip()
        return val or None

    base = _attr('label') or _attr('name') or default
    unit = _attr('unit')
    if unit is not None and '$' not in unit:
        # 'V/Am^4' or 'Am^{-2}' -> mathtext superscripts ('V/Am$^{4}$')
        unit = re.sub(r'\^(\{[^}]*\}|[+-]?\d+)',
                      lambda m: '$^{%s}$' % m.group(1).strip('{}'), unit)
    return '%s (%s)' % (base, unit) if unit is not None else base


_data_axis_label = _axis_label


def plot_data_xy(f_data_h5, Dkey='D1', data_key='d_obs', data_channel=0, uselog=False, clim=[], **kwargs):
    """
    Create 2D spatial plot of actual data values from electromagnetic surveys.

    Generates a scatter plot showing the spatial distribution of survey data
    with color-coding based on actual measured values. Useful for visualizing
    data distribution and identifying spatial patterns.

    Parameters
    ----------
    f_data_h5 : str
        Path to the HDF5 file containing observational data.
    Dkey : str, optional
        Data group identifier to plot (e.g., 'D1', 'D2', default is 'D1').
    data_key : str, optional
        Data dataset to plot within the group (default is 'd_obs').
        Options: 'd_obs', 'd_std', or other datasets in the data group.
    data_channel : int, optional
        Channel/gate number to plot for multi-channel data (default is 0).
        For data of shape [N_stations, N_channels], selects which channel to display.
    uselog : bool, optional
        Apply logarithmic scaling to the colorbar (default is False).
    clim : list, optional
        Color scale limits as [min, max]. If empty list, uses automatic limits
        (default is []).
    **kwargs : dict
        Additional keyword arguments:
        - hardcopy : bool, save plot as PNG file (default False)
        - s : int, marker size for scatter plot (default 20)
        - cmap : str, colormap name (default 'viridis')

    Returns
    -------
    matplotlib.figure.Figure
        The matplotlib figure object containing the plot.

    Notes
    -----
    Coordinates are automatically scaled to kilometers for better readability.
    The plot uses equal aspect ratio and includes grid lines. For multi-channel
    data, only the specified channel is displayed. Figure size is automatically 
    adjusted based on the aspect ratio of the survey area.
    """
    import matplotlib.pyplot as plt
    import h5py
    
    kwargs.setdefault('hardcopy', False)
    kwargs.setdefault('s', 20)
    kwargs.setdefault('cmap', 'viridis')
    
    # Get geometry
    X, Y, LINE, ELEVATION = get_geometry(f_data_h5)
    
    # Load data
    with h5py.File(f_data_h5, 'r') as f:
        if Dkey not in f:
            raise ValueError(f"Data group '{Dkey}' not found in file")
        if data_key not in f[Dkey]:
            raise ValueError(f"Data key '{data_key}' not found in group '{Dkey}'")
            
        data = f[Dkey][data_key][:]
        
        # Get name attribute if it exists
        name_attr = f[Dkey].attrs.get('name', None)
        cbar_label = _axis_label(f, Dkey, '%s_%s' % (Dkey, data_key[2:])) if data_key in ('d_obs', 'd_std') else data_key
    
    # Handle data dimensions
    if data.ndim == 1:
        plot_data = data
    elif data.ndim == 2:
        if data_channel >= data.shape[1]:
            raise ValueError(f"Channel {data_channel} not available. Data has {data.shape[1]} channels.")
        plot_data = data[:, data_channel]
    else:
        raise ValueError(f"Unsupported data dimensions: {data.shape}")
    
    # Calculate figure ratio and create plot
    fig, ax = plt.subplots(figsize=_map_figsize(X, Y, 12))
    
    # Create title
    if name_attr is not None:
        title = f"Data set {Dkey}: {name_attr} - {data_key}"
    else:
        title = f"Data set {Dkey} - {data_key}"
    
    if data.ndim == 2 and data.shape[1] > 1:
        title += f" (channel {data_channel})"
    
    ax.set_title(title)
    
    clim_kw = list(clim) if len(clim) == 2 else None
    fig, ax, _ = plot_xy(
        plot_data, X=X, Y=Y,
        cmap=kwargs['cmap'], clim=clim_kw,
        uselog=uselog, title=title,
        colorbar=True, colorbar_label=cbar_label,
        ax=ax, s=kwargs['s'],
        hardcopy=f"{os.path.splitext(f_data_h5)[0]}_{Dkey}_{data_key}_ch{data_channel}.png"
                 if kwargs['hardcopy'] else False,
    )

    return fig


def plot_discrete_data_entropy(f_data_h5, id_list=None, depth_reduce='min', **kwargs):
    """
    Plot the pointwise entropy of one or more multinomial discrete data
    entries in a DATA HDF5 file, as a 2D map via :func:`plot_xy`.

    See :func:`discrete_data_entropy` for how the entropy value at each
    location is computed. Useful for visualizing, on a map, where one or
    more discrete-type observations (e.g. borehole-derived data written by
    :func:`save_borehole_data`) constrain the inversion versus where they
    don't — low entropy marks confident/informative locations, high entropy
    marks uninformative ones.

    Parameters
    ----------
    f_data_h5 : str
        Path to the DATA HDF5 file.
    id_list : int or list of int, optional
        One or more dataset ids referencing multinomial /D{id} groups
        (e.g. from ``save_borehole_data()``'s ``id_out`` / ``id_borehole_list``).
        If ``None`` (default), every /D{id} group in the file with
        ``noise_model == 'multinomial'`` is used.
    depth_reduce : {'min', 'mean'}, optional
        See :func:`discrete_data_entropy`. Default ``'min'``.
    **kwargs
        Forwarded to :func:`plot_xy` (e.g. cmap, clim, hardcopy, title, ax, ...).

    Returns
    -------
    fig, ax, sc
        As returned by :func:`plot_xy`.

    Examples
    --------
    >>> fig, ax, sc = ig.plot_discrete_data_entropy(f_data_h5, id_borehole_list)
    """
    import re
    import h5py
    import integrate as ig

    if id_list is None:
        with h5py.File(f_data_h5, 'r') as f_data:
            id_list = sorted(
                int(re.search(r'D(\d+)', key).group(1))
                for key in f_data.keys()
                if re.match(r'D\d+$', key)
                and f_data[f'/{key}'].attrs.get('noise_model', 'none') == 'multinomial'
            )
        if len(id_list) == 0:
            raise ValueError(
                "No multinomial /D{id} datasets found in %s" % f_data_h5)

    H = ig.discrete_data_entropy(f_data_h5, id_list, depth_reduce=depth_reduce,
                                  showInfo=kwargs.pop('showInfo', 1))

    ids_str = ','.join(str(i) for i in (id_list if isinstance(id_list, list) else [id_list]))
    kwargs.setdefault('title', '%s discrete data entropy (D%s)'
                      % ({'min': 'Minimum', 'mean': 'Mean'}.get(depth_reduce, depth_reduce), ids_str))
    kwargs.setdefault('colorbar_label', 'Entropy')
    _cmap, _clim = get_colormap_and_limits('discrete_data_entropy')
    kwargs.setdefault('cmap', _cmap)
    kwargs.setdefault('clim', _clim)

    return plot_xy(H, f_data_h5=f_data_h5, **kwargs)


def plot_data(f_data_h5, i_plot=[], Dkey=[], id=None, plType='imshow', uselog=True, **kwargs):
    """
    Plot observational data from an HDF5 file.

    This function creates visualizations of electromagnetic data including time-series plots,
    2D image displays, and other data representations. Supports multiple data types and
    plotting styles for comprehensive data analysis.

    :param f_data_h5: Path to the HDF5 file containing observational data
    :type f_data_h5: str
    :param i_plot: Indices of data points to plot. If empty, plots all available data
    :type i_plot: list or array-like, optional
    :param Dkey: Data keys/identifiers to plot. If empty, uses all available datasets
    :type Dkey: str or list, optional
    :param id: Dataset id to plot (e.g. id=1 plots only 'D1'). If None (default) and
        Dkey is also unset, every dataset found in the file (D1, D2, ...) is plotted.
    :type id: int, optional
    :param plType: Plotting method - 'imshow' for 2D image display, 'plot' for line plots
    :type plType: str, optional
    :param uselog: Apply logarithmic scaling to data visualization (default is True)
    :type uselog: bool, optional
    :param kwargs: ``hardcopy`` (save the figures as PNG files, default False) and ``showInfo``
    :type kwargs: dict
    
    :returns: None (creates matplotlib plots)
    :rtype: None
    
    .. note::
        The function automatically handles different data formats and creates appropriate
        visualizations based on data dimensions and type.

    :raises: None
    """

    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib
    import h5py

    showInfo = kwargs.get('showInfo', -1)

    # Check if the data file f_data_h5 exists
    if not os.path.exists(f_data_h5):
        print("plot_data: File %s does not exist" % f_data_h5)
        return


    # set plot in kwarg to True if not already set
    kwargs.setdefault('hardcopy', False)

    with h5py.File(f_data_h5,'r') as f_data:

        if id is not None:
            Dkeys = ['D%d' % id]
        elif len(Dkey)==0:
            Dkeys = _data_keys(f_data)
            if showInfo>0:
                print("plot_data: Using data set(s) %s" % Dkeys)
        elif isinstance(Dkey, str):
            Dkeys = [Dkey]
        else:
            Dkeys = list(Dkey)

        for Dkey in Dkeys:
            noise_model = f_data['/%s' % Dkey].attrs['noise_model']

            # Get name attribute if it exists
            name_attr = f_data['/%s' % Dkey].attrs.get('name', None)
            lab_obs = _data_axis_label(f_data, Dkey, '%s_obs' % Dkey)
            lab_std = _data_axis_label(f_data, Dkey, '%s_std' % Dkey)

            # An image needs more than one channel
            cur_plType = plType
            if noise_model == 'gaussian' and f_data['/%s/d_obs' % Dkey].shape[1] < 2:
                cur_plType = 'plot'

            if noise_model == 'gaussian':
                noise_model = 'Gaussian'
                d_obs = f_data['/%s' % Dkey]['d_obs'][:]
                d_std = _data_std(f_data[Dkey])

                ndata,ns = f_data['/%s' % Dkey]['d_obs'].shape
                # set i_plot_cur as an array from 0 to ndata
                if len(i_plot)==0:
                    i_plot_cur = np.arange(ndata)
                else:
                    i_plot_cur = np.asarray(i_plot)

                # remove all values in i_plot_cur that are larger than the number of data
                i_plot_cur = i_plot_cur[i_plot_cur<ndata]
                # remove all values in i_plot_cur that are smaller than 0
                i_plot_cur = i_plot_cur[i_plot_cur>=0]

                # find number of nan values on d_obs
                non_nan = np.sum(~np.isnan(d_obs), axis=1)

                # Calculate the extent
                # extent = [left, right, bottom, top]; imshow row 0 maps to top,
                # so bottom=N_gates and top=0 gives gate 0 at the top of the plot
                # with the y-axis label reading 0→N_gates from top to bottom.
                xlim = [i_plot_cur.min(), i_plot_cur.max()]
                extent = [xlim[0], xlim[1], d_obs.shape[1], 1]

                # plot figure with data

                fig, ax = plt.subplots(4,1,figsize=(10,12), gridspec_kw={'height_ratios': [3, 3, 3, 1]})

                # Set suptitle with optional name attribute

                if cur_plType=='plot':
                    # plot against the data index, so i_plot subsets keep their x position
                    if uselog:
                        im1 = ax[0].semilogy(i_plot_cur, d_obs[i_plot_cur,:], linewidth=.5)
                        im2 = ax[1].semilogy(i_plot_cur, d_std[i_plot_cur,:], linewidth=.5)
                    else:
                        im1 = ax[0].plot(i_plot_cur, d_obs[i_plot_cur,:], linewidth=.5)
                        im2 = ax[1].plot(i_plot_cur, d_std[i_plot_cur,:], linewidth=.5)
                    im3 = ax[2].plot(i_plot_cur, 100.0 * d_std[i_plot_cur,:]/d_obs[i_plot_cur,:], linewidth=.5)
                    ax[0].set_xlim(xlim)
                    ax[1].set_xlim(xlim)
                    ax[2].set_xlim(xlim)
                    ax[2].set_ylim([0, 20])
                    ax[0].set_ylabel(lab_obs)
                    ax[1].set_ylabel(lab_std)
                    ax[2].set_ylabel('Relative noise [%] (d_std/d_obs × 100)')

                elif cur_plType=='imshow':
                    def _masked(arr):
                        """Mask NaN, inf, and non-positive values; leave positives intact."""
                        return np.ma.masked_where(~np.isfinite(arr) | (arr <= 0), arr)

                    def _cmap_white_bad(name):
                        cmap = matplotlib.colormaps[name].copy()
                        cmap.set_bad('white')
                        return cmap

                    if uselog:
                        im1 = ax[0].imshow(_masked(d_obs[i_plot_cur,:]).T, aspect='auto',
                                           cmap=_cmap_white_bad('jet_r'),
                                           norm=matplotlib.colors.LogNorm(), extent=extent)
                        im2 = ax[1].imshow(_masked(d_std[i_plot_cur,:]).T, aspect='auto',
                                           cmap=_cmap_white_bad('hot_r'),
                                           norm=matplotlib.colors.LogNorm(), extent=extent)
                    else:
                        im1 = ax[0].imshow(np.ma.masked_invalid(d_obs[i_plot_cur,:]).T,
                                           aspect='auto', cmap=_cmap_white_bad('jet_r'), extent=extent)
                        im2 = ax[1].imshow(np.ma.masked_invalid(d_std[i_plot_cur,:]).T,
                                           aspect='auto', cmap=_cmap_white_bad('hot_r'), extent=extent)

                    # Relative noise in % — mask invalid entries
                    rel_noise = np.ma.masked_invalid(100.0 * d_std[i_plot_cur,:] / d_obs[i_plot_cur,:])
                    im3 = ax[2].imshow(rel_noise.T, aspect='auto', vmin=0, vmax=20,
                                       cmap=_cmap_white_bad('turbo'), extent=extent)

                    fig.colorbar(im1, ax=ax[0]).set_label(lab_obs)
                    fig.colorbar(im2, ax=ax[1]).set_label(lab_std)
                    fig.colorbar(im3, ax=ax[2])

                    ax[0].set_ylabel('gate number')
                    ax[1].set_ylabel('gate number')
                    ax[2].set_ylabel('gate number')

                    ax[0].set_title('d_obs: observed data')
                    ax[1].set_title('d_std: standard deviation')
                    ax[2].set_title('Relative noise, % (d_std / d_obs × 100)')


                ax[3].plot(i_plot_cur,non_nan[i_plot_cur], 'k.', markersize=.5)
                ax[3].set_ylabel('Number of data')
                ax[3].set_xlim(xlim)

                if cur_plType=='imshow':
                    # Create an invisible colorbar for the last subplot
                    cbar4 = fig.colorbar(im3, ax=ax[3])
                    cbar4.solids.set(alpha=0)
                    cbar4.outline.set_visible(False)
                    cbar4.ax.set_yticks([])  # Hide the colorbar ticks
                    cbar4.ax.set_yticklabels([])  # Hide the colorbar ticks labels

                ax[-1].set_xlabel('Index')

                ax[0].grid()
                ax[1].grid()
                ax[2].grid()
                ax[3].grid()

                if name_attr is not None:
                    fig.suptitle("Dataset %s: %s" % (Dkey, name_attr))
                else:
                    fig.suptitle("Dataset %s" % Dkey)

                plt.tight_layout()

                if kwargs['hardcopy']:
                    # strip the filename from f_data_h5
                    plt.savefig('%s_%s_%s.png' % (os.path.splitext(f_data_h5)[0],Dkey,cur_plType), bbox_inches='tight')
            elif noise_model == 'multinomial':
                print("plot_data: %s holds class probabilities (multinomial), not plotted. "
                      "See plot_discrete_data_entropy" % Dkey)
            else:
                print("plot_data: Unknown noise model: %s" % noise_model)




def plot_data_prior(f_prior_data_h5,
                    f_data_h5,
                    nr=1000,
                    id=1,
                    id_data = None,
                    d_str='d_obs',
                    alpha=0.5,
                    ylim=None,
                    plot_type=['prior', 'data'],
                    **kwargs):
    """
    Compare observed data with prior model predictions.

    Creates a logarithmic plot showing prior data realizations (model predictions)
    overlaid with observed data. Useful for validating forward models and
    assessing prior-data compatibility before inversion.

    Parameters
    ----------
    f_prior_data_h5 : str
        Path to the HDF5 file containing prior data realizations from forward modeling.
    f_data_h5 : str
        Path to the HDF5 file containing observed data.
    nr : int, optional
        Maximum number of prior realizations to plot (default is 1000).
    id : int, optional
        Data set identifier for prior data (default is 1).
    id_data : int, optional
        Data set identifier for observed data. If None, uses same as id (default is None).
    d_str : str, optional
        Data array key within the dataset (default is 'd_obs').
    alpha : float, optional
        Transparency level for prior realization lines, range 0-1 (default is 0.5).
    ylim : tuple or list, optional
        Y-axis limits as (ymin, ymax). If None, uses automatic scaling (default is None).
    plot_type : str or list of str, optional
        Which data to show: 'prior' (prior realizations only), 'data' (observed
        data only), or both. Accepts a single string or a list, e.g.
        plot_type='prior' or plot_type=['prior', 'data'] (default is
        ['prior', 'data'], i.e. show both).
    **kwargs : dict
        Additional keyword arguments:
        - hardcopy : bool, save plot as PNG file (default False)

    Returns
    -------
    bool
        True if plotting was successful.

    Notes
    -----
    Prior realizations are plotted as thin black lines with specified transparency.
    Observed data is plotted as thin red lines. The number of plotted realizations
    is limited by both the nr parameter and available data. Random sampling is
    used when more realizations are available than requested.
    """
    import h5py
    import numpy as np
    import matplotlib.pyplot as plt

    if id_data is None:
        id_data = id
    
    cols=['wheat','black','red']

    # Normalize plot_type to a list and decide what to show
    if isinstance(plot_type, str):
        plot_type = [plot_type]
    plot_type = [str(p).lower() for p in plot_type]
    do_prior = 'prior' in plot_type
    do_data = 'data' in plot_type
    if not (do_prior or do_data):
        raise ValueError("plot_type must contain 'prior' and/or 'data', got %s" % plot_type)

    with h5py.File(f_data_h5,'r') as f_data, h5py.File(f_prior_data_h5,'r') as f_prior_data:

        # Get data dimensions to determine plot type
        prior_data = None
        obs_data = None
        is_1d = False

        # Read name attribute from observed data group
        dh5_str_name = 'D%d' % id_data
        name_attr = f_data[dh5_str_name].attrs.get('name', None) if dh5_str_name in f_data else None
        if isinstance(name_attr, bytes):
            name_attr = name_attr.decode('utf-8')
        data_label = _data_axis_label(f_data, dh5_str_name, '%s_obs' % dh5_str_name) if dh5_str_name in f_data else '%s_obs' % dh5_str_name

        # Load prior data
        if do_prior:
            dh5_str_prior = 'D%d' % (id)
            if dh5_str_prior in f_prior_data:
                npr = f_prior_data[dh5_str_prior].shape[0]
                nr_prior = np.min([nr, npr])
                i_use = np.sort(np.random.choice(npr, nr_prior, replace=False))
                prior_data = f_prior_data[dh5_str_prior][i_use]

                # Check if data is 1D (only one column)
                if prior_data.shape[1] == 1:
                    is_1d = True
                    prior_data = prior_data.flatten()
            else:
                print('%s not in f_prior_data' % dh5_str_prior)

        # Load observed data
        if do_data:
            dh5_str_obs = 'D%d/%s' % (id_data, d_str)
            if dh5_str_obs in f_data:
                d_obs_full = f_data[dh5_str_obs][:]
                if len(d_obs_full.shape) == 1:
                    d_obs_full = d_obs_full.reshape(-1, 1)
                ns, nd = d_obs_full.shape
                nr_obs = np.min([nr, ns])
                i_use_d = np.sort(np.random.choice(ns, nr_obs, replace=False))
                obs_data = d_obs_full[i_use_d, :]

                # Check if observed data is also 1D
                if obs_data.shape[1] == 1:
                    is_1d = True
                    obs_data = obs_data.flatten()
            else:
                print('%s not in f_data' % dh5_str_obs)

    plt.figure(figsize=(7,6))

    if is_1d:
        # Create histogram plot for 1D data
        bins = 50

        if prior_data is not None:
            plt.hist(prior_data, bins=bins, alpha=alpha, color=cols[1],
                    label='Prior data', density=True, histtype='stepfilled')

        if obs_data is not None:
            plt.hist(obs_data, bins=bins, alpha=alpha, color=cols[2],
                    label='Observed data', density=True, histtype='stepfilled')

        plt.xlabel(data_label)
        plt.ylabel('Probability Density')
        plt.legend()
        name_suffix = ': %s' % name_attr if name_attr else ''
        shown = ' vs '.join([s for s, ok in
                             (('Prior', prior_data is not None),
                              ('Observed', obs_data is not None)) if ok])
        plt.title('D%d%s: %s (1D Histogram)' % (id_data, name_suffix, shown))
    else:
        # Original 2D line plot
        if prior_data is not None:
            plt.semilogy(prior_data.T, '-', alpha=alpha, linewidth=0.1,
                        color=cols[1], label='Prior data')

        if obs_data is not None:
            plt.semilogy(obs_data.T, '-', alpha=alpha, linewidth=0.1,
                        label='Observed data', color=cols[2])

        plt.xlabel('Data #')
        plt.ylabel(data_label)
        name_suffix = ': %s' % name_attr if name_attr else ''
        shown = ' vs '.join([s for s, ok in
                             (('Prior (black)', prior_data is not None),
                              ('Observed (red)', obs_data is not None)) if ok])
        plt.title('D%d%s: %s' % (id_data, name_suffix, shown))

    if ylim is not None:
        if is_1d:
            plt.xlim(ylim)  # For histogram, ylim becomes xlim
        else:
            plt.ylim(ylim)

    plt.grid()
    plt.tight_layout()

    # set plot in kwarg to True if not already set
    kwargs.setdefault('hardcopy', False)
    if kwargs['hardcopy']:
        # in the folder of f_data_h5
        pt_tag = '_'.join(plot_type)
        plt.savefig('%s_%s_id%d_%s_%s.png' % (os.path.splitext(f_data_h5)[0],os.path.splitext(os.path.basename(f_prior_data_h5))[0],id,d_str,pt_tag), bbox_inches='tight')
    plt.show()
    
    return True

def plot_data_prior_post(f_post_h5, i_plot=-1, nr=200, id=0, ylim=None, Dkey=[], **kwargs):
    """
    Compare prior predictions, posterior predictions, and observed data.

    Creates logarithmic plots showing the evolution from prior to posterior
    predictions compared to observed data. Displays data fit quality and
    sampling results with temperature and evidence information.

    Parameters
    ----------
    f_post_h5 : str
        Path to the HDF5 file containing posterior sampling results.
    i_plot : int, optional
        Index of specific observation to plot. If -1, plots random selection
        of data points (default is -1).
    nr : int, optional
        Maximum number of realizations to plot for each type (default is 200).
    id : int or list of int, optional
        Data set identifier(s) to plot. If 0, plots all available datasets.
        If list, plots each dataset separately (default is 0).
    ylim : tuple or list, optional
        Y-axis limits as (ymin, ymax). If None, uses automatic scaling (default is None).
    Dkey : list or str, optional
        Data set(s) to plot, e.g. 'D1' or ['D1', 'D3']. Used instead of ``id``
        if given (default is []).
    showInfo : int, optional
        Level of debug output (0=none, >0=verbose).
    is_log : bool, optional
        The data are already log10 values: plot them on a linear y-axis (default False).
    hardcopy : bool, optional
        Save plot as PNG file (default False).
    title : str, optional
        Custom title for the plot. If not provided, uses default format
        ``'Data set {Dkey}, Observation # {i_plot+1}'``.
    fontsize : int or float, optional
        Font size of all text. If None, matplotlib's current default is used (default None).

    Returns
    -------
    None
        Function creates and displays plots but does not return values.

    Notes
    -----
    The plot shows three data types:
    - Prior realizations (wheat/gray lines): model predictions before inversion
    - Posterior realizations (black lines): model predictions after inversion 
    - Observed data (red dots with error bars): actual measurements
    
    For specific observations (i_plot >= 0), temperature and log evidence
    values are displayed. Random subsets are used when more realizations
    are available than requested.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import h5py
    import os
    
    showInfo = kwargs.get('showInfo', 0)
    is_log = kwargs.get('is_log', False)
    hardcopy = kwargs.get('hardcopy', False)
    fontsize = kwargs.get('fontsize', None)
    fs_kw = {'fontsize': fontsize} if fontsize is not None else {}
    title_fs_kw = {'fontsize': fontsize + 2} if fontsize is not None else {}
    
    ## Check if the data file f_data_h5 exists
    if not os.path.exists(f_post_h5):
        print("plot_data_prior_post: File %s does not exist" % f_post_h5)
        return


    with h5py.File(f_post_h5,'r') as f_post:
        f_prior_h5 = f_post['/'].attrs['f5_prior']
        f_data_h5 = f_post['/'].attrs['f5_data']

        # Load CHI2 if it exists
        try:
            CHI2 = f_post['/CHI2'][:]
        except:
            CHI2 = None

    # Data set(s) to plot: Dkey, else id, else all in the data file
    if isinstance(Dkey, str):
        Dkeys = [Dkey] if len(Dkey)>0 else []
    else:
        Dkeys = list(Dkey)
    if len(Dkeys)==0:
        ids = list(np.atleast_1d(id))
        if ids != [0]:
            Dkeys = ['D%d' % i for i in ids]
        else:
            with h5py.File(f_data_h5,'r') as f_data:
                Dkeys = _data_keys(f_data)
    if showInfo>0:
        print("plot_data_prior_post: Using data set(s) %s" % Dkeys)
    if len(Dkeys)!=1:
        for key in Dkeys:
            plot_data_prior_post(f_post_h5, i_plot=i_plot, nr=nr, ylim=ylim, Dkey=key, **kwargs)
        return
    Dkey = Dkeys[0]

    with h5py.File(f_post_h5,'r') as f_post, h5py.File(f_data_h5,'r') as f_data, h5py.File(f_prior_h5,'r') as f_prior:

        cols=['gray','black','red']
        cols=['wheat','black','red']

        # the prior data this data set is compared to
        Dkey_prior = Dkey
        if 'id_prior' in f_data[Dkey]:
            Dkey_prior = 'D%d' % np.ravel(f_data[Dkey]['id_prior'][()])[0]

        noise_model = f_data['/%s' % Dkey].attrs['noise_model']
        data_label = _data_axis_label(f_data, Dkey, '%s_obs' % Dkey)
        if noise_model == 'gaussian':
            noise_model = 'Gaussian'
            d_obs = f_data['/%s' % Dkey]['d_obs'][:]
            d_std = _data_std(f_data[Dkey])

            ns, ndata = d_obs.shape
            if i_plot>-1:
                if _not_inverted(f_post)[i_plot]:
                    print("plot_data_prior_post: data point i_plot=%d was not inverted, nothing to plot" % i_plot)
                    return
                i_use = f_post['/i_use'][i_plot].flatten()[0:nr]
                nr = len(i_use)
                d_post = np.zeros((nr,ndata))
                for i in range(nr):
                    d_post[i]=f_prior[Dkey_prior][i_use[i],:]
            else:
                # random data points, and no posterior
                i_d = np.random.choice(ns, min(nr, ns), replace=False)

            # random prior realizations
            N = f_prior[Dkey_prior].shape[0]
            i_prior_plot = np.random.randint(0,N,nr)
            d_prior = np.zeros((nr,ndata))
            for i in range(nr):
                d_prior[i]=f_prior[Dkey_prior][i_prior_plot[i],:]

            fig, ax = plt.subplots(1,1,figsize=(7,7))
            if ndata>1:
                plot = ax.plot if is_log else ax.semilogy
                plot(d_prior.T,'-',linewidth=.2, label='d_prior', color=cols[0])

                if i_plot>-1:
                    plot(d_post.T,'-',linewidth=.2, label='d_post', color=cols[1])
                    plot(d_obs[i_plot,:],'.',markersize=6, label='d_obs', color=cols[2])
                    plot(d_obs[i_plot,:]-2*d_std[i_plot,:],'-',linewidth=1, label='d_obs', color=cols[2])
                    plot(d_obs[i_plot,:]+2*d_std[i_plot,:],'-',linewidth=1, label='d_obs', color=cols[2])
                else:
                    plot(d_obs[i_d,:].T,'-',linewidth=1, label='d_obs', color=cols[2])
                    plot(d_obs[i_d,:].T,'*',linewidth=1, label='d_obs', color=cols[2])

                if ylim is not None:
                    plt.ylim(ylim)
                plt.ylabel(data_label, **fs_kw)
                plt.xlabel('Data #', **fs_kw)
                if fontsize is not None:
                    ax.tick_params(labelsize=fontsize)
                plt.grid()

            else:
                plt.hist(d_prior.flatten(), bins=50, alpha=0.5, color=cols[0], label='d_prior', density=True)
                if i_plot>-1:
                    plt.hist(d_post.flatten(), bins=50, alpha=0.5, color=cols[1], label='d_post', density=True)
                    plt.plot([d_obs[i_plot],d_obs[i_plot]], [0, plt.ylim()[1]], 'r-', label='d_obs', linewidth=2)
                else:
                    d_obs_plot = d_obs[i_d].flatten()
                    plt.hist(d_obs_plot[np.isfinite(d_obs_plot)], bins=50, alpha=0.5, color=cols[2], label='d_obs', density=True)

                plt.xlabel(data_label, **fs_kw)
                plt.ylabel('PDF', **fs_kw)
                plt.legend(**(({'fontsize': fontsize} if fontsize is not None else {})))
                if fontsize is not None:
                    plt.gca().tick_params(labelsize=fontsize)
                plt.grid()


            if i_plot>-1:

                ax.text(0.1, 0.1, 'T = %4.2f.' % (f_post['/T'][i_plot]), transform=ax.transAxes, **fs_kw)
                ax.text(0.1, 0.2, 'log(EV) = %4.2f.' % (f_post['/EV'][i_plot]), transform=ax.transAxes, **fs_kw)
                try:
                    if CHI2 is not None:
                        if len(CHI2.shape) == 2:
                            CHI2_total = np.nansum(CHI2[i_plot, :])
                            n_types = np.sum(~np.isnan(CHI2[i_plot, :]))
                            ax.text(0.1, 0.3, rf'$\chi^2_{{\nu}}$ = {CHI2_total:.2f} ({n_types} data types)', transform=ax.transAxes, **fs_kw)
                        else:
                            ax.text(0.1, 0.3, rf'$\chi^2_{{\nu}}$ = {CHI2[i_plot]:.2f}', transform=ax.transAxes, **fs_kw)
                except:
                    pass
                if 'title' in kwargs:
                    plt.title(kwargs['title'], **title_fs_kw)
                else:
                    plt.title('Data set %s, Observation # %d' % (Dkey, i_plot+1), **title_fs_kw)
            elif 'title' in kwargs:
                plt.title(kwargs['title'], **title_fs_kw)



            if hardcopy:
                # strip the filename from f_data_h5
                # get filename without extension of f_post_h5
                if i_plot==-1:
                    plt.savefig('%s_%s.png' % (os.path.splitext(f_post_h5)[0],Dkey), bbox_inches='tight')
                else:
                    plt.savefig('%s_%s_id%05d.png' % (os.path.splitext(f_post_h5)[0],Dkey,i_plot), bbox_inches='tight')
            plt.show()


def find_points_along_line_segments(X, Y, Xl, Yl, ID=None, tolerance=None, method='closest'):
    """
    Find point indices that lie along or near specified line segments.

    Parameters:
    -----------
    X : array-like
        X coordinates of points
    Y : array-like
        Y coordinates of points
    Xl : array-like
        X coordinates of the points that define the line (length = number of segments + 1)
    Yl : array-like
        Y coordinates of the points that define the line (length = number of segments + 1)
    ID : array-like, optional
        Not used (only its length is checked)
    tolerance : float, optional
        Maximum distance from line segments to include points
        If None, uses 1% of the maximum coordinate range
    method : str, optional
        Not used: all points within ``tolerance`` of a segment are returned

    Returns:
    --------
    indices : numpy.ndarray
        Indices of points that lie along the line segments
    distances : numpy.ndarray
        Distances from selected points to their nearest line segments
    segment_ids : numpy.ndarray
        Which line segment each selected point is closest to

    Notes:
    ------
    For 2 line segments, len(Xl) = len(Yl) = 3, defining segments:
    - Segment 0: from (Xl[0], Yl[0]) to (Xl[1], Yl[1])
    - Segment 1: from (Xl[1], Yl[1]) to (Xl[2], Yl[2])

    Examples:
    ---------
    >>> X = np.array([1, 2, 3, 4, 5])
    >>> Y = np.array([1, 2, 3, 4, 5])
    >>> Xl = np.array([0, 3, 6])  # Two line segments
    >>> Yl = np.array([0, 3, 6])
    >>> indices, distances, seg_ids = find_points_along_line_segments(X, Y, Xl, Yl)
    """
    import numpy as np

    X = np.array(X)
    Y = np.array(Y)
    Xl = np.array(Xl)
    Yl = np.array(Yl)

    if len(X) != len(Y):
        raise ValueError("X and Y must have the same length")

    if len(Xl) != len(Yl):
        raise ValueError("Xl and Yl must have the same length")

    if len(Xl) < 2:
        raise ValueError("Need at least 2 points to define line segments")

    if ID is not None:
        ID = np.array(ID)
        if len(ID) != len(X):
            raise ValueError("ID must have the same length as X and Y")

    # Set default tolerance if not provided
    if tolerance is None:
        x_range = np.max(X) - np.min(X)
        y_range = np.max(Y) - np.min(Y)
        tolerance = 0.01 * max(x_range, y_range)

    n_points = len(X)
    n_segments = len(Xl) - 1

    # Store results for each point
    min_distances = np.full(n_points, np.inf)
    closest_segments = np.full(n_points, -1, dtype=int)

    # Calculate distance from each point to each line segment
    for seg_idx in range(n_segments):
        # Line segment endpoints
        x1, y1 = Xl[seg_idx], Yl[seg_idx]
        x2, y2 = Xl[seg_idx + 1], Yl[seg_idx + 1]

        # Vector from start to end of segment
        dx = x2 - x1
        dy = y2 - y1
        segment_length_sq = dx*dx + dy*dy

        if segment_length_sq < 1e-12:  # Degenerate segment (same start/end point)
            # Distance to single point
            distances = np.sqrt((X - x1)**2 + (Y - y1)**2)
        else:
            # Calculate perpendicular distance to line segment
            # Project each point onto the line segment
            t = ((X - x1) * dx + (Y - y1) * dy) / segment_length_sq

            # Clamp t to [0, 1] to stay within segment bounds
            t = np.clip(t, 0, 1)

            # Find closest points on segment
            closest_x = x1 + t * dx
            closest_y = y1 + t * dy

            # Calculate distances
            distances = np.sqrt((X - closest_x)**2 + (Y - closest_y)**2)

        # Update minimum distances and closest segments
        mask = distances < min_distances
        min_distances[mask] = distances[mask]
        closest_segments[mask] = seg_idx

    if method not in ('closest', 'within_tolerance', 'perpendicular'):
        raise ValueError(f"Unknown method: {method}")
    # The three methods give the same points
    selected_mask = min_distances <= tolerance

    # Get indices of selected points
    selected_indices = np.where(selected_mask)[0]

    return (selected_indices,
            min_distances[selected_indices],
            closest_segments[selected_indices])


def _plot_model_stats(M, M_show, z, Mkey, label, title, clim, cmap, classes=None, panels=('hist', 'stats', 'reals'),
                      use_log=None, stat_mean=None, stat_median=None, fontsize=None, showInfo=0, caller=''):
    """
    Histogram, statistics against depth, and realizations of one model parameter: the
    figure of :func:`plot_prior_stats` and :func:`plot_post_stats`.

    ``M`` (N, Nm) gives the statistics and ``M_show`` (nr, Nm) the realizations shown.
    ``classes`` is ``(class_id, class_name)`` for a discrete model, else None.
    ``stat_mean`` and ``stat_median`` (Nm,) are used instead of those of ``M`` if given.
    """
    from matplotlib.colors import LogNorm

    N, Nm = M.shape
    nr = M_show.shape[0]
    is_discrete = classes is not None
    if is_discrete:
        class_id, class_name = classes
    if isinstance(cmap, str):
        cmap = matplotlib.colormaps[cmap]
    # lines in the histogram: (values, function, color, name)
    averages = [(stat, func, color, stat_name) for stat, func, color, stat_name in
                ((stat_mean, np.mean, 'red', 'Mean'), (stat_median, np.median, 'blue', 'Median'))
                if stat is not None]

    # Determine whether to use log scale
    if use_log is None:
        # Automatic selection based on data characteristics
        if is_discrete:
            # Always use linear for discrete parameters
            use_log_scale = False
        else:
            # For continuous parameters, check if data spans many orders of magnitude
            M_positive = M[M > 0]  # Only consider positive values
            if len(M_positive) > 0:
                data_min = np.min(M_positive)
                data_max = np.max(M_positive)
                # Use log if data spans more than 1.3 orders of magnitude
                orders_of_magnitude = np.log10(data_max / data_min)
                use_log_scale = orders_of_magnitude > 1.3
                if showInfo > 0:
                    print(f'{caller}: Data range: {data_min:.2e} to {data_max:.2e} ({orders_of_magnitude:.1f} orders of magnitude)')
                    print(f'{caller}: Auto-selected {"log" if use_log_scale else "linear"} scale')
            else:
                # No positive values, use linear
                use_log_scale = False
    else:
        # User explicitly set use_log
        use_log_scale = use_log

    fs_kw = {'fontsize': fontsize} if fontsize is not None else {}
    title_fs_kw = {'fontsize': fontsize + 2} if fontsize is not None else {}
    legend_fs = fontsize if fontsize is not None else 8

    # --- resolve which sub-panels to draw --------------------------------
    _PANEL_ORDER = ('hist', 'stats', 'reals')
    _req = (panels,) if isinstance(panels, str) else tuple(panels)
    _want = [p for p in _PANEL_ORDER if p in _req] or list(_PANEL_ORDER)

    def _panel_grid(avail, width_ratios):
        """1xN GridSpec over the requested + available panels.

        ``avail`` maps panel name -> bool, ``width_ratios`` panel name ->
        float. Returns ``(fig, {panel: axes})`` with axes only for the
        panels actually drawn (always at least ``'reals'``).
        """
        import matplotlib.gridspec as _gs
        cols = [p for p in _want if avail.get(p, False)] or ['reals']
        ratios = [width_ratios[p] for p in cols]
        fig_w = {1: 7, 2: 12, 3: 18}.get(len(cols), 6 * len(cols))
        _fig = plt.figure(figsize=(fig_w, 6))
        _grid = _gs.GridSpec(1, len(cols), width_ratios=ratios, figure=_fig)
        return _fig, {p: _fig.add_subplot(_grid[i]) for i, p in enumerate(cols)}

    if not is_discrete:
        # CONTINUOUS

        show_stats = (Nm > 1)

        fig, _ax = _panel_grid(
            {'hist': True, 'stats': show_stats, 'reals': True},
            {'hist': 1.0, 'stats': 1.5, 'reals': 2.0},
        )
        ax_left, ax_middle, ax_right = _ax.get('hist'), _ax.get('stats'), _ax.get('reals')

        if ax_left is not None and show_stats:
            # Multi-layer: vertical histogram (parameter on x-axis, Counts on y-axis)
            if use_log_scale:
                M_hist = M.flatten()
                M_hist = M_hist[M_hist > 0]
                if len(M_hist) > 0:
                    ax_left.hist(np.log10(M_hist), 101)
                else:
                    ax_left.hist([], 101)
                ax_left.set_xlabel('log10(%s)' % label, **fs_kw)
                ticks = ax_left.get_xticks()
                ax_left.set_xticks(ticks)
                ax_left.set_xticklabels(['$10^{%3.1f}$' % i for i in ticks])
                for stat, func, color, stat_name in averages:
                    if np.any(stat > 0):
                        ax_left.axvline(np.log10(func(stat[stat > 0])), color=color, linestyle='--',
                                        linewidth=2, label=stat_name)
            else:
                M_hist = M.flatten()
                ax_left.hist(M_hist, 101)
                ax_left.set_xlabel(label, **fs_kw)
            ax_left.set_ylabel('Counts', **fs_kw)
        elif ax_left is not None:
            # Scalar: vertical histogram (parameter on x-axis, Counts on y-axis), always linear
            M_hist = M.flatten()
            ax_left.hist(M_hist, 101)
            ax_left.set_xlabel(label, **fs_kw)
            ax_left.set_ylabel('Counts', **fs_kw)

        if ax_left is not None:
            if not (show_stats and use_log_scale):
                for stat, func, color, stat_name in averages:
                    ax_left.axvline(func(stat), color=color, linestyle='--', linewidth=2, label=stat_name)
            if len(averages) > 0:
                ax_left.legend(loc='best', fontsize=legend_fs)
            if fontsize is not None:
                ax_left.tick_params(labelsize=fontsize)
            ax_left.grid()

        if ax_middle is not None:

            if stat_mean is not None and stat_median is not None:
                M_mean, M_median = stat_mean, stat_median
            else:
                M_mean = np.mean(M, axis=0)
                M_median = np.median(M, axis=0)
            M_p2_5 = np.percentile(M, 2.5, axis=0)
            M_p97_5 = np.percentile(M, 97.5, axis=0)

            ax_middle.invert_yaxis()

            if use_log_scale:
                ax_middle.plot(M_mean, z, 'r-', linewidth=2, label='Mean')
                ax_middle.plot(M_median, z, 'b-', linewidth=2, label='Median')
                ax_middle.fill_betweenx(z, M_p2_5, M_p97_5,
                                       alpha=0.3, color='gray', label='95% CI')
                ax_middle.set_xscale('log')
                ax_middle.set_xlabel(label, **fs_kw)
            else:
                ax_middle.plot(M_mean, z, 'r-', linewidth=2, label='Mean')
                ax_middle.plot(M_median, z, 'b-', linewidth=2, label='Median')
                ax_middle.fill_betweenx(z, M_p2_5, M_p97_5,
                                       alpha=0.3, color='gray', label='95% CI')
                ax_middle.set_xlabel(label, **fs_kw)

            if clim is not None and len(clim) == 2:
                ax_middle.set_xlim(clim[0], clim[1])

            ax_middle.set_ylabel('Depth (m)', **fs_kw)
            ax_middle.grid(True, alpha=0.3)
            ax_middle.legend(loc='best', fontsize=legend_fs)

            if fontsize is not None:
                ax_middle.tick_params(labelsize=fontsize)

        if ax_right is not None:
            X,Y = np.meshgrid(np.arange(1,nr+1),z)
            if Nm>1:
                ax_right.invert_yaxis()
                if use_log_scale:
                    m2 = ax_right.pcolor(X,Y,M_show.T,
                                    cmap=cmap,
                                    shading='auto',
                                    norm=LogNorm())
                else:
                    m2 = ax_right.pcolor(X,Y,M_show.T,
                                    cmap=cmap,
                                    shading='auto')
                m2.set_clim(clim[0],clim[1])
                cbar_label = '%s: %s' % (Mkey[1::], label)
                cbar = fig.colorbar(m2, ax=ax_right, label=cbar_label)
                if fontsize is not None:
                    cbar.set_label(cbar_label, **fs_kw)
                    cbar.ax.tick_params(labelsize=fontsize)
            else:
                m2 = ax_right.plot(np.arange(1,nr+1),M_show.flatten())
                ax_right.set_xlim(1,nr)

            ax_right.set_xlabel('Realization #', **fs_kw)
            ax_right.set_ylabel('Depth (m)' if Nm > 1 else label, **fs_kw)
            if fontsize is not None:
                ax_right.tick_params(labelsize=fontsize)

    else:
        # DISCRETE

        n_class = len(class_name)

        show_histogram = (Nm > 1)

        fig, _ax = _panel_grid(
            {'hist': show_histogram, 'stats': True, 'reals': True},
            {'hist': 1.0, 'stats': 2.0, 'reals': 3.0},
        )
        ax_left, ax_middle, ax_right = _ax.get('hist'), _ax.get('stats'), _ax.get('reals')

        if ax_left is not None:
            ax_left.barh(np.arange(n_class)+1, [np.sum(M == c) for c in class_id], height=1)
            ax_left.set_ylabel(label, **fs_kw)
            ax_left.set_xlabel('Counts', **fs_kw)
            ax_left.set_yticks(np.arange(n_class)+1)
            ax_left.set_yticklabels(class_name)
            if fontsize is not None:
                ax_left.tick_params(labelsize=fontsize)
            ax_left.grid()

        if ax_middle is not None and Nm > 1:
            P_class = np.zeros((Nm, n_class))
            for i in range(Nm):
                for c in range(n_class):
                    class_val = class_id[c]
                    P_class[i, c] = np.sum(M[:, i] == class_val) / N

            ax_middle.invert_yaxis()

            norm = plt.Normalize(vmin=clim[0], vmax=clim[1])

            for c in range(n_class):
                class_val = class_id[c]
                color = cmap(norm(class_val))
                ax_middle.plot(P_class[:, c], z, linewidth=2, label=class_name[c], color=color)

            ax_middle.set_xlim([0, 1])
            ax_middle.set_xlabel('Probability', **fs_kw)
            ax_middle.set_ylabel('Depth (m)', **fs_kw)
            ax_middle.grid(True, alpha=0.3)
            if ax_right is None:
                ax_middle.legend(loc='best', fontsize=legend_fs)     # else the colorbar names the classes
        elif ax_middle is not None:

            class_counts = np.zeros(n_class)
            for c in range(n_class):
                class_val = class_id[c]
                class_counts[c] = np.sum(M == class_val) / N

            norm = plt.Normalize(vmin=clim[0], vmax=clim[1])
            colors = [cmap(norm(class_id[c])) for c in range(n_class)]

            ax_middle.barh(np.arange(n_class) + 1, class_counts, color=colors)
            ax_middle.set_yticks(np.arange(n_class) + 1)
            ax_middle.set_yticklabels(class_name)
            ax_middle.set_xlabel('Probability', **fs_kw)
            ax_middle.set_xlim([0, 1])
            ax_middle.grid(True, alpha=0.3)

        if ax_middle is not None and fontsize is not None:
            ax_middle.tick_params(labelsize=fontsize)

        if ax_right is not None:
            X,Y = np.meshgrid(np.arange(1,nr+1),z)
            if Nm>1:
                ax_right.invert_yaxis()
                m2 = ax_right.pcolor(X,Y,M_show.T,
                                cmap=cmap,
                                shading='auto')
                m2.set_clim(clim[0],clim[1])
                cbar1 = fig.colorbar(m2, ax=ax_right, label='%s : %s' %(Mkey[1::],label))
                cbar1.set_ticks(class_id)
                cbar1.set_ticklabels(class_name)
                cbar1.ax.invert_yaxis()
                if fontsize is not None:
                    cbar1.set_label('%s : %s' % (Mkey[1::], label), **fs_kw)
                    cbar1.ax.tick_params(labelsize=fontsize)
            else:
                m2 = ax_right.plot(np.arange(1,nr+1), M_show.flatten(), '.', markersize=4)
                ax_right.set_xlim(1,nr)
                if class_id is not None and class_name is not None:
                    ax_right.set_yticks(class_id)
                    ax_right.set_yticklabels(class_name)
                ax_right.yaxis.tick_right()
                ax_right.yaxis.set_label_position('right')

            ax_right.set_xlabel('Realization #', **fs_kw)
            ax_right.set_ylabel('Depth (m)' if Nm > 1 else label, **fs_kw)
            if fontsize is not None:
                ax_right.tick_params(labelsize=fontsize)

    plt.tight_layout(rect=[0, 0, 1, 0.95] if title else [0, 0, 1, 1])
    plt.suptitle(title, **title_fs_kw)


def plot_prior_stats(f_prior_h5, Mkey=[], nr=100, use_log=None, showInfo=0, im=None,
                     panels=('hist', 'stats', 'reals'), **kwargs):
    """
    Visualize prior model parameter distributions and sample realizations.

    Creates comprehensive plots showing parameter histograms, logarithmic
    distributions, and spatial/temporal realizations for prior model
    parameters. Useful for validating prior distributions before inversion.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the HDF5 file containing prior model realizations.
    Mkey : str or list, optional
        Model parameter key(s) to plot (e.g., 'M1', 'M2'). If empty list,
        plots statistics for all available model parameters (default is []).
    nr : int, optional
        Maximum number of realizations to display in realization plots.
        Actual number used is minimum of nr and available realizations (default is 100).
    use_log : bool or None, optional
        Whether to use log10 scale for both histogram and realizations plot. If None
        (default), automatically determines scale based on data range:
        - Discrete parameters: always linear
        - Continuous parameters: log if data spans > 1.3 orders of magnitude, else linear
        Set to True to force log10 scale, or False to force linear scale.
        For continuous parameters, this controls both the histogram bins (log10 values)
        and the color normalization in the realizations plot (LogNorm vs linear).
    showInfo : int, optional
        Verbosity level for diagnostic output. If > 0, prints data range and
        auto-selected scale choice (default is 0).
    panels : str or sequence of str, optional
        Which of the sub-panels to draw, any subset of
        ``('hist', 'stats', 'reals')`` (left histogram, middle stats-vs-depth,
        right realizations panel). Order is fixed regardless of how it is
        given; a single string is accepted. Panels not available for the
        parameter (e.g. ``'stats'`` for a scalar) are silently skipped.
        Default is all three.
    im : int, optional
        Model number: im=1 is the same as Mkey='M1' (default None).
    hardcopy : bool, optional
        Save plots as PNG files (default False).
    title : str, optional
        Figure title (default None: built from the model name).
    fontsize : int or float, optional
        Font size of all text. If None, matplotlib's current default is used (default None).

    Returns
    -------
    None
        Function creates and displays plots but does not return values.

    Notes
    -----
    Creates a 1x3 subplot layout with custom width ratios (fewer if ``panels``
    selects a subset).

    For continuous parameters: left panel (width 1) shows a histogram,
    middle panel (width 1.5) shows statistics vs depth (Mean, Median, 2.5-97.5 % range),
    and right panel (width 2) shows realizations with LogNorm or linear colormap.

    For discrete parameters: left panel (width 1) shows a class distribution
    histogram, middle panel (width 2) shows class probabilities vs depth,
    and right panel (width 3) shows categorical realizations.

    The ``use_log`` parameter controls log10 vs linear scaling for histogram bins
    and colormap normalization. When ``use_log=None``, log scale is chosen
    automatically for continuous parameters spanning more than 1.3 orders of magnitude.

    **Automatic Scale Selection (when use_log=None):**
    For continuous parameters, the function automatically chooses between log and
    linear scale based on the data range. Log scale is used if the data spans more
    than 1.3 orders of magnitude (a factor of 20), otherwise linear scale
    is used. This ensures appropriate visualization for both wide-range parameters
    (like resistivity) and narrow-range parameters (like thickness in meters).

    Color limits and colormaps are automatically retrieved from file attributes.
    Multi-dimensional parameters show spatial patterns, while single parameters
    show temporal variation.

    The layout uses matplotlib GridSpec with width_ratios=[1, 1.5, 2] for continuous
    and [1, 2, 3] for discrete parameters.

    Examples
    --------
    >>> # Plot with default (log10 for continuous, linear for discrete)
    >>> plot_prior_stats('prior.h5', Mkey='M1')
    >>>
    >>> # Force linear scale for continuous parameter
    >>> plot_prior_stats('prior.h5', Mkey='M1', use_log=False)
    >>>
    >>> # Force log scale
    >>> plot_prior_stats('prior.h5', Mkey='M1', use_log=True)
    """
    with h5py.File(f_prior_h5,'r') as f_prior:

        # Convert im to Mkey if provided
        if im is not None and len(Mkey) == 0:
            Mkey = 'M%d' % im

        # If Mkey is not set, plot for all M* keys in prior and return
        if len(Mkey)==0:
            for key in f_prior.keys():
                if (key[0]=='M'):
                    plot_prior_stats(f_prior_h5, Mkey=key, nr=nr, use_log=use_log,
                                     showInfo=showInfo, panels=panels, **kwargs)
            return

        if Mkey[0]!='/':
            Mkey = '/%s' % Mkey

        # check if Mkey is in the keys of f_prior
        if Mkey not in f_prior.keys():
            print("Mkey=%s not found in %s" % (Mkey, f_prior_h5))
            return

        # check if name is in the attributes of key Mkey
        if 'name' in f_prior['/%s'%Mkey].attrs.keys():
            name = '%s' %  (f_prior['/%s'%Mkey].attrs['name'][:])
        else:
            name = Mkey
        label = _axis_label(f_prior, Mkey, name)

        z = _model_depth(f_prior, Mkey)


        # update nr if it is larger than the number of realizations in f_prior[Mkey]
        if len(f_prior[Mkey][:])<nr:
            nr = np.min([nr, len(f_prior[Mkey][:])])
            print('plot_prior_stats: Using %d realizations' % nr)

        M = f_prior[Mkey][:]
        clim,cmap = h5_get_clim_cmap(f_prior_h5, Mstr=Mkey)

        is_discrete = f_prior['/%s'%Mkey].attrs['is_discrete']

        if is_discrete:
            class_id, class_name = _class_attributes(f_prior, Mkey)

    title = kwargs.get('title', None)
    if title is None:
        title = '%s - %s' % (os.path.splitext(f_prior_h5)[0], name)
    _plot_model_stats(M, M[0:nr, :], z, Mkey, label, title, clim, cmap,
                      classes=(class_id, class_name) if is_discrete else None, panels=panels,
                      use_log=use_log, fontsize=kwargs.get('fontsize', None), showInfo=showInfo,
                      caller='plot_prior_stats')

    kwargs.setdefault('hardcopy', False)
    if kwargs['hardcopy']:
        # strip the filename from f_data_h5
        plt.savefig('%s_%s.png' % (os.path.splitext(f_prior_h5)[0],Mkey[1::]), bbox_inches='tight')


def plot_post_stats(f_post_h5, i_plot=0, Mkey=[], nr=100, use_log=None, showInfo=0, im=None, **kwargs):
    """
    Visualize posterior model parameter distributions and sample realizations.

    Creates comprehensive plots showing parameter histograms and spatial/temporal
    realizations for posterior model parameters at a specific data point. Similar
    to plot_prior_stats() but displays the posterior distribution (accepted samples)
    for a selected observation location.

    Parameters
    ----------
    f_post_h5 : str
        Path to the HDF5 file containing posterior sampling results.
    i_plot : int, optional
        Data point index to visualize (0-based indexing, default is 0).
        This selects which observation's posterior to display.
    Mkey : str or list, optional
        Model parameter key(s) to plot (e.g., 'M1', 'M2'). If empty list,
        plots statistics for all available model parameters (default is []).
    nr : int, optional
        Maximum number of posterior realizations to display in realization plots.
        Actual number used is minimum of nr and available accepted samples (default is 100).
    use_log : bool or None, optional
        Whether to use log10 scale for both histogram and realizations plot. If None
        (default), automatically determines scale based on data range:
        - Discrete parameters: always linear
        - Continuous parameters: log if data spans > 1.3 orders of magnitude, else linear
        Set to True to force log10 scale, or False to force linear scale.
    showInfo : int, optional
        Verbosity level for diagnostic output. If > 0, prints data range and
        auto-selected scale choice (default is 0).
    im : int, optional
        Model number: im=1 is the same as Mkey='M1' (default None).
    hardcopy : bool, optional
        Save plots as PNG files (default False).
    title : str, optional
        Figure title (default None: built from the model name and the data point).
    fontsize : int or float, optional
        Font size of all text. If None, matplotlib's current default is used (default None).

    Returns
    -------
    None
        Function creates and displays plots but does not return values.

    Notes
    -----
    Creates a 1x3 subplot layout with custom width ratios.

    For continuous parameters: left panel (width 1) shows a histogram of posterior
    samples, middle panel (width 1.5) shows posterior statistics vs depth (Mean,
    Median, 2.5-97.5 % range, using pre-computed stats when available), and right panel
    (width 2) shows the accepted realizations.

    For discrete parameters: left panel (width 1) shows a class distribution
    histogram, middle panel (width 2) shows class probabilities vs depth for the
    posterior, and right panel (width 3) shows categorical realizations.

    The function reads i_use[i_plot, :] to get accepted sample indices from the
    posterior file, then retrieves corresponding realizations from the referenced
    prior file.

    For continuous parameters, the histogram shows either log10(values) or linear
    values, and the realizations use corresponding LogNorm or linear colormap
    normalization.

    The layout uses matplotlib GridSpec with width_ratios=[1, 1.5, 2] for continuous
    and [1, 2, 3] for discrete parameters.

    Examples
    --------
    >>> # Plot posterior for first data point, all models
    >>> plot_post_stats('posterior.h5')
    >>>
    >>> # Plot posterior for data point 100, model M1
    >>> plot_post_stats('posterior.h5', i_plot=100, Mkey='M1')
    >>>
    >>> # Force linear scale for continuous parameter
    >>> plot_post_stats('posterior.h5', i_plot=50, Mkey='M1', use_log=False)
    """

    # Open posterior file
    if not os.path.exists(f_post_h5):
        print("plot_post_stats: File %s does not exist" % f_post_h5)
        return

    with h5py.File(f_post_h5, 'r') as f_post:

        # Get prior file path
        if 'f5_prior' not in f_post.attrs.keys():
            print("plot_post_stats: Posterior file does not contain 'f5_prior' attribute")
            return

        f_prior_h5 = f_post.attrs['f5_prior']

        # Check if prior file exists (might be relative path)
        if not os.path.exists(f_prior_h5):
            # Try relative to posterior file directory
            post_dir = os.path.dirname(f_post_h5)
            f_prior_h5_abs = os.path.join(post_dir, f_prior_h5)
            if os.path.exists(f_prior_h5_abs):
                f_prior_h5 = f_prior_h5_abs
            else:
                print("plot_post_stats: Prior file %s not found" % f_prior_h5)
                print("plot_post_stats: Searched in: %s" % f_prior_h5_abs)
                return

        # Check i_plot bounds
        if 'i_use' not in f_post.keys():
            print("plot_post_stats: Posterior file does not contain 'i_use' dataset")
            return

        i_use = f_post['i_use']
        n_data, n_accepted = i_use.shape

        if i_plot < 0 or i_plot >= n_data:
            print("plot_post_stats: i_plot=%d out of bounds [0, %d)" % (i_plot, n_data))
            return

        if _not_inverted(f_post)[i_plot]:
            print("plot_post_stats: data point i_plot=%d was not inverted, nothing to plot" % i_plot)
            return

        # Get accepted indices for this data point
        i_accepted = i_use[i_plot, :]

        # Convert im to Mkey if provided
        if im is not None and len(Mkey) == 0:
            Mkey = 'M%d' % im

        # If Mkey is not set, plot for all M* keys in posterior and return
        if len(Mkey) == 0:
            for key in f_post.keys():
                if (key[0] == 'M') and isinstance(f_post[key], h5py.Group):
                    plot_post_stats(f_post_h5, i_plot=i_plot, Mkey=key, nr=nr, use_log=use_log, showInfo=showInfo, **kwargs)
            return

        if Mkey[0] != '/':
            Mkey = '/%s' % Mkey

        # Check if Mkey is in the keys of f_post (as a Group with stats)
        if Mkey not in f_post.keys():
            print("plot_post_stats: Mkey=%s not found in %s" % (Mkey, f_post_h5))
            return

        # Load pre-computed statistics from posterior file
        if isinstance(f_post[Mkey], h5py.Group):
            if 'Mean' in f_post[Mkey].keys():
                stat_mean = f_post[Mkey]['Mean'][i_plot, :]
            else:
                stat_mean = None

            if 'Median' in f_post[Mkey].keys():
                stat_median = f_post[Mkey]['Median'][i_plot, :]
            else:
                stat_median = None
        else:
            stat_mean = None
            stat_median = None

    with h5py.File(f_prior_h5, 'r') as f_prior:

        if Mkey not in f_prior.keys():
            print("plot_post_stats: Mkey=%s not found in prior file %s" % (Mkey, f_prior_h5))
            return

        # Get parameter name
        if 'name' in f_prior['/%s' % Mkey].attrs.keys():
            name = '%s' % (f_prior['/%s' % Mkey].attrs['name'][:])
        else:
            name = Mkey
        label = _axis_label(f_prior, Mkey, name)

        # Get depth/coordinate vector
        z = _model_depth(f_prior, Mkey)

        # Update nr if it is larger than the number of accepted samples
        nr_actual = np.min([nr, n_accepted])
        if showInfo > 0:
            print('plot_post_stats: Using %d realizations for display out of %d accepted' % (nr_actual, n_accepted))

        # Load ALL posterior realizations from prior file for statistics computation
        M_prior_all = f_prior[Mkey][:]
        M_all = M_prior_all[i_accepted, :]  # All accepted samples for statistics

        # Load subset for realizations display (right panel only)
        M_display = M_prior_all[i_accepted[:nr_actual], :]

        # Get color limits and colormap
        clim, cmap = h5_get_clim_cmap(f_prior_h5, Mstr=Mkey)

        # Check if discrete
        is_discrete = f_prior['/%s' % Mkey].attrs['is_discrete']

        if is_discrete:
            class_id, class_name = _class_attributes(f_prior, Mkey)

    title = kwargs.get('title', None)
    if title is None:
        title = '%s - %s (i_plot=%d)' % (os.path.splitext(f_post_h5)[0], name, i_plot)
    _plot_model_stats(M_all, M_display, z, Mkey, label, title, clim, cmap,
                      classes=(class_id, class_name) if is_discrete else None,
                      use_log=use_log, stat_mean=stat_mean, stat_median=stat_median,
                      fontsize=kwargs.get('fontsize', None), showInfo=showInfo, caller='plot_post_stats')

    kwargs.setdefault('hardcopy', False)
    if kwargs['hardcopy']:
        # Save with data point index in filename
        plt.savefig('%s_%s_i%d.png' % (os.path.splitext(f_post_h5)[0], Mkey[1::], i_plot), bbox_inches='tight')


# function that reads cmap and clim if they are set
def h5_get_clim_cmap(f_prior_h5, Mstr='/M1'):
    """
    Retrieve color scale limits and colormap from prior model attributes.

    Extracts visualization parameters stored in HDF5 file attributes,
    providing default values when attributes are not present. Used by
    plotting functions for consistent color scaling across visualizations.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the HDF5 file containing prior model data.
    Mstr : str, optional
        Model parameter key string (e.g., '/M1', '/M2', default is '/M1').

    Returns
    -------
    clim : list
        Color scale limits as [min_value, max_value]: the 'clim' attribute. If it is
        not found: [0.1, 2600] (resistivity). For a discrete model the limits are
        always at least half a class outside the first and last ``class_id``.
    cmap : matplotlib.colors.ListedColormap
        Colormap object created from stored colormap array. If the 'cmap'
        attribute is not found: one 'jet' color per class for a discrete model,
        else the resistivity colormap.

    Notes
    -----
    The function automatically converts stored colormap arrays to matplotlib
    ListedColormap objects with proper transposition. Color limits and
    colormaps are typically set during prior model generation to ensure
    consistent visualization across different plotting functions.
    """
    from matplotlib.colors import ListedColormap
    with h5py.File(f_prior_h5,'r') as f_prior:
        attrs = f_prior[Mstr].attrs
        cmap, clim = get_colormap_and_limits('resistivity')
        if 'clim' in attrs:
            clim = np.asarray(attrs['clim']).flatten()
        if attrs.get('is_discrete', 0):
            class_id, _ = _class_attributes(f_prior, Mstr)
            clim = _class_clim(clim if 'clim' in attrs else None, class_id)
            cmap = ListedColormap(plt.cm.jet(np.linspace(0, 1, int(np.ptp(class_id)) + 1)))
        if 'cmap' in attrs:
            cmap = ListedColormap(attrs['cmap'][:].T)

        return clim, cmap


def plot_cumulative_probability_profile(P_hypothesis, i1=0, i2=0, label=None, colors = None, hardcopy=False, name='cumulative_probability_profile'):
    """
    Plot the cumulative probability profile of different hypotheses.
    
    This function visualizes how the probability of different hypotheses accumulates
    over a sequence of data points, with each hypothesis represented as a colored
    area in a stacked plot.
    
    :param P_hypothesis: A 2D array where each row represents a hypothesis and each column represents a data point. Values should be probabilities
    :type P_hypothesis: numpy.ndarray
    :param i1: Starting index for the x-axis (data points), 0-based
    :type i1: int, optional
    :param i2: Ending index for the x-axis (data points), not included. If 0, uses the number of data points in P_hypothesis
    :type i2: int, optional
    :param label: List of labels for each hypothesis. If None, generic labels will be created
    :type label: list of str, optional
    :param colors: List of colors for each hypothesis. If None, colors from the 'hot' colormap will be used
    :type colors: list or numpy.ndarray, optional
    :param hardcopy: If True, saves the figure to a file
    :type hardcopy: bool, optional
    :param name: Base name for the output file when hardcopy is True
    :type name: str, optional
    
    :returns: None (displays the plot and optionally saves it to a file)
    :rtype: None
    
    .. note::
        The plot shows how probabilities accumulate across hypotheses, with each hypothesis
        represented as a colored band. The total height of all bands at any x position equals 1.0
        (or the sum of probabilities for that data point).
    """

    import matplotlib.pyplot as plt
    import numpy as np

    nhypothesis = P_hypothesis.shape[0]

    if i2==0:
        i2 = P_hypothesis.shape[1]

    if label is None:
        # Generate  list of length nhypothesis, with generic label names
        label = [f'Hypothesis {i+1}' for i in range(nhypothesis)]

    # Define nypothesis colors from the hot colormap
    if colors is None:
        colors = plt.cm.hot(np.linspace(0, 1, nhypothesis))

    ii  = np.arange(i1,i2,1)
    P_hypothesis_plot = P_hypothesis[:,ii]
    fig, ax = plt.subplots(figsize=(12, 6))

    
    # Calculate cumulative probabilities
    cum_probs = np.zeros((P_hypothesis_plot.shape[0] + 1, P_hypothesis_plot.shape[1]))
    for i in range(P_hypothesis_plot.shape[0]):
        cum_probs[i+1] = cum_probs[i] + P_hypothesis_plot[i]

    # Plot filled areas between cumulative probabilities
    for i in range(P_hypothesis_plot.shape[0]):
        ax.fill_between(
            ii, 
            cum_probs[i], 
            cum_probs[i+1], 
            color=colors[i], 
            alpha=0.7,
            label=label[i]
        )

    # Add labels and title
    ax.set_xlabel('Data point index')
    ax.set_ylabel('Cumulative Probability')
    ax.set_title('Cumulative Probability of Hypotheses')
    ax.legend(loc='upper right')

    # Optional: Limit x-axis if needed to focus on a specific range
    # ax.set_xlim(0, 1000)  # Uncomment to focus on first 1000 data points

    plt.tight_layout()
    # Save the figure if hardcopy is True
    if hardcopy:
        plt.savefig(name, dpi=300, bbox_inches='tight')
        print("Saved figure as %s.png" % (name))
    plt.show()


def _normalize_boreholes(W):
    """Return borehole input (dict, list of dicts or JSON path) as a list of dicts."""
    import json
    if isinstance(W, str):
        with open(W, 'r', encoding='utf-8') as fh:
            W = json.load(fh)
    if isinstance(W, dict):
        W = [W]
    return list(W)


def _borehole_class_colors(W, f_prior_h5=None, Mstr='/M2', showInfo=0):
    """
    Map borehole class ids to colors and legend labels.

    With a prior: the classes of ``Mstr`` in ``f_prior_h5``, in the colours of
    :func:`plot_profile`. Otherwise a ``'tab10'`` colormap over the classes present in ``W``.

    Returns
    -------
    color_map : dict
        class id -> RGBA color.
    label_map : dict
        class id -> legend label.
    legend_classes : list
        Class ids to show in a legend (all prior classes if a prior is given).
    """
    # collect all class ids appearing in data
    all_classes = sorted({int(c) for bh in W for c in bh.get('class_obs', [])})

    class_id = None
    mkey = Mstr if Mstr.startswith('/') else '/' + Mstr
    if f_prior_h5 is not None:
        try:
            with h5py.File(f_prior_h5, 'r') as f_prior:
                if mkey in f_prior:
                    class_id, class_name = _class_attributes(f_prior, mkey)
                    class_id = class_id.astype(int)
        except Exception as e:
            if showInfo > 0:
                print(f'_borehole_class_colors: could not read prior attributes: {e}')

    if class_id is not None:
        if showInfo > 0:
            print(f'_borehole_class_colors: read {len(class_id)} classes from {f_prior_h5}:{mkey}')
        # the colours of plot_profile
        clim, cmap = h5_get_clim_cmap(f_prior_h5, mkey)
        cmap = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
        norm = plt.Normalize(vmin=clim[0], vmax=clim[1])
        color_map = {int(cid): cmap(norm(cid)) for cid in class_id}
        # name + id, e.g. "Sand (2)"
        label_map = {int(cid): f'{nm} ({cid})' if nm != str(cid) else nm
                     for cid, nm in zip(class_id, class_name)}
    else:
        tab10 = matplotlib.colormaps['tab10']
        color_map = {cid: tab10(i % 10) for i, cid in enumerate(all_classes)}
        label_map = {cid: str(cid) for cid in all_classes}

    # When a prior is provided use ALL its classes in the legend so the
    # full legend is shown even if some classes are absent from this set
    # of boreholes.  Without a prior, show only classes present in data.
    if class_id is not None and color_map:
        legend_classes = list(class_id)
    else:
        legend_classes = all_classes

    return color_map, label_map, legend_classes


def _borehole_elevation(bh):
    """Elevation (float) of a borehole; 0 if it is missing (None, NaN or -9999)."""
    elev = bh.get('elevation', None)
    if elev is None or not np.isfinite(float(elev)) or float(elev) == -9999.0:
        return 0.0
    return float(elev)


def _first_discrete_model(f_prior_h5):
    """Return the key (e.g. '/M2') of the first discrete model in f_prior_h5, or None."""
    with h5py.File(f_prior_h5, 'r') as f_prior:
        keys = sorted((k for k in f_prior.keys() if k[0] == 'M' and k[1:].isdigit()),
                      key=lambda k: int(k[1:]))
        for k in keys:
            if f_prior[k].attrs.get('is_discrete', 0):
                return '/' + k
    return None


def _overlay_boreholes_on_profile(ax, BHOLES, ii, X, Y, ELEVATION, x_axis_values,
                                  f_prior_h5, Mstr_bh, max_dist=200, width_px=10,
                                  label=True, use_prob_alpha=False, showInfo=0):
    """
    Draw boreholes as colored columns on a profile panel.

    Each borehole is placed at the profile location (in ``ii``) nearest to it, if that
    location is within ``max_dist`` (horizontal distance, same units as X/Y). The column
    hangs from the borehole ``elevation`` if valid (not missing, 0 or -9999), otherwise
    from ``ELEVATION`` at the nearest sounding. The column width is ``width_px`` pixels,
    independent of the x-axis scale.
    """
    import matplotlib.patheffects as pe

    W = _normalize_boreholes(BHOLES)
    if len(W) == 0:
        return
    color_map, _, _ = _borehole_class_colors(W, f_prior_h5, Mstr_bh, showInfo=showInfo)

    ii = np.asarray(ii, dtype=int)
    x_axis_values = np.asarray(x_axis_values)
    Xp = np.asarray(X)[ii]
    Yp = np.asarray(Y)[ii]

    fig = ax.get_figure()
    width_pt = width_px * 72.0 / fig.dpi
    stroke = [pe.withStroke(linewidth=width_pt + 1.5, foreground='k')]
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    for bh in W:
        try:
            bx = float(bh['X'])
            by = float(bh['Y'])
        except (KeyError, TypeError, ValueError):
            continue
        d = np.hypot(Xp - bx, Yp - by)
        j = int(np.argmin(d))
        bh_name = str(bh.get('name', ''))
        if d[j] > max_dist:
            if showInfo > 0:
                print('plot_profile: borehole %s skipped, distance %.1f > bhole_max_dist=%g'
                      % (bh_name, d[j], max_dist))
            continue
        if showInfo > 0:
            print('plot_profile: borehole %s at profile index %d (distance %.1f)'
                  % (bh_name, j, d[j]))

        x = x_axis_values[j]
        elev = bh.get('elevation', None)
        if _borehole_elevation(bh) == 0.0:
            elev = ELEVATION[ii[j]]
        elev = float(elev)

        depth_top    = bh.get('depth_top',    [])
        depth_bottom = bh.get('depth_bottom', [])
        class_obs    = bh.get('class_obs',    [])
        class_prob   = bh.get('class_prob',   [1.0] * len(class_obs))
        for top, bot, cid, prob in zip(depth_top, depth_bottom, class_obs, class_prob):
            col = color_map.get(int(cid), (0.7, 0.7, 0.7, 1.0))
            ax.plot([x, x], [elev - top, elev - bot], color=col, linewidth=width_pt,
                    alpha=float(prob) if use_prob_alpha else 1.0,
                    solid_capstyle='butt', path_effects=stroke, zorder=5)
        # Interval boundaries and ground surface as short horizontal ticks
        z_bounds = [elev - t for t in depth_top] + [elev - b for b in depth_bottom]
        if len(z_bounds) > 0:
            ax.plot([x] * len(z_bounds), z_bounds, linestyle='none', marker='_',
                    markersize=width_pt + 1.5, markeredgewidth=0.8, color='k', zorder=6)
        ax.plot([x], [elev], linestyle='none', marker='_', markersize=width_pt + 4,
                markeredgewidth=2.0, color='k', zorder=6)
        if label and bh_name:
            ax.annotate(bh_name, xy=(x, elev), xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=7, rotation=90,
                        annotation_clip=True, zorder=7)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def plot_boreholes(W, f_prior_h5=None, Mstr='/M2', hardcopy=False, **kwargs):
    """
    Plot borehole data as 1-D lithology sticks, one subplot per borehole.

    Parameters
    ----------
    W : dict, list of dict, or str
        Borehole data in one of three forms:

        * A single borehole dict (keys: ``name``, ``X``, ``Y``,
          ``depth_top``, ``depth_bottom``, ``class_obs``, ``class_prob``,
          and optionally ``elevation``).
        * A list of such dicts.
        * A path to a JSON file written by :func:`write_borehole`.

        If any borehole dict contains a non-zero ``elevation`` key (float,
        metres above sea level), the function switches to **elevation mode**:
        the shared Y-axis shows absolute elevation instead of depth, and every
        borehole is vertically positioned at its ground-surface elevation.
        Boreholes without an ``elevation`` (missing, None, NaN or -9999) are
        treated as if they sit at elevation 0 m a.s.l.

    f_prior_h5 : str, optional
        Path to an HDF5 prior file.  When supplied, class names and the
        RGB colormap stored on ``Mstr`` are used to colour and label the
        lithology intervals.  When omitted, a default ``'tab10'`` colormap
        is used and classes are labelled by their numeric ID.
    Mstr : str, optional
        HDF5 dataset key that holds the discrete lithology model in
        ``f_prior_h5`` (default ``'/M2'``).  Must point to a dataset with
        ``is_discrete == 1`` and ``class_id`` / ``class_name`` attributes.
    hardcopy : bool, optional
        Save the figure to a PNG file.  Default is ``False``.
    **kwargs
        figsize : tuple, optional
            Figure size per subplot column, e.g. ``(2, 8)``.
            Default is ``(2, 8)`` per well.
        showInfo : int, optional
            Verbosity level. Default 0.
        name : str, optional
            Base name for the saved PNG (without extension).
            Default is ``'boreholes'``.
        depth_max : float, optional
            Maximum depth shown on y-axis.  Defaults to the deepest
            ``depth_bottom`` value across all boreholes.
        title : str, optional
            Overall figure title.
        fontsize : int or float, optional
            Font size applied to all text elements (per-well headers, axis
            label, tick labels, legend); the overall ``title`` is drawn two
            points larger. If None, the module's default sizes are used
            (default None).
        n_per_figure : int, optional
            Maximum number of boreholes per figure. If there are more
            boreholes than this, they are split over several figures (in
            input order) that share the same y-axis range. Default None
            (all boreholes in one figure).
        i_start : int, optional
            Index of the first borehole, used only in the auto-generated
            PNG name ``boreholes_<i_start>_<i_end>``. Default 0.

    Returns
    -------
    fig : matplotlib.figure.Figure or list of matplotlib.figure.Figure
        A list of figures when ``n_per_figure`` splits the boreholes over
        more than one figure.

    Examples
    --------
    >>> ig.plot_boreholes(BHOLES)
    >>> ig.plot_boreholes(BHOLES, f_prior_h5='PRIOR.h5')
    >>> ig.plot_boreholes('all_boreholes.json', f_prior_h5='PRIOR.h5')
    >>> figs = ig.plot_boreholes(BHOLES, f_prior_h5='PRIOR.h5', n_per_figure=5)
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    showInfo  = kwargs.get('showInfo', 0)
    figsize_w = kwargs.get('figsize', (2, 8))
    _fname_kw = kwargs.get('name', None)
    depth_max = kwargs.get('depth_max', None)
    title     = kwargs.get('title', None)
    n_per_figure = kwargs.get('n_per_figure', None)
    _y_range  = kwargs.get('_y_range', None)   # internal: shared (y_min, y_max) across split figures

    # Font sizes: a single ``fontsize`` kwarg overrides every text element,
    # matching the convention used by the other plot_* functions in this
    # module.  When None, the previous hard-coded sizes are kept.
    fontsize   = kwargs.get('fontsize', None)
    fs_sub     = fontsize if fontsize is not None else 8    # per-well header
    fs_tick    = fontsize if fontsize is not None else 7    # y tick labels
    fs_legend  = fontsize if fontsize is not None else 8    # class legend
    fs_ylabel  = {'fontsize': fontsize} if fontsize is not None else {}
    fs_suptitle = (fontsize + 2) if fontsize is not None else 10

    # --- normalise input to a list of dicts ---
    W = _normalize_boreholes(W)

    n_wells = len(W)

    # --- split over several figures, sharing one y-axis range ---
    if n_per_figure is not None and n_wells > n_per_figure:
        elevations = [_borehole_elevation(bh) for bh in W]
        if any(e != 0.0 for e in elevations):
            y_range = (min(e - max(bh.get('depth_bottom', [0]))
                           for e, bh in zip(elevations, W)),
                       max(elevations))
        else:
            if depth_max is None:
                depth_max = max(
                    (max(bh['depth_bottom']) for bh in W if bh.get('depth_bottom')),
                    default=50.0
                )
            y_range = (0, depth_max)
        i_offset = kwargs.get('i_start', 0)
        figs = []
        for i0 in range(0, n_wells, n_per_figure):
            W_chunk = W[i0:i0 + n_per_figure]
            kw = dict(kwargs, n_per_figure=None, _y_range=y_range,
                      i_start=i_offset + i0)
            if _fname_kw is not None:
                kw['name'] = '%s_%d_%d' % (_fname_kw, i_offset + i0,
                                           i_offset + i0 + len(W_chunk) - 1)
            figs.append(plot_boreholes(W_chunk, f_prior_h5=f_prior_h5, Mstr=Mstr,
                                       hardcopy=hardcopy, **kw))
        return figs

    # Build filename: use caller-supplied name, or auto-generate
    if _fname_kw is not None:
        fname = _fname_kw
    elif n_wells == 1:
        bh_name = W[0].get('name', '0').replace(' ', '_')
        fname = 'borehole_%s' % bh_name
    else:
        i_start = kwargs.get('i_start', 0)
        i_end   = i_start + n_wells - 1
        fname   = 'boreholes_%d_%d' % (i_start, i_end)

    # --- resolve per-borehole elevations ---
    elevations    = [_borehole_elevation(bh) for bh in W]
    use_elevation = any(e != 0.0 for e in elevations)

    # --- class -> color / label mapping (from prior if available) ---
    color_map, label_map, legend_classes = _borehole_class_colors(
        W, f_prior_h5, Mstr, showInfo=showInfo)

    # --- global y-axis range ---
    if use_elevation:
        y_max_global = max(elevations)
        y_min_global = min(
            e - max(bh.get('depth_bottom', [0]))
            for e, bh in zip(elevations, W)
        )
    else:
        if depth_max is None:
            depth_max = max(
                (max(bh['depth_bottom']) for bh in W if bh.get('depth_bottom')),
                default=50.0
            )
        y_max_global = depth_max
        y_min_global = 0
    if _y_range is not None:
        y_min_global, y_max_global = _y_range

    # --- figure layout: one column per well ---
    fig_w = figsize_w[0] * n_wells
    fig_h = figsize_w[1]
    fig, axes = plt.subplots(1, n_wells, figsize=(fig_w, fig_h),
                             sharey=True, squeeze=False)
    axes = axes[0]   # shape (n_wells,)

    for i, (ax, bh) in enumerate(zip(axes, W)):
        depth_top    = bh.get('depth_top',    [])
        depth_bottom = bh.get('depth_bottom', [])
        class_obs    = bh.get('class_obs',    [])
        class_prob   = bh.get('class_prob',   [1.0] * len(class_obs))
        elev         = elevations[i]

        for top, bot, cid, prob in zip(depth_top, depth_bottom, class_obs, class_prob):
            cid  = int(cid)
            col  = color_map.get(cid, (0.7, 0.7, 0.7, 1.0))
            alpha = float(prob)

            if use_elevation:
                y_top_iv = elev - top
                y_bot_iv = elev - bot
            else:
                y_top_iv = top
                y_bot_iv = bot

            y_center = (y_top_iv + y_bot_iv) / 2
            height   = abs(y_top_iv - y_bot_iv)

            ax.barh(
                y      = y_center,
                width  = 1.0,
                height = height,
                left   = 0.0,
                color  = col,
                alpha  = alpha,
                align  = 'center',
                edgecolor='white',
                linewidth=0.3,
            )
            # Dashed vertical line showing class_prob value for this interval
            ax.plot(
                [prob, prob], [y_top_iv, y_bot_iv],
                color='black', linewidth=1.0,
                linestyle='--', alpha=0.8,
            )
            # Thick horizontal boundary lines at top and bottom of each interval
            ax.plot([-0.05, 1.05], [y_top_iv, y_top_iv], color='black', linewidth=1.5, solid_capstyle='butt')
            ax.plot([-0.05, 1.05], [y_bot_iv, y_bot_iv], color='black', linewidth=1.5, solid_capstyle='butt')

        # Thick black line at the ground surface (z=0 for this well)
        y_surface = elev if use_elevation else 0
        ax.plot([-0.05, 1.05], [y_surface, y_surface],
                color='black', linewidth=3.0, solid_capstyle='butt')

        bh_name = bh.get('name', '')
        x_coord  = bh.get('X', '')
        y_coord  = bh.get('Y', '')
        if x_coord and y_coord:
            if use_elevation:
                subtitle = f'X={x_coord:.0f}\nY={y_coord:.0f}\nElev={elev:.1f} m'
            else:
                subtitle = f'X={x_coord:.0f}\nY={y_coord:.0f}'
        else:
            subtitle = ''
        ax.set_title(f'{bh_name}\n{subtitle}', fontsize=fs_sub)
        ax.set_xlim(-0.05, 1.05)
        if use_elevation:
            ax.set_ylim(y_min_global, y_max_global)   # high elevation at top
        else:
            ax.set_ylim(y_max_global, y_min_global)   # depth increases downward
        ax.set_xticks([])
        ax.set_xlabel('')
        ax.tick_params(axis='y', labelsize=fs_tick)

    axes[0].set_ylabel('Elevation (m a.s.l.)' if use_elevation else 'Depth (m)',
                       **fs_ylabel)

    # --- shared legend ---
    patches = [
        mpatches.Patch(color=color_map.get(int(cid), (0.7, 0.7, 0.7)),
                       label=label_map.get(int(cid), str(cid)))
        for cid in legend_classes
    ]
    if n_wells == 1:
        fig.legend(handles=patches, loc='center left',
                   fontsize=fs_legend, frameon=True,
                   bbox_to_anchor=(1.0, 0.5))
    else:
        fig.legend(handles=patches, loc='lower center',
                   ncol=min(len(patches), 6),
                   fontsize=fs_legend, frameon=True,
                   bbox_to_anchor=(0.5, 0.0))

    if title:
        fig.suptitle(title, fontsize=fs_suptitle, y=1.01)

    plt.tight_layout(rect=[0, 0.06, 1, 1])

    if hardcopy:
        out = f'{fname}.png'
        plt.savefig(out, dpi=150, bbox_inches='tight')
        if showInfo >= 0:
            print(f'plot_boreholes: saved {out}')

    return fig


def plot_voronoi_cells(AREA, P=None, ax=None, cmap='hot_r', vmin=None, vmax=None,
                       show_edge_affected=True, show_boundary=True, hardcopy=False):
    """Plot the Voronoi cells of a region returned by :func:`find_coherent_area`.

    Every cell in ``AREA['cells']`` is drawn as a polygon. Cells that failed
    the edge filter (``AREA['good'] == False``) are hatched grey. If ``P``
    (one value per sounding, same length as ``AREA['cells']``) is given, the
    kept cells are filled and colour-mapped by ``P``; otherwise they are
    drawn unfilled, just the cell boundaries (the Voronoi tessellation).

    Parameters
    ----------
    AREA : dict
        Output of :func:`find_coherent_area` (or any dict with the same
        ``cells`` / ``good`` / ``boundary`` keys).
    P : ndarray (N,), optional
        Per-sounding value to colour the kept cells by (e.g. ``P_raw``).
    ax : matplotlib Axes, optional
        Draw into this axes instead of a new figure.
    cmap, vmin, vmax : colour-mapping of `P` (ignored if `P` is None).
    show_edge_affected : bool
        Draw the dropped (edge-affected) cells, hatched grey.
    show_boundary : bool
        Draw the concave survey outline (``AREA['boundary']``).
    hardcopy : bool or str
        Save the figure as PNG (``True`` -> ``'voronoi_cells.png'``, or a
        given file name).

    Returns
    -------
    fig, ax, mappable
        The figure/axes, and the coloured `PatchCollection` to pass to
        ``fig.colorbar(mappable, ...)`` (``None`` if `P` was not given).
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 8))
    else:
        fig = ax.figure

    def _patches(idx):
        patches, keep = [], []
        for i in idx:
            c = AREA['cells'][i]
            if c is None or c.is_empty:
                continue
            parts = c.geoms if c.geom_type == "MultiPolygon" else [c]
            for part in parts:
                if part.geom_type == "Polygon" and not part.is_empty:
                    patches.append(MplPolygon(np.asarray(part.exterior.coords)))
                    keep.append(i)
        return patches, np.asarray(keep, dtype=int)

    good = AREA['good']
    patches_good, keep_good = _patches(np.where(good)[0])
    mappable = None
    if P is not None:
        P = np.asarray(P)
        pc_good = PatchCollection(patches_good, edgecolor='0.75', linewidths=0.15)
        pc_good.set_cmap(cmap)
        pc_good.set_array(P[keep_good])
        pc_good.set_clim(vmin, vmax)
        mappable = pc_good
    else:
        pc_good = PatchCollection(patches_good, facecolor='none', edgecolor='0.3', linewidths=0.5)
    ax.add_collection(pc_good, autolim=True)

    if show_edge_affected:
        patches_edge, _ = _patches(np.where(~good)[0])
        pc_edge = PatchCollection(patches_edge, facecolor='0.85', edgecolor='0.6',
                                  linewidths=0.15, hatch='//')
        ax.add_collection(pc_edge, autolim=True)

    if show_boundary:
        ax.plot(*AREA['boundary'].exterior.xy, color='0.5', lw=0.8, ls=':')

    ax.set_aspect('equal')
    ax.autoscale_view()

    if hardcopy:
        fname = hardcopy if isinstance(hardcopy, str) else 'voronoi_cells.png'
        fig.savefig(fname, dpi=200, bbox_inches='tight')

    return fig, ax, mappable



# ---------------------------------------------------------------------------
# 3D Voronoi volumes (pyvista)
# ---------------------------------------------------------------------------

def _voronoi_companion(f_post_h5, name, given):
    """Path of the DATA / PRIOR file a POST file names in attribute ``name``, unless ``given``.

    A relative name is tried as given (the current directory) and then next to the POST file.
    """
    if given is not None:
        return given
    with h5py.File(f_post_h5, 'r') as f:
        value = f.attrs[name]
    value = value.decode() if isinstance(value, bytes) else str(value)
    if not os.path.isabs(value) and not os.path.isfile(value):
        beside = os.path.join(os.path.dirname(os.path.abspath(f_post_h5)), value)
        if os.path.isfile(beside):
            return beside
    return value


def _voronoi_cmap_rgb(cmap, n=256):
    """An (n, 3) float array of RGB colours of a matplotlib colormap (name or object)."""
    cm = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    return np.asarray(cm(np.linspace(0, 1, n)))[:, :3]


def post_to_voronoi_columns(f_post_h5, ii=None, im=1, key=None, r_max=150, iz_step=1, z_max=None,
                            log=None, f_data_h5=None, f_prior_h5=None):
    """
    Posterior statistic ``/M{im}/{key}`` of a POST file on Voronoi columns: the compact form of
    :func:`post_to_voronoi_grid`.

    Each sounding gets the 2D Voronoi cell of its location (shapely), clipped to a square of half-width
    ``r_max`` around the sounding, so a cell is the area closest to that sounding (nearest-neighbour
    interpolation in the horizontal). The column below the cell starts at the surface elevation of the
    sounding and follows the depth grid of the prior (attribute ``x`` of ``/M{im}`` in the PRIOR file),
    so the model follows the terrain.

    Parameters
    ----------
    f_post_h5 : str
        POST file (attributes ``f5_data`` and ``f5_prior`` name the DATA and PRIOR files; a relative
        name is also looked for next to the POST file).
    ii : array_like of int, optional
        Soundings to use (default all), e.g. ``np.arange(N)[::5]`` for every 5th sounding.
        Soundings that are NaN in all layers are left out. Of soundings at identical X, Y only the
        first one in ``ii`` (that is not all NaN) gets a column.
    im : int, optional
        Model number (default 1).
    key : str, optional
        Posterior statistic, e.g. 'Median', 'Mean', 'HarmonicMean', 'Std', 'Mode', 'Entropy'.
        Default: 'Median' when it exists, else 'Mode'.
    r_max : float, optional
        Maximum half-width [m] of a Voronoi cell (default 150).
    iz_step : int, optional
        Use every ``iz_step``'th depth cell (default 1, all). The value of a thicker cell is the value at
        its top.
    z_max : float, optional
        Maximum depth [m] (default: the full depth of the prior).
    log : bool, optional
        The values are shown on a log10 scale. Default: True for a continuous model and a positive
        statistic other than Std, LogStd, Entropy and KL.
    f_data_h5, f_prior_h5 : str, optional
        DATA / PRIOR files, overriding the attributes of the POST file.

    Returns
    -------
    columns : dict
        - 'sounding' : (Nc,) int, index of each column's sounding in the DATA file
        - 'xy' : (Nc, 2) float, sounding location (UTM)
        - 'elevation' : (Nc,) float, surface elevation of the sounding
        - 'poly_xy' : (Nv, 2) float, vertices of all Voronoi cells, counter-clockwise seen from above
        - 'poly_offset' : (Nc + 1,) int, the vertices of column ``c`` are ``poly_xy[poly_offset[c]:poly_offset[c+1]]``
        - 'z' : (nz + 1,) float, depth [m] of the top of each layer and of the bottom of the last one
          (as thick as the one above it)
        - 'iz' : (nz,) int, the depth index in the prior of each layer
        - 'values' : (Nc, nz) float, the statistic; NaN where not inverted or below the DOI
        - 'key', 'im', 'log', 'is_discrete'
        - 'clim' : [min, max] colour limits in value units (the prior's for statistics in model units)
        - 'cmap_rgb' : (256, 3) float colours of the colormap
        - 'n_duplicate' : int, number of selected soundings left out because another one has the same X, Y

    Examples
    --------
    >>> col = ig.post_to_voronoi_columns('POST.h5', ii=np.arange(N)[::5], iz_step=2)
    >>> grid = ig.voronoi_columns_to_grid(col)
    """
    import shapely

    f_data_h5 = _voronoi_companion(f_post_h5, 'f5_data', f_data_h5)
    f_prior_h5 = _voronoi_companion(f_post_h5, 'f5_prior', f_prior_h5)
    with h5py.File(f_post_h5, 'r') as f:
        if key is None:
            key = 'Median' if f'/M{im}/Median' in f else 'Mode'
        M = f[f'/M{im}/{key}'][:]
    if M.ndim > 2:
        raise ValueError(f'post_to_voronoi_columns: /M{im}/{key} has more than one value per layer '
                         f'(shape {M.shape}) and cannot be shown')
    with h5py.File(f_prior_h5, 'r') as f:
        z = _model_depth(f, f'/M{im}')
        is_discrete = bool(f[f'/M{im}'].attrs.get('is_discrete', 0))
    with h5py.File(f_data_h5, 'r') as f:
        X = f['/UTMX'][:].flatten().astype(float)
        Y = f['/UTMY'][:].flatten().astype(float)
        ELEVATION = f['/ELEVATION'][:].flatten().astype(float)
    M = np.asarray(M, dtype=float).reshape(len(X), -1)
    ii = np.arange(len(X)) if ii is None else np.asarray(ii, dtype=int).flatten()
    if len(ii) == 0:
        raise ValueError('post_to_voronoi_columns: no soundings selected (ii is empty)')

    # Layers: tops z[iz]; the last one as thick as the one above it
    nz_all = min(len(z), M.shape[1])
    n_use = nz_all if z_max is None else max(1, int(np.searchsorted(z[:nz_all], z_max, side='right')))
    iz = np.arange(0, n_use, max(1, int(iz_step)))
    if len(iz) > 1:
        dz_last = z[iz[-1]] - z[iz[-2]]
    else:
        dz_last = z[1] - z[0] if len(z) > 1 else 1.0
    z_lev = np.r_[z[iz], z[iz[-1]] + dz_last]

    # Soundings with a value in at least one layer; one column per location: of soundings with
    # identical X, Y (e.g. repeated soundings) only the first in ii is kept
    values = M[ii][:, iz]
    finite = np.isfinite(values).any(axis=1)
    if not finite.any():
        raise ValueError(f'post_to_voronoi_columns: /M{im}/{key} is NaN for all selected soundings')
    ii, values = ii[finite], values[finite]
    _, first_at = np.unique(np.c_[X[ii], Y[ii]], axis=0, return_index=True)
    first_at = np.sort(first_at)
    n_duplicate = len(ii) - len(first_at)
    ii, values = ii[first_at], values[first_at]

    # 2D Voronoi cells, clipped to a square around each sounding, counter-clockwise
    xy = np.c_[X[ii], Y[ii]]
    boxes = shapely.box(xy[:, 0] - r_max, xy[:, 1] - r_max, xy[:, 0] + r_max, xy[:, 1] + r_max)
    if len(ii) > 1:
        vor = shapely.get_parts(shapely.voronoi_polygons(shapely.MultiPoint(xy), ordered=True))
        if len(vor) != len(ii):
            raise ValueError('post_to_voronoi_columns: could not build one Voronoi cell per sounding')
        cells2d = shapely.intersection(vor, boxes)
    else:
        cells2d = boxes
    cells2d = shapely.orient_polygons(cells2d, exterior_cw=False)
    nv = shapely.get_num_coordinates(cells2d) - 1  # the ring repeats its first vertex

    keep = nv >= 3
    if not keep.any():
        raise ValueError('post_to_voronoi_columns: no Voronoi cell with an area')
    ring = shapely.get_coordinates(shapely.get_exterior_ring(cells2d[keep]))
    nk = nv[keep]
    first = np.r_[0, np.cumsum(nk + 1)[:-1]]               # each ring repeats its first vertex: drop it
    take = np.concatenate([f + np.arange(n) for f, n in zip(first, nk)])
    v = values[keep][np.isfinite(values[keep])]

    if log is None:
        log = (not is_discrete) and key not in ('Std', 'LogStd', 'Entropy', 'KL') and bool(np.all(v > 0))
    elif log and np.any(v <= 0):
        raise ValueError(f'post_to_voronoi_columns: log=True, but /M{im}/{key} has values <= 0')

    # Colour scale: the prior's for statistics in model units, else the value range
    if key == 'KL':
        clim = _kl_clim(M)
        cmap = get_colormap_and_limits('entropy')[0]
    elif key in ('Std', 'LogStd', 'Entropy'):
        clim = [float(np.min(v)), float(np.max(v))]
        cmap = 'gray_r' if key == 'Entropy' else 'viridis'
    else:
        clim, cmap = h5_get_clim_cmap(f_prior_h5, f'/M{im}')
        clim = [float(c) for c in np.asarray(clim).flatten()[:2]]
    if clim[1] <= clim[0]:
        clim = [clim[0] / 2, clim[0] * 2] if log else [clim[0] - 0.5, clim[0] + 0.5]

    return {
        'sounding': ii[keep].astype(np.int64),
        'xy': xy[keep],
        'elevation': ELEVATION[ii[keep]],
        'poly_xy': ring[take],
        'poly_offset': np.r_[0, np.cumsum(nk)].astype(np.int64),
        'z': z_lev,
        'iz': iz.astype(np.int64),
        'values': values[keep],
        'key': str(key),
        'im': int(im),
        'log': bool(log),
        'is_discrete': is_discrete,
        'clim': clim,
        'cmap_rgb': _voronoi_cmap_rgb(cmap),
        'n_duplicate': int(n_duplicate),
    }


@functools.lru_cache(maxsize=None)
def _vtk_wedge_top_ccw():
    """
    True when a VTK wedge whose first (top) triangle is counter-clockwise seen from above has a positive
    volume in the installed VTK.

    Recent VTK (e.g. 9.6) follows the documented convention (the normal of the first triangle points away
    from the second one); older versions computed wedge volumes with the opposite orientation.
    """
    import pyvista as pv
    top = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
    pts = np.vstack([top, top - [0., 0., 1.]])
    cell = pv.UnstructuredGrid({pv.CellType.WEDGE: np.array([[0, 1, 2, 3, 4, 5]])}, pts)
    vol = cell.compute_cell_sizes(length=False, area=False, volume=True).cell_data['Volume'][0]
    return bool(vol > 0)


def voronoi_columns_to_grid(columns):
    """
    3D grid (pyvista.UnstructuredGrid of VTK wedges) of Voronoi columns from :func:`post_to_voronoi_columns`.

    Each layer of a column is a prism, built from wedges fanned from the sounding location, oriented so
    that each wedge has a positive volume. Layers with a NaN value are left out.

    Returns
    -------
    grid : pyvista.UnstructuredGrid
        Cell data ``value``, ``log10_value`` (when ``columns['log']``), ``sounding`` (index in the DATA
        file) and ``iz`` (depth index in the prior); field data ``key``, ``im``, ``clim`` (value units),
        ``log`` (0/1) and ``cmap_rgb``. Save it with ``grid.save('model.vtu')`` to open in ParaView.
    """
    import pyvista as pv

    xy, elev, z_lev = columns['xy'], columns['elevation'], columns['z']
    off, poly, vals = columns['poly_offset'], columns['poly_xy'], columns['values']
    sid, iz = columns['sounding'], columns['iz']
    nz = len(iz)
    nv = np.diff(off)
    top_ccw = _vtk_wedge_top_ccw()

    points, wedges, values, sounding, depth = [], [], [], [], []
    n_points = 0
    for n in np.unique(nv):
        g = np.where(nv == n)[0]
        m = len(g)
        V = poly[off[g][:, None] + np.arange(n)]            # (m, n, 2)
        P2 = np.concatenate([xy[g, None, :], V], axis=1)    # (m, n+1, 2): centre, vertices
        P3 = np.empty((m, nz + 1, n + 1, 3))
        P3[..., :2] = P2[:, None]
        P3[..., 2] = elev[g, None, None] - z_lev[None, :, None]
        pid = n_points + np.arange(P3[..., 0].size).reshape(m, nz + 1, n + 1)
        j1 = 1 + np.arange(n)
        j2 = 1 + (np.arange(n) + 1) % n
        # The top triangle comes first; its winding (seen from above) depends on the VTK wedge
        # convention of the installed VTK, so that each cell has a positive volume
        if not top_ccw:
            j1, j2 = j2, j1
        w = np.stack([pid[:, :-1, 0, None].repeat(n, -1), pid[:, :-1][..., j1], pid[:, :-1][..., j2],
                      pid[:, 1:, 0, None].repeat(n, -1), pid[:, 1:][..., j1], pid[:, 1:][..., j2]],
                     axis=-1)  # (m, nz, n, 6)
        points.append(P3.reshape(-1, 3))
        wedges.append(w.reshape(-1, 6))
        values.append(np.repeat(vals[g], n, axis=1).reshape(-1))
        sounding.append(np.repeat(sid[g], nz * n))
        depth.append(np.tile(np.repeat(iz, n), m))
        n_points += P3[..., 0].size

    wedges, values = np.concatenate(wedges), np.concatenate(values)
    sounding, depth = np.concatenate(sounding), np.concatenate(depth)
    ok = np.isfinite(values)
    grid = pv.UnstructuredGrid({pv.CellType.WEDGE: wedges[ok]}, np.concatenate(points))
    grid.cell_data['value'] = values[ok]
    if columns['log']:
        grid.cell_data['log10_value'] = np.log10(values[ok])
    grid.cell_data['sounding'] = sounding[ok].astype(np.int64)
    grid.cell_data['iz'] = depth[ok].astype(np.int64)
    grid = grid.clean()
    grid.field_data['key'] = [str(columns['key'])]
    grid.field_data['im'] = np.array([int(columns['im'])])
    grid.field_data['clim'] = np.array(columns['clim'], dtype=float)
    grid.field_data['log'] = np.array([int(bool(columns['log']))])
    grid.field_data['cmap_rgb'] = np.asarray(columns['cmap_rgb'], dtype=float)
    return grid


def post_to_voronoi_grid(f_post_h5, ii=None, im=1, key=None, r_max=150, iz_step=1, z_max=None,
                         log=None, f_data_h5=None, f_prior_h5=None):
    """
    Posterior statistic ``/M{im}/{key}`` of a POST file on 3D Voronoi prisms (a pyvista.UnstructuredGrid).

    Each sounding gets the 2D Voronoi cell of its location, clipped to a square of half-width ``r_max``
    around the sounding (nearest-neighbour interpolation in the horizontal), extruded below the surface
    elevation of the sounding along the depth grid of the prior. Each prism is built from VTK wedges
    fanned from the sounding location. Cells with a NaN value (not inverted, below the depth of
    investigation) are left out. Same as ``voronoi_columns_to_grid(post_to_voronoi_columns(...))``; the
    parameters are those of :func:`post_to_voronoi_columns`.

    Returns
    -------
    grid : pyvista.UnstructuredGrid
        Wedge cells with cell data ``value``, ``log10_value`` (when ``log``), ``sounding`` (index in the
        DATA file) and ``iz`` (depth index in the prior), and field data ``key``, ``im``, ``clim``
        (in value units), ``log`` (0/1) and ``cmap_rgb`` ((256, 3) colours). Save it with
        ``grid.save('model.vtu')`` to open in ParaView.

    Examples
    --------
    >>> grid = ig.post_to_voronoi_grid('POST.h5', ii=np.arange(N)[::5], iz_step=2)
    >>> ig.plot_voronoi_3d(grid, threshold=[1, 30])
    >>> ig.plot_voronoi_slices(grid, z=[300])
    """
    return voronoi_columns_to_grid(post_to_voronoi_columns(
        f_post_h5, ii=ii, im=im, key=key, r_max=r_max, iz_step=iz_step, z_max=z_max, log=log,
        f_data_h5=f_data_h5, f_prior_h5=f_prior_h5))


def _voronoi_style(grid, cmap, clim, scalars):
    """Scalars name, colormap, colour limits (in scalar units) and colour-bar title of a Voronoi grid."""
    from matplotlib.colors import ListedColormap
    log = 'log10_value' in grid.cell_data
    if scalars is None:
        scalars = 'log10_value' if log else 'value'
    if cmap is None:
        cmap = ListedColormap(np.asarray(grid.field_data['cmap_rgb'])) if 'cmap_rgb' in grid.field_data else 'jet'
    if clim is None:
        clim = np.asarray(grid.field_data['clim']) if 'clim' in grid.field_data else grid.get_data_range('value')
    clim = np.asarray(clim, dtype=float)
    key = str(grid.field_data['key'][0]) if 'key' in grid.field_data else 'value'
    if scalars == 'log10_value':
        clim = np.log10(clim)
        title = f'log10 {key}'
    else:
        title = key
    return scalars, cmap, clim, title


def plot_voronoi_3d(grid, cmap=None, clim=None, threshold=None, opacity_out=0.05, z_scale=10,
                    scalars=None, title='', sliders=True, plotter=None, show=True, notebook=False):
    """
    Interactive 3D plot of a grid from :func:`post_to_voronoi_grid`, thresholded with transparency.

    Cells with a value within ``threshold`` are drawn opaque, the others with opacity ``opacity_out``
    (0 hides them). Both can be changed with sliders. The vertical axis is exaggerated by ``z_scale``.

    Parameters
    ----------
    grid : pyvista.UnstructuredGrid
        From :func:`post_to_voronoi_grid`.
    cmap, clim : optional
        Colormap and colour limits in value units (default: those stored in the grid).
    threshold : [min, max], optional
        Value range drawn opaque, in value units (default ``clim``).
    opacity_out : float, optional
        Opacity of the cells outside ``threshold`` (default 0.05).
    z_scale : float, optional
        Vertical exaggeration (default 10).
    scalars : str, optional
        Cell data to show (default 'log10_value' when stored, else 'value').
    title : str, optional
    sliders : bool, optional
        Add sliders for the threshold and the opacity (default True).
    plotter : pyvista.Plotter, optional
        Plot into this plotter, e.g. a ``pyvistaqt.BackgroundPlotter``; it is not shown.
    show : bool, optional
        Show a new plotter (default True). notebook=True renders in a notebook with trame.

    Returns
    -------
    pyvista.Plotter
    """
    import pyvista as pv
    scalars, cmap, clim_s, cbar_title = _voronoi_style(grid, cmap, clim, scalars)
    to_s = np.log10 if scalars == 'log10_value' else (lambda a: np.asarray(a, dtype=float))
    lo, hi = to_s(threshold) if threshold is not None else clim_s
    state = {'lo': float(lo), 'hi': float(hi), 'opacity_out': float(opacity_out)}
    mesh_kw = dict(scalars=scalars, cmap=cmap, clim=clim_s, scalar_bar_args={'title': cbar_title})

    own = plotter is None
    pl = pv.Plotter(notebook=notebook) if own else plotter
    pl.enable_depth_peeling()
    pl.set_scale(zscale=z_scale)

    def add_or_remove(mesh, name, **kw):
        if mesh is not None and mesh.n_cells > 0:
            pl.add_mesh(mesh, name=name, **mesh_kw, **kw)
        else:
            pl.remove_actor(name)

    def update(*_):
        rng = sorted([state['lo'], state['hi']])
        add_or_remove(grid.threshold(rng, scalars=scalars), 'opaque')
        outside = (grid.threshold(rng, scalars=scalars, invert=True)
                   if state['opacity_out'] > 0 else None)
        add_or_remove(outside, 'transparent', opacity=state['opacity_out'], show_scalar_bar=False)

    if sliders:
        def slider(name, rng, label, y):
            def cb(value):
                state[name] = value
                update()
            pl.add_slider_widget(cb, rng, value=state[name], title=label, style='modern',
                                 pointa=(0.02, y), pointb=(0.3, y), interaction_event='end')
        slider('lo', clim_s, f'{cbar_title} min (opaque)', 0.9)
        slider('hi', clim_s, f'{cbar_title} max (opaque)', 0.77)
        slider('opacity_out', [0, 1], 'Opacity outside range', 0.64)
    update()
    pl.add_text(f'{title} (vertical exaggeration {z_scale}x)', position='upper_right', font_size=9)
    pl.show_grid(xtitle='X [m]', ytitle='Y [m]', ztitle='Elevation [m]')
    if own and show:
        pl.show(jupyter_backend='trame' if notebook else None)
    return pl


def plot_voronoi_slices(grid, cmap=None, clim=None, x=None, y=None, z=None, z_scale=10, scalars=None,
                        title='', interactive=False, normal='x', plotter=None, show=True,
                        screenshot=None, notebook=False):
    """
    Slices through a grid from :func:`post_to_voronoi_grid`.

    ``grid.slice`` cuts the Voronoi prisms with a plane, giving a polygon mesh with the values of the cut
    cells.

    Parameters
    ----------
    grid : pyvista.UnstructuredGrid
        From :func:`post_to_voronoi_grid`.
    cmap, clim : optional
        Colormap and colour limits in value units (default: those stored in the grid).
    x, y : float or list, optional
        Eastings / northings [m] of vertical slices.
    z : float or list, optional
        Elevations [m] of horizontal slices. All None: one slice of each through the centre of the grid.
    z_scale : float, optional
        Vertical exaggeration (default 10).
    interactive : bool, optional
        Show one slice, initially with normal ``normal``, that can be moved with the mouse. The widget
        does not work in a scaled view, so the elevations of the model are multiplied by ``z_scale``.
    scalars : str, optional
        Name of the cell values to show (default: the active values of the grid).
    title : str, optional
        Title of the colour bar.
    notebook : bool, optional
        Passed to ``pyvista.Plotter`` (default False).
    plotter : pyvista.Plotter, optional
        Plot into this plotter, e.g. a ``pyvistaqt.BackgroundPlotter``; it is not shown.
    show : bool, optional
        Show a new plotter (default True). screenshot: save the view as PNG when closed.

    Returns
    -------
    pyvista.Plotter
    """
    import pyvista as pv
    scalars, cmap, clim_s, cbar_title = _voronoi_style(grid, cmap, clim, scalars)
    mesh_kw = dict(scalars=scalars, cmap=cmap, clim=clim_s, scalar_bar_args={'title': cbar_title})
    own = plotter is None
    pl = pv.Plotter(notebook=notebook) if own else plotter

    if interactive:
        grid_s = grid.scale([1, 1, z_scale], inplace=False)
        pl.add_mesh(grid_s.outline(), color='k')
        pl.add_mesh_slice(grid_s, normal=normal, **mesh_kw)
        ztitle = f'Elevation x {z_scale} [m]'
    else:
        c = grid.center
        if x is None and y is None and z is None:
            x, y, z = [c[0]], [c[1]], [c[2]]
        planes = ([('x', (v, c[1], c[2])) for v in np.atleast_1d(x if x is not None else [])] +
                  [('y', (c[0], v, c[2])) for v in np.atleast_1d(y if y is not None else [])] +
                  [('z', (c[0], c[1], v)) for v in np.atleast_1d(z if z is not None else [])])
        pl.set_scale(zscale=z_scale)
        pl.add_mesh(grid.outline(), color='k')
        shown = 0
        for nrm, origin in planes:
            sl = grid.slice(normal=nrm, origin=origin)
            if sl.n_cells == 0:
                print(f'Slice {nrm}={origin["xyz".index(nrm)]:.0f} m is outside the model')
                continue
            pl.add_mesh(sl, show_scalar_bar=(shown == 0), **mesh_kw)
            shown += 1
        ztitle = 'Elevation [m]'

    pl.add_text(f'{title} (vertical exaggeration {z_scale}x)', position='upper_right', font_size=9)
    pl.show_grid(xtitle='X [m]', ytitle='Y [m]', ztitle=ztitle)
    if own and show:
        pl.show(jupyter_backend='trame' if notebook else None, screenshot=screenshot)
    return pl

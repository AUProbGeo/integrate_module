"""
INTEGRATE I/O Module - Data Input/Output and File Management

This module provides comprehensive input/output functionality for the INTEGRATE
geophysical data integration package. It handles reading and writing of HDF5 files,
data format conversions, and management of prior/posterior data structures.

Key Features:
    - HDF5 file I/O for prior models, data, and posterior results
    - Support for multiple geophysical data formats (GEX, STM, USF)
    - Automatic data validation and format checking
    - File conversion utilities between different formats
    - Data merging and aggregation functions
    - Checksum verification and file integrity checks

Main Functions:
    - load_*(): Functions for loading prior models, data, and results
    - save_*(): Functions for saving prior models and data arrays
    - read_*(): File format readers (GEX, USF, etc.)
    - write_*(): File format writers and converters
    - merge_*(): Data and posterior merging utilities

File Format Support:
    - HDF5: Primary data storage format
    - GEX: Geometry and survey configuration files
    - STM: System transfer function files
    - USF: Field measurement files
    - CSV: Export format for GIS integration

Author: Thomas Mejer Hansen
Email: tmeha@geo.au.dk
"""

import os
import numpy as np
import h5py
import re
from typing import Dict, List, Union, Any

# Global default storage settings for HDF5 datasets.
# Precedence for every writer: explicit argument > environment variable > these defaults.
# The defaults can be changed module-wide, e.g. ig.integrate_io.DEFAULT_FLOAT_BITS = 16
DEFAULT_COMPRESSION = 'gzip'
DEFAULT_COMPRESSION_OPTS = 1  # gzip level 1: optimal balance (78% faster than level 9, only 2% larger files)
DEFAULT_FLOAT_BITS = 32       # maximum floating point precision stored (16, 32 or 64)

# Environment variables that override the defaults above, e.g.
#   export INTEGRATE_H5_COMPRESSION=gzip   (gzip | lzf | none)
#   export INTEGRATE_H5_COMPRESSION_OPTS=9 (gzip level 0-9)
#   export INTEGRATE_H5_FLOAT_BITS=16      (16 | 32 | 64)
ENV_COMPRESSION = 'INTEGRATE_H5_COMPRESSION'
ENV_COMPRESSION_OPTS = 'INTEGRATE_H5_COMPRESSION_OPTS'
ENV_FLOAT_BITS = 'INTEGRATE_H5_FLOAT_BITS'

# Datasets (last path component) whose floating point precision is never reduced:
# map coordinates (float32 resolves UTM northings to ~0.5 m only), and the small
# per-sounding POST diagnostics (EV is used to compare priors)
HDF5_KEEP_PRECISION = ('UTMX', 'UTMY', 'ELEVATION', 'LINE',
                       'T', 'T_all', 'EV', 'EV_all', 'EV_post', 'EV_post_mean',
                       'CHI2', 'CHI2_all')

_FLOAT16_MAX = float(np.finfo(np.float16).max)    # 65504
_FLOAT16_TINY = float(np.finfo(np.float16).tiny)  # 6.1e-05, smallest normal float16


def get_hdf5_settings(compression=None, compression_opts=None, float_bits=None):
    """
    Resolve the HDF5 compression and floating point precision to use.

    Every HDF5 writer in INTEGRATE calls this function, so the storage of all
    PRIOR, PRIOR_DATA, POST and DATA files can be controlled in one place.
    Each setting is taken from, in order of precedence:

    1. the explicit argument (if not None),
    2. an environment variable (``INTEGRATE_H5_COMPRESSION``,
       ``INTEGRATE_H5_COMPRESSION_OPTS``, ``INTEGRATE_H5_FLOAT_BITS``),
    3. the module defaults ``DEFAULT_COMPRESSION`` (``'gzip'``),
       ``DEFAULT_COMPRESSION_OPTS`` (``1``) and ``DEFAULT_FLOAT_BITS`` (``32``).

    Parameters
    ----------
    compression : str, bool or None, optional
        ``'gzip'``, ``'lzf'``, or ``'none'``/``False`` for no compression.
    compression_opts : int or None, optional
        gzip level 0-9 (9 = strongest and slowest). Ignored unless gzip.
    float_bits : int or None, optional
        Maximum precision of stored floating point arrays: 16, 32 or 64.
        Floating point arrays are never stored with more bits than they have.

    Returns
    -------
    compression : str or None
    compression_opts : int or None
    float_bits : int

    Examples
    --------
    >>> import os
    >>> os.environ['INTEGRATE_H5_COMPRESSION_OPTS'] = '9'   # strongest gzip everywhere
    >>> ig.get_hdf5_settings()
    ('gzip', 9, 32)
    """
    if compression is None:
        compression = os.environ.get(ENV_COMPRESSION, '').strip() or DEFAULT_COMPRESSION
    if compression is False or (isinstance(compression, str)
                                and compression.strip().lower() in ('none', 'false', 'off', '0')):
        compression = None
    if compression is not None:
        compression = str(compression).strip().lower()
        if compression not in ('gzip', 'lzf'):
            raise ValueError("compression must be 'gzip', 'lzf' or None, got %r" % compression)

    if compression == 'gzip':
        if compression_opts is None:
            env_opts = os.environ.get(ENV_COMPRESSION_OPTS, '').strip()
            compression_opts = int(env_opts) if env_opts else DEFAULT_COMPRESSION_OPTS
        compression_opts = int(compression_opts)
        if not 0 <= compression_opts <= 9:
            raise ValueError('gzip compression_opts must be 0-9, got %d' % compression_opts)
    else:
        compression_opts = None

    if float_bits is None:
        env_bits = os.environ.get(ENV_FLOAT_BITS, '').strip()
        float_bits = int(env_bits) if env_bits else DEFAULT_FLOAT_BITS
    float_bits = int(float_bits)
    if float_bits not in (16, 32, 64):
        raise ValueError('float_bits must be 16, 32 or 64, got %d' % float_bits)

    return compression, compression_opts, float_bits


def _h5_stats(a):
    """Value range of an array, as needed by _h5_storage_dtype.

    Returns (vmin, vmax, min_abs_nonzero) over the finite values, or Nones.
    """
    a = np.asarray(a)
    if a.size == 0 or a.dtype.kind not in 'fiu':
        return None, None, None
    if a.dtype.kind == 'f':
        a = a[np.isfinite(a)]
        if a.size == 0:
            return None, None, None
        nz = np.abs(a[a != 0])
        return float(a.min()), float(a.max()), (float(nz.min()) if nz.size else None)
    return int(a.min()), int(a.max()), None


def _h5_merge_stats(s1, s2):
    """Combine two _h5_stats results (for reading a dataset block by block)."""
    def pick(x, y, fun):
        if x is None:
            return y
        if y is None:
            return x
        return fun(x, y)
    return (pick(s1[0], s2[0], min), pick(s1[1], s2[1], max), pick(s1[2], s2[2], min))


def _h5_needs_stats(dtype, float_bits):
    """True if _h5_storage_dtype needs the value range to decide (float16 or int64)."""
    dtype = np.dtype(dtype)
    return ((dtype.kind == 'f' and float_bits == 16 and dtype.itemsize > 2)
            or (dtype.kind in 'iu' and dtype.itemsize > 4))


def _h5_storage_dtype(dtype, float_bits, stats=None, name=''):
    """
    Choose the dtype an array is stored with.

    - Floating point: ``min(current bits, float_bits)``; never upcast. float16
      is only used when all finite values fit in its range (``stats`` given,
      ``|x| <= 65504`` and nonzero ``|x| >= 6.1e-5``); otherwise float32 is
      used and a warning is printed.
    - Integers wider than 32 bit are stored as (u)int32 when ``stats`` shows
      that the values fit (lossless).
    - Anything else is unchanged.
    """
    dtype = np.dtype(dtype)
    if dtype.kind == 'f':
        bits = min(dtype.itemsize * 8, float_bits)
        if bits == 16:
            vmin, vmax, min_abs = stats if stats is not None else (None, None, None)
            fits = (stats is not None
                    and (vmin is None or max(abs(vmin), abs(vmax)) <= _FLOAT16_MAX)
                    and (min_abs is None or min_abs >= _FLOAT16_TINY))
            if not fits:
                if stats is not None:
                    print("WARNING: '%s' does not fit in float16 (range [%g, %g], smallest |x|=%g); using float32"
                          % (name, vmin, vmax, min_abs if min_abs is not None else 0))
                bits = min(dtype.itemsize * 8, 32)
        return np.dtype('f%d' % (bits // 8))
    if dtype.kind in 'iu' and dtype.itemsize > 4 and stats is not None:
        vmin, vmax, _ = stats
        target = np.dtype('i4' if dtype.kind == 'i' else 'u4')
        info = np.iinfo(target)
        if vmin is None or (vmin >= info.min and vmax <= info.max):
            return target
    return dtype


def _h5_filter_kwargs(shape, dtype, compression, compression_opts):
    """create_dataset() keyword arguments for compression.

    Only numeric/boolean arrays with at least one element are compressed
    (scalars cannot be chunked). The HDF5 shuffle filter is not used: on
    layered prior models it made gzip files ~25% larger.
    """
    dtype = np.dtype(dtype)
    if compression is None or len(shape) == 0 or int(np.prod(shape)) == 0 or dtype.kind not in 'fiub':
        return {}
    kw = {'compression': compression}
    if compression_opts is not None:
        kw['compression_opts'] = compression_opts
    return kw


def write_hdf5_dataset(f, key, data, compression=None, compression_opts=None,
                       float_bits=None, replace=True):
    """
    Write an array to an open HDF5 file with INTEGRATE's storage settings.

    This is the single place where INTEGRATE decides how arrays are stored:
    floating point arrays are cast to at most ``float_bits`` bits, wide integer
    arrays are stored as 32 bit when lossless, and the dataset is compressed.
    Settings default to :func:`get_hdf5_settings` (arguments > environment
    variables > module defaults). Datasets named in ``HDF5_KEEP_PRECISION``
    (coordinates UTMX/UTMY/..., and POST diagnostics T/EV/CHI2) keep their
    floating point precision.

    Parameters
    ----------
    f : h5py.File or h5py.Group
        Open, writable HDF5 file or group.
    key : str
        Dataset name.
    data : array_like
        Data to write.
    compression, compression_opts, float_bits : optional
        See :func:`get_hdf5_settings`.
    replace : bool, optional
        If the dataset exists: overwrite it (default). An existing dataset of
        the same shape and storage dtype is written in place, so repeated
        writes do not grow the file. If False, a ValueError is raised.

    Returns
    -------
    h5py.Dataset
        The written dataset.
    """
    compression, compression_opts, float_bits = get_hdf5_settings(
        compression, compression_opts, float_bits)
    if key.split('/')[-1] in HDF5_KEEP_PRECISION:
        float_bits = 64
    data = np.asarray(data)
    if data.dtype.kind in 'fiu':
        stats = _h5_stats(data) if _h5_needs_stats(data.dtype, float_bits) else None
        dtype = _h5_storage_dtype(data.dtype, float_bits, stats, name=key)
        if dtype != data.dtype:
            data = data.astype(dtype)

    if key in f:
        if not replace:
            raise ValueError("Dataset '%s' already exists" % key)
        dset = f[key]
        if isinstance(dset, h5py.Dataset) and dset.shape == data.shape and dset.dtype == data.dtype:
            dset[...] = data
            return dset
        del f[key]

    return f.create_dataset(key, data=data,
                            **_h5_filter_kwargs(data.shape, data.dtype, compression, compression_opts))

def load_prior(f_prior_h5, N_use=0, idx = [], Randomize=False, ii=None):
    """
    Load prior model parameters and data from HDF5 file.

    Loads both model parameters and forward-modeled data from a prior HDF5 file,
    with options for sample selection, indexing, and randomization. This is a
    convenience function that combines model and data loading operations.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the HDF5 file containing prior model realizations and data.
    N_use : int, optional
        Number of samples to load. If 0, loads all available samples (default is 0).
    idx : list, optional
        Specific indices to load. If empty, uses N_use or loads all samples
        (default is []).
    Randomize : bool, optional
        Whether to randomize the order of loaded samples (default is False).
    ii : array-like, optional
        Array of indices specifying which models and data to load. If provided,
        only len(ii) models and data will be loaded from 'M1', 'M2', ... and 
        'D1', 'D2', ... datasets using these indices (default is None).

    Returns
    -------
    D : list of numpy.ndarray
        Forward-modeled data, one array per data type (D[0] is /D1, D[1] is /D2, ...).
    M : list of numpy.ndarray
        Model parameters, one array per type (M[0] is /M1, M[1] is /M2, ...).
    idx : numpy.ndarray
        Array of indices corresponding to the loaded samples.

    Notes
    -----
    This function internally calls load_prior_data() and load_prior_model()
    with consistent indexing to ensure data and model correspondence.
    Sample selection priority: ii > explicit idx > N_use > all samples.
    """
    # If ii is provided, use it as the index selection
    if ii is not None:
        ii = np.asarray(ii)
        D, idx = load_prior_data(f_prior_h5, idx=ii, Randomize=Randomize)
        M, idx = load_prior_model(f_prior_h5, idx=ii, Randomize=Randomize)
    elif len(idx)==0:
        D, idx = load_prior_data(f_prior_h5, N_use=N_use, Randomize=Randomize)
        M, idx = load_prior_model(f_prior_h5, idx=idx, Randomize=Randomize)
    else:
        D, idx = load_prior_data(f_prior_h5, idx=idx, Randomize=Randomize)
        M, idx = load_prior_model(f_prior_h5, idx=idx, Randomize=Randomize)
    return D, M, idx



def load_prior_model(f_prior_h5, im_use=[], idx=[], N_use=0, Randomize=False):
    """
    Load model parameter arrays from prior HDF5 file.

    Loads model parameter arrays (e.g., resistivity, layer thickness, geological units)
    from a prior HDF5 file with flexible model selection and sample indexing options.
    Supports loading specific model types and sample subsets.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the HDF5 file containing prior model parameter realizations.
    im_use : list of int, optional
        Model parameter indices to load (e.g., [1, 2] for M1 and M2).
        If empty, loads all available model parameters (default is []).
    idx : list or array-like, optional
        Specific sample indices to load. If empty, uses N_use and Randomize
        to determine samples (default is []).
    N_use : int, optional
        Number of samples to load. If 0, loads all available samples.
        Ignored if idx is provided (default is 0).
    Randomize : bool, optional
        Whether to randomly select samples when idx is empty.
        If False, uses sequential selection (default is False).

    Returns
    -------
    M : list of numpy.ndarray
        List of model parameter arrays, one for each requested model type.
        Each array has shape (N_samples, N_model_parameters).
    idx : numpy.ndarray
        Array of sample indices that were loaded, useful for consistent
        indexing across related datasets.

    Notes
    -----
    The function automatically detects available model parameters (M1, M2, ...)
    and loads the requested subset. Sample selection priority follows:
    explicit idx > N_use random/sequential > all samples.
    
    When idx length differs from N_use, the function uses len(idx) and
    issues a warning message.
    """
    import h5py
    import numpy as np


    with h5py.File(f_prior_h5, 'r') as f_prior:
        if len(im_use)==0:
            Nmt = sum(1 for key in f_prior.keys() if key[0]=='M')
            im_use = np.arange(1, Nmt+1)

        N = f_prior['/M1'].shape[0]
        if N_use == 0:
            N_use = N if len(idx)==0 else len(idx)
        if N_use > N:
            N_use = N

        if len(idx)==0:
            if Randomize:
                idx = np.sort(np.random.choice(N, min(N_use, N), replace=False)) if N_use < N else np.arange(N)
            else:
                idx = np.arange(N_use)
        else:
            # check if length of idx is equal to N_use
            if len(idx)!=N_use:
                print('Length of idx (%d) must be equal to N_use)=%d' % (len(idx), N_use))
                N_use = len(idx)
                print('using N_use=len(idx)=%d' % N_use)

        M = [f_prior[f'/M{id}'][:][idx] for id in im_use]
    
    
    return M, idx

def save_prior_model(f_prior_h5, M_new,
                     im=None,
                     force_replace=False,
                     delete_if_exist=False,
                     compression=None,
                     compression_opts=None,
                     float_bits=None,
                     **kwargs):
    """
    Save model parameter arrays to prior HDF5 file.

    Saves model parameter realizations (e.g., resistivity, layer thickness) to an
    HDF5 file with automatic model identifier assignment and data type optimization.
    Supports overwriting existing models and file management options.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the HDF5 file where model data will be saved.
    M_new : numpy.ndarray
        Model parameter array to save. Can be 1D or 2D; 1D arrays are
        automatically converted to column vectors.
    im : int, optional
        Model identifier for the dataset key (creates '/M{im}'). If None,
        automatically assigns the next available ID (default is None).
    force_replace : bool, optional
        Whether to overwrite existing model data with the same identifier.
        If False, raises error when key exists (default is False).
    delete_if_exist : bool, optional
        Whether to delete the entire HDF5 file before saving. Use with
        caution as this removes all existing data (default is False).
    compression : str, bool or None, optional
        Compression filter: 'gzip', 'lzf', or False/'none' for no compression.
        Default None uses :func:`get_hdf5_settings` (env var
        ``INTEGRATE_H5_COMPRESSION``, else 'gzip').
    compression_opts : int, optional
        gzip level 0-9 (9 = strongest, slowest). Default None uses env var
        ``INTEGRATE_H5_COMPRESSION_OPTS``, else 1.
    float_bits : int, optional
        Maximum floating point precision stored (16, 32 or 64). Default None
        uses env var ``INTEGRATE_H5_FLOAT_BITS``, else 32.
    **kwargs : dict
        Additional arguments:

        - showInfo : int, verbosity level (0=silent, >0=verbose)
        - name, label, unit : str, optional attributes. ``name`` is used in titles;
          ``label`` (default ``name``) and ``unit`` give axis labels 'LABEL (UNIT)'.

    Returns
    -------
    im : int
        The model identifier used for saving the data.

    Notes
    -----
    Model data is stored as HDF5 datasets with keys '/M1', '/M2', etc.
    Data type optimization is performed automatically (see
    :func:`write_hdf5_dataset`):
    - Floating-point arrays are stored with at most ``float_bits`` bits (float32 by default)
    - Integer arrays are stored as int32 when the values fit

    Compression settings (based on performance tests with N=50000):
    - compression=None: Fastest (baseline), but 3.6x larger files
    - compression='gzip', compression_opts=1: OPTIMAL - 78% faster than level 9, only 2% larger (NEW DEFAULT)
    - compression='gzip', compression_opts=4: 71% faster than level 9, only 0.5% larger
    - compression='gzip', compression_opts=9: Maximum compression, very slow (diminishing returns)

    **Recommendation**: The new default (gzip level 1) provides the best balance:
    - 3.5x file size reduction vs no compression
    - 78% faster write than the old default (level 9)
    - Only 2% larger files than maximum compression

    For temporary files or rapid iteration, use compression=None.
    For maximum compression (archival), use compression_opts=9.

    The function ensures 2D array format with shape (N_samples, N_parameters)
    where 1D arrays are converted to column vectors.
    """
    import h5py
    import numpy as np
    import os

    showInfo = kwargs.get('showInfo', 0)
    # if f_prior_h5 exists, delete it
    if delete_if_exist:
        
        # Assuming f_prior_h5 already contains the filename
        if os.path.exists(f_prior_h5):
            os.remove(f_prior_h5)
            if showInfo>1:
                print("File %s has been deleted." % f_prior_h5)
        else:
            if showInfo>1:
                print("File %s does not exist." % f_prior_h5)
            pass

        
    # Make sure the data is 2D using atleast_2d
    if M_new.ndim<2:
        M_new = np.atleast_2d(M_new.flatten()).T

    with h5py.File(f_prior_h5, 'a') as f_prior:
        if im is None:
            Nmt = sum(1 for key in f_prior.keys() if key[0]=='M')
            im = Nmt+1

        key = '/M%d' % im
        if showInfo>1:
            print("Saving new prior model '%s' to file: %s " % (key,f_prior_h5))

        if key in f_prior:
            print("Deleting prior model '%s' from file: %s " % (key,f_prior))
            if force_replace:
                del f_prior[key]
            else:
                print("Key '%s' already exists. Use force_replace=True to overwrite." % key)
                return False

        # Write the new data (reduced precision and compression, see write_hdf5_dataset)
        write_hdf5_dataset(f_prior, key, M_new, compression=compression,
                           compression_opts=compression_opts, float_bits=float_bits)

        # if 'name' is not set in kwargs, set it to 'XXX'
        if 'name' not in kwargs:
            kwargs['name'] = 'Model %d' % (im)
        if 'is_discrete' not in kwargs:
            kwargs['is_discrete'] = 0
        if 'x' not in kwargs:
            kwargs['x'] = np.arange(M_new.shape[1])

        # if kwargs is set print keys
        if showInfo>2:
            for kwargkey in kwargs:
                print('save_prior_model: key=%s, value=%s' % (kwargkey, kwargs[kwargkey]))


        # if kwarg has keyy 'method' then write it to the file as att
        if 'x' in kwargs:
             f_prior[key].attrs['x'] = kwargs['x']
        if 'name' in kwargs:
             f_prior[key].attrs['name'] = kwargs['name']
        if 'label' in kwargs:
             f_prior[key].attrs['label'] = kwargs['label']
        if 'unit' in kwargs:
             f_prior[key].attrs['unit'] = kwargs['unit']
        if 'method' in kwargs:
             f_prior[key].attrs['method'] = kwargs['method']
        if 'is_discrete' in kwargs:
            f_prior[key].attrs['is_discrete'] = kwargs['is_discrete']
        if 'class_id' in kwargs:
            f_prior[key].attrs['class_id'] = kwargs['class_id']
        if 'class_name' in kwargs:
            f_prior[key].attrs['class_name'] = kwargs['class_name']
        if 'clim' in kwargs:
            f_prior[key].attrs['clim'] = kwargs['clim']
        if 'cmap' in kwargs:
            f_prior[key].attrs['cmap'] = kwargs['cmap']

        if showInfo>1:
            print("New prior data '%s' saved to file: %s " % (key,f_prior_h5))
    
    return im


def load_prior_data(f_prior_h5, id_use=[], idx=[], N_use=0, Randomize=False, **kwargs):
    """
    Load forward-modeled data arrays from prior HDF5 file.

    Loads electromagnetic or other geophysical data predictions from forward
    modeling runs stored in the prior file. Supports selective loading by
    data type, sample indices, and randomization for sampling purposes.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the HDF5 file containing forward-modeled data arrays.
    id_use : list of int, optional
        Data type identifiers to load (e.g., [1, 2] for D1 and D2).
        If empty, loads all available data types (default is []).
    idx : list or array-like, optional
        Specific sample indices to load. If empty, uses N_use and Randomize
        to determine samples (default is []).
    N_use : int, optional
        Number of samples to load. If 0, loads all available samples.
        Automatically limited to available data size (default is 0).
    Randomize : bool, optional
        Whether to randomly select samples when idx is empty.
        If False, uses sequential selection (default is False).

    Returns
    -------
    D : list of numpy.ndarray
        List of forward-modeled data arrays, one for each requested data type.
        Each array has shape (N_samples, N_data_points).
    idx : numpy.ndarray
        Array of sample indices that were loaded, useful for consistent
        indexing with corresponding model parameters.

    Notes
    -----
    Data arrays are stored as HDF5 datasets with keys '/D1', '/D2', etc.,
    representing different data types (e.g., different measurement systems,
    frequencies, or processing stages). The function automatically detects
    available data types and loads the requested subset.
    
    Sample selection follows the same priority as load_prior_model():
    explicit idx > N_use random/sequential > all samples.
    """

    showInfo = kwargs.get('showInfo', 1)

    if showInfo > 0:
        print('Loading prior data from %s. ' % f_prior_h5, end='')
        print('Using prior data ids: %s' % str(id_use))

    import h5py
    import numpy as np

    if len(id_use)==0:        
        Ndt=0
        with h5py.File(f_prior_h5, 'r') as f_prior:
            for key in f_prior.keys():
                if key[0]=='D':
                    Ndt = Ndt+1
        if len(id_use)==0:
            id_use = np.arange(1,Ndt+1) 

    with h5py.File(f_prior_h5, 'r') as f_prior:
        # The requested datasets may hold a different number of realizations
        # (e.g. when forwards were run with different N), so index by the
        # smallest one rather than assuming /D1 sets the size.
        N = min(f_prior['/D%d' % id].shape[0] for id in id_use)
        if N_use == 0:
            N_use = N if len(idx)==0 else len(idx)
        if N_use>N:
            N_use = N

        if len(idx)==0:
            if Randomize:
                idx = np.sort(np.random.choice(N, min(N_use, N), replace=False)) if N_use < N else np.arange(N)
            else:
                idx = np.arange(N_use)
        else:
            # check if length of idx is equal to N_use
            if len(idx)!=N_use:
                print('Length of idx (%d) must be equal to N_use)=%d' % (len(idx), N_use))
                N_use = len(idx)      
                print('using N_use=len(idx)=%d' % N_use)


        D = [f_prior[f'/D{id}'][:][idx] for id in id_use]

    if showInfo>0:
        for i in range(len(D)):
            print('  - /D%d: ' % (id_use[i]), end='')
            print(' N,nd = %d/%d' % (D[i].shape[0], D[i].shape[1]))

        
    return D, idx

def save_prior_data(f_prior_h5, D_new, id=None, force_delete=False,
                    compression=None, compression_opts=None, float_bits=None, **kwargs):
    """
    Save forward-modeled data arrays to prior HDF5 file.

    Saves electromagnetic or other geophysical data predictions from forward
    modeling to an HDF5 file with automatic data identifier assignment and
    data type optimization. Supports overwriting existing data arrays.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the HDF5 file where forward-modeled data will be saved.
    D_new : numpy.ndarray
        Forward-modeled data array to save. Should have shape
        (N_samples, N_data_points) for consistency.
    id : int, optional
        Data identifier for the dataset key (creates '/D{id}'). If None,
        automatically assigns the next available ID (default is None).
    force_delete : bool, optional
        Whether to delete existing data with the same identifier before
        saving. If False, raises error when key exists (default is False).
    compression : str, bool or None, optional
        Compression filter: 'gzip', 'lzf', or False/'none' for no compression.
        Default None uses :func:`get_hdf5_settings` (env var
        ``INTEGRATE_H5_COMPRESSION``, else 'gzip').
    compression_opts : int, optional
        gzip level 0-9 (9 = strongest, slowest). Default None uses env var
        ``INTEGRATE_H5_COMPRESSION_OPTS``, else 1.
    float_bits : int, optional
        Maximum floating point precision stored (16, 32 or 64). Default None
        uses env var ``INTEGRATE_H5_FLOAT_BITS``, else 32. float16 is only
        used if all values fit (e.g. log10 data); otherwise float32.
    **kwargs : dict
        Additional arguments:

        - showInfo : int, verbosity level (0=silent, >0=verbose)
        - name, label, unit : str, optional attributes. ``name`` is used in titles;
          ``label`` (default ``name``) and ``unit`` give axis labels 'LABEL (UNIT)'.
        - method, type, im, Nhank, Nfreq, f5_forward, with_noise : optional attributes.
        - attrs : dict, any further attributes to set on the dataset.

    Returns
    -------
    id : int
        The data identifier used for saving the data.

    Notes
    -----
    Forward-modeled data is stored as HDF5 datasets with keys '/D1', '/D2', etc.,
    representing different data types (e.g., electromagnetic frequencies,
    measurement systems, or processing variants).

    Data type optimization is performed automatically (see
    :func:`write_hdf5_dataset`):
    - Floating-point arrays are stored with at most ``float_bits`` bits (float32 by default)
    - Integer arrays are stored as int32 when the values fit

    Compression settings (default: gzip level 1):
    - Provides 3.5x file size reduction vs no compression
    - 78% faster write than gzip level 9 (old default)
    - Only 2% larger files than maximum compression

    The function ensures 2D array format with shape (N_samples, N_data_points).
    """
    showInfo = kwargs.get('showInfo', 1)

    import h5py
    import numpy as np

    with h5py.File(f_prior_h5, 'a') as f_prior:
        if id is None:
            Ndt = sum(1 for key in f_prior.keys() if key[0]=='D')
            id = Ndt+1

        key = '/D%d' % id
        if showInfo>2:
            print("Saving new prior data '%s' to file: %s " % (key,f_prior_h5))

        if key in f_prior:
            print("Deleting prior data '%s' from file: %s " % (key,f_prior))
            if force_delete:
                del f_prior[key]
            else:
                print("Key '%s' already exists. Use force_delete=True to overwrite." % key)
                return False

        # Ensure 2D array: reshape 1D (N,) to (N, 1)
        if D_new.ndim == 1:
            D_new = D_new.reshape(-1, 1)

        # Write the new data (reduced precision and compression, see write_hdf5_dataset)
        write_hdf5_dataset(f_prior, key, D_new, compression=compression,
                           compression_opts=compression_opts, float_bits=float_bits)
        if showInfo>1:
            print("New prior data '%s' saved to file: %s " % (key,f_prior_h5))
        # if kwarg has keyy 'method' then write it to the file as att
        for _k in ('name', 'label', 'unit'):
            if _k in kwargs:
                f_prior[key].attrs[_k] = kwargs[_k]
        if 'method' in kwargs:
             f_prior[key].attrs['method'] = kwargs['method']
        if 'type' in kwargs:
            f_prior[key].attrs['type'] = kwargs['type']
        if 'im' in kwargs:
            f_prior[key].attrs['im'] = kwargs['im']
        if 'Nhank' in kwargs:
            f_prior[key].attrs['Nhank'] = kwargs['Nhank']
        if 'Nfreq' in kwargs:
            f_prior[key].attrs['Nfreq'] = kwargs['Nfreq']
        if 'f5_forward' in kwargs:
            f_prior[key].attrs['f5_forward'] = kwargs['f5_forward']
        if 'with_noise' in kwargs:
            f_prior[key].attrs['with_noise'] = kwargs['with_noise']
        for _k, _v in (kwargs.get('attrs') or {}).items():
            f_prior[key].attrs[_k] = _v

    return id


def save_compute_time(f_h5, keys, t_elapsed, call, t_start=None):
    """
    Store the computation time of prior model/data arrays as dataset attributes.

    Every prior model (``/M1``, ``/M2``, ...) and prior data (``/D1``, ``/D2``, ...)
    array made by INTEGRATE records how long it took to make. Three attributes are
    written on each dataset in ``keys``:

    - ``compute_time`` : float, wall-clock time in seconds of the call that
      created the dataset (including its own load/save I/O).
    - ``compute_call`` : str, ``'<call>@<ISO start time>'``. Datasets made by the
      same call (e.g. ``/M1``-``/M3`` from ``prior_model_layered``) share the same
      ``compute_call`` and ``compute_time``, and are counted once in totals
      (see :func:`get_prior_timing`).
    - ``compute_date`` : str, ISO start time.

    The attributes travel with the dataset when the file is copied
    (``copy_hdf5_file``, ``doMakePriorCopy=True``).

    Parameters
    ----------
    f_h5 : str
        Prior (or prior data) HDF5 file.
    keys : str or list of str
        Dataset key(s), e.g. ``'/D1'`` or ``['/M1', '/M2', '/M3']``.
    t_elapsed : float
        Computation time in seconds.
    call : str
        Name of the function (or program) that created the datasets.
    t_start : float, optional
        Start time (``time.time()``). Default: ``now - t_elapsed``.

    Examples
    --------
    Time a prior made outside INTEGRATE, e.g. with geoprior1d:

    >>> t0 = time.time()
    >>> geoprior1d(f_xlsx, Nreals=N, dz=1, dmax=90, output_file=f_prior_h5)
    >>> ig.save_compute_time(f_prior_h5, ['/M1', '/M2', '/M3'], time.time() - t0, 'geoprior1d', t0)
    """
    import time
    import datetime
    if isinstance(keys, str):
        keys = [keys]
    if t_start is None:
        t_start = time.time() - t_elapsed
    date = datetime.datetime.fromtimestamp(t_start).isoformat(timespec='seconds')
    with h5py.File(f_h5, 'a') as f:
        for key in keys:
            if key not in f:
                print("save_compute_time: '%s' not in %s, skipped" % (key, f_h5))
                continue
            f[key].attrs['compute_time'] = float(t_elapsed)
            f[key].attrs['compute_call'] = '%s@%s' % (call, date)
            f[key].attrs['compute_date'] = date


def get_prior_timing(f_prior_h5, showInfo=1):
    """
    Read the computation times stored on the prior model/data arrays.

    See :func:`save_compute_time` for the attribute convention. Datasets made by
    the same call are counted once in the totals.

    Parameters
    ----------
    f_prior_h5 : str
        Prior (or prior data) HDF5 file.
    showInfo : int, optional
        Print a table if > 0 (default 1).

    Returns
    -------
    timing : dict
        ``timing['datasets'][key] = {'compute_time', 'compute_call', 'compute_date'}``
        (``compute_time`` is None for datasets without timing, e.g. old files),
        and the totals ``timing['T_model']``, ``timing['T_data']``,
        ``timing['T_total']`` in seconds (from datasets with timing only).
    """
    with h5py.File(f_prior_h5, 'r') as f:
        timing = _collect_prior_timing(f)
    if showInfo > 0:
        print('Computation time: %s' % f_prior_h5)
        _print_prior_timing(timing, print)
    return timing


def _collect_prior_timing(f):
    """Timing dict (see get_prior_timing) from an open h5py.File."""
    def _str(v):
        return v.decode() if isinstance(v, bytes) else str(v)

    datasets = {}
    keys = [k for k in f.keys() if re.fullmatch(r'[MD]\d+', k)]
    keys.sort(key=lambda k: (k[0] != 'M', int(k[1:])))
    for k in keys:
        a = f[k].attrs
        datasets['/' + k] = {
            'compute_time': float(a['compute_time']) if 'compute_time' in a else None,
            'compute_call': _str(a['compute_call']) if 'compute_call' in a else '',
            'compute_date': _str(a['compute_date']) if 'compute_date' in a else '',
        }

    def _total(prefix):
        seen = {}   # one entry per call: datasets from the same call are counted once
        for k, v in datasets.items():
            if k[1] == prefix and v['compute_time'] is not None:
                seen[v['compute_call'] or k] = v['compute_time']
        return float(sum(seen.values()))

    timing = {'datasets': datasets, 'T_model': _total('M'), 'T_data': _total('D')}
    timing['T_total'] = timing['T_model'] + timing['T_data']
    return timing


def _print_prior_timing(timing, print_fn):
    """Print a timing dict from _collect_prior_timing with print_fn(text)."""
    for k, v in timing['datasets'].items():
        t = '%10.2f s' % v['compute_time'] if v['compute_time'] is not None else '   unknown  '
        print_fn('  %-5s %s  %s' % (k, t, v['compute_call'].split('@')[0]))
    print_fn('  Prior models (M): %10.2f s' % timing['T_model'])
    print_fn('  Prior data   (D): %10.2f s' % timing['T_data'])
    print_fn('  Total           : %10.2f s' % timing['T_total'])
    if any(v['compute_time'] is None for v in timing['datasets'].values()):
        print_fn('  (datasets marked unknown carry no timing and are not in the totals)')


def load_data(f_data_h5, id_arr=[], ii=None, **kwargs):
    """
    Load observational electromagnetic data from HDF5 file.

    Loads observed electromagnetic measurements, uncertainties, covariance matrices,
    and associated metadata from structured HDF5 files. Handles multiple data types
    and noise models with automatic fallback for missing data components.

    Parameters
    ----------
    f_data_h5 : str
        Path to the HDF5 file containing observational electromagnetic data.
    id_arr : list of int, optional
        Dataset identifiers to load (e.g., [1, 2] for D1 and D2).
        Each ID corresponds to a different measurement system or processing
        stage. If empty (default), all datasets are loaded.
    ii : array-like, optional
        Array of indices specifying which data points to load from each dataset.
        If provided, only len(ii) data points will be loaded from each dataset
        using these indices (default is None).
    **kwargs : dict
        Additional arguments:

        - showInfo : int, verbosity level (0=silent, 1=normal, >1=verbose)

    Returns
    -------
    dict
        Dictionary containing loaded observational data with keys:
        
        - 'noise_model' : list of str
            Noise model type for each dataset ('gaussian', 'multinomial', etc.)
        - 'd_obs' : list of numpy.ndarray
            Observed data measurements, shape (N_stations, N_channels) per dataset
        - 'd_std' : list of numpy.ndarray or None
            Standard deviations of observations, same shape as d_obs
        - 'Cd' : list of numpy.ndarray or None
            Full covariance matrices for each dataset
        - 'id_arr' : list of int
            Dataset identifiers that were loaded
        - 'i_use' : list of numpy.ndarray
            Data point usage indicators (1=use, 0=ignore)
        - 'id_prior' : list of int or numpy.ndarray
            Index of prior data type to compare against, used for cross-referencing.
            If 'id_prior' is not present in the file, it defaults to the dataset id_arr

    Notes
    -----
    The function gracefully handles missing data components:
    - Missing 'id_prior' defaults to sequential dataset IDs (1, 2, 3, ...)
    - Missing 'i_use' defaults to ones array (use all data points)
    - Missing 'd_std' and 'Cd' remain as None (diagonal noise assumed)

    Data structure follows INTEGRATE standard format:
    - '/D{id}/d_obs': observed measurements
    - '/D{id}/d_std': measurement uncertainties
    - '/D{id}/Cd': full covariance matrix (optional)
    - '/D{id}/i_use': data usage flags (optional)
    - '/D{id}/id_prior': prior dataset cross-reference IDs (optional)
    
    Each dataset can have a different noise model specified in the 'noise_model'
    attribute, enabling mixed data types in the same file.
    """

    showInfo = kwargs.get('showInfo', 1)

    import h5py
        
    id_arr = [int(i) for i in np.atleast_1d(id_arr)]

    if showInfo > 0:
        print('Loading data from %s. ' % f_data_h5, end='')

    # Convert ii to numpy array if provided
    if ii is not None:
        ii = np.asarray(ii)

    with h5py.File(f_data_h5, 'r') as f_data:
        # If id_arr is empty find all '/D{id}' datasets in the file
        if len(id_arr) == 0:
            id_arr = [int(re.search(r'D(\d+)', key).group(1)) for key in f_data.keys() if re.match(r'D\d+', key)]
            id_arr.sort()

        if showInfo > 0:
            print('Using data types: %s' % str(id_arr))
        noise_model = [f_data[f'/D{id}'].attrs.get('noise_model', 'none') for id in id_arr]
        
        # Load the data of the soundings ii (default: all)
        def read(id, name):
            group = f_data[f'/D{id}']
            if name not in group:
                return None
            dset = group[name]
            if name == 'Cd' and dset.ndim < 3:
                return dset[:]                    # one covariance for all soundings
            n = group['d_obs'].shape[0]
            if name == 'd_std' and dset.shape[0] == 1 and n > 1:
                n_out = n if ii is None else len(np.arange(n)[ii])
                return np.repeat(dset[:], n_out, axis=0)    # one d_std for all soundings
            if ii is None:
                return dset[:]
            if ii.ndim == 0:
                return dset[int(ii)]
            # h5py needs increasing indices without duplicates
            u, inverse = np.unique(np.arange(n)[ii], return_inverse=True)
            return dset[u][inverse]

        d_obs = [read(id, 'd_obs') for id in id_arr]
        d_std = [read(id, 'd_std') for id in id_arr]
        i_use = [read(id, 'i_use') for id in id_arr]
        Cd = [read(id, 'Cd') for id in id_arr]
        id_prior = [f_data[f'/D{id}/id_prior'][()] if 'id_prior' in f_data[f'/D{id}'] and f_data[f'/D{id}/id_prior'].shape == () else f_data[f'/D{id}/id_prior'][:] if 'id_prior' in f_data[f'/D{id}'] else None for id in id_arr]

    for i in range(len(id_arr)):
        if id_prior[i] is None:
            #id_prior[i] = i+1
            id_prior[i] = id_arr[i]
        if i_use[i] is None:
            i_use[i] = np.ones((len(d_obs[i]),1))

        
    DATA = {}
    DATA['noise_model'] = noise_model
    DATA['d_obs'] = d_obs
    DATA['d_std'] = d_std
    DATA['Cd'] = Cd
    DATA['id_arr'] = id_arr
    DATA['i_use'] = i_use
    DATA['id_prior'] = id_prior
    # return noise_model, d_obs, d_std, Cd, id_arr

    if showInfo>0:
        for i in range(len(id_arr)):
            print('  - D%d: id_prior=%d, %11s, Using %d/%d data' % (id_arr[i], id_prior[i], noise_model[i],  DATA['d_obs'][i].shape[0],  DATA['d_obs'][i].shape[1]))

    return DATA


## def ###################################################

def _stm_lowpass_lists(GEX, ch):
    """Cut-off frequencies / orders for the STM ``LowPassFilter`` block of channel ``ch``.

    The channel's ``TiBLowPassFilter`` (``[order, fcut]``) plus the receiver-coil
    filter of the channel's ``RxCoilNumber``, as two first-order poles from
    :func:`integrate.em_system.rx_coil_lowpass`.  GA-AEM accepts several
    filters only as space-separated lists inside ONE ``LowPassFilter`` block
    (extra blocks are silently ignored), so both are returned as strings.
    Orders are rounded to integers (GA-AEM Butterworth order is integral).
    """
    from integrate.em_system import rx_coil_lowpass
    chan = GEX['Channel%d' % ch]
    rows = [np.atleast_1d(chan['TiBLowPassFilter']).astype(float)]
    coil = int(np.atleast_1d(chan.get('RxCoilNumber', 1))[0])
    rows.extend(rx_coil_lowpass(GEX['General'], coil))
    fcut = ' '.join('%.0f' % r[1] for r in rows)
    order = ' '.join('%d' % int(round(r[0])) for r in rows)
    return fcut, order


#def write_stm_files(GEX, Nhank=140, Nfreq=6, Ndig=7, **kwargs):
def write_stm_files(GEX, **kwargs):
    """
    Generate STM (System Transfer Matrix) files from GEX system configuration.

    Creates system transfer matrix files required for electromagnetic forward modeling
    using GA-AEM. Processes both high-moment (HM) and low-moment (LM) configurations
    with customizable frequency content and Hankel transform parameters.

    Parameters
    ----------
    GEX : dict
        Dictionary containing GEX system configuration data with keys:
        - 'General': System description and waveform information
        - Waveform and timing parameters for electromagnetic modeling
    **kwargs : dict
        Additional configuration parameters:
        - Nhank : int, number of Hankel transform coefficients (default 280)
        - Nfreq : int, number of frequencies for transform (default 12)
        - Ndig : int, number of digital filters (default 7)
        - showInfo : int, verbosity level (0=silent, >0=verbose)
        - WindowWeightingScheme : str, weighting scheme ('AreaUnderCurve', 'BoxCar')
        - NumAbsHM : int, number of abscissae for high moment (default Nhank)
        - NumAbsLM : int, number of abscissae for low moment (default Nhank)
        - NumFreqHM : int, number of frequencies for high moment (default Nfreq)
        - NumFreqLM : int, number of frequencies for low moment (default Nfreq)

    Returns
    -------
    list of str
        List of file paths for the generated STM files (typically HM and LM variants).

    Notes
    -----
    STM files contain system transfer functions that describe the electromagnetic
    system response characteristics needed for accurate forward modeling. The
    function generates separate files for high-moment and low-moment configurations
    when applicable.
    
    The generated STM files follow GA-AEM format specifications and include:
    - Frequency domain transfer functions
    - Hankel transform coefficients
    - Digital filter parameters
    - System timing and waveform information
    
    File naming convention follows: {system_description}_{moment_type}.stm
    """
    system_name = GEX['General']['Description']

    # Parse kwargs
    Nhank = kwargs.get('Nhank', 280)
    Nfreq = kwargs.get('Nfreq', 12)
    Ndig = kwargs.get('Ndig', 7)
    showInfo = kwargs.get('showInfo', 0)
    WindowWeightingScheme  = kwargs.get('WindowWeightingScheme', 'AreaUnderCurve')
    #WindowWeightingScheme  = kwargs.get('WindowWeightingScheme', 'BoxCar')


    NumAbsHM = kwargs.get('NumAbsHM', Nhank)
    NumAbsLM = kwargs.get('NumAbsLM', Nhank)
    NumFreqHM = kwargs.get('NumFreqHM', Nfreq)
    NumFreqLM = kwargs.get('NumFreqLM', Nfreq)
    DigitFreq = kwargs.get('DigitFreq', 4E6)
    stm_dir = kwargs.get('stm_dir', os.getcwd())
    file_gex = kwargs.get('file_gex', '')

    # A dual-moment Workbench GEX has separate LM and HM gate tables
    # (read_gex_workbench: GateArrayLM, GateArrayHM); use each moment's own.
    windows_lm_all = GEX['General'].get('GateArrayLM', GEX['General']['GateArray'])
    windows_hm_all = GEX['General'].get('GateArrayHM', GEX['General']['GateArray'])

    # Handle both scalar and array values for NumPy 2.x compatibility
    LastWin_LM = int(np.atleast_1d(GEX['Channel1']['NoGates'])[0])
    LastWin_HM = int(np.atleast_1d(GEX['Channel2']['NoGates'])[0])

    SkipWin_LM = int(np.atleast_1d(GEX['Channel1']['RemoveInitialGates'])[0])
    SkipWin_HM = int(np.atleast_1d(GEX['Channel2']['RemoveInitialGates'])[0])

    # Get MeaTimeDelay with default value of 0.0 if not present (Workbench format compatibility)
    MeaTimeDelay_LM = np.atleast_1d(GEX['Channel1'].get('MeaTimeDelay', np.array([0.0])))[0]
    MeaTimeDelay_HM = np.atleast_1d(GEX['Channel2'].get('MeaTimeDelay', np.array([0.0])))[0]

    windows_LM = windows_lm_all[SkipWin_LM:LastWin_LM, :] + np.atleast_1d(GEX['Channel1']['GateTimeShift'])[0] + MeaTimeDelay_LM
    windows_HM = windows_hm_all[SkipWin_HM:LastWin_HM, :] + np.atleast_1d(GEX['Channel2']['GateTimeShift'])[0] + MeaTimeDelay_HM

    #windows_LM = GEX['Channel1']['GateFactor'][0] * windows_LM
    #windows_HM = GEX['Channel2']['GateFactor'][0] * windows_HM
    #windows_LM = windows_LM/GEX['Channel1']['GateFactor'][0] 
    #windows_HM = windows_HM/GEX['Channel2']['GateFactor'][0] 
    
    NWin_LM = windows_LM.shape[0]
    NWin_HM = windows_HM.shape[0]

    # PREPARE WAVEFORMS
    LMWF = GEX['General']['WaveformLM']
    HMWF = GEX['General']['WaveformHM']


    # GA-AEM needs the waveform to span at least one half cycle,
    # 1/(2*BaseFrequency), and stops with "One complete halfcycle of the
    # waveform has not been specified" otherwise. A GEX waveform often covers
    # only the pulse (e.g. the SkyTEM LM pulse: 2.5 ms at 25 Hz, half cycle
    # 20 ms), so add a zero-current point at the end of the half cycle.
    def _pad_half_cycle(wf, rep_freq):
        t_half = 0.5 / rep_freq
        if wf[-1, 0] - wf[0, 0] < t_half:
            wf = np.vstack((wf, [wf[0, 0] + t_half, 0.0]))
        return wf
    LMWF = _pad_half_cycle(LMWF, np.atleast_1d(GEX['Channel1']['RepFreq'])[0])
    HMWF = _pad_half_cycle(HMWF, np.atleast_1d(GEX['Channel2']['RepFreq'])[0])

    # Make sure the output folder exists
    if not os.path.isdir(stm_dir):
        os.mkdir(stm_dir)

    if len(file_gex) > 0:
        p, gex_f = os.path.split(file_gex)
        # get filename without extension
        gex_f = os.path.splitext(gex_f)[0]
        gex_str = gex_f + '_'
        # Remove next line when working OK
        gex_str = gex_f + '-P-'
    else:
        gex_str = ''

    LM_name = os.path.join(stm_dir, gex_str + system_name + '_LM.stm')
    HM_name = os.path.join(stm_dir, gex_str + system_name + '_HM.stm')

    stm_files = [LM_name, HM_name]
    if (showInfo>0):
        print('writing LM to %s'%(LM_name))
        print('writing HM to %s'%(HM_name))

    # WRITE LM AND HM FILES
    with open(LM_name, 'w') as fID_LM:
        fID_LM.write('System Begin\n')
        
        fID_LM.write('\tName = %s\n' % (GEX['General']['Description']))        
        fID_LM.write("\tType = Time Domain\n\n")

        fID_LM.write("\tTransmitter Begin\n")
        fID_LM.write("\t\tNumberOfTurns = 1\n")
        fID_LM.write("\t\tPeakCurrent = 1\n")
        fID_LM.write("\t\tLoopArea = 1\n")
        fID_LM.write("\t\tBaseFrequency = %f\n" % np.atleast_1d(GEX['Channel1']['RepFreq'])[0])
        fID_LM.write("\t\tWaveformDigitisingFrequency = %s\n" % ('%21.8f' % DigitFreq))
        fID_LM.write("\t\tWaveFormCurrent Begin\n")
        np.savetxt(fID_LM, LMWF, fmt='%23.6e', delimiter=' ')
        fID_LM.write("\t\tWaveFormCurrent End\n")
        fID_LM.write("\tTransmitter End\n\n")
        
        fID_LM.write("\tReceiver Begin\n")
        fID_LM.write("\t\tNumberOfWindows = %d\n" % NWin_LM)
        fID_LM.write("\t\tWindowWeightingScheme = %s\n" % WindowWeightingScheme)
        fID_LM.write('\t\tWindowTimes Begin\n')
        #np.savetxt(fID_LM, windows_LM, fmt='%23.6e', delimiter=' ')
        np.savetxt(fID_LM, windows_LM[:,1::], fmt='%23.6e', delimiter=' ')
        fID_LM.write('\t\tWindowTimes End\n\n')
        fcut, order = _stm_lowpass_lists(GEX, 1)
        fID_LM.write('\t\tLowPassFilter Begin\n')
        fID_LM.write('\t\t\tCutOffFrequency = %s\n' % fcut)
        fID_LM.write('\t\t\tOrder = %s\n' % order)
        fID_LM.write('\t\tLowPassFilter End\n\n')
        
        fID_LM.write('\tReceiver End\n\n')
        
        fID_LM.write('\tForwardModelling Begin\n')
        #fID_LM.write('\t\tModellingLoopRadius = %f\n' % (np.sqrt(GEX['General']['TxLoopArea'][0] / np.pi)))
        fID_LM.write('\t\tModellingLoopRadius = %5.4f\n' % (np.sqrt(np.atleast_1d(GEX['General']['TxLoopArea'])[0] / np.pi)))
        fID_LM.write('\t\tOutputType = dB/dt\n')
        fID_LM.write('\t\tSaveDiagnosticFiles = no\n')
        fID_LM.write('\t\tXOutputScaling = 0\n')
        fID_LM.write('\t\tYOutputScaling = 0\n')
        fID_LM.write('\t\tZOutputScaling = 1\n')
        fID_LM.write('\t\tSecondaryFieldNormalisation = none\n')
        fID_LM.write('\t\tFrequenciesPerDecade = %d\n' % NumFreqLM)
        fID_LM.write('\t\tNumberOfAbsiccaInHankelTransformEvaluation = %d\n' % NumAbsLM)
        fID_LM.write('\tForwardModelling End\n\n')

        fID_LM.write('System End\n')

    with open(HM_name, 'w') as fID_HM:
        fID_HM.write('System Begin\n')
        fID_HM.write('\tName = %s\n' % (GEX['General']['Description']))
        fID_HM.write("\tType = Time Domain\n\n")

        fID_HM.write("\tTransmitter Begin\n")
        fID_HM.write("\t\tNumberOfTurns = 1\n")
        fID_HM.write("\t\tPeakCurrent = 1\n")
        fID_HM.write("\t\tLoopArea = 1\n")
        fID_HM.write("\t\tBaseFrequency = %f\n" % np.atleast_1d(GEX['Channel2']['RepFreq'])[0])
        fID_HM.write("\t\tWaveformDigitisingFrequency = %s\n" % ('%21.8f' % DigitFreq))
        fID_HM.write("\t\tWaveFormCurrent Begin\n")
        np.savetxt(fID_HM, HMWF, fmt='%23.6e', delimiter=' ')
        fID_HM.write("\t\tWaveFormCurrent End\n")
        fID_HM.write("\tTransmitter End\n\n")

        fID_HM.write("\tReceiver Begin\n")
        fID_HM.write("\t\tNumberOfWindows = %d\n" % NWin_HM)
        fID_HM.write("\t\tWindowWeightingScheme = %s\n" % WindowWeightingScheme)
        fID_HM.write('\t\tWindowTimes Begin\n')
        #np.savetxt(fID_HM, windows_HM, fmt='%23.6e', delimiter=' ')
        np.savetxt(fID_HM, windows_HM[:,1::], fmt='%23.6e', delimiter=' ')
        fID_HM.write('\t\tWindowTimes End\n\n')
        fcut, order = _stm_lowpass_lists(GEX, 2)
        fID_HM.write('\t\tLowPassFilter Begin\n')
        fID_HM.write('\t\t\tCutOffFrequency = %s\n' % fcut)
        fID_HM.write('\t\t\tOrder = %s\n' % order)
        fID_HM.write('\t\tLowPassFilter End\n\n')
        
        fID_HM.write('\tReceiver End\n\n')

        fID_HM.write('\tForwardModelling Begin\n')
        #fID_HM.write('\t\tModellingLoopRadius = %f\n' % (np.sqrt(GEX['General']['TxLoopArea'][0] / np.pi)))
        fID_HM.write('\t\tModellingLoopRadius = %5.4f\n' % (np.sqrt(np.atleast_1d(GEX['General']['TxLoopArea'])[0] / np.pi)))
        fID_HM.write('\t\tOutputType = dB/dt\n')
        fID_HM.write('\t\tSaveDiagnosticFiles = no\n')
        fID_HM.write('\t\tXOutputScaling = 0\n')
        fID_HM.write('\t\tYOutputScaling = 0\n')
        fID_HM.write('\t\tZOutputScaling = 1\n')
        fID_HM.write('\t\tSecondaryFieldNormalisation = none\n')
        fID_HM.write('\t\tFrequenciesPerDecade = %d\n' % NumFreqHM)
        fID_HM.write('\t\tNumberOfAbsiccaInHankelTransformEvaluation = %d\n' % NumAbsHM)
        fID_HM.write('\tForwardModelling End\n\n')

        fID_HM.write('System End\n')

    return stm_files


def read_gex(file_gex, **kwargs):
    """
    Parse GEX (Geometry Exchange) file into structured dictionary.

    Reads and parses electromagnetic system configuration files in GEX format,
    which contain survey geometry, system parameters, waveforms, and timing
    information required for electromagnetic forward modeling.

    Parameters
    ----------
    file_gex : str
        Path to the GEX file containing electromagnetic system configuration.
    Nhank : int, optional
        Number of Hankel transform abscissae for both frequency windows.
    Nfreq : int, optional
        Number of frequencies per decade for both frequency windows.
    Ndig : int, optional
        Number of digits for waveform digitizing frequency.
    showInfo : int, optional
        Verbosity level (0=silent, >0=verbose, default 0).

    Returns
    -------
    dict
        Dictionary containing parsed GEX file contents. Keys include
        ``'filename'`` (str), ``'General'`` (dict), section-specific
        parameter dicts, ``'WaveformLM'`` (ndarray), ``'WaveformHM'``
        (ndarray), and ``'GateArray'`` (ndarray).

    Raises
    ------
    FileNotFoundError
        If the specified GEX file does not exist or cannot be accessed.

    Notes
    -----
    GEX files use a section-based format with key=value pairs:
    - [Section] headers define parameter groups
    - Numeric values are automatically converted to numpy arrays
    - String values are preserved as text
    - Waveform and gate timing data are consolidated into arrays
    
    The parser automatically handles:
    - Multi-point waveform definitions (WaveformLMPoint*, WaveformHMPoint*)
    - Gate timing arrays (GateTime*)
    - Numeric array conversion with space-separated values
    - Comments and formatting variations
    
    Output dictionary structure matches INTEGRATE conventions for
    electromagnetic system configuration and GA-AEM compatibility.
    """
    showInfo = kwargs.get('showInfo', 0)
    
    GEX = {}
    GEX['filename']=file_gex
    comment_counter = 1
    current_key = None

    # Check if file_gex exists
    if not os.path.exists(file_gex):
        raise FileNotFoundError(f"Error: file {file_gex} does not exist")

    with open(file_gex, 'r') as file:
        for line in file.readlines():
            line = line.strip()
            if line.startswith('/'):
                GEX[f'comment{comment_counter}'] = line[1:].strip()
                comment_counter += 1
            elif line.startswith('['):
                current_key = line[1:-1]
                GEX[current_key] = {}
            else:
                key_value = line.split('=')
                if len(key_value) == 2:
                    key, value = key_value[0].strip(), key_value[1].strip()
                    
                    try:
                        GEX[current_key][key] = np.fromstring(value, sep=' ')
                        # Check if array is empty before converting
                        if isinstance(GEX[current_key][key], np.ndarray) and len(GEX[current_key][key]) == 0:
                            # value is probably a string
                            GEX[current_key][key] = value
                        # Convert single-element arrays to scalars for NumPy 2.x compatibility
                        elif isinstance(GEX[current_key][key], np.ndarray) and GEX[current_key][key].size == 1:
                            GEX[current_key][key] = GEX[current_key][key].item()
                    #except ValueError:
                    except:
                        GEX[current_key][key] = value


    # WaveformLM
    waveform_keys = [key for key in GEX['General'].keys() if 'WaveformLMPoint' in key]
    waveform_keys.sort(key=lambda x: int(x.replace('WaveformLMPoint', '')))

    waveform_values = [GEX['General'][key] for key in waveform_keys]
    GEX['General']['WaveformLM'] = np.vstack(waveform_values)
    
    for key in waveform_keys:
        del GEX['General'][key]

    # WaveformHM
    waveform_keys = [key for key in GEX['General'].keys() if 'WaveformHMPoint' in key]
    waveform_keys.sort(key=lambda x: int(x.replace('WaveformHMPoint', '')))

    waveform_values = [GEX['General'][key] for key in waveform_keys]
    GEX['General']['WaveformHM']=np.vstack(waveform_values)

    for key in waveform_keys:
        del GEX['General'][key]

    # GateArray
    gate_keys = [key for key in GEX['General'].keys() if 'GateTime' in key]
    gate_keys.sort(key=lambda x: int(x.replace('GateTime', '')))

    gate_values = [GEX['General'][key] for key in gate_keys]
    GEX['General']['GateArray']=np.vstack(gate_values)

    for key in gate_keys:
        del GEX['General'][key]

    return GEX



def read_gex_workbench(file_gex, **kwargs):
    """
    Parse Seequent Workbench GEX file into structured dictionary.

    Reads and parses electromagnetic system configuration files in the newer
    Seequent Workbench GEX format, which supports both dual-moment (LM/HM) and
    single-moment configurations. This function handles:
    - Dual-moment systems with GateTimeLM## and GateTimeHM## entries
    - Single-moment systems with GateTime## entries (e.g., Diamond SkyTEM)
    - WaveformLMPoint## and WaveformHMPoint## entries

    Parameters
    ----------
    file_gex : str
        Path to the GEX file containing electromagnetic system configuration.
    **kwargs : dict
        Additional parsing parameters:
        - showInfo : int, verbosity level (0=silent, >0=verbose, default 0)

    Returns
    -------
    dict
        Dictionary containing parsed GEX file contents with structure:
        - 'filename' : str, original file path
        - 'General' : dict, system description and general parameters
        - 'WaveformLM' : numpy.ndarray, low-moment waveform points
        - 'WaveformHM' : numpy.ndarray, high-moment waveform points (if present)
        - 'GateArrayLM' : numpy.ndarray, low-moment gate timing (if dual-moment)
        - 'GateArrayHM' : numpy.ndarray, high-moment gate timing (if dual-moment)
        - 'GateArray' : numpy.ndarray, gate timing (if single-moment)

    Raises
    ------
    FileNotFoundError
        If the specified GEX file does not exist or cannot be accessed.

    Notes
    -----
    This function supersedes read_gex() for newer Workbench-exported files.

    Format detection:
    - Dual-moment: Keys contain 'GateTimeLM' or 'GateTimeHM' suffixes
    - Single-moment: Keys are 'GateTime##' without moment identifier

    Examples
    --------
    >>> GEX = read_gex_workbench('TX08_20201112.gex')
    >>> print(GEX['General']['GateArrayLM'].shape)  # Dual-moment
    (30, 3)
    >>> print(GEX['General']['GateArrayHM'].shape)
    (30, 3)

    >>> GEX = read_gex_workbench('diamond_system.gex')
    >>> print(GEX['General']['GateArray'].shape)  # Single-moment
    (25, 3)
    """
    showInfo = kwargs.get('showInfo', 0)

    GEX = {}
    GEX['filename'] = file_gex
    comment_counter = 1
    current_key = None

    # Check if file_gex exists
    if not os.path.exists(file_gex):
        raise FileNotFoundError(f"Error: file {file_gex} does not exist")

    # Parse the file
    with open(file_gex, 'r') as file:
        for line in file.readlines():
            line = line.strip()
            if line.startswith('/'):
                GEX[f'comment{comment_counter}'] = line[1:].strip()
                comment_counter += 1
            elif line.startswith('['):
                current_key = line[1:-1]
                GEX[current_key] = {}
            else:
                key_value = line.split('=')
                if len(key_value) == 2:
                    key, value = key_value[0].strip(), key_value[1].strip()

                    try:
                        GEX[current_key][key] = np.fromstring(value, sep=' ')
                        # Check if array is empty before converting
                        if isinstance(GEX[current_key][key], np.ndarray) and len(GEX[current_key][key]) == 0:
                            # value is probably a string
                            GEX[current_key][key] = value
                        # Convert single-element arrays to scalars for NumPy 2.x compatibility
                        elif isinstance(GEX[current_key][key], np.ndarray) and GEX[current_key][key].size == 1:
                            GEX[current_key][key] = GEX[current_key][key].item()
                    except:
                        GEX[current_key][key] = value

    # Process WaveformLM
    waveform_keys = [key for key in GEX['General'].keys() if 'WaveformLMPoint' in key]
    if waveform_keys:
        waveform_keys.sort(key=lambda x: int(x.replace('WaveformLMPoint', '')))
        waveform_values = [GEX['General'][key] for key in waveform_keys]
        GEX['General']['WaveformLM'] = np.vstack(waveform_values)
        for key in waveform_keys:
            del GEX['General'][key]
        if showInfo > 0:
            print(f"Processed {len(waveform_values)} WaveformLM points")

    # Process WaveformHM
    waveform_keys = [key for key in GEX['General'].keys() if 'WaveformHMPoint' in key]
    if waveform_keys:
        waveform_keys.sort(key=lambda x: int(x.replace('WaveformHMPoint', '')))
        waveform_values = [GEX['General'][key] for key in waveform_keys]
        GEX['General']['WaveformHM'] = np.vstack(waveform_values)
        for key in waveform_keys:
            del GEX['General'][key]
        if showInfo > 0:
            print(f"Processed {len(waveform_values)} WaveformHM points")

    # Process GateTimes - detect format (dual-moment vs single-moment)
    all_gate_keys = [key for key in GEX['General'].keys() if 'GateTime' in key]

    # Check for dual-moment format (GateTimeLM## or GateTimeHM##)
    gate_keys_lm = [key for key in all_gate_keys if 'GateTimeLM' in key]
    gate_keys_hm = [key for key in all_gate_keys if 'GateTimeHM' in key]

    if gate_keys_lm or gate_keys_hm:
        # Dual-moment format
        if gate_keys_lm:
            gate_keys_lm.sort(key=lambda x: int(x.replace('GateTimeLM', '')))
            gate_values_lm = [GEX['General'][key] for key in gate_keys_lm]
            GEX['General']['GateArrayLM'] = np.vstack(gate_values_lm)
            for key in gate_keys_lm:
                del GEX['General'][key]
            if showInfo > 0:
                print(f"Processed {len(gate_values_lm)} GateTimeLM entries")

        if gate_keys_hm:
            gate_keys_hm.sort(key=lambda x: int(x.replace('GateTimeHM', '')))
            gate_values_hm = [GEX['General'][key] for key in gate_keys_hm]
            GEX['General']['GateArrayHM'] = np.vstack(gate_values_hm)
            for key in gate_keys_hm:
                del GEX['General'][key]
            if showInfo > 0:
                print(f"Processed {len(gate_values_hm)} GateTimeHM entries")

        # Create combined GateArray for compatibility with write_stm_files()
        # Use HM gates as the base (typically contains all gates)
        if gate_keys_hm:
            GEX['General']['GateArray'] = GEX['General']['GateArrayHM'].copy()
            if showInfo > 0:
                print(f"Created unified GateArray from GateArrayHM ({GEX['General']['GateArray'].shape[0]} gates)")
    else:
        # Single-moment format (standard GateTime##)
        gate_keys = [key for key in all_gate_keys if key.startswith('GateTime')]
        if gate_keys:
            gate_keys.sort(key=lambda x: int(x.replace('GateTime', '')))
            gate_values = [GEX['General'][key] for key in gate_keys]
            GEX['General']['GateArray'] = np.vstack(gate_values)
            for key in gate_keys:
                del GEX['General'][key]
            if showInfo > 0:
                print(f"Processed {len(gate_values)} GateTime entries")

    return GEX


# gex_to_stm: convert a GEX file to a set of STM files
def gex_to_stm(file_gex, **kwargs):
    """
    Convert GEX system configuration to STM files for electromagnetic modeling.

    Convenience function that combines GEX file reading and STM file generation
    into a single operation. Handles both file paths and pre-loaded GEX dictionaries
    to create system transfer matrix files required for GA-AEM forward modeling.

    Parameters
    ----------
    file_gex : str or dict
        GEX system configuration. Pass a file path (str) to read and process
        a GEX file, or pass a pre-loaded GEX dictionary from a previous
        ``read_gex()`` call.
    Nhank : int, optional
        Number of Hankel transform coefficients.
    Nfreq : int, optional
        Number of frequencies for transform.
    showInfo : int, optional
        Verbosity level.

    Returns
    -------
    stm_files : list of str
        Paths to the generated STM files.
    GEX : dict
        Processed GEX dictionary used for STM generation.

    Raises
    ------
    TypeError
        If file_gex is neither a string nor a dictionary.
    FileNotFoundError
        If file_gex is a string pointing to a non-existent file.

    Notes
    -----
    This function provides a streamlined workflow for electromagnetic system
    setup by automating the GEX→STM conversion process. The generated STM files
    contain system transfer functions needed for accurate forward modeling
    with GA-AEM.

    When file_gex is a string, the function first tries ``read_gex()`` for
    legacy format compatibility. If that fails (e.g., Workbench format), it
    automatically falls back to ``read_gex_workbench()``.

    When file_gex is a dictionary, it is assumed to be a valid GEX structure
    from a previous ``read_gex()`` or ``read_gex_workbench()`` call.

    The write_stm_files() function handles the actual STM file generation
    with the provided or default parameters.

    Examples
    --------
    >>> # Direct file path (automatically detects format)
    >>> stm_files, GEX = gex_to_stm('TX08_20201112.gex')

    >>> # Pre-loaded GEX dictionary
    >>> GEX = read_gex_workbench('TX08_20201112.gex')
    >>> stm_files, _ = gex_to_stm(GEX)
    """
    if isinstance(file_gex, str):
        # Try legacy read_gex first for backward compatibility
        try:
            GEX = read_gex(file_gex)
        except (ValueError, KeyError) as e:
            # Fall back to read_gex_workbench for newer Workbench format
            showInfo = kwargs.get('showInfo', 0)
            if showInfo > 0:
                print(f"Legacy read_gex() failed ({type(e).__name__}), trying read_gex_workbench()...")
            GEX = read_gex_workbench(file_gex, showInfo=showInfo)

        stm_files = _write_stm_files_any_moment(GEX, file_gex=file_gex, **kwargs)
    else:
        GEX = file_gex
        stm_files = _write_stm_files_any_moment(GEX, file_gex=GEX.get('filename', ''), **kwargs)

    return stm_files, GEX


def _write_stm_files_any_moment(GEX, **kwargs):
    """``write_stm_files`` that also accepts single-moment GEX files.

    ``write_stm_files`` needs a ``[Channel2]``.  For a single-moment system (e.g.
    SkyTEM Diamond, LM only) Channel1 is duplicated as a dummy second moment, the
    waveform is padded with zero current to a full half repetition period (GA-AEM
    wants a complete half cycle) and only the first (real) STM file is returned.
    """
    if 'Channel2' in GEX:
        return write_stm_files(GEX, **kwargs)

    g = {}
    for k in GEX:
        if isinstance(GEX[k], dict):
            g[k] = dict(GEX[k])
        else:
            g[k] = GEX[k]
    g['Channel2'] = dict(g['Channel1'])
    wf = np.asarray(g['General']['WaveformLM'], dtype=float)
    rep = float(np.atleast_1d(g['Channel1']['RepFreq'])[0])
    t_half = wf[0, 0] + 0.5 / rep + 1e-6   # margin: the STM has 7 digits
    if wf[-1, 0] < t_half:
        wf = np.vstack([wf, [t_half, 0.0]])
    g['General']['WaveformLM'] = wf
    g['General']['WaveformHM'] = wf
    stm_files = write_stm_files(g, **kwargs)
    os.remove(stm_files[1])
    return [stm_files[0]]


def get_gex_file_from_data(f_data_h5, id=1):
    """
    Retrieves the 'gex' attribute from the specified HDF5 file.

    :param str f_data_h5: The path to the HDF5 file.
    :param int id: The ID of the dataset within the HDF5 file. Defaults to 1.
    :return: The value of the 'gex' attribute if found, otherwise an empty string.
    :rtype: str
    """
    with h5py.File(f_data_h5, 'r') as f:
        dname = '/D%d' % id
        if 'gex' in f[dname].attrs:
            file_gex = f[dname].attrs['gex']
        else:
            print('"gex" attribute not found in %s:%s' % (f_data_h5,dname))
            file_gex = ''
    return file_gex


def _not_inverted(f_post, i_use_key='i_use'):
    """
    True for each sounding that was not inverted (e.g. outside ``ip_range``).

    ``/i_use`` holds random prior indices there. T alone does not tell: it can also be NaN
    for an inverted sounding without active data, but then the evidence EV is finite.

    Other realization sets (e.g. ``/i_use_3d``) may have been simulated from the
    neighbouring soundings, so for these no sounding is marked.

    Parameters
    ----------
    f_post : h5py.File
        Open posterior file.
    i_use_key : str, optional
        Dataset with the realization indices that will be used.

    Returns
    -------
    ndarray (nd,) of bool
    """
    if i_use_key.strip('/') != 'i_use' or 'T' not in f_post:
        return np.zeros(f_post[i_use_key].shape[0], dtype=bool)
    out = np.isnan(np.asarray(f_post['T'][:], dtype=float).ravel())
    if 'EV' in f_post:
        out &= np.isnan(np.asarray(f_post['EV'][:], dtype=float).ravel())
    return out


def get_geometry(f_data_h5):
    """
    Extract survey geometry data from HDF5 file.

    Retrieves spatial coordinates, survey line identifiers, and elevation data
    from an INTEGRATE data file. Automatically handles both direct data files
    and posterior files that reference data files.

    Parameters
    ----------
    f_data_h5 : str
        Path to the HDF5 file containing geometry data. Can be either a data
        file or posterior file (function automatically detects and uses correct file).

    Returns
    -------
    X : numpy.ndarray
        UTM X coordinates in meters, shape (N_points,).
    Y : numpy.ndarray  
        UTM Y coordinates in meters, shape (N_points,).
    LINE : numpy.ndarray
        Survey line identifiers, shape (N_points,).
    ELEVATION : numpy.ndarray
        Ground surface elevation in meters, shape (N_points,).

    Raises
    ------
    OSError
        If the HDF5 file cannot be opened.
    KeyError
        If one of the geometry datasets is missing.

    Examples
    --------
    >>> X, Y, LINE, ELEVATION = get_geometry('data.h5')
    >>> print(f"Survey covers {X.max()-X.min():.0f}m x {Y.max()-Y.min():.0f}m")

    Notes
    -----
    The function expects geometry data to be stored in standard INTEGRATE format:
    - '/UTMX': UTM X coordinates
    - '/UTMY': UTM Y coordinates  
    - '/LINE': Survey line numbers
    - '/ELEVATION': Ground elevation
    
    When passed a posterior file, automatically extracts the reference to the
    original data file from the 'f5_data' attribute.
    """

    with h5py.File(f_data_h5, 'r') as f_data:
        if 'f5_data' in f_data.attrs:
            f_data_h5 = f_data.attrs['f5_data']
            print('Using f5_data_h5: %s' % f_data_h5)
        else:
            X = f_data['/UTMX'][:].flatten()
            Y = f_data['/UTMY'][:].flatten()
            LINE = f_data['/LINE'][:].flatten()
            ELEVATION = f_data['/ELEVATION'][:].flatten()
            return X, Y, LINE, ELEVATION

    with h5py.File(f_data_h5, 'r') as f_data:
        X = f_data['/UTMX'][:].flatten()
        Y = f_data['/UTMY'][:].flatten()
        LINE = f_data['/LINE'][:].flatten()
        ELEVATION = f_data['/ELEVATION'][:].flatten()

    return X, Y, LINE, ELEVATION


def extract_feature_at_elevation(f_post_h5, elevation, im=1, key='', iz=None, ic=None, iclass=None, feature_data=None):
    """
    Extract model parameter feature values at a specific elevation for all data points.

    This function extracts values from a posterior model parameter at a specified
    elevation (e.g., 40m above sea level) across all data points. The function
    performs linear interpolation between model layers to obtain values at the
    exact requested elevation. For each data point, it uses the ELEVATION from
    the data file and the depth discretization from the prior model to compute
    the interpolated value.

    Parameters
    ----------
    f_post_h5 : str
        Path to the HDF5 file containing posterior sampling results.
    elevation : float
        Elevation in meters at which to extract the feature values. This is
        an absolute elevation value (e.g., 40 means 40m above sea level).
    im : int, optional
        Model index to extract from (e.g., 1 for M1, 2 for M2, default is 1).
    key : str, optional
        Dataset key within the model group to extract. If empty string,
        automatically selects appropriate statistic based on parameter type:

        **Continuous parameters**: 'Mean', 'Median', 'Std'
        - Default: 'Median'

        **Discrete parameters**: 'Mode', 'Entropy', 'P' (probability)
        - Default: 'Mode'
        - For 'P': requires ic/iclass parameter to specify which class

    iz : int or None, optional
        Specific layer/feature index to extract. If None, attempts to find the
        appropriate depth layer automatically based on the elevation and model
        discretization (default is None). This parameter is primarily for
        advanced use when you want to extract a specific indexed feature rather
        than interpolating at an elevation.
    ic : int or None, optional
        Class index for probability extraction when key='P'. Specifies which
        class probability to extract. If None and key='P', defaults to 0
        (first class). Alias for iclass parameter (default is None).
    iclass : int or None, optional
        Alternative name for ic parameter. Class index for probability extraction
        when key='P' (default is None).
    feature_data : numpy.ndarray or None, optional
        Values to extract from, shape (N_points, N_layers), used instead of reading
        ``/Mx/key`` from f_post_h5 (``key`` is then ignored), e.g. one realization
        of model ``im``. For a discrete model the value of the layer nearest to
        the elevation is returned (no interpolation between class ids).
        Default is None.

    Returns
    -------
    numpy.ndarray
        Array of feature values at the specified elevation for all data points.
        Shape is (N_points,) where N_points is the number of data locations.
        Values are interpolated from the model layers surrounding the requested
        elevation. Returns NaN for data points where the requested elevation is
        outside the model domain (above surface or below maximum depth).

    Raises
    ------
    FileNotFoundError
        If the specified HDF5 file does not exist.
    KeyError
        If the requested model index (im) or key is not found in the file.
    ValueError
        If the elevation is invalid or cannot be interpolated from the model.

    Notes
    -----
    **Elevation and Depth Calculation:**

    The function uses the following coordinate system:
    - ELEVATION: Ground surface elevation for each data point (from data file)
    - z: Depth below surface from the prior model (e.g., 0, 1, 2, ... meters)
    - Absolute elevation = ELEVATION - z

    For example, if a data point has ELEVATION=50m and the model has z=[0,10,20,30]:
    - At z=0: absolute elevation = 50m (surface)
    - At z=10: absolute elevation = 40m (10m below surface)
    - At z=20: absolute elevation = 30m (20m below surface)

    To extract a value at elevation=40m, the function:
    1. Computes depth below surface: depth = ELEVATION - elevation = 50 - 40 = 10m
    2. Interpolates the feature value at depth=10m from the model

    **Interpolation:**

    Linear interpolation is used between model layers. If the requested elevation
    falls exactly on a model layer boundary, that layer's value is returned.
    If the elevation is between two layers, values are linearly interpolated.
    Class ids (``key='Mode'`` of a discrete model) are not interpolated: the value of
    the nearest layer is returned.

    **Automatic Key Selection:**

    When key='', the function automatically selects an appropriate statistic:
    - Discrete parameters: defaults to 'Mode' (most probable class)
    - Continuous parameters: defaults to 'Median' (robust central estimate)

    **Valid Keys by Parameter Type:**

    Continuous parameters:
    - 'Mean': Average value
    - 'Median': Median value (default)
    - 'Std': Standard deviation

    Discrete parameters:
    - 'Mode': Most probable class (default)
    - 'Entropy': Uncertainty measure
    - 'P': Probability for a specific class (requires ic/iclass parameter)

    **Probability Extraction:**

    When extracting probabilities (key='P'), the function requires a class index
    specified by ic or iclass. The P array has shape (nd, n_classes, nz) where:
    - nd = number of data points
    - n_classes = number of discrete classes
    - nz = number of depth layers

    The ic/iclass parameter selects which class probability to extract.

    Examples
    --------
    Extract median resistivity at 40m elevation (continuous):

    >>> values = extract_feature_at_elevation('post.h5', elevation=40, im=1, key='Median')
    >>> print(values.shape)  # (N_points,)

    Extract mean and standard deviation (continuous):

    >>> mean_vals = extract_feature_at_elevation('post.h5', elevation=40, im=1, key='Mean')
    >>> std_vals = extract_feature_at_elevation('post.h5', elevation=40, im=1, key='Std')

    Extract mode (most probable class) at 25m elevation (discrete):

    >>> classes = extract_feature_at_elevation('post.h5', elevation=25, im=2, key='Mode')

    Extract entropy (uncertainty) for discrete parameter:

    >>> entropy = extract_feature_at_elevation('post.h5', elevation=25, im=2, key='Entropy')

    Extract probability for first class (discrete):

    >>> prob_class0 = extract_feature_at_elevation('post.h5', elevation=25, im=2, key='P', ic=0)

    Extract probability for second class using iclass parameter:

    >>> prob_class1 = extract_feature_at_elevation('post.h5', elevation=25, im=2, key='P', iclass=1)

    Use automatic key selection (Mode for discrete, Median for continuous):

    >>> values = extract_feature_at_elevation('post.h5', elevation=30, im=1)

    Extract mean values at sea level (elevation=0):

    >>> values = extract_feature_at_elevation('post.h5', elevation=0, im=1, key='Mean')
    """
    import integrate as ig

    # Load file references
    with h5py.File(f_post_h5, 'r') as f_post:
        f_prior_h5 = f_post['/'].attrs['f5_prior']
        f_data_h5 = f_post['/'].attrs['f5_data']

    # Get geometry (ELEVATION for each data point)
    X, Y, LINE, ELEVATION = get_geometry(f_data_h5)
    nd = len(ELEVATION)

    # Get model information
    Mstr = '/M%d' % im

    with h5py.File(f_prior_h5, 'r') as f_prior:
        # Get depth array (z or x)
        if 'z' in f_prior[Mstr].attrs.keys():
            z = f_prior[Mstr].attrs['z'][:].flatten()
        elif 'x' in f_prior[Mstr].attrs.keys():
            z = f_prior[Mstr].attrs['x'][:].flatten()
        else:
            raise KeyError(f"Neither 'z' nor 'x' found in attributes of {Mstr}")

        is_discrete = f_prior[Mstr].attrs['is_discrete']

    if feature_data is not None:
        # Values given by the caller (e.g. one realization); nothing is read from /Mx/key
        feature_data = np.asarray(feature_data)
        nearest = bool(is_discrete)   # class ids: no interpolation between layers
    else:
        # Determine key if not provided
        if len(key) == 0:
            with h5py.File(f_post_h5, 'r') as f_post:
                available_keys = list(f_post[Mstr].keys())
                if is_discrete:
                    key = 'Mode' if 'Mode' in available_keys else available_keys[0]
                else:
                    key = 'Median' if 'Median' in available_keys else available_keys[0]
            print(f"No key provided. Using default key for {'discrete' if is_discrete else 'continuous'} parameter: {key}")
        nearest = bool(is_discrete) and key == 'Mode'   # class ids, as above

        # Handle class index for probability extraction
        if key == 'P' or key == 'p':
            key = 'P'  # Normalize to uppercase
            # Determine class index - ic takes priority over iclass
            class_idx = ic if ic is not None else iclass
            if class_idx is None:
                class_idx = 0  # Default to first class
                print(f"No class index provided for key='P'. Using default class index: {class_idx} (first class)")
            else:
                print(f"Extracting probability for class index: {class_idx}")
        else:
            class_idx = None

        # Load the feature data
        with h5py.File(f_post_h5, 'r') as f_post:
            if Mstr not in f_post:
                raise KeyError(f"Model {Mstr} not found in {f_post_h5}")
            if key not in f_post[Mstr].keys():
                raise KeyError(f"Key '{key}' not found in {Mstr} (available: {list(f_post[Mstr].keys())})")

            # Load feature data
            if key == 'P':
                # P has shape (nd, n_classes, nz) - extract specific class
                P_data = f_post[Mstr][key][:]
                if P_data.ndim != 3:
                    raise ValueError(f"Expected P data to have 3 dimensions (nd, n_classes, nz), got {P_data.ndim}")

                n_classes = P_data.shape[1]
                if class_idx < 0 or class_idx >= n_classes:
                    raise ValueError(f"Class index {class_idx} out of range. Valid range: 0 to {n_classes-1}")

                # Extract probability for the specified class: shape (nd, nz)
                feature_data = P_data[:, class_idx, :]
            else:
                # Load feature data: shape is (nd, nz) where nd=number of data points, nz=number of depth layers
                feature_data = f_post[Mstr][key][:]

    # Initialize output array
    values_at_elevation = np.full(nd, np.nan)

    # For each data point, interpolate at the requested elevation
    for i in range(nd):
        elev_i = ELEVATION[i]

        # Compute absolute elevations for this data point
        # elevation_abs = elev_i - z (surface is at z=0)
        elevation_abs = elev_i - z

        # Check if requested elevation is within the model domain
        if elevation > elev_i:
            # Requested elevation is above ground surface
            continue  # Leave as NaN
        if elevation < elevation_abs[-1]:
            # Requested elevation is below the deepest model layer
            continue  # Leave as NaN

        # Interpolate feature value at the requested elevation
        # Note: elevation_abs is in descending order (surface to depth)
        # so we need to be careful with interpolation
        if nearest:
            values_at_elevation[i] = feature_data[i, np.argmin(np.abs(elevation_abs - elevation))]
        else:
            values_at_elevation[i] = np.interp(elevation, elevation_abs[::-1], feature_data[i, :][::-1])

    return values_at_elevation


def get_discrete_classes(f_h5, im=1):
    """
    Get class IDs and class names for a discrete model parameter.

    Retrieves the classification information (class IDs and class names) for
    a discrete model parameter from either a prior or posterior HDF5 file.
    This function is useful for understanding the categorical classes used in
    discrete parameter inversion (e.g., geological units, lithology types).

    Parameters
    ----------
    f_h5 : str
        Path to the HDF5 file. Can be a prior file (reads classes directly)
        or a posterior file (extracts the prior file reference first, then
        reads classes from the prior).

    im : int, optional
        Model index to get classes for (e.g., 1 for M1, 2 for M2, default is 1).

    Returns
    -------
    class_id : numpy.ndarray or list
        Array of class IDs. Empty list if the model parameter is not discrete
        or if class_id attribute is not set.
    class_name : numpy.ndarray or list
        Array of class names corresponding to the class IDs. Empty list if
        the model parameter is not discrete or if class_name attribute is not set.

    Examples
    --------
    Get classes from a prior file:

    >>> class_id, class_name = get_discrete_classes('PRIOR.h5', im=2)
    >>> for cid, cname in zip(class_id, class_name):
    ...     print(f"Class {cid}: {cname}")

    Get classes from a posterior file (automatically finds prior):

    >>> class_id, class_name = get_discrete_classes('POST.h5', im=2)
    >>> if len(class_id) > 0:
    ...     print(f"Found {len(class_id)} classes")

    Check if parameter is discrete:

    >>> class_id, class_name = get_discrete_classes('POST.h5', im=1)
    >>> if len(class_id) == 0:
    ...     print("Model parameter M1 is continuous")
    ... else:
    ...     print(f"Model parameter M1 is discrete with {len(class_id)} classes")

    Notes
    -----
    The function automatically determines whether the input file is a prior or
    posterior file. For posterior files, it extracts the prior file reference
    from the file attributes and reads the class information from the prior.

    Class information is stored in the prior file attributes:
    - 'class_id': Numeric identifiers for each class (e.g., [0, 1, 2, 3])
    - 'class_name': Text labels for each class (e.g., ['Clay', 'Sand', 'Gravel', 'Bedrock'])
    - 'is_discrete': Boolean flag indicating if the parameter is discrete

    If the model parameter is continuous (is_discrete=False) or if the class
    attributes are not set, the function returns empty lists.
    """

    import os

    Mstr = '/M%d' % im

    # Try to open as posterior first, if it fails, assume it's a prior file
    try:
        with h5py.File(f_h5, 'r') as f:
            # Check if this is a posterior file by looking for typical posterior attributes
            if 'f5_prior' in f['/'].attrs:
                # It's a posterior file, get the prior file reference
                f_prior_h5_rel = f['/'].attrs['f5_prior']

                # Make path absolute relative to the posterior file location
                if not os.path.isabs(f_prior_h5_rel):
                    # Get directory of the posterior file
                    post_dir = os.path.dirname(os.path.abspath(f_h5))
                    # Construct absolute path to prior file
                    f_prior_h5 = os.path.join(post_dir, f_prior_h5_rel)
                else:
                    f_prior_h5 = f_prior_h5_rel
            else:
                # It's a prior file
                f_prior_h5 = f_h5
    except Exception:
        # If something goes wrong, assume it's the prior file
        f_prior_h5 = f_h5

    # Now read class information from the prior file
    class_id = []
    class_name = []

    try:
        with h5py.File(f_prior_h5, 'r') as f_prior:
            if Mstr not in f_prior:
                # Model parameter doesn't exist
                return class_id, class_name

            # Check if the parameter is discrete
            if 'is_discrete' in f_prior[Mstr].attrs:
                is_discrete = f_prior[Mstr].attrs['is_discrete']
                if not is_discrete:
                    # Parameter is continuous, return empty lists
                    return class_id, class_name
            else:
                # Attribute not set, assume continuous
                return class_id, class_name

            # Get class_id if available
            if 'class_id' in f_prior[Mstr].attrs.keys():
                class_id = f_prior[Mstr].attrs['class_id'][:].flatten()
            else:
                class_id = []

            # Get class_name if available
            if 'class_name' in f_prior[Mstr].attrs.keys():
                class_name = f_prior[Mstr].attrs['class_name'][:].flatten()
            else:
                class_name = []

    except Exception as e:
        # If any error occurs, return empty lists
        print(f"Warning: Could not read class information: {e}")
        return [], []

    return class_id, class_name


def get_number_of_datasets(f_data_h5, return_ids=False):
    """
    Get the number of datasets (D1, D2, D3, etc.) in an INTEGRATE data HDF5 file.

    Counts the number of dataset groups with names following the pattern 'D1', 'D2', 'D3', etc.
    in an INTEGRATE HDF5 data file. This function is useful for determining how many different
    data types or measurement systems are stored in a single file.

    Parameters
    ----------
    f_data_h5 : str
        Path to the HDF5 file containing INTEGRATE data with dataset groups.
    return_ids : bool, optional
        If True, returns the list of dataset IDs instead of just the count (default is False).

    Returns
    -------
    int or list
        If return_ids=False: Number of datasets found in the file. Returns 0 if no datasets are found.
        If return_ids=True: List of dataset IDs (e.g., [1, 2, 3] for D1, D2, D3). Returns empty list if none found.
        
    Raises
    ------
    FileNotFoundError
        If the specified HDF5 file does not exist.
    IOError
        If the HDF5 file cannot be opened or read.
        
    Examples
    --------
    >>> # Get number of datasets
    >>> n_datasets = get_number_of_datasets('data.h5')
    >>> print(f"File contains {n_datasets} datasets")
    File contains 3 datasets

    >>> # Get dataset IDs
    >>> dataset_ids = get_number_of_datasets('data.h5', return_ids=True)
    >>> print(f"Dataset IDs: {dataset_ids}")
    Dataset IDs: [1, 2, 3]
    
    Notes
    -----
    This function looks for HDF5 groups with names starting with 'D' followed by digits.
    The typical INTEGRATE data file structure includes:
    - '/D1/': First dataset (e.g., high moment data)
    - '/D2/': Second dataset (e.g., low moment data)  
    - '/D3/': Third dataset (e.g., processed data)
    - And so on...
    
    The function only counts top-level groups that match the 'D{number}' pattern,
    ignoring other groups like geometry data (UTMX, UTMY, etc.).
    """
    dataset_ids = []
    try:
        with h5py.File(f_data_h5, 'r') as f:
            for key in f.keys():
                if key[0] == 'D' and key[1:].isdigit():
                    dataset_ids.append(int(key[1:]))
        dataset_ids.sort()
    except (FileNotFoundError, IOError) as e:
        raise e
    except Exception:
        # Return appropriate empty value for any other errors (e.g., corrupted file)
        return [] if return_ids else 0

    return dataset_ids if return_ids else len(dataset_ids)


def get_number_of_data(f_data_h5, id=None, count_nan=False):
    """
    Get the number of data per location for datasets in an INTEGRATE data HDF5 file.

    Returns a 2D numpy array of size (Ndataset, Ndatapoints) containing the number
    of valid (non-NaN) or total data values at each measurement location for each dataset.

    Parameters
    ----------
    f_data_h5 : str
        Path to the HDF5 file containing INTEGRATE data with dataset groups.
    id : int or list of int, optional
        Dataset identifier(s) to query (e.g., 1 for D1, [1,2] for D1 and D2).
        If None, returns data for all datasets found in the file.
    count_nan : bool, optional
        If False (default), counts only non-NaN values at each location.
        If True, counts total number of data channels regardless of NaN values.

    Returns
    -------
    numpy.ndarray
        2D array of shape (Ndataset, Ndatapoints) where:
        - Ndataset: number of datasets
        - Ndatapoints: maximum number of data locations across all datasets
        - Values: number of valid data channels per location (or total if count_nan=True)

    Raises
    ------
    FileNotFoundError
        If the specified HDF5 file does not exist.
    IOError
        If the HDF5 file cannot be opened or read.
    KeyError
        If the specified dataset ID does not exist in the file.

    Examples
    --------
    >>> # Get non-NaN data counts for all datasets
    >>> data_counts = get_number_of_data('data.h5')
    >>> print(f"Shape: {data_counts.shape}")  # (3, 4000) for 3 datasets, 4000 locations
    Shape: (3, 4000)

    >>> # Get total data counts (including NaN) for specific dataset
    >>> counts_d1 = get_number_of_data('data.h5', id=1, count_nan=True)
    >>> print(f"Shape: {counts_d1.shape}")  # (1, 4000) for 1 dataset, 4000 locations
    Shape: (1, 4000)

    Notes
    -----
    This function analyzes d_obs arrays in each dataset:
    - d_obs shape: (N_locations, N_data_per_location)
    - By default, counts non-NaN values: np.sum(~np.isnan(d_obs), axis=1)
    - With count_nan=True, returns total data channels: d_obs.shape[1] for each location

    The returned 2D array allows easy comparison across datasets and locations.
    Missing datasets are filled with zeros in the output array.
    """
    import h5py
    import numpy as np

    try:
        # Get dataset IDs using get_number_of_datasets (avoids code duplication)
        if id is None:
            dataset_ids = get_number_of_datasets(f_data_h5, return_ids=True)
        else:
            # Handle single id or list of ids
            if not isinstance(id, list):
                dataset_ids = [id]
            else:
                dataset_ids = id

        with h5py.File(f_data_h5, 'r') as f:

            if not dataset_ids:
                return np.array([]).reshape(0, 0)

            # First pass: determine maximum number of data points across all datasets
            max_datapoints = 0
            valid_datasets = []

            for dataset_id in dataset_ids:
                d_obs_path = f'D{dataset_id}/d_obs'
                if d_obs_path in f:
                    data_shape = f[d_obs_path].shape
                    if len(data_shape) >= 2:
                        max_datapoints = max(max_datapoints, data_shape[0])
                        valid_datasets.append(dataset_id)
                    elif len(data_shape) == 1:
                        max_datapoints = max(max_datapoints, 1)
                        valid_datasets.append(dataset_id)

            if not valid_datasets:
                return np.array([]).reshape(0, 0)

            # Initialize result array
            result = np.zeros((len(valid_datasets), max_datapoints), dtype=int)

            # Second pass: fill the result array
            for i, dataset_id in enumerate(valid_datasets):
                d_obs_path = f'D{dataset_id}/d_obs'
                if d_obs_path in f:
                    d_obs = f[d_obs_path][:]

                    if len(d_obs.shape) >= 2:
                        n_locations = d_obs.shape[0]

                        if count_nan:
                            # Count total data channels per location
                            n_data_per_location = d_obs.shape[1]
                            result[i, :n_locations] = n_data_per_location
                        else:
                            # Count non-NaN values per location
                            for loc in range(n_locations):
                                result[i, loc] = np.sum(~np.isnan(d_obs[loc, :]))
                    else:
                        # Handle 1D case
                        if count_nan:
                            result[i, 0] = d_obs.shape[0]
                        else:
                            result[i, 0] = np.sum(~np.isnan(d_obs))

            return result

    except (FileNotFoundError, IOError) as e:
        raise e
    except Exception as e:
        raise IOError(f"Error reading HDF5 file: {str(e)}")


def post_to_csv(f_post_h5='', Mstr='/M1'):
    """
    Export posterior results to CSV format for GIS integration.

    Converts posterior sampling results to CSV files containing spatial coordinates
    and model parameter statistics. Creates files suitable for import into GIS
    software or other analysis tools.

    Parameters
    ----------
    f_post_h5 : str, optional
        Path to the HDF5 file containing posterior results. If empty string,
        uses a default example file (default is '').
    Mstr : str, optional
        Model parameter dataset path within the HDF5 file (e.g., '/M1', '/M2').
        Specifies which model parameter to export (default is '/M1').

    Returns
    -------
    f_post_csv : str
        Path of the CSV file with one row per data location, and one column per
        statistic and layer (``<f_post_h5>_M1.csv``).
    f_csv : str
        Path of the CSV file with one row per data location and layer
        (``<f_post_h5>_M1_point.csv``).

    Raises
    ------
    KeyError
        If the specified model parameter dataset does not exist in the HDF5 file.
    FileNotFoundError
        If the specified HDF5 file does not exist or cannot be accessed.

    Notes
    -----
    Both files contain the UTM coordinates (X, Y), the line number, and

    - for continuous models: Median, Mean and Std
    - for discrete models: Mode and Entropy

    The first file has the surface elevation (ELEVATION) and the depth to the bottom
    of each layer (``zbot_*``), the second the elevation of each layer (Z).

    The function automatically handles both discrete and continuous model types
    based on the 'is_discrete' attribute in the prior file. Output format is
    suited for import into GIS software. No coordinate reference system is written.
    """
    
    # TODO: Would be nice if also the LINE number was exported (to allow filter by LINE)
    # Perhaps this function should be split into two functions, 
    #   one for exporting the grid data and one for exporting the point data.
    # Also, split into a function the generates the points scatter data, and one that stores them as a csv file


    import pandas as pd
    import integrate as ig

    #Mstr = '/M1'
    # if f_post_h5 is Null then use the last f_post_h5 file

    if len(f_post_h5)==0:
        f_post_h5 = 'POST_PRIOR_Daugaard_N2000000_TX07_20230731_2x4_RC20-33_Nh280_Nf12_Nu2000000_aT1.h5'

    with h5py.File(f_post_h5, 'r') as f_post:
        f_prior_h5 = f_post.attrs['f5_prior']
        f_data_h5 = f_post.attrs['f5_data']
        with h5py.File(f_prior_h5, 'r') as f_prior:
            if 'x' in f_prior[Mstr].attrs.keys():
                z = f_prior[Mstr].attrs['x']
            else:
                z = f_prior[Mstr].attrs['z']
            is_discrete = f_prior[Mstr].attrs['is_discrete']

            X, Y, LINE, ELEVATION = ig.get_geometry(f_data_h5)

            # Check that Dstr exist in f_poyt_h5
            if Mstr not in f_post:
                raise KeyError("%s not in %s: run integrate_posterior_stats first" % (Mstr, f_post_h5))

            D_mul = []
            D_name = []
            if is_discrete:
                D_mul.append(f_post[Mstr+'/Mode'])
                D_name.append('Mode')
                D_mul.append(f_post[Mstr+'/Entropy'])
                D_name.append('Entropy')
            else:
                D_mul.append(f_post[Mstr+'/Median'])
                D_name.append('Median')
                D_mul.append(f_post[Mstr+'/Mean'])
                D_name.append('Mean')
                D_mul.append(f_post[Mstr+'/Std'])
                D_name.append('Std')


            # replicate z[1::] to be a 2D matric of zie ndx89
            ZZ = np.tile(z[1::], (D_mul[0].shape[0], 1))

            #
            df = pd.DataFrame(data={'X': X, 'Y': Y, 'Line': LINE, 'ELEVATION': ELEVATION})

            dataframes = [df]

            for i in range(len(D_mul)):
                D = D_mul[i][:]

                for j in range(D.shape[1]):
                    temp_df = pd.DataFrame(D[:,j], columns=[D_name[i]+'_'+str(j)])
                    dataframes.append(temp_df)

            for j in range(ZZ.shape[1]):
                temp_df = pd.DataFrame(ZZ[:,j], columns=['zbot_'+str(j)])
                dataframes.append(temp_df)

            df = pd.concat(dataframes, axis=1)
            f_post_csv='%s_%s.csv' % (os.path.splitext(f_post_h5)[0],Mstr[1::])
            #f_post_csv='%s.csv' % (os.path.splitext(f_post_h5)[0])
            #f_post_csv = f_post_h5.replace('.h5', '.csv')
            print('Writing to %s' % f_post_csv)
            df.to_csv(f_post_csv, index=False)


            #%% Store point data sets of varianle in D_name
            # # Save a file with columns, x, y, z, and the median.
            print("----------------------------------------------------")
            D_mul_out = []
            for icat in range(len(D_name)):
                #icat=0
                Vstr = D_name[icat]
                print('Creating point data set: %s'  % Vstr)
                D=f_post[Mstr+'/'+Vstr]
                nd,nz=D.shape
                n = nd*nz

                Xp = np.zeros(n)
                Yp = np.zeros(n)
                Zp = np.zeros(n)
                LINEp = np.zeros(n)
                Dp = np.zeros(n)

                for i in range(nd):
                    for j in range(nz):
                        k = i*nz+j
                        Xp[k] = X[i]
                        Yp[k] = Y[i]
                        Zp[k] = ELEVATION[i]-z[j]
                        LINEp[k] = LINE[i]
                        Dp[k] = D[i,j]
                D_mul_out.append(Dp)

            if is_discrete:
                df = pd.DataFrame(data={'X': Xp, 'Y': Yp, 'Z': Zp, 'LINE': LINEp, D_name[0]: D_mul_out[0], D_name[1]: D_mul_out[1] })
            else:
                df = pd.DataFrame(data={'X': Xp, 'Y': Yp, 'Z': Zp, 'LINE': LINEp, D_name[0]: D_mul_out[0], D_name[1]: D_mul_out[1], D_name[2]: D_mul_out[2] })

            f_csv = '%s_%s_point.csv' % (os.path.splitext(f_post_h5)[0],Mstr[1::])
            print('- saving to : %s'  % f_csv)

            df.to_csv(f_csv, index=False)

    return f_post_csv, f_csv


'''
HDF5 related functions
'''
def _check_output_not_input(f_out, f_in, caller):
    """Raise ValueError if f_out is (one of) the input file(s) f_in.

    Opening the output for writing would destroy the input before it is read.
    """
    for f in ([f_in] if isinstance(f_in, str) else f_in):
        if os.path.realpath(f_out) == os.path.realpath(f):
            raise ValueError('%s: the output file %s is also an input file. '
                             'Use another name for the output.' % (caller, f_out))


def copy_hdf5_file(input_filename, output_filename, N=None, loadToMemory=True, compress=True, randomize=True, **kwargs):
    """
    Copy the contents of an HDF5 file to another HDF5 file.

    :param input_filename: The path to the input HDF5 file.
    :type input_filename: str
    :param output_filename: The path to the output HDF5 file.
    :type output_filename: str
    :param N: The number of elements to copy from each dataset. If not specified, all elements will be copied.
    :type N: int, optional
    :param loadToMemory: Whether to load the entire dataset to memory before slicing. Default is True.
    :type loadToMemory: bool, optional
    :param compress: Whether to compress the output dataset. Default is True.
        Compression and floating point precision follow :func:`get_hdf5_settings`
        (env vars / module defaults: gzip level 1, float32), and can be set with
        the kwargs ``compression``, ``compression_opts`` and ``float_bits``.
        Floating point precision of DATA files is kept (coordinates need float64).
    :type compress: bool, optional
    :param randomize: When N < N_in, pick N realizations at random (True, default)
        or copy the first N sequentially (False). Sequential copies made from the
        same input file with different N share their leading realizations.
    :type randomize: bool, optional

    :return: output_filename
    """
    import time
    
    showInfo = kwargs.get('showInfo', 0)
    delay_after_close = kwargs.get('delay_after_close', 0.1)
    compression = kwargs.get('compression', None) if compress else False
    compression_opts = kwargs.get('compression_opts', None)
    float_bits = kwargs.get('float_bits', None)

    _check_output_not_input(output_filename, input_filename, 'copy_hdf5_file')

    if N is not None:
        with h5py.File(input_filename, 'r') as f:
            groups = [name for name in f if isinstance(f[name], h5py.Group)]
            n_rows = [f[name].shape[0] for name in f if name not in groups and f[name].ndim > 0]
        if len(groups) > 0 and len(n_rows) > 0 and N < n_rows[0]:
            raise ValueError('copy_hdf5_file: N=%d can only be used for prior files, but %s has the '
                             'group(s) %s' % (N, input_filename, ', '.join(groups)))

    # Check and close any open HDF5 file handles for these files
    try:
        # Get all open file objects
        open_files = list(h5py.h5f.get_obj_ids())
        for fid in open_files:
            try:
                f_temp = h5py.h5i.get_name(fid)
                if f_temp:
                    f_temp = f_temp.decode('utf-8') if isinstance(f_temp, bytes) else f_temp
                    if f_temp == input_filename or f_temp == output_filename:
                        if showInfo > 0:
                            print(f'Closing open HDF5 file handle for: {f_temp}')
                        h5py.h5f.close(fid)
            except (ValueError, OSError, RuntimeError):
                # Handle cases where the file ID might be invalid or already closed
                continue
    except (ValueError, OSError):
        # If we can't get file IDs, continue without closing
        if showInfo > 0:
            print('Could not check for open HDF5 file handles')

    # Open the input file
    if showInfo > 0:
        print('Trying to copy %s to %s' % (input_filename, output_filename))

    # Remove any stale/corrupted output file before writing (important on
    # Windows/NTFS and WSL mounts where h5py 'w' mode may fail to truncate)
    import os as _os
    if _os.path.exists(output_filename):
        try:
            _os.remove(output_filename)
        except OSError:
            pass

    try:
        with h5py.File(input_filename, 'r') as input_file, h5py.File(output_filename, 'w') as output_file:
            # DATA files keep their floating point precision (UTMX/UTMY need float64)
            float_bits_copy = 64 if hdf5_file_type(input_file) == 'DATA' else float_bits
            # Copy each group/dataset from the input file to the output file
            i_use = []
            for name in input_file:
                if showInfo > 2:
                    print('Copying %s. ' % name, end='')
                if isinstance(input_file[name], h5py.Dataset):
                    # If N is specified, only copy the first N elements

                    if len(i_use) == 0:
                        N_in = input_file[name].shape[0]
                        if N is None:
                            N = N_in
                        if N > N_in:
                            N = N_in
                        if N == N_in or not randomize:
                            i_use = np.arange(N)
                        else:
                            i_use = np.sort(np.random.choice(N_in, N, replace=False))

                    if N < 20000:
                        loadToMemory = False

                    # Read full dataset into memory
                    if loadToMemory:
                        # Load all data to memory, before slicing
                        if showInfo > 1:
                            print('%s ' % name, end='')
                        data_in = input_file[name][:]
                        data = data_in[i_use]
                    else:
                        # Read directly from HDF5 file
                        data = input_file[name][i_use]

                    # Create new dataset in output file with compression and
                    # reduced floating point precision (see write_hdf5_dataset)
                    output_dataset = write_hdf5_dataset(
                        output_file, name, data, compression=compression,
                        compression_opts=compression_opts, float_bits=float_bits_copy)
                    # Copy the attributes of the dataset
                    for key, value in input_file[name].attrs.items():
                        output_dataset.attrs[key] = value
                else:
                    input_file.copy(name, output_file)

            # Copy the attributes of the input file to the output file
            for key, value in input_file.attrs.items():
                output_file.attrs[key] = value

    except Exception as e:
        # Remove partially created output file
        try:
            import os
            if os.path.exists(output_filename):
                os.remove(output_filename)
        except:
            pass
        raise e

    # Add small delay to ensure file handles are fully released
    if delay_after_close > 0:
        time.sleep(delay_after_close)

    if showInfo > 1:
        print('')

    return output_filename

def copy_prior(input_filename, output_filename, idx=None, N_use=None, loadtomem=False, **kwargs):
    """
    Copy a PRIOR file, optionally subsetting the data.

    This function copies an HDF5 PRIOR file, which may contain model parameters
    (M1, M2, ...) and forward-modeled data (D1, D2, ...). It allows for
    copying only a specific subset of samples using either an index array (`idx`)
    or a specified number of random samples (`N_use`).

    Parameters
    ----------
    input_filename : str
        Path to the input PRIOR HDF5 file.
    output_filename : str
        Path to the output PRIOR HDF5 file.
    idx : array-like, optional
        An array of indices to copy. If provided, only the data corresponding
        to these indices will be included in the new file. This takes
        precedence over `N_use`. Default is None (copy all data).
    N_use : int, optional
        The number of random samples to select and copy. This is ignored if
        `idx` is provided. Default is None.
    loadtomem : bool, optional
        If True, datasets are loaded entirely into memory before slicing.
        This can significantly speed up copying large subsets of data but
        increases memory consumption. Default is False.
    **kwargs : dict
        Additional keyword arguments: `showInfo`, `compress` (default True),
        and `compression`, `compression_opts`, `float_bits` (see
        :func:`get_hdf5_settings`; default gzip level 1 and float32).

    Returns
    -------
    str
        The path to the output HDF5 file (`output_filename`).

    Raises
    ------
    ValueError
        If `N_use` is greater than the total number of samples in the file,
        or if no datasets are found to determine the size for random sampling.
    """
    import time
    import numpy as np

    showInfo = kwargs.get('showInfo', 0)
    delay_after_close = kwargs.get('delay_after_close', 0.1)
    compress = kwargs.get('compress', True)
    compression = kwargs.get('compression', None) if compress else False
    compression_opts = kwargs.get('compression_opts', None)
    float_bits = kwargs.get('float_bits', None)

    _check_output_not_input(output_filename, input_filename, 'copy_prior')

    # Open the input file to determine dataset size if needed, then copy
    try:
        with h5py.File(input_filename, 'r') as input_file:
            # Handle N_use parameter: generate random indices if N_use is set and idx is not
            if idx is None and N_use is not None:
                # Find the first dataset to determine the total number of samples
                first_dataset_name = None
                for name in input_file:
                    if isinstance(input_file[name], h5py.Dataset) and input_file[name].ndim > 0:
                        first_dataset_name = name
                        break

                if first_dataset_name is None:
                    raise ValueError("Could not find any dataset in the prior file to determine size")

                N_total = input_file[first_dataset_name].shape[0]

                if N_use > N_total:
                    raise ValueError(f"N_use ({N_use}) exceeds total number of samples ({N_total})")

                # Generate random indices
                idx = np.random.choice(N_total, size=N_use, replace=False)
                idx = np.sort(idx)  # Sort for better HDF5 read performance

                if showInfo > 0:
                    print(f'Randomly selected {N_use} samples from {N_total} total samples')

            if showInfo > 0:
                print('Copying PRIOR file %s to %s' % (input_filename, output_filename))
                if idx is not None:
                    print('Using subset with %d indices' % len(idx))

            # Convert idx to numpy array if provided
            if idx is not None:
                idx = np.asarray(idx)

            with h5py.File(output_filename, 'w') as output_file:
                # Copy each group/dataset from the input file to the output file
                for name in input_file:
                    if showInfo > 0:
                        print('Copying %s' % name)

                    if isinstance(input_file[name], h5py.Dataset):
                        # Determine if this is a dataset that should be subset
                        dataset = input_file[name]

                        if idx is not None and dataset.ndim > 0:
                            if len(idx) > dataset.shape[0]:
                                raise ValueError(f"Index array length ({len(idx)}) exceeds dataset size ({dataset.shape[0]}) for {name}")

                            # Get the subset of data
                            if loadtomem:
                                if showInfo > 1:
                                    print(f"Loading '{name}' to memory before slicing.", end='')
                                data = dataset[:][idx]
                            else:
                                # h5py needs increasing indices without duplicates
                                i_read, inverse = np.unique(np.arange(dataset.shape[0])[idx],
                                                            return_inverse=True)
                                data = dataset[i_read][inverse]
                        else:
                            # Copy all data
                            data = dataset[:]

                        # Create new dataset in output file with compression and
                        # reduced floating point precision (see write_hdf5_dataset)
                        output_dataset = write_hdf5_dataset(
                            output_file, name, data, compression=compression,
                            compression_opts=compression_opts, float_bits=float_bits)

                        # Copy all attributes of the dataset
                        for key, value in dataset.attrs.items():
                            output_dataset.attrs[key] = value

                    else:
                        # Copy groups and other non-dataset objects directly
                        input_file.copy(name, output_file)

                # Copy all attributes of the input file to the output file
                for key, value in input_file.attrs.items():
                    output_file.attrs[key] = value

    except Exception as e:
        # Remove partially created output file
        try:
            import os
            if os.path.exists(output_filename):
                os.remove(output_filename)
        except:
            pass
        raise e

    # Add small delay to ensure file handles are fully released
    if delay_after_close > 0:
        time.sleep(delay_after_close)

    return output_filename


def filter_prior(f_prior_h5, index_use=None, *, type=None, id=1,
                 f_prior_filtered_h5='', makeCopy=True, f_prior_out_h5=None, **kwargs):
    """
    Filter prior realizations and write the result to a new HDF5 file.

    Removes rows (realizations) from all M and D datasets in a prior file,
    either by supplying an explicit index array (``index_use``) or by applying
    a named criterion to a D dataset (``type``). The filtered file is a
    complete, self-consistent prior that can be used directly in place of the
    original.

    Parameters
    ----------
    f_prior_h5 : str
        Path to the input prior HDF5 file.
    index_use : array-like, optional
        Explicit array of row indices to keep. When provided, ``type`` and
        ``id`` are ignored. If ``None`` and ``makeCopy=True``, all rows are
        kept (i.e. the result is a full copy). Default is ``None``.
    type : str, optional
        Filter criterion used when ``index_use`` is ``None``. Supported values:

        ``'nonnegative_data'``
            Keep only realizations where every value in ``/D{id}`` is >= 0.
            Useful after forward modelling to remove unphysical responses.

        When ``None`` (default) and ``index_use`` is also ``None``, all rows
        are kept (equivalent to a full copy).
    id : int, optional
        Index of the D dataset used for criterion-based filtering
        (e.g. ``id=1`` uses ``/D1``). Default is 1.
    f_prior_filtered_h5 : str, optional
        Output filename (kept for backward compatibility). Superseded by
        ``f_prior_out_h5`` when both are provided. Default is ``''``.
    makeCopy : bool, optional
        If ``True`` (default), write to a new file and leave the original
        untouched. If ``False``, overwrite the original file in-place.
    f_prior_out_h5 : str, optional
        Output filename. Auto-generated when ``None`` (default):
        ``<stem>_filtered_index.h5`` for index-based filtering or
        ``<stem>_filtered_<type>.h5`` for criterion-based filtering.
    **kwargs
        showInfo : int, optional
            Verbosity level (default 0). Passed through to ``copy_prior``.

    Returns
    -------
    str
        Path to the filtered output HDF5 file.

    Raises
    ------
    KeyError
        If ``/D{id}`` is not found in the input file (criterion mode only).
    ValueError
        If an unknown ``type`` is specified (criterion mode only).

    Examples
    --------
    >>> f_out = ig.filter_prior(f_prior_h5, index_use=np.arange(1000))
    >>> f_out = ig.filter_prior(f_prior_h5, type='nonnegative_data', id=1)
    """
    import numpy as np
    import os

    showInfo = kwargs.get('showInfo', 0)

    # Determine output path
    if f_prior_out_h5 is not None:
        out_file = f_prior_out_h5
    elif f_prior_filtered_h5:
        out_file = f_prior_filtered_h5
    elif not makeCopy:
        out_file = f_prior_h5 + '.tmp'
    else:
        stem = os.path.splitext(f_prior_h5)[0]
        if index_use is not None:
            out_file = '%s_filtered_index.h5' % stem
        elif type is not None:
            out_file = '%s_filtered_%s.h5' % (stem, type)
        else:
            out_file = '%s_filtered.h5' % stem

    # Determine indices
    if index_use is not None:
        idx = np.asarray(index_use)
        with h5py.File(f_prior_h5, 'r') as f:
            first = next(k for k in f if isinstance(f[k], h5py.Dataset))
            N_in = f[first].shape[0]
        N_out = len(idx)
        if showInfo >= 0:
            print("filter_prior [index_use]: keeping %d / %d realizations (%.1f%%)"
                  % (N_out, N_in, 100.0 * N_out / N_in))
    elif type is not None:
        Dname = '/D%d' % id
        with h5py.File(f_prior_h5, 'r') as f:
            if Dname not in f:
                raise KeyError("Dataset '%s' not found in %s" % (Dname, f_prior_h5))
            D = f[Dname][:]

        if type == 'nonnegative_data':
            idx = np.where(np.all(D >= 0, axis=1))[0]
        else:
            raise ValueError("Unknown filter type: '%s'" % type)

        N_in = D.shape[0]
        N_out = len(idx)
        if showInfo >= 0:
            print("filter_prior [%s on %s]: keeping %d / %d realizations (%.1f%%)"
                  % (type, Dname, N_out, N_in, 100.0 * N_out / N_in))
    else:
        idx = None

    copy_prior(f_prior_h5, out_file, idx=idx, **kwargs)

    if not makeCopy:
        os.replace(out_file, f_prior_h5)
        return f_prior_h5

    return out_file


def _data_outliers(d_obs, d_std, line, outlier_std):
    """
    Find values that stick out from both neighbouring soundings, relative to the noise.

    Parameters
    ----------
    d_obs, d_std : ndarray, shape (n_soundings, n_channels)
        Data and noise standard deviation.
    line : ndarray, shape (n_soundings,)
        Line number. Only soundings next to each other on the same line are compared.
    outlier_std : float
        Largest accepted difference, in standard deviations of the difference.

    Returns
    -------
    ndarray of bool, shape (n_soundings, n_channels)
        True for outliers. Values without a neighbour on both sides (line ends, NaN) are False.
    """
    outlier = np.zeros(d_obs.shape, dtype=bool)
    if d_obs.shape[0] < 3:
        return outlier
    # Difference to the next sounding, in units of its noise std. A NaN compares as False.
    step = np.diff(d_obs, axis=0)
    limit = outlier_std * np.hypot(d_std[1:], d_std[:-1])
    same_line = (line[1:] == line[:-1])[:, None]
    up = (step > limit) & same_line
    down = (step < -limit) & same_line
    outlier[1:-1] = (up[:-1] & down[1:]) | (down[:-1] & up[1:])
    return outlier


def _filter_data_stats(data, noise_model):
    """Number of non-NaN values, per sounding, and median relative noise of one data type."""
    d_obs = data['d_obs']
    ns = d_obs.shape[0]
    if noise_model == 'multinomial':
        n_data = np.sum(~np.isnan(d_obs.reshape(ns, d_obs.shape[1], -1)).any(axis=1), axis=1)
        return n_data, np.nan
    d_obs = d_obs.reshape(ns, -1)
    n_data = np.sum(~np.isnan(d_obs), axis=1)
    if 'Cd' in data:
        d_std = np.sqrt(np.diagonal(data['Cd'], axis1=-2, axis2=-1))
    elif 'd_std' in data:
        d_std = data['d_std'].reshape(-1, d_obs.shape[1])
    else:
        return n_data, np.nan
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = d_std / np.abs(d_obs)
    rel = rel[np.isfinite(rel)]
    return n_data, np.median(rel) if rel.size > 0 else np.nan


def _filter_data_summary(f_data_h5, f_data_out_h5, options, line, keep, stats):
    """
    Print what :func:`filter_data` changed.

    ``stats`` has, for each data type, a dict with ``noise_model``, ``used`` (bool), ``outlier`` (bool array
    (n_soundings, n_channels), or None) and ``before`` and ``after``: the output of
    :func:`_filter_data_stats` for the input and the output file.
    """
    def change(a, b):
        text = '%d -> %d' % (a, b)
        return text + (' (%d removed, %.1f%%)' % (a - b, 100 * (a - b) / a) if a > b else ' (unchanged)')

    used = ['%s=%s' % (name, value if isinstance(value, list) else '%g' % value)
            for name, value in options if value is not None]
    print('filter_data summary')
    print('  Input     : %s' % f_data_h5)
    print('  Output    : %s' % f_data_out_h5)
    print('  Options   : %s' % (', '.join(used) or 'none (a copy)'))
    print('  Soundings : %s' % change(len(keep), np.sum(keep)))
    if line is not None:
        print('  Lines     : %s' % change(len(np.unique(line)), len(np.unique(line[keep]))))
    for key, stat in stats.items():
        (n_before, rel_before), (n_after, rel_after) = stat['before'], stat['after']
        print('  %s (%s%s)' % (key, stat['noise_model'], '' if stat['used'] else ', not in id_use'))
        print('    Values           : %s' % change(np.sum(n_before), np.sum(n_after)))
        n_outlier = 0
        if stat['outlier'] is not None:
            n_outlier = np.sum(stat['outlier'])
            print('      as outliers    : %d, in %d soundings'
                  % (n_outlier, np.sum(stat['outlier'].any(axis=1))))
            per_channel = np.sum(stat['outlier'], axis=0)
            if n_outlier > 0:
                print('      per channel    : %s' % ', '.join(
                    '%d: %d' % (i, per_channel[i]) for i in np.where(per_channel > 0)[0]))
        if not np.all(keep):
            print('      with soundings : %d' % (np.sum(n_before) - np.sum(n_after) - n_outlier))
        if np.isfinite(rel_before) and np.isfinite(rel_after):
            print('    Median noise std : %.3g%% -> %.3g%% of the data value'
                  % (100 * rel_before, 100 * rel_after))


def filter_data(f_data_h5, noise_inflate=None, Ndata_min=None, outlier_std=None,
                f_data_out_h5=None, showInfo=0, id_use=None):
    """
    Remove outliers and soundings with few data, inflate the noise, and write a new data file.

    The input file is not changed. Each option is off when ``None`` (default). They are
    applied in this order: ``outlier_std``, ``Ndata_min``, ``noise_inflate``.

    Parameters
    ----------
    f_data_h5 : str
        Path to the input data HDF5 file.
    noise_inflate : float, optional
        Factor on the standard deviation of the Gaussian noise: ``d_std`` is multiplied by
        ``noise_inflate``, and a covariance matrix ``Cd`` by ``noise_inflate**2``.
    Ndata_min : int, optional
        Keep only soundings with at least ``Ndata_min`` non-NaN data, all data types
        (in ``id_use``) together, counted after the outliers are removed. The other soundings are deleted,
        so sounding indices differ from those of the input file.
    outlier_std : float, optional
        Set single outliers to NaN; 3 is a reasonable first choice. A value is an outlier if
        it is above, or below, the same channel of both the previous and the next sounding
        on the same line, each time by more than ``outlier_std`` standard deviations of the
        difference, ``sqrt(std_i**2 + std_neighbour**2)``. The noise is that of the input
        file, before ``noise_inflate``.
    f_data_out_h5 : str, optional
        Output filename. Default: the input name with the options in use added, e.g.
        ``<stem>_OUTLIER3_NDATA5_NOISE2.h5``, or ``<stem>_filtered.h5`` without options.
        An existing file is overwritten.
    showInfo : int, optional
        0 (default): one line per filter. 1: a summary of what is changed: the number of
        soundings, lines and values before and after, the outliers per channel (counted
        from 0), and the median noise level. -1: nothing.
    id_use : int or list of int, optional
        The data types the options apply to, e.g. ``1`` or ``[1, 2]`` for ``/D1`` and ``/D2``.
        Default (None or an empty list): all. The other data types do not count for
        ``Ndata_min``, and their data and noise are not changed. They are still written to
        the new file, without the soundings that ``Ndata_min`` deletes.

    Returns
    -------
    str
        Path to the new data file.

    Raises
    ------
    ValueError
        If ``noise_inflate`` or ``outlier_std`` is not positive, if a data type in ``id_use``
        is not in the file, if no sounding has ``Ndata_min`` data, if the file has no data or its data types differ in number of
        soundings, or if the output is the input file.

    Notes
    -----
    - Values at the ends of a line, or next to a NaN, have only one neighbour or none. They
      are not tested, and are kept. So are two or more outliers next to each other.
    - The distance between soundings is not considered, also not across gaps in a line.
      Without ``LINE`` in the file, all soundings are treated as one line.
    - With EM data together with e.g. borehole data or the flight height, use ``id_use`` to
      select the EM data. Otherwise the flight height, which is Gaussian data with one
      channel, is also filtered, gets a larger noise, and counts as one more value.
      Different options for different data types need one call for each.
    - Multinomial data are not changed by ``outlier_std`` and ``noise_inflate``. For
      ``Ndata_min`` their number of data is the number of features without NaN.

    Examples
    --------
    >>> f_out = ig.filter_data('DATA.h5', noise_inflate=2)
    >>> f_out = ig.filter_data('DATA.h5', outlier_std=3, Ndata_min=5, noise_inflate=2,
    ...                        f_data_out_h5='DATA_clean.h5')
    >>> # D1: EM data, D2: flight height, D3: borehole data. Use the options on the EM data only
    >>> f_out = ig.filter_data('DATA.h5', outlier_std=3, Ndata_min=20, id_use=1)
    """
    for name, value in (('noise_inflate', noise_inflate), ('outlier_std', outlier_std)):
        if value is not None and not value > 0:
            raise ValueError('filter_data: %s must be positive, not %s' % (name, value))

    ids = get_number_of_datasets(f_data_h5, return_ids=True)
    if len(ids) == 0:
        raise ValueError('filter_data: no data (/D1, /D2, ...) in %s' % f_data_h5)
    id_use = [] if id_use is None else [int(id) for id in np.atleast_1d(id_use)]
    missing = [id for id in id_use if id not in ids]
    if missing:
        raise ValueError('filter_data: id_use=%s, but %s has only the data types %s'
                         % (id_use, f_data_h5, ids))

    if not f_data_out_h5:
        label = '_ID' + '-'.join('%d' % id for id in id_use) if id_use else ''
        if outlier_std is not None:
            label += '_OUTLIER%g' % outlier_std
        if Ndata_min is not None:
            label += '_NDATA%d' % Ndata_min
        if noise_inflate is not None:
            label += '_NOISE%g' % noise_inflate
        f_data_out_h5 = os.path.splitext(f_data_h5)[0] + (label or '_filtered') + '.h5'
    _check_output_not_input(f_data_out_h5, f_data_h5, 'filter_data')

    keys = ['D%d' % id for id in ids]
    keys_use = ['D%d' % id for id in (id_use or ids)]

    with h5py.File(f_data_h5, 'r') as f_in:
        n_all = [f_in[key]['d_obs'].shape[0] for key in keys]
        ns = n_all[0]
        if any(n != ns for n in n_all):
            raise ValueError('filter_data: the data types in %s have different numbers of '
                             'soundings: %s' % (f_data_h5, n_all))
        line = f_in['LINE'][:].reshape(-1) if 'LINE' in f_in else np.zeros(ns)

        # The datasets with one row per sounding, for each data type
        data_all = {}
        stats = {}
        n_data = np.zeros(ns, dtype=int)
        for key in keys:
            group = f_in[key]
            data = {name: group[name][()] for name in ('d_obs', 'd_std', 'i_use', 'Cd') if name in group}
            data_all[key] = data
            noise_model = group.attrs.get('noise_model', 'gaussian')
            if isinstance(noise_model, bytes):
                noise_model = noise_model.decode()
            stats[key] = {'noise_model': noise_model, 'outlier': None, 'used': key in keys_use,
                          'before': _filter_data_stats(data, noise_model)}
            if key not in keys_use:
                continue

            if noise_model == 'multinomial':
                n_data += stats[key]['before'][0]
                continue

            d_obs = data['d_obs'].reshape(ns, -1)
            if 'd_std' in data:
                data['d_std'] = np.array(np.broadcast_to(data['d_std'], data['d_obs'].shape))
            if outlier_std is not None and ('Cd' in data or 'd_std' in data):
                if 'Cd' in data:
                    d_std = np.sqrt(np.diagonal(data['Cd'], axis1=-2, axis2=-1))
                    d_std = np.broadcast_to(d_std, d_obs.shape)
                else:
                    d_std = data['d_std'].reshape(ns, -1)
                outlier = _data_outliers(d_obs, d_std, line, outlier_std)
                stats[key]['outlier'] = outlier
                if showInfo == 0:
                    print('filter_data [outlier_std=%g]: removing %d of %d values of %s, in %d soundings'
                          % (outlier_std, np.sum(outlier), np.sum(~np.isnan(d_obs)), key,
                             np.sum(outlier.any(axis=1))))
                outlier = outlier.reshape(data['d_obs'].shape)
                data['d_obs'][outlier] = np.nan
                if 'd_std' in data:
                    data['d_std'][outlier] = np.nan
            n_data += np.sum(~np.isnan(d_obs), axis=1)

            if noise_inflate is not None:
                if 'd_std' in data:
                    data['d_std'] = data['d_std'] * noise_inflate
                if 'Cd' in data:
                    data['Cd'] = data['Cd'] * noise_inflate**2

        keep = np.ones(ns, dtype=bool)
        if Ndata_min is not None:
            keep = n_data >= Ndata_min
            if showInfo == 0:
                print('filter_data [Ndata_min=%d]: keeping %d of %d soundings'
                      % (Ndata_min, np.sum(keep), ns))
            if not np.any(keep):
                raise ValueError('filter_data: no sounding has %d data or more (at most %d); '
                                 'use a smaller Ndata_min' % (Ndata_min, np.max(n_data)))

        with h5py.File(f_data_out_h5, 'w') as f_out:
            f_out.attrs.update(f_in.attrs)

            # DATA files keep their floating point precision (float_bits=64)
            def write(group_out, name, data, attrs):
                write_hdf5_dataset(group_out, name, data, float_bits=64).attrs.update(attrs)

            for name, obj in f_in.items():
                if name in data_all:
                    group_out = f_out.create_group(name)
                    group_out.attrs.update(obj.attrs)
                    for key, item in obj.items():
                        if key in data_all[name]:
                            data = data_all[name][key]
                            if not (key == 'Cd' and data.ndim == 2):   # one matrix for all soundings
                                data = data[keep]
                            write(group_out, key, data, item.attrs)
                        else:
                            obj.copy(key, group_out)   # id_prior, i_lm, i_hm, ...
                elif isinstance(obj, h5py.Dataset) and obj.ndim > 0 and obj.shape[0] == ns:
                    write(f_out, name, obj[()][keep], obj.attrs)   # UTMX, UTMY, LINE, ...
                else:
                    f_in.copy(name, f_out)

        has_line = 'LINE' in f_in

    if showInfo == 0:
        print('filter_data: wrote %s' % f_data_out_h5)
    elif showInfo > 0:
        for key, data in data_all.items():
            data = {name: value if name == 'Cd' and value.ndim == 2 else value[keep]
                    for name, value in data.items()}
            stats[key]['after'] = _filter_data_stats(data, stats[key]['noise_model'])
        _filter_data_summary(
            f_data_h5, f_data_out_h5,
            [('outlier_std', outlier_std), ('Ndata_min', Ndata_min), ('noise_inflate', noise_inflate),
             ('id_use', id_use or None)],
            line if has_line else None, keep, stats)
    return f_data_out_h5


def hdf5_scan(file_path):
    """
    Scans an HDF5 file and prints information about datasets (including their size) and attributes.

    Args:
        file_path (str): The path to the HDF5 file.

    """
    import h5py
    with h5py.File(file_path, 'r') as f:
        def print_info(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"Dataset: {name}")
                print(f"  Shape: {obj.shape}")
                print(f"  Data type: {obj.dtype}")
                if obj.attrs:
                    print("  Attributes:")
                    for attr_name, attr_value in obj.attrs.items():
                        print(f"    {attr_name}: {attr_value}")
            elif isinstance(obj, h5py.Group):
                if obj.attrs:
                    print(f"Group: {name}")
                    print("  Attributes:")
                    for attr_name, attr_value in obj.attrs.items():
                        print(f"    {attr_name}: {attr_value}")

        f.visititems(print_info)




def file_checksum(file_path):
    """
    Calculate the MD5 checksum of a file.

    :param file_path: The path to the file.
    :type file_path: str
    :return: The MD5 checksum of the file.
    :rtype: str
    """
    import hashlib
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()


def download_file(url, download_dir, **kwargs):
    """
    Download a file from a URL to a specified directory.

    :param url: The URL of the file to download.
    :type url: str
    :param download_dir: The directory to save the downloaded file.
    :type download_dir: str
    :param kwargs: Additional keyword arguments.
    :return: None
    """
    import requests
    import os
    showInfo = kwargs.get('showInfo', 0)
    # Extract the file name from the URL
    file_name = os.path.basename(url)
    file_path = os.path.join(download_dir, file_name)

    # Check if the file already exists locally
    if os.path.exists(file_path):
        if showInfo>0:
            print(f'File {file_name} already exists. Skipping download.')
        return

    # Check if the remote file exists
    if showInfo>1:
        print('Checking if file exists on the remote server...')
    head_response = requests.head(url)
    if head_response.status_code != 200:
        if showInfo>-1:
            print(f'File {file_name} does not exist on the remote server. Skipping download.')
        return

    # Download and save the file
    if showInfo>0:
        print(f'Downloading {file_name}')
    response = requests.get(url)
    response.raise_for_status()  # Check if the request was successful

    with open(file_path, 'wb') as file:
        file.write(response.content)
    if showInfo>-1:
        print(f'Downloaded {file_name}')


def download_file_old(url, download_dir, **kwargs):
    """
    Download a file from a URL to a specified directory (old version).

    :param url: The URL of the file to download.
    :type url: str
    :param download_dir: The directory to save the downloaded file.
    :type download_dir: str
    :param kwargs: Additional keyword arguments.
    :return: None
    """
    import requests
    import os
    showInfo = kwargs.get('showInfo', 0)
    # Extract the file name from the URL
    file_name = os.path.basename(url)
    file_path = os.path.join(download_dir, file_name)

    # Check if the remote file exists
    head_response = requests.head(url)
    if head_response.status_code != 200:
        print(f'File {file_name} does not exist on the remote server. Skipping download.')
        return

    # Check if the file already exists locally
    if os.path.exists(file_path):
        # Get the local file checksum
        local_checksum = file_checksum(file_path)

        # Download the remote file to a temporary location to compare checksums
        response = requests.get(url)
        response.raise_for_status()  # Check if the request was successful

        remote_temp_path = os.path.join(download_dir, f'temp_{file_name}')
        with open(remote_temp_path, 'wb') as temp_file:
            temp_file.write(response.content)

        # Get the remote file checksum
        remote_checksum = file_checksum(remote_temp_path)

        # Compare checksums
        if local_checksum == remote_checksum:
            print(f'File {file_name} already exists and is identical. Skipping download.')
            os.remove(remote_temp_path)
            return
        else:
            print(f'File {file_name} exists but is different. Downloading new version.')
            os.remove(remote_temp_path)

    # Download and save the file
    response = requests.get(url)
    response.raise_for_status()  # Check if the request was successful

    print(f'Downloading {file_name}')
    with open(file_path, 'wb') as file:
        file.write(response.content)
    print(f'Downloaded {file_name}')


def get_case_data(case='DAUGAARD', loadAll=False, loadType='', filelist=None, **kwargs):
    """
    Get case data for a specific case.

    :param case: The case name. Default is 'DAUGAARD'. Options are 'DAUGAARD', 'ESBJERG', 'GRUSGRAV', 'FANGEL', 'HALD', 'OERUM', 'HJOELLUND', 'HADERUP', 'SOENDER_FELDING', 'SKYTEM_REF', 'DIAMOND_REF' and 'TTEM_REF' (forward model reference data).
    :type case: str
    :param loadAll: Whether to load all files for the case. Default is False.
    :type loadAll: bool
    :param loadType: The type of files to load, depending on the case, e.g. '', 'prior', 'prior_data', 'post', 'inout', and 'gex' (ESBJERG, HADERUP: one data file per GEX file).
    :type loadType: str
    :param filelist: A list of files to load. Default is None (creates new empty list).
    :type filelist: list or None
    :param kwargs: Additional keyword arguments.
    :return: A list of file names for the case.
    :rtype: list
    """
    if filelist is None:
        filelist = []

    showInfo = kwargs.get('showInfo', 0)

    if showInfo>-1:
        print('Getting data for case: %s' % case)

    if case=='DAUGAARD':

        if len(filelist)==0:
            filelist.append('DAUGAARD_AVG.h5')
            filelist.append('TX07_20231016_2x4_RC20-33.gex')
            filelist.append('daugaard_12boreholes.json')
            filelist.append('README_DAUGAARD')

        if loadAll:
            filelist.append('DAUGAARD_RAW.h5')
            filelist.append('TX07_20230731_2x4_RC20-33.gex')
            filelist.append('TX07_20230828_2x4_RC20-33.gex')
            filelist.append('TX07_20230906_2x4_RC20-33.gex')
            filelist.append('tTEM_20230727_AVG_export.h5')
            filelist.append('tTEM_20230814_AVG_export.h5')
            filelist.append('tTEM_20230829_AVG_export.h5')
            filelist.append('tTEM_20230913_AVG_export.h5')
            filelist.append('tTEM_20231109_AVG_export.h5')
            filelist.append('DAUGAARD_AVG_inout.h5')

        if (loadAll or loadType=='xyz'):            
            filelist.append('tTEM_20230727_AVG_export.xyz')
            filelist.append('tTEM_20230814_AVG_export.xyz')
            filelist.append('tTEM_20230829_AVG_export.xyz')
            filelist.append('tTEM_20230913_AVG_export.xyz')
            filelist.append('tTEM_20231109_AVG_export.xyz')
            filelist.append('tTEM_20230727_RAW_export.xyz')
            filelist.append('tTEM_20230814_RAW_export.xyz')
            filelist.append('tTEM_20230829_RAW_export.xyz')
            filelist.append('tTEM_20230913_RAW_export.xyz')
            filelist.append('tTEM_20231109_RAW_export.xyz')
            filelist.append('TX07_20230731_2x4_RC20-33.gex')
            filelist.append('TX07_20230828_2x4_RC20-33.gex')
            filelist.append('TX07_20230906_2x4_RC20-33.gex')
            filelist.append('TX07_20231016_2x4_RC20-33.gex')
            
        if (loadAll or loadType=='shapefiles'):            
            #filelist.append('Begravet dal.zip')
            filelist.append('Begravet dal.shp')
            filelist.append('Begravet dal.shx')
            #filelist.append('Erosion øvre.zip')
            filelist.append('Erosion øvre.shp')
            filelist.append('Erosion øvre.shx')
            
        
        if (loadAll or loadType=='prior'):            
            filelist.append('prior_detailed_general_N2000000_dmax90.h5')
        
        if (loadAll or loadType=='prior_data' or loadType=='post'):            
            filelist.append('prior_detailed_general_N2000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5')
            filelist.append('prior_detailed_invalleys_N2000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5')
            filelist.append('prior_detailed_outvalleys_N2000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5')
            filelist.append('daugaard_valley_new_N1000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5')
            filelist.append('daugaard_standard_new_N1000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5')
            
            
        if (loadAll or loadType=='post'):
            filelist.append('POST_DAUGAARD_AVG_prior_detailed_general_N2000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12_Nu2000000_aT1.h5')
                    
        if (loadAll or loadType=='inout'):
            filelist.append('prior_detailed_invalleys_N2000000_dmax90.h5')
            filelist.append('prior_detailed_outvalleys_N2000000_dmax90.h5')
            filelist.append('prior_detailed_invalleys_N2000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5')
            filelist.append('prior_detailed_outvalleys_N2000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5')
            filelist.append('POST_DAUGAARD_AVG_prior_detailed_invalleys_N2000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12_Nu2000000_aT1.h5')
            filelist.append('POST_DAUGAARD_AVG_prior_detailed_outvalleys_N2000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12_Nu2000000_aT1.h5')    
            filelist.append('prior_detailed_inout_N4000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5')

        if (loadAll or loadType=='WB_sharp'):
            filelist.append('SCI7_40_ml_sharp2_I02_MOD_syn.xyz')
            filelist.append('SCI7_40_ml_sharp2_I02_MOD_dat.xyz')
            filelist.append('SCI7_40_ml_sharp2_I02_MOD_inv.xyz')
            filelist.append('SCI7_40_ml_sharp2_I02_MOD.xyz')
            filelist.append('SCI7_40_ml_sharp2_Daugaard.gdb')
        
        if (loadAll or loadType=='WB_smooth'):
            filelist.append('SCI7_40_ml_Daugaard_I01_MOD_syn.xyz')
            filelist.append('SCI7_40_ml_Daugaard_I01_MOD_dat.xyz')
            filelist.append('SCI7_40_ml_Daugaard_I01_MOD_inv.xyz')
            filelist.append('SCI7_40_ml_Daugaard_I01_MOD.xyz')
            filelist.append('SCI7_40_ml_Daugaard_I01.gdb')



    elif case=='ESBJERG':

        if len(filelist)==0:
            filelist.append('ESBJERG_ALL.h5')
            filelist.append('TX07_20230906_2x4_RC20-33.gex')
            filelist.append('README_ESBJERG')
            

        if (loadAll or loadType=='gex'):  
            filelist.append('TX07_20230906_2x4_RC20-33.gex')
            filelist.append('TX07_20231016_2x4_RC20-33.gex')
            filelist.append('TX07_20231127_2x4x1_RC20_33.gex')
            filelist.append('TX07_20240125_2x4_RC20-33.gex')
            filelist.append('TX07_20230906_2x4_RC20-33_merged.h5')  
            filelist.append('TX07_20231016_2x4_RC20-33_merged.h5')
            filelist.append('TX07_20231127_2x4x1_RC20_33_merged.h5')
            filelist.append('TX07_20240125_2x4_RC20-33_merged.h5')
        
        if (loadAll or loadType=='premerge'):
            filelist.append('20230921_AVG_export.h5')
            filelist.append('20230922_AVG_export.h5')
            filelist.append('20230925_AVG_export.h5')
            filelist.append('20230926_AVG_export.h5')
            filelist.append('20231026_AVG_export.h5')
            filelist.append('20231027_AVG_export.h5')
            filelist.append('20240109_AVG_export.h5')
            filelist.append('20240313_AVG_export.h5')
            filelist.append('TX07_20230906_2x4_RC20-33.gex')
            filelist.append('TX07_20231016_2x4_RC20-33.gex')
            filelist.append('TX07_20231127_2x4x1_RC20_33.gex')
            filelist.append('TX07_20240125_2x4_RC20-33.gex')

        if (loadAll or loadType=='ESBJERG_ALL' or len(filelist)==0):
            filelist.append('ESBJERG_ALL.h5')
            filelist.append('TX07_20230906_2x4_RC20-33.gex')
            filelist.append('README_ESBJERG')
   
        if (loadAll or loadType=='prior' or len(filelist)==0):
            filelist.append('prior_Esbjerg_claysand_N2000000_dmax90.h5')
            filelist.append('prior_Esbjerg_piggy_N2000000.h5')
            
        if (loadAll or loadType=='priordata' or len(filelist)==0):
            filelist.append('prior_Esbjerg_piggy_N2000000_TX07_20230906_2x4_RC20-33_Nh280_Nf12.h5')
            filelist.append('prior_Esbjerg_claysand_N2000000_dmax90_TX07_20231016_2x4_RC20-33_Nh280_Nf12.h5')


    elif case=='GRUSGRAV':
        if len(filelist)==0:
            filelist.append('GRUSGRAV_AVG.h5')
            filelist.append('TX07_20230425_2x4_RC20_33.gex')
            filelist.append('README_GRUSGRAV')
        if (loadAll or loadType=='prior'):
            filelist.append('DJURSLAND_P01_N1000000_NB-13_NR03_PRIOR.h5')
            filelist.append('DJURSLAND_P03_N1000000_NB-13_NR03_PRIOR.h5')
            filelist.append('DJURSLAND_P13_N1000000_NB-13_NR03_PRIOR.h5')
            filelist.append('DJURSLAND_P40_N1000000_NB-13_NR03_PRIOR.h5')
            filelist.append('DJURSLAND_P02_N1000000_NB-13_NR03_PRIOR.h5')
            filelist.append('DJURSLAND_P12_N1000000_NB-13_NR03_PRIOR.h5')
            filelist.append('DJURSLAND_P34_N1000000_NB-13_NR03_PRIOR.h5')
            filelist.append('DJURSLAND_P60_N1000000_NB-13_NR03_PRIOR.h5')

    elif case=='FANGEL':
        if len(filelist)==0:
            filelist.append('FANGEL_AVG.h5')
            filelist.append('TX07_20230828_2x4_RC20-33.gex')
            filelist.append('README_FANGEL')

    elif case=='HALD':
        if len(filelist)==0:
            filelist.append('HALD_AVG.h5')
            filelist.append('TX07_20230731_2x4_RC20-33.gex')
            filelist.append('README_HALD')
        if loadAll:
            filelist.append('TX07_20231016_2x4_RC20-33.gex')
            filelist.append('HALD_RAW.h5')
            filelist.append('tTEM_20230801_AVG_export.h5')
            filelist.append('tTEM_20230815_AVG_export.h5')
            filelist.append('tTEM_20230905_AVG_export.h5')
            filelist.append('tTEM_20231018_AVG_export.h5')

    elif case=='OERUM':
        if len(filelist)==0:
            filelist.append('OERUM_AVG.h5')
            filelist.append('TX07_20240802_2x4_RC20-39.gex')
            filelist.append('README_OERUM')
        if loadAll:
            filelist.append('OERUM_RAW.h5')
            filelist.append('20240827_AVG_export.h5')
            filelist.append('20240828_AVG_export.h5')
            filelist.append('20240903_AVG_export.h5')
            filelist.append('20240827_RAW_export.h5')
            filelist.append('20240828_RAW_export.h5')
            filelist.append('20240903_RAW_export.h5')

    elif case=='HJOELLUND':
        if len(filelist)==0:
            filelist.append('HJOELLUND_AVG.h5')
            filelist.append('TX07_20241014_2x4_RC20_33_and_57_EksternGPS.gex')
            filelist.append('README_HJOELLUND')
        if loadAll:
            filelist.append('HJOELLUND_RAW.h5')

    elif case=='HADERUP':
        if len(filelist)==0:
            filelist.append('HADERUP_MEAN_ALL.h5')
            filelist.append('TX07_Haderup_mean.gex')
            filelist.append('README_HADERUP')
            filelist.append('prior_haderup_dec25.xlsx')
        if (loadAll or loadType=='gex'):
            # The surveys with each their own GEX file (HADERUP_MEAN_ALL.h5 uses one mean GEX)
            filelist.append('TX07_20240802_2x4_RC20-39.gex')
            filelist.append('TX07_20241202_2x4_RC20_57.gex')
            filelist.append('HADERUP_TX07_20240802_2x4_RC20-39_AVG.h5')
            filelist.append('HADERUP_TX07_20241202_2x4_RC20_57_AVG.h5')
        if loadAll:
            filelist.append('haderup_N1000000_dmax90_dz1.h5')

    elif case=='SOENDER_FELDING':
        if len(filelist)==0:
            filelist.append('README_SOENDER_FELDING')
            filelist.append('TX07_20240802_2x4_RC20-39.gex')
            filelist.append('TX07_20240802_2x4_RC20-39_eksternGPS.gex')
            filelist.append('TX07_20240912_2x4_RC20-39_eksterngps.gex')
            filelist.append('TX07_20241014_2x4_RC20_33_and_57_EksternGPS.gex')
            filelist.append('TX07_20241202_2x4_RC20_57.gex')
            filelist.append('TX07_20241202_2x4_RC20_57_EksternGPS.gex')
            filelist.append('20240819_AVG_export.xyz')
            filelist.append('20240820_AVG_export.xyz')
            filelist.append('20240821_AVG_export.xyz')
            filelist.append('20240911_AVG_export.xyz')
            filelist.append('20240924_AVG_export.xyz')
            filelist.append('20240924_test_AVG_export.xyz')
            filelist.append('20241007_AVG_export.xyz')
            filelist.append('20241008_AVG_export.xyz')
            filelist.append('20241029_AVG_export.xyz')
            filelist.append('20240911_eksterngps_AVG_export.xyz')
            filelist.append('20241210_AVG_export.xyz')
            filelist.append('20241210_InternGPS_AVG_export.xyz')
            filelist.append('SdrFelding_boreholes.json')
            filelist.append('sdr_felding_rostof_201126.xlsx')
            # Target-area polygon (raw-material sub-area); all parts of the shapefile
            for ext in ('shp', 'shx', 'dbf', 'prj', 'cpg'):
                filelist.append('Sdr_Felding_delområde.%s' % ext)

    elif case=='SKYTEM_REF':
        # Reference data for forward model tests: anonymized SkyTEM models
        # from a Workbench inversion and their AarhusInv forward response
        if len(filelist)==0:
            filelist.append('README_SKYTEM_REF')
            filelist.append('SKYTEM_REF.gex')
            filelist.append('SKYTEM_REF_inv.xyz')
            filelist.append('SKYTEM_REF_syn.xyz')

    elif case=='DIAMOND_REF':
        # Reference data for forward model tests: anonymized Diamond models
        # from a Workbench inversion and their AarhusInv forward response;
        # the GEX uses the system response in DIAMOND_REF.sr2
        if len(filelist)==0:
            filelist.append('README_DIAMOND_REF')
            filelist.append('DIAMOND_REF.gex')
            filelist.append('DIAMOND_REF.sr2')
            filelist.append('DIAMOND_REF_inv.xyz')
            filelist.append('DIAMOND_REF_syn.xyz')

    elif case=='TTEM_REF':
        # Reference data for forward model tests: anonymized tTEM models
        # (one day of the DAUGAARD inversion) and their AarhusInv response
        if len(filelist)==0:
            filelist.append('README_TTEM_REF')
            filelist.append('TTEM_REF.gex')
            filelist.append('TTEM_REF_inv.xyz')
            filelist.append('TTEM_REF_syn.xyz')

    else:
        
        filelist = []
        print('Case %s not found' % case)

    if showInfo>2:
        print("filelist to download:")
        print(filelist)

    # Direct-download endpoint for the shared data. Use ERDA's 'share_redirect'
    # form (serves raw file bytes, returns proper 404s), NOT the 'sharelink'
    # browse link, which returns an HTML directory page with status 200 for any
    # path and would be saved as a corrupt file.
    urlErda = 'https://anon.erda.au.dk/share_redirect/dxOLKDtoul'
    urlErdaCase = '%s/%s' % (urlErda,case)
    from tqdm import tqdm
    for remotefile in tqdm(filelist, desc='Downloading %s' % case):
        remoteurl = '%s/%s' % (urlErdaCase,remotefile)
        download_file(remoteurl,'.',showInfo=showInfo)
    if showInfo>-1:
        print('--> Got data for case: %s' % case)

    # Return the local filename for each requested file, but only if it was
    # actually obtained (downloaded or already present locally). download_file
    # saves to download_dir='.' using the basename, so we check for that here.
    # Files that could not be obtained (e.g. missing on the remote server)
    # return an empty string, so callers can test `if len(name) == 0`.
    result = []
    for f in filelist:
        basename = f.replace('\\', '/').split('/')[-1]
        if os.path.exists(basename):
            result.append(basename)
        else:
            if showInfo>-1:
                print('File %s was not obtained (missing locally and on remote); returning empty string.' % basename)
            result.append('')

    return result



def save_data_gaussian(D_obs, D_std = [], d_std=[], Cd=[], id=1, id_prior=None, i_use=None, is_log = 0, f_data_h5='data.h5', UTMX=None, UTMY=None, LINE=None, ELEVATION=None, delete_if_exist=False, name=None, label=None, unit=None, compression=None, compression_opts=None, **kwargs):
    """
    Save observational data with Gaussian noise model to HDF5 file.

    Creates HDF5 datasets for electromagnetic or other geophysical measurements
    assuming Gaussian-distributed uncertainties. Handles both diagonal and full
    covariance representations of measurement errors.

    Parameters
    ----------
    D_obs : numpy.ndarray
        Observed data measurements with shape (N_stations, N_channels).
        Each row represents a measurement location, each column a data channel.
    D_std : array_like, optional
        Standard deviation of the data, same shape as D_obs ([1, Nd] or one value: the
        same for all soundings). If not given, ``|d_std * D_obs|`` is used.
    d_std : float or array_like, optional
        Relative standard deviation, used if D_std is not given. Default is 0.01 (1 %).
    Cd : list, optional
        Full covariance matrices for measurement uncertainties.
        If provided, takes precedence over D_std (default is []).
    id : int, optional
        Dataset identifier for HDF5 group naming ('/D{id}', default is 1).
    id_prior : int, optional
        Prior dataset identifier to compare against during inversion. If specified,
        observed data in /D{id} will be compared with prior data in /D{id_prior}.
        If None, defaults to same ID (D1 compares with D1, D2 with D2, etc.) (default is None).
    i_use : numpy.ndarray, optional
        Binary mask indicating which data points to use in inversion, shape (N_stations,) or (N_stations,1).
        Values of 1 indicate data should be used, 0 indicates data should be excluded.
        If None, creates array of ones (all data used by default, default is None).
    is_log : int, optional
        Flag indicating logarithmic data scaling (0=linear, 1=log, default is 0).
    f_data_h5 : str, optional
        Path to output HDF5 file (default is 'data.h5').
    UTMX : numpy.ndarray, optional
        UTM X coordinates in meters, shape (N_stations,) or (N_stations,1).
        If None, creates sequential integers (default is None).
    UTMY : numpy.ndarray, optional
        UTM Y coordinates in meters, shape (N_stations,) or (N_stations,1).
        If None, creates zeros array (default is None).
    LINE : numpy.ndarray, optional
        Survey line identifiers, shape (N_stations,) or (N_stations,1).
        If None, creates array filled with 1s (default is None).
    ELEVATION : numpy.ndarray, optional
        Ground surface elevation in meters, shape (N_stations,) or (N_stations,1).
        If None, creates zeros array (default is None).
    delete_if_exist : bool, optional
        Whether to delete the entire HDF5 file if it exists before creating
        new data. Use with caution as this removes all existing data (default is False).
    name : str, optional
        Optional name attribute to be written to the data group. If provided,
        this string will be stored as an attribute alongside 'noise_model' (default is None).
    label : str, optional
        Optional axis label for the data (e.g. 'dB/dt'), stored as the 'label' attribute
        and used by plotting routines for the data axis (default is None).
    unit : str, optional
        Optional unit of the data (e.g. 'V/Am^4'), stored as the 'unit' attribute.
        Plots label the axis 'LABEL (UNIT)', or 'LABEL' if no unit is set (default is None).
    compression : str or None, optional
        Compression filter to use. Options: 'gzip', 'lzf', or None.
        If None (default), uses :func:`get_hdf5_settings` (env var
        ``INTEGRATE_H5_COMPRESSION``, else DEFAULT_COMPRESSION='gzip').
        Set to False to explicitly disable compression.
    compression_opts : int, optional
        Compression level (0-9 for gzip). If None (default), uses env var
        ``INTEGRATE_H5_COMPRESSION_OPTS``, else DEFAULT_COMPRESSION_OPTS=1.
        Floating point precision of DATA files is never reduced, as
        coordinates (UTMX, UTMY) need float64.
    **kwargs : dict
        Additional metadata parameters:
        - showInfo : int, verbosity level
        - Other dataset attributes for electromagnetic processing

    Returns
    -------
    str
        Path to the HDF5 file where data was written.

    Notes
    -----
    The function creates HDF5 structure following INTEGRATE conventions:
    - '/D{id}/d_obs': observed measurements
    - '/D{id}/d_std': measurement standard deviations (if available)
    - '/D{id}/Cd': full covariance matrix (if provided)
    - Dataset attributes include 'noise_model'='gaussian'
    
    Uncertainty handling priority: Cd > D_std > computed from d_std
    The Gaussian noise model assumes independent, normally distributed
    measurement errors with specified standard deviations or covariances.

    Compression settings default to module-wide DEFAULT_COMPRESSION and
    DEFAULT_COMPRESSION_OPTS values (gzip level 1 by default), providing
    3.5x file size reduction with good performance.
    
    .. note::
        **Additional Parameters (kwargs):**
        
        - showInfo (int): Level of verbosity for printing information. Default is 0.
        - f_gex (str): Name of the GEX file associated with the data. Default is empty string.
        
        **Behavior:**
        
        - If D_std is not provided, it is calculated as d_std * D_obs
        - If coordinate parameters (UTMX, UTMY, LINE, ELEVATION) are provided, uses check_data() to create/update geometry datasets
        - If coordinate parameters are not provided, creates default geometry datasets if they don't exist
        - If a group with name 'D{id}' exists, it is removed before adding new data
        - Writes attributes 'noise_model' and 'is_log' to the dataset group
    """
    
    showInfo = kwargs.get('showInfo', 0)
    f_gex = kwargs.get('f_gex', '')

    # Compression settings: argument > environment variable > module default
    compression, compression_opts, _ = get_hdf5_settings(compression, compression_opts)

    # Delete entire file if requested
    if delete_if_exist:
        import os
        if os.path.exists(f_data_h5):
            os.remove(f_data_h5)
            if showInfo > 1:
                print("File %s has been deleted." % f_data_h5)
        else:
            if showInfo > 1:
                print("File %s does not exist." % f_data_h5)

    # Ensure D_obs is 2D with shape (N_stations, N_channels)
    D_obs = np.atleast_2d(D_obs)
    #if D_obs.shape[0] == 1 and D_obs.shape[1] > 1:
    #    D_obs = D_obs.T

    if np.size(D_std)==0:
        if np.size(d_std)==0:
            d_std = 0.01
        D_std = np.abs(d_std * D_obs)
    elif np.size(D_std)==1:
        # one value for all data
        D_std = np.full(D_obs.shape, np.ravel(D_std)[0], dtype=float)
    else:
        # Ensure D_std is 2D with same shape as D_obs
        D_std = np.atleast_2d(D_std)
        #if D_std.shape[0] == 1 and D_std.shape[1] > 1:
        #    D_std = D_std.T

    D_str = 'D%d' % id
    ns,nd=D_obs.shape
    if showInfo>-1:
        print('Data has %d stations and %d channels' % (ns,nd))

    # Handle i_use parameter
    if i_use is None:
        i_use = np.ones((ns, 1))
    else:
        i_use = np.atleast_2d(i_use)
        if i_use.shape[0] == 1 and i_use.shape[1] > 1:
            i_use = i_use.T

    # Handle geometry data
    coord_provided = any(coord is not None for coord in [UTMX, UTMY, LINE, ELEVATION])
    
    if coord_provided:
        # Use check_data to handle geometry with provided coordinates
        import integrate as ig
        check_kwargs = {'showInfo': showInfo}
        if UTMX is not None:
            check_kwargs['UTMX'] = UTMX
        if UTMY is not None:
            check_kwargs['UTMY'] = UTMY
        if LINE is not None:
            check_kwargs['LINE'] = LINE
        if ELEVATION is not None:
            check_kwargs['ELEVATION'] = ELEVATION
        ig.check_data(f_data_h5, **check_kwargs)
    else:
        # Original behavior: create default geometry datasets if they don't exist
        with h5py.File(f_data_h5, 'a') as f:
            # check if '/UTMX' exists and create it if it does not
            if 'UTMX' not in f:
                if showInfo>0:
                    print('Creating %s:/UTMX' % f_data_h5) 
                UTMX_default = np.atleast_2d(np.arange(ns)).T
                write_hdf5_dataset(f, 'UTMX', UTMX_default)
            if 'UTMY' not in f:
                if showInfo>0:
                    print('Creating %s:/UTMY' % f_data_h5)
                UTMY_default = f['UTMX'][:]*0
                write_hdf5_dataset(f, 'UTMY', UTMY_default)
            if 'LINE' not in f:
                if showInfo>0:
                    print('Creating %s:/LINE' % f_data_h5)
                LINE_default = f['UTMX'][:]*0+1
                write_hdf5_dataset(f, 'LINE', LINE_default)
            if 'ELEVATION' not in f:
                if showInfo>0:
                    print('Creating %s:/ELEVATION' % f_data_h5)
                ELEVATION_default = f['UTMX'][:]*0
                write_hdf5_dataset(f, 'ELEVATION', ELEVATION_default)

    # check if group 'D{id}/' exists and remove it if it does
    with h5py.File(f_data_h5, 'a') as f:
        if D_str in f:
            if showInfo>-1:
                print('Removing group %s:%s ' % (f_data_h5,D_str))
            del f[D_str]

    # Write DATA
    with h5py.File(f_data_h5, 'a') as f:
        if showInfo>-1:
            print('Adding group %s:%s ' % (f_data_h5,D_str))

        # Helper function to create a compressed dataset. DATA files keep their
        # floating point precision (float_bits=64: never reduced)
        def create_ds(name, data):
            write_hdf5_dataset(f, name, data, compression=compression,
                               compression_opts=compression_opts, float_bits=64)

        create_ds('/%s/d_obs' % D_str, D_obs)
        create_ds('/%s/i_use' % D_str, i_use)

        # Write id_prior if specified
        if id_prior is not None:
            create_ds('/%s/id_prior' % D_str, id_prior)

        # Write either Cd or d_std
        if len(Cd) == 0:
            create_ds('/%s/d_std' % D_str, D_std)
        else:
            create_ds('/%s/Cd' % D_str, Cd)

        # wrote attribute noise_model
        f['/%s/' % D_str].attrs['noise_model'] = 'gaussian'
        f['/%s/' % D_str].attrs['is_log'] = is_log
        if name is not None:
            f['/%s/' % D_str].attrs['name'] = name
        if label is not None:
            f['/%s/' % D_str].attrs['label'] = label
        if unit is not None:
            f['/%s/' % D_str].attrs['unit'] = unit
        if len(f_gex)>0:
            f['/%s/' % D_str].attrs['gex'] = f_gex
    
    return f_data_h5


def _xyz_node_to_gates(xyz_list, fl, ld, file_gex, gate_rtol=3e-3, showInfo=0):
    """
    Map a Workbench inversion-node export onto the used GEX gates.

    An inversion-node export (``*_dat.xyz``, ``*_syn.xyz``) has one row per
    sounding and moment (``SEGMENTS`` 1 = LM, 2 = HM), with the gates of all
    moments in one merged block (``DATA_i``, ``DATASTD_i``) on the
    ``GATE TIMES`` of the file header. Each gate is matched to the nearest
    gate centre of its moment in the GEX (relative tolerance ``gate_rtol``);
    gates that do not match are dropped (and reported). A sounding processed
    with another GEX (other gate time shift) is set to NaN: that is, one with
    no gate that matches unambiguously (late gates of different GEX files can
    be closer than the 4 digits of the header gate times).

    ``DATASTD`` is a std factor (1.03 = 3 %). Without it (``*_syn.xyz``), the
    std is 3 %.

    Returns
    -------
    i_row : ndarray
        Row in ``fl`` of the first row of each sounding.
    d_obs, d_std : ndarray
        Data and absolute std, shape (n_sounding, n_used_gates), [LM | HM].
    """
    import pandas as pd
    from integrate.em_system import gex_to_em_system

    t_gex = [m['gate_centre'] for m in gex_to_em_system(file_gex)['moments']]
    i0 = np.r_[0, np.cumsum([len(t) for t in t_gex])]

    data = ld['data'].values.astype(float)  # dummy already NaN
    if 'datastd' in ld:
        std_fac = ld['datastd'].values.astype(float)
    else:
        std_fac = np.full_like(data, 1.03)
    seg = fl['segments'].values.astype(int)
    i_file = np.repeat(np.arange(len(xyz_list)), [len(xyz.flightlines) for xyz in xyz_list])

    # A sounding is one (file, line, record), in order of first appearance
    codes, _ = pd.factorize(pd.MultiIndex.from_arrays(
        [i_file, fl['line_no'].values, fl['record'].values]))
    n_snd = codes.max() + 1
    i_row = np.unique(codes, return_index=True)[1]

    d_obs = np.full((n_snd, i0[-1]), np.nan)
    d_std = np.full((n_snd, i0[-1]), np.nan)
    unique_hit = np.zeros(n_snd, dtype=bool)
    snd_dropped, t_dropped = [], []  # sounding and gate time of each dropped gate
    for i_f, xyz in enumerate(xyz_list):
        t_xyz = np.asarray(xyz.model_info['gate times (s)'], dtype=float)
        for i_mom, t_mom in enumerate(t_gex):
            # nearest GEX gate of this moment, for every merged gate
            k = np.abs(np.log(t_xyz[:, None] / t_mom[None, :])).argmin(axis=1)
            match = np.abs(t_xyz / t_mom[k] - 1) < gate_rtol
            # ambiguous: another merged gate matches the same GEX gate
            n_hit = np.bincount(k[match], minlength=len(t_mom))
            unique = match & (n_hit[k] == 1)
            rows = np.where((i_file == i_f) & (seg == i_mom + 1))[0]
            has = ~np.isnan(data[rows])
            unique_hit[codes[rows[(has & unique).any(axis=1)]]] = True
            r, c = np.nonzero(has & match)
            d_obs[codes[rows[r]], i0[i_mom] + k[c]] = data[rows[r], c]
            d_std[codes[rows[r]], i0[i_mom] + k[c]] = (std_fac[rows[r], c] - 1) * np.abs(data[rows[r], c])
            r, c = np.nonzero(has & ~match)
            snd_dropped.append(codes[rows[r]])
            t_dropped.append(t_xyz[c])
    reject = ~unique_hit
    d_obs[reject] = np.nan
    d_std[reject] = np.nan

    if showInfo > -1:
        print('Inversion-node XYZ: %d soundings, %d with gate times not matching the GEX (set to NaN)'
              % (n_snd, reject.sum()))
        snd_dropped, t_dropped = np.concatenate(snd_dropped), np.concatenate(t_dropped)
        kept = ~reject[snd_dropped]
        if np.any(kept):
            print('  %d kept soundings have gates not matching the GEX; dropped gate times [s]: %s'
                  % (np.unique(snd_dropped[kept]).size,
                     ' '.join('%.4e' % t for t in np.unique(t_dropped[kept]))))
    return i_row, d_obs, d_std


def xyz_to_h5(file_xyz, file_gex, f_data_h5=None,i_lm_skip=None, i_hm_skip=None, nan_value=None, showInfo=0, disregardFullNan=True, data_obs=None, data_std=None, altitude=None, altitude_std=None, tx_altitude=None, tx_altitude_std=None, rx_altitude=None, rx_altitude_std=None, name=None, label=None, unit=None, data_scale=1.0):
    """
    Convert Aarhus Workbench XYZ export file(s) to an INTEGRATE HDF5 data file.

    Reads one or more tTEM/SkyTEM XYZ files exported from Aarhus Workbench and
    writes a Gaussian-noise HDF5 data file suitable for use with
    ``integrate_rejection()``.  The GEX file is used to determine which initial
    gates to skip per channel (``RemoveInitialGates``) and the total gate count
    (``NoGates``).

    Workbench inversion-node exports (``*_dat.xyz`` with the data used in an
    inversion, ``*_syn.xyz`` with the forward response of the inversion
    models) are also read. Their merged gates are mapped onto the used GEX
    gates by gate time; soundings whose gate times do not match the GEX are
    NaN (and dropped with ``disregardFullNan=True``).

    Parameters
    ----------
    file_xyz : str or list of str
        Path(s) to Aarhus Workbench XYZ export file(s).  Multiple files are
        concatenated in order (e.g. several flight days sharing one GEX).
    file_gex : str
        Path to the GEX file describing the EM system configuration.  Gate
        selection and channel count are read from this file.
    f_data_h5 : str, optional
        Output HDF5 file path.  If None, derived by joining the XYZ
        basename(s) with ``'_'`` and appending ``'.h5'``.
    i_lm_skip : list of int, optional
        Workbench LM gate numbers to exclude from inversion (1-indexed, same
        numbering as in the XYZ file header, e.g. ``DBDT_Ch1GT3`` = gate 3).
        Gates already removed by ``RemoveInitialGates`` in the GEX are silently
        ignored.  Excluded gates have their ``d_obs`` set to NaN and
        ``d_std`` set to 100.
    i_hm_skip : list of int, optional
        Same as ``i_lm_skip`` but for HM (channel 2) Workbench gate numbers.
    nan_value : float or None, optional
        Value used as a missing-data sentinel in the XYZ file.  If None
        (default), the value is read from the XYZ file header (``/DUMMY``
        field, via ``model_info['dummy']``); falls back to 9999 if the
        header field is absent.  Pass an explicit value to override the
        header (e.g. ``nan_value=9999``).
    showInfo : int, optional
        Verbosity level (default 0).
        ``-1``: suppress all output.
        ``0``: minimal — print only the output file summary ("Adding group …").
        ``>=1``: verbose — also print each XYZ file as it is read.
    disregardFullNan : bool, optional
        If True (default), soundings where all gates are NaN are excluded
        from the output HDF5 file.
    data_obs : list of str, optional
        Flightlines column names (case-insensitive) to write as additional
        data blocks.  The first entry becomes ``/D2/d_obs``, the second
        ``/D3/d_obs``, and so on.  Example: ``['RX_ALTITUDE', 'TX_ALTITUDE']``.
    data_std : list of str or None, optional
        Flightlines column names for the corresponding standard deviations,
        same length as ``data_obs``.  Use ``None`` for an individual entry to
        fall back to ``0.05 * |d_obs|`` for that column.  If the whole
        parameter is omitted, all columns default to ``0.05 * |d_obs|``.
    altitude : str, optional
        Flightlines column name (case-insensitive) holding the platform's
        flight altitude/height, e.g. ``'Alt'``.  When given, written as its
        own Gaussian data block with ``id=2`` (the second dataset, after the
        ``/D1`` dbdt data).  Any ``data_obs`` columns are then written
        starting at ``id=3`` instead of ``id=2``.
    altitude_std : str, float, or None, optional
        Uncertainty for ``altitude``.

        - A **string** is treated as another flightlines column name
          (case-insensitive) holding the absolute std directly.
        - A **number** with ``abs(altitude_std) < 1`` is treated as a
          *relative* std: ``std = altitude_std * altitude``.
        - A **number** with ``abs(altitude_std) >= 1`` is treated as an
          *absolute* std in meters, constant for all soundings.
        - If ``None`` (default), falls back to ``0.05 * |altitude|``.
    tx_altitude : str, optional
        Flightlines column name (case-insensitive) holding the transmitter
        altitude/height. When given, written as its own Gaussian data block,
        immediately after ``altitude`` (if also given). Optional — omitted
        entirely if not given.
    tx_altitude_std : str, float, or None, optional
        Uncertainty for ``tx_altitude``. Same rules as ``altitude_std``
        (string column name / relative number / absolute number / default
        5% relative if ``None``). Only used if ``tx_altitude`` is given.
    rx_altitude : str, optional
        Flightlines column name (case-insensitive) holding the receiver
        altitude/height. When given, written as its own Gaussian data block,
        after ``altitude`` and ``tx_altitude`` (if also given). Optional —
        omitted entirely if not given.
    rx_altitude_std : str, float, or None, optional
        Uncertainty for ``rx_altitude``. Same rules as ``altitude_std``.
        Only used if ``rx_altitude`` is given.
    name : str, optional
        Name of the dB/dt data in ``/D1`` (used in titles). Default ``'dBdT'``.
    label : str, optional
        Axis label of the dB/dt data in ``/D1``. Default ``'dB/dt'``.
    unit : str, optional
        Unit of the dB/dt data in ``/D1``. Default ``'V/(Am^4)'``.
    data_scale : float, optional
        Factor applied to the dB/dt data and its std before writing ``/D1``
        (default 1). Use it when the XYZ file is not in V/(Am^4): e.g. Workbench
        SkyTEM exports store ``Z_dBdt[xx]`` in pV/(Am^4), so ``data_scale=1e-12``
        gives V/(Am^4), the unit returned by the forward models.

    Returns
    -------
    str
        Path to the written HDF5 file.

    Notes
    -----
    - ``d_std`` in the XYZ file is a relative (fractional) uncertainty;
      absolute ``d_std`` is computed as ``relative_std * d_obs``.
    - Geometry (UTMX, UTMY, LINE, ELEVATION) is taken from channel-1 rows.
    - The ``/D1/i_lm`` and ``/D1/i_hm`` datasets store the 0-indexed gate
      arrays that were used (mirrors the MATLAB output).
    - The GEX file path is stored as the ``gex`` attribute on ``/D1``.
    - Requires ``libaarhusxyz`` (``pip install libaarhusxyz``).

    Examples
    --------
    Single file:

    >>> f = xyz_to_h5('tTEM_20230727_AVG_export.xyz',
    ...                          'TX07_20230731_2x4_RC20-33.gex')

    Multiple files merged into one HDF5:

    >>> f = xyz_to_h5(
    ...     ['tTEM_20230727_AVG_export.xyz', 'tTEM_20230814_AVG_export.xyz'],
    ...     'TX07_20230731_2x4_RC20-33.gex'
    ... )

    Skip Workbench LM gates 2, 3 and HM gates 27-30:

    >>> f = xyz_to_h5('data.xyz', 'system.gex',
    ...                          i_lm_skip=[2, 3], i_hm_skip=[27, 28, 29, 30])
    """
    try:
        import libaarhusxyz
    except ImportError:
        raise ImportError(
            "libaarhusxyz is required for xyz_to_h5(). "
            "Install it with: pip install libaarhusxyz"
        )
    import contextlib, io
    import pandas as pd

    if showInfo > -1:
        print('Converting XYZ to HDF5: %s → %s' % (file_xyz, f_data_h5 if f_data_h5 else '(derived from XYZ)'))

    _sink = contextlib.redirect_stdout(io.StringIO())

    if isinstance(file_xyz, str):
        file_xyz = [file_xyz]
    if i_lm_skip is None:
        i_lm_skip = []
    if i_hm_skip is None:
        i_hm_skip = []

    # --- default output filename ---
    if f_data_h5 is None:
        basenames = [os.path.splitext(os.path.basename(f))[0] for f in file_xyz]
        f_data_h5 = '_'.join(basenames) + '.h5'

    # --- read GEX for gate/channel configuration ---
    with (_sink if showInfo < 1 else contextlib.nullcontext()):
        gex = libaarhusxyz.GEX(file_gex)
    n_channels = int(gex.number_channels)
    i_lm_start = int(gex.remove_initial_gates(1))
    i_lm_end   = int(gex.no_gates(1))
    if n_channels >= 2:
        i_hm_start = int(gex.remove_initial_gates(2))
        i_hm_end   = int(gex.no_gates(2))

    if showInfo >= 1:
        print('LM gates used: %d (gates %d-%d)' % (i_lm_end - i_lm_start, i_lm_start + 1, i_lm_end))
        if n_channels >= 2:
            print('HM gates used: %d (gates %d-%d)' % (i_hm_end - i_hm_start, i_hm_start + 1, i_hm_end))

    # --- read and concatenate XYZ file(s) ---
    xyz_list = []
    for f in file_xyz:
        if showInfo >= 1:
            print('Reading %s' % f)
        with (_sink if showInfo < 1 else contextlib.nullcontext()):
            xyz_list.append(libaarhusxyz.XYZ(f))
    fl = pd.concat([xyz.flightlines for xyz in xyz_list], ignore_index=True)
    ld = {k: pd.concat([xyz.layer_data[k] for xyz in xyz_list], ignore_index=True)
          for k in xyz_list[0].layer_data}

    # Handle XYZ files that use alternate column names for geometry
    # (e.g. tTEM: utmx/utmy/line_no/elevation, SkyTEM: e/n/line/dem)
    if 'utmx' not in fl.columns and 'x' in fl.columns:
        fl = fl.rename(columns={'x': 'utmx', 'y': 'utmy'})
    if 'utmx' not in fl.columns and 'e' in fl.columns:
        fl = fl.rename(columns={'e': 'utmx', 'n': 'utmy'})
    if 'line_no' not in fl.columns and 'line' in fl.columns:
        fl = fl.rename(columns={'line': 'line_no'})
    if 'elevation' not in fl.columns and 'dem' in fl.columns:
        fl = fl.rename(columns={'dem': 'elevation'})

    # Handle single-channel XYZ files (e.g. SkyTEM) that store the sounding
    # data under a plain component name instead of the tTEM 'ch1gt' naming
    if 'dbdt_ch1gt' not in ld and 'z_dbdt' in ld:
        ld['dbdt_ch1gt'] = ld['z_dbdt']
        ld['dbdt_std_ch1gt'] = ld['relunc_z_dbdt']

    # Determine dummy/missing value: explicit arg > XYZ header > fallback 9999
    if nan_value is None:
        nan_value = xyz_list[0].model_info.get('dummy', 9999)
    for k in ld:
        ld[k] = ld[k].replace(nan_value, np.nan)
    # ... also in the columns stored as data (altitudes, data_obs and their std)
    for col in [altitude, altitude_std, tx_altitude, tx_altitude_std, rx_altitude, rx_altitude_std,
                *(data_obs or []), *(data_std or [])]:
        if isinstance(col, str):
            fl[col.lower()] = fl[col.lower()].replace(nan_value, np.nan)

    # --- Workbench inversion-node export (*_dat.xyz, *_syn.xyz) ---
    # One row per sounding and moment, all gates in one merged block.
    # ch1_pos is then the first row of each sounding.
    is_node = 'dbdt_ch1gt' not in ld and 'data' in ld and 'segments' in fl.columns
    if is_node:
        ch1_pos, d_obs, d_std = _xyz_node_to_gates(xyz_list, fl, ld, file_gex, showInfo=showInfo)
    else:
        # --- pair ch1 / ch2 rows (mirrors MATLAB logic) ---
        # Every ch1 row becomes a sounding.  HM data is filled where the
        # immediately following row is ch2; otherwise those columns stay NaN.
        # Single-channel systems (e.g. SkyTEM) have no 'channel_no' column at
        # all: every row is its own (channel-1) sounding.
        if 'channel_no' in fl.columns:
            channel_arr = fl['channel_no'].values
        else:
            channel_arr = np.ones(len(fl))
        ch1_pos = np.where(channel_arr == 1)[0]

        # --- LM data (channel 1) ---
        lm_obs = ld['dbdt_ch1gt'].values[ch1_pos, i_lm_start:i_lm_end].astype(float)
        lm_rel = ld['dbdt_std_ch1gt'].values[ch1_pos, i_lm_start:i_lm_end].astype(float)
        lm_std = lm_rel * np.abs(lm_obs)  # relative → absolute

        # --- HM data (channel 2, dual-channel systems only) ---
        if n_channels >= 2:
            n_hm = i_hm_end - i_hm_start
            hm_obs = np.full((len(ch1_pos), n_hm), np.nan)
            hm_std = np.full((len(ch1_pos), n_hm), np.nan)
            ch2_pos = ch1_pos + 1  # candidate ch2 row index for each ch1 sounding
            has_ch2 = channel_arr[np.minimum(ch2_pos, len(channel_arr) - 1)] == 2
            ch2_valid = ch2_pos[has_ch2]
            raw_obs = ld['dbdt_ch2gt'].values[:, i_hm_start:i_hm_end].astype(float)
            raw_rel = ld['dbdt_std_ch2gt'].values[:, i_hm_start:i_hm_end].astype(float)
            hm_obs[has_ch2] = raw_obs[ch2_valid]
            hm_std[has_ch2] = raw_rel[ch2_valid] * np.abs(raw_obs[ch2_valid])
            d_obs = np.hstack([lm_obs, hm_obs])
            d_std = np.hstack([lm_std, hm_std])
        else:
            d_obs = lm_obs
            d_std = lm_std

    # geometry from channel-1 rows (all of them)
    UTMX      = fl['utmx'].values[ch1_pos].astype(float)
    UTMY      = fl['utmy'].values[ch1_pos].astype(float)
    LINE      = fl['line_no'].values[ch1_pos].astype(float)
    ELEVATION = fl['elevation'].values[ch1_pos].astype(float)

    n_lm = i_lm_end - i_lm_start

    # --- apply gate skipping using Workbench gate numbers (mirrors MATLAB) ---
    # Workbench gate number → column index in d_obs:
    #   LM col j = Workbench gate (i_lm_start + 1 + j)
    #   HM col j = Workbench gate (i_hm_start + 1 + j)
    d_std_high = 100.0
    lm_wb_gates = np.arange(i_lm_start + 1, i_lm_end + 1)  # Workbench gate nums used
    for il in i_lm_skip:
        j_arr = np.where(lm_wb_gates == il)[0]
        if len(j_arr):
            d_obs[:, j_arr[0]] = np.nan
            d_std[:, j_arr[0]] = d_std_high
    if n_channels >= 2:
        hm_wb_gates = np.arange(i_hm_start + 1, i_hm_end + 1)
        for ih in i_hm_skip:
            j_arr = np.where(hm_wb_gates == ih)[0]
            if len(j_arr):
                d_obs[:, n_lm + j_arr[0]] = np.nan
                d_std[:, n_lm + j_arr[0]] = d_std_high

    # --- exclude all-NaN soundings ---
    keep = ~np.all(np.isnan(d_obs), axis=1) if disregardFullNan else np.ones(len(d_obs), dtype=bool)
    if disregardFullNan and showInfo >= 1:
        n_removed = np.sum(~keep)
        if n_removed > 0:
            print('Removed %d all-NaN soundings (%d remaining)' % (n_removed, np.sum(keep)))
    d_obs     = d_obs[keep] * data_scale
    d_std     = d_std[keep] * data_scale
    UTMX      = UTMX[keep]
    UTMY      = UTMY[keep]
    LINE      = LINE[keep]
    ELEVATION = ELEVATION[keep]

    # --- write HDF5 ---
    save_data_gaussian(
        d_obs, D_std=d_std,
        f_data_h5=f_data_h5,
        UTMX=UTMX, UTMY=UTMY, LINE=LINE, ELEVATION=ELEVATION,
        delete_if_exist=True,
        f_gex=file_gex,
        name='dBdT' if name is None else name,
        label='dB/dt' if label is None else label,
        unit='V/(Am^4)' if unit is None else unit,
        showInfo=showInfo,
    )

    # store gate index arrays (0-indexed; mirrors MATLAB i_lm / i_hm)
    with h5py.File(f_data_h5, 'a') as hf:
        write_hdf5_dataset(hf, '/D1/i_lm', np.arange(i_lm_start, i_lm_end))
        if n_channels >= 2:
            write_hdf5_dataset(hf, '/D1/i_hm', np.arange(i_hm_start, i_hm_end))

    # --- write altitude / rx_altitude / tx_altitude (if given) as their own Gaussian data blocks ---
    def _resolve_std(obs, std_arg):
        if isinstance(std_arg, str):
            return fl[std_arg.lower()].values[ch1_pos][keep].reshape(-1, 1).astype(float)
        elif isinstance(std_arg, (int, float)):
            if abs(std_arg) < 1:
                return std_arg * np.abs(obs)  # relative
            else:
                return np.full_like(obs, float(std_arg))  # absolute, meters
        else:
            return 0.05 * np.abs(obs)  # default: 5% relative

    next_id = 2
    for col, col_std, blk_name in (
        (altitude, altitude_std, 'Altitude'),
        (tx_altitude, tx_altitude_std, 'Tx_altitude'),
        (rx_altitude, rx_altitude_std, 'Rx_altitude'),
    ):
        if col is not None:
            obs = fl[col.lower()].values[ch1_pos][keep].reshape(-1, 1).astype(float)
            std = _resolve_std(obs, col_std)
            save_data_gaussian(
                obs, D_std=std,
                f_data_h5=f_data_h5,
                id=next_id,
                name=blk_name,
                unit='m',
                delete_if_exist=False,
                showInfo=showInfo,
            )
            next_id += 1

    # --- write additional data columns as D2, D3, ... (or shifted if altitude present) ---
    if data_obs is not None:
        _data_std = data_std if data_std is not None else [None] * len(data_obs)
        for i, col_obs in enumerate(data_obs):
            obs = fl[col_obs.lower()].values[ch1_pos][keep].reshape(-1, 1).astype(float)
            std_col = _data_std[i]
            if std_col is not None:
                std = fl[std_col.lower()].values[ch1_pos][keep].reshape(-1, 1).astype(float)
            else:
                std = 0.05 * np.abs(obs)
            save_data_gaussian(
                obs, D_std=std,
                f_data_h5=f_data_h5,
                id=next_id + i,
                name=col_obs,
                delete_if_exist=False,
                showInfo=showInfo,
            )

    return f_data_h5


def save_data_multinomial(D_obs, i_use=None, id=[],  id_prior=None, f_data_h5='data.h5', name=None, label=None, unit=None, compression=None, compression_opts=None, **kwargs):
    """
    Save observed data to an HDF5 file in a specified group with a multinomial noise model.

    :param D_obs: The observed data array to be written to the file.
    :type D_obs: numpy.ndarray
    :param id: The ID of the group to write the data to. If not provided, the function will find the next available ID.
    :type id: list, optional
    :param id_prior: The ID of PRIOR data to compare against this data. If not set, id_prior=id
    :type id_prior: int, optional
    :param f_data_h5: The path to the HDF5 file where the data will be written. Default is 'data.h5'.
    :type f_data_h5: str, optional
    :param name: Optional human-readable name for this dataset (e.g. 'Lithology'). Stored as
        the ``name`` attribute on the HDF5 group and used by plotting routines for titles.
    :type name: str, optional
    :param label: Optional axis label for this dataset (e.g. 'dB/dt'). Stored as the ``label``
        attribute on the HDF5 group and used by plotting routines as the data axis label.
    :type label: str, optional
    :param unit: Optional unit of this dataset (e.g. 'V/Am^4'). Stored as the ``unit`` attribute;
        plots label the axis as 'LABEL (UNIT)' (or 'LABEL' if no unit is set).
    :type unit: str, optional
    :param kwargs: Additional keyword arguments.
    :return: ``(id, f_data_h5)``: the ID the data was written to, and the path of the HDF5 file.
    :rtype: tuple
    """
    showInfo = kwargs.get('showInfo', 0)

    # Compression settings: argument > environment variable > module default
    compression, compression_opts, _ = get_hdf5_settings(compression, compression_opts)

    if np.ndim(D_obs)==1:
        D_obs = np.atleast_2d(D_obs).T

    # Handle 2D input: assume shape (ns, nclass) and expand to (ns, nclass, 1)
    if np.ndim(D_obs)==2:
        if showInfo>0:
            print(f"Converting 2D input with shape {D_obs.shape} to 3D with shape {D_obs.shape + (1,)}")
            print("Assuming input has shape (ns, nclass) and setting nm=1")
        D_obs = D_obs[:, :, np.newaxis]

    # Use the first id without a group '/D1', '/D2', ...
    if not id:
        with h5py.File(f_data_h5, 'a') as f:
            id = 1
            while 'D%d' % id in f:
                id += 1
        if showInfo>0:
            print('Using id=%d' % id)


    D_str = 'D%d' % id

    if showInfo>-1:
        print("Trying to write %s to %s" % (D_str,f_data_h5))

    ns,nclass,nm=D_obs.shape

    if i_use is None:
        i_use = np.ones((ns,1))
    if np.ndim(i_use)==1:
        i_use = np.asarray(i_use)[:, np.newaxis]
    
    if id_prior is None:
        id_prior = id
        
    # check if group 'D{id}/' exists and remove it if it does
    with h5py.File(f_data_h5, 'a') as f:
        if D_str in f:
            if showInfo>-1:
                print('Removing group %s:%s ' % (f_data_h5,D_str))
            del f[D_str]


    # Write DATA
    with h5py.File(f_data_h5, 'a') as f:
        if showInfo>-1:
            print('Adding group %s:%s ' % (f_data_h5,D_str))

        # Helper function to create a compressed dataset. DATA files keep their
        # floating point precision (float_bits=64: never reduced)
        def create_ds(name, data):
            write_hdf5_dataset(f, name, data, compression=compression,
                               compression_opts=compression_opts, float_bits=64)

        create_ds('/%s/d_obs' % D_str, D_obs)
        create_ds('/%s/i_use' % D_str, i_use)
        create_ds('/%s/id_prior' % D_str, id_prior)
            

        # write attribute noise_model as 'multinomial'
        f['/%s/' % D_str].attrs['noise_model'] = 'multinomial'
        if name is not None:
            f['/%s/' % D_str].attrs['name'] = name
        if label is not None:
            f['/%s/' % D_str].attrs['label'] = label
        if unit is not None:
            f['/%s/' % D_str].attrs['unit'] = unit

    return id, f_data_h5


def check_data(f_data_h5='data.h5', **kwargs):
    """
    Validate and complete INTEGRATE data file structure.

    Ensures HDF5 data files contain required geometry datasets (UTMX, UTMY, LINE,
    ELEVATION) for electromagnetic surveys. Creates missing datasets using provided
    values or sensible defaults based on existing data dimensions.

    Parameters
    ----------
    f_data_h5 : str, optional
        Path to the HDF5 data file to validate and update (default is 'data.h5').
    **kwargs : dict
        Dataset values and configuration options:
        - UTMX : array-like, UTM X coordinates
        - UTMY : array-like, UTM Y coordinates  
        - LINE : array-like, survey line identifiers
        - ELEVATION : array-like, ground elevation values
        - showInfo : int, verbosity level (0=silent, >0=verbose)

    Returns
    -------
    None
        Function modifies the HDF5 file in place, adding missing datasets.

    Raises
    ------
    KeyError
        If 'D1/d_obs' dataset is missing and geometry dimensions cannot be determined.
        A file that does not exist is created, so this is also the result of a
        misspelled file name when no coordinates are given.

    Notes
    -----
    The function ensures INTEGRATE data files have complete geometry information:
    - UTMX, UTMY: Spatial coordinates (required for mapping and modeling)
    - LINE: Survey line identifiers (required for data organization) 
    - ELEVATION: Ground surface elevation (required for depth calculations)
    
    **Behavior:**
    
    - If coordinate parameters are provided (UTMX, UTMY, LINE, ELEVATION):
      * Updates existing datasets with new values
      * Creates datasets if they don't exist
    - If coordinate parameters are not provided:
      * Leaves existing datasets unchanged
      * Creates missing datasets with default values
    
    Default value generation when datasets are missing and no values provided:
    - UTMX: Sequential values 0, 1, 2, ... (placeholder coordinates)
    - UTMY: Zeros array with same length as UTMX
    - LINE: All values set to 1 (single survey line)
    - ELEVATION: All values set to 0 (sea level reference)
    
    Dataset dimensions are inferred from existing 'D1/d_obs' observations
    when no coordinate data is provided.
    """

    showInfo = kwargs.get('showInfo', 0)

    if showInfo>0:
        print('Checking INTEGRATE data in %s' % f_data_h5)
    
    # Check which coordinate parameters were provided
    coord_params = ['UTMX', 'UTMY', 'LINE', 'ELEVATION']
    provided_coords = {param: kwargs.get(param, None) for param in coord_params}
    coords_provided = any(coord is not None for coord in provided_coords.values())
    
    with h5py.File(f_data_h5, 'a') as f:
        # Handle each coordinate dataset
        for coord_name in coord_params:
            coord_data = provided_coords[coord_name]
            
            if coord_data is not None:
                # Coordinate data provided - update or create
                # Ensure coordinate data is 2D with shape (N_stations, 1)
                coord_data_2d = np.atleast_2d(coord_data)
                if coord_data_2d.shape[0] == 1 and coord_data_2d.shape[1] > 1:
                    coord_data_2d = coord_data_2d.T
                
                if coord_name in f:
                    if showInfo > 0:
                        print('Updating %s' % coord_name)
                    write_hdf5_dataset(f, coord_name, coord_data_2d)
                else:
                    if showInfo > 0:
                        print('Creating %s' % coord_name)
                    write_hdf5_dataset(f, coord_name, coord_data_2d)
            else:
                # No coordinate data provided - create defaults only if missing
                if coord_name not in f:
                    if showInfo > 0:
                        print('Creating default %s' % coord_name)
                    
                    # Determine size from existing data or other coordinates
                    ns = None
                    if 'D1/d_obs' in f:
                        ns = f['D1/d_obs'].shape[0]
                    elif 'UTMX' in f:
                        ns = f['UTMX'].shape[0]
                    elif any(provided_coords[c] is not None for c in coord_params):
                        # Use size from first provided coordinate
                        for c in coord_params:
                            if provided_coords[c] is not None:
                                ns = len(np.atleast_1d(provided_coords[c]))
                                break
                    
                    if ns is None:
                        print('Warning: Cannot determine dataset size for %s' % coord_name)
                        continue
                        
                    # Create default data based on coordinate type
                    if coord_name == 'UTMX':
                        default_data = np.atleast_2d(np.arange(ns)).T
                    elif coord_name == 'UTMY':
                        default_data = np.zeros((ns, 1))
                    elif coord_name == 'LINE':
                        default_data = np.ones((ns, 1))
                    elif coord_name == 'ELEVATION':
                        default_data = np.zeros((ns, 1))
                    
                    write_hdf5_dataset(f, coord_name, default_data)
                else:
                    if showInfo > 0:
                        print('%s already exists - leaving unchanged' % coord_name)




def _merge_data_mismatch(groups, groups_ref):
    """
    Why the observed data of a file cannot be stacked with those of a reference file.

    Parameters
    ----------
    groups, groups_ref : dict
        ``{'D1': {'data': {name: array}, 'attrs': {name: value}}, ...}`` of each file.

    Returns
    -------
    str or None
        Description of the first difference, None if the files can be merged.
    """
    if set(groups) != set(groups_ref):
        return 'it has the data types %s, not %s' % (sorted(groups), sorted(groups_ref))

    def properties(key, group):
        data, attrs = group['data'], group['attrs']
        return {'number of data per sounding': data['d_obs'].shape[1:],
                'noise_model': attrs.get('noise_model', 'none'),
                'is_log': int(attrs.get('is_log', 0)),
                'id_prior': int(np.squeeze(data.get('id_prior', int(key[1:])))),
                'uncertainty': [name for name in ('d_std', 'Cd') if name in data]}

    for key in groups_ref:
        ref = properties(key, groups_ref[key])
        for name, value in properties(key, groups[key]).items():
            if value != ref[name]:
                return '%s: %s is %s, not %s' % (key, name, value, ref[name])
    return None


def _merge_data_group(groups, f_gex=''):
    """
    Merge one observed data type ('D1', 'D2', ...) of several data files.

    ``d_obs``, ``d_std``, ``i_use`` and ``Cd`` are stacked. Other datasets and attributes
    are kept if they are the same in all files. The files must be compatible, see
    :func:`_merge_data_mismatch`.

    Parameters
    ----------
    groups : list of dict
        ``{'data': {name: array}, 'attrs': {name: value}}`` for each file.
    f_gex : str, optional
        If set, used as attribute ``gex`` of Gaussian data.

    Returns
    -------
    (dict, dict)
        Datasets and attributes of the merged data type.
    """
    def same(a, b):
        return a is not None and b is not None and np.array_equal(a, b)

    data_all = [group['data'] for group in groups]
    attrs_all = [group['attrs'] for group in groups]
    n_all = [data['d_obs'].shape[0] for data in data_all]

    out = {'d_obs': np.concatenate([data['d_obs'] for data in data_all])}
    out['i_use'] = np.concatenate(
        [np.reshape(data['i_use'], (-1, 1)) if 'i_use' in data else np.ones((n, 1))
         for n, data in zip(n_all, data_all)])
    if 'd_std' in data_all[0]:
        out['d_std'] = np.concatenate(
            [np.broadcast_to(data['d_std'], data['d_obs'].shape) for data in data_all])
    if 'Cd' in data_all[0]:
        Cd_all = [data['Cd'] for data in data_all]
        if Cd_all[0].ndim == 2 and all(same(Cd, Cd_all[0]) for Cd in Cd_all):
            out['Cd'] = Cd_all[0]     # one matrix for all soundings
        else:
            out['Cd'] = np.concatenate([np.broadcast_to(Cd, (n,) + Cd.shape[-2:])
                                        for n, Cd in zip(n_all, Cd_all)])

    # Other datasets (id_prior, i_lm, ...) and attributes
    for name, value in data_all[0].items():
        if name not in out and all(same(data.get(name), value) for data in data_all):
            out[name] = value
    attrs = {name: value for name, value in attrs_all[0].items()
             if all(same(a.get(name), value) for a in attrs_all)}
    if len(f_gex) > 0 and attrs.get('noise_model') == 'gaussian':
        attrs['gex'] = f_gex
    return out, attrs


def _merge_data_per_file(f_data, f_data_merged_h5, delta_line=0, showInfo=0):
    """
    Merge data files into one file with one data type per file, see :func:`merge_data`.

    File k (k = 1..K) becomes ``/Dk``. Its ``d_obs`` and ``d_std`` (and a ``Cd`` given
    per sounding) are NaN, and ``i_use`` is 0, for the soundings of the other files.
    ``/Dk/id_prior`` is k. The other datasets and the attributes of the file's data type
    are kept.
    """
    import h5py
    import integrate as ig

    groups, geometry = [], []
    for i, f_data_h5 in enumerate(f_data):
        with h5py.File(f_data_h5, 'r') as f:
            keys = [key for key in f.keys()
                    if re.fullmatch(r'D\d+', key) and isinstance(f[key], h5py.Group)]
            if len(keys) != 1:
                raise ValueError('merge_data(data_type_per_file=True): %s has the data types %s; '
                                 'each file must have exactly one' % (f_data_h5, sorted(keys)))
            groups.append({'data': {k: v[()] for k, v in f[keys[0]].items()},
                           'attrs': dict(f[keys[0]].attrs)})
        X, Y, LINE, ELEVATION = ig.get_geometry(f_data_h5)
        geometry.append((X, Y, LINE + i*delta_line, ELEVATION))

    n_all = [group['data']['d_obs'].shape[0] for group in groups]
    n_total = int(np.sum(n_all))
    offsets = np.concatenate(([0], np.cumsum(n_all)))
    if showInfo > 0:
        print('Merging %d data files to %s, one data type per file' % (len(f_data), f_data_merged_h5))

    with h5py.File(f_data_merged_h5, 'w') as f:
        for k, name in enumerate(('UTMX', 'UTMY', 'LINE', 'ELEVATION')):
            write_hdf5_dataset(f, name, np.concatenate([g[k] for g in geometry]).reshape(-1, 1))
        for k, group in enumerate(groups):
            data, attrs = group['data'], group['attrs']
            rows = slice(offsets[k], offsets[k + 1])
            d_obs = data['d_obs']

            def padded(values, fill=np.nan):
                out = np.full((n_total,) + values.shape[1:], fill, dtype=np.float64)
                out[rows] = values
                return out

            out = {'d_obs': padded(d_obs)}
            i_use = np.reshape(data['i_use'], (-1, 1)) if 'i_use' in data else np.ones((n_all[k], 1))
            out['i_use'] = padded(i_use, fill=0)
            if 'd_std' in data:
                out['d_std'] = padded(np.broadcast_to(data['d_std'], d_obs.shape))
            if 'Cd' in data:
                Cd = data['Cd']
                out['Cd'] = padded(Cd) if Cd.ndim == 3 else Cd   # one matrix for all soundings
            for name, value in data.items():
                if name not in out and name != 'id_prior':
                    out[name] = value
            out['id_prior'] = k + 1

            key = 'D%d' % (k + 1)
            f.create_group(key)
            for name, values in out.items():
                write_hdf5_dataset(f, '/%s/%s' % (key, name), values, float_bits=64)
            for name, value in attrs.items():
                f[key].attrs[name] = value
            if showInfo > 0:
                print('  %s: %s, %d soundings, %d data' % (key, f_data[k], n_all[k], d_obs.shape[1]))

    return f_data_merged_h5


def merge_data(f_data, f_gex='', delta_line=0, f_data_merged_h5='', skip_incompatible=False,
               data_type_per_file=False, **kwargs):
    """
    Merge multiple data files into a single HDF5 file.

    The soundings of the files are stacked, for all data types ``/D1``, ``/D2``, ...
    All files must have the same data types, with the same number of data per sounding,
    noise model and ``id_prior``. ``i_use``, the data uncertainties (``d_std`` or ``Cd``)
    and the attributes that are the same in all files are kept.

    :param f_data: List of input data files to merge.
    :type f_data: list
    :param f_gex: Path to geometry exchange file, by default ''.
    :type f_gex: str, optional
    :param delta_line: Line number increment for each merged file, by default 0.
    :type delta_line: int, optional
    :param f_data_merged_h5: Output merged HDF5 file path, by default derived from f_gex.
    :type f_data_merged_h5: str, optional
    :param skip_incompatible: If True, files that cannot be merged with the first file are
        left out, with a message. By default (False) they raise a ValueError.
    :type skip_incompatible: bool, optional
    :param data_type_per_file: If True, the files are not stacked into the same data types:
        file k (k = 1..K) becomes data type ``/Dk``, which is compared with prior data
        ``/Dk`` (``id_prior = k``). ``d_obs`` and ``d_std`` are NaN, and ``i_use`` is 0,
        for the soundings of the other files, so each sounding is inverted with its own
        data only. Each file must have exactly one data type; the files may have a
        different number of data per sounding (e.g. surveys with different GEX files and
        gates). The attributes of each file's data type (e.g. ``gex``) are kept.
        Default False.
    :type data_type_per_file: bool, optional
    :param kwargs: Additional keyword arguments.
    :return: Filename of the merged HDF5 file.
    :rtype: str
    :raises ValueError: If f_data is not a list, if a file cannot be merged (e.g. a
        different number of gates) and ``skip_incompatible`` is False, or if the output
        file is one of the input files.
    """
    
    import h5py
    import numpy as np
    import integrate as ig

    showInfo = kwargs.get('showInfo', 0)

    # CHeck the f_data is a list. If so return a error
    if not isinstance(f_data, list):
        raise ValueError('f_data must be a list of strings')

    if len(f_data_merged_h5) == 0:
        if data_type_per_file and len(f_gex) == 0:
            f_data_merged_h5 = 'DATA_merged_N%d.h5' % len(f_data)
        else:
            f_data_merged_h5 = os.path.splitext(f_gex)[0] + '_merged.h5'

    _check_output_not_input(f_data_merged_h5, f_data, 'merge_data')

    if data_type_per_file:
        return _merge_data_per_file(f_data, f_data_merged_h5, delta_line=delta_line,
                                    showInfo=showInfo)

    nd = len(f_data)
    if showInfo:
        print('Merging %d data sets to %s ' % (nd, f_data_merged_h5))

    # Read everything, and check that the files can be merged, before writing.
    # A file that does not fit is an error by default: leaving it out shifts the
    # soundings relative to e.g. the posteriors merged by merge_posterior.
    geometry = []   # (X, Y, LINE, ELEVATION) per merged file
    groups = []     # {'D1': {'data': {...}, 'attrs': {...}}, ...} per merged file
    for i, f_data_h5 in enumerate(f_data):
        if showInfo>1:
            print('.. Merging ', f_data_h5)
        group = {}
        with h5py.File(f_data_h5, 'r') as f:
            for key in f.keys():
                if re.fullmatch(r'D\d+', key) and isinstance(f[key], h5py.Group):
                    group[key] = {'data': {k: v[()] for k, v in f[key].items()},
                                  'attrs': dict(f[key].attrs)}
        mismatch = _merge_data_mismatch(group, groups[0]) if groups else None
        if mismatch is not None:
            message = 'merge_data: cannot merge %s with %s: %s' % (f_data_h5, f_data[0], mismatch)
            if not skip_incompatible:
                raise ValueError(message + '. Use skip_incompatible=True to leave out such files.')
            if showInfo > -1:
                print(message + '. The file is left out.')
            continue
        groups.append(group)
        X, Y, LINE, ELEVATION = ig.get_geometry(f_data_h5)
        geometry.append((X, Y, LINE + i*delta_line, ELEVATION))

    keys = sorted(groups[0], key=lambda key: int(key[1:]))
    merged = {key: _merge_data_group([group[key] for group in groups], f_gex) for key in keys}

    with h5py.File(f_data_merged_h5, 'w') as f:
        for k, name in enumerate(('UTMX', 'UTMY', 'LINE', 'ELEVATION')):
            write_hdf5_dataset(f, name, np.concatenate([g[k] for g in geometry]).reshape(-1, 1))
        for key in keys:
            data, attrs = merged[key]
            f.create_group(key)
            for name, values in data.items():
                write_hdf5_dataset(f, '/%s/%s' % (key, name), values, float_bits=64)
            for name, value in attrs.items():
                f[key].attrs[name] = value

    return f_data_merged_h5




## 

def merge_posterior(f_post_h5_files, f_data_h5_files, f_post_merged_h5='', showInfo=0,
                    ip_range_list=None, f_prior_merged_h5='', shared_prior=False):
    """
    Merge multiple posterior sampling results into unified datasets.

    Combines posterior results from separate electromagnetic survey areas or
    time periods into single merged files for comprehensive regional analysis.
    Handles both model parameter statistics and observational data consolidation.

    With ``ip_range_list``, merges posteriors that share ONE data file but
    each inverted a different subset of soundings (``ip_range``), possibly
    with a different prior per subset (e.g. one prior per flight-height
    interval). See Notes.

    Parameters
    ----------
    f_post_h5_files : list of str
        List of paths to posterior HDF5 files containing sampling results
        from different survey areas or processing runs.
    f_data_h5_files : list of str or str
        List of paths to corresponding observational data HDF5 files.
        Must have same length as f_post_h5_files with matching order.
        With ``ip_range_list``, a single path (or a list of the same path).
    f_post_merged_h5 : str, optional
        Output path for merged posterior file. If empty, generates default
        name based on input files (default is '').
    ip_range_list : list of array-like, optional
        One array of sounding indices per posterior file: the soundings that
        posterior was inverted for (the ``ip_range`` given to
        :func:`integrate_rejection`). Default None (merge separate data files).
    f_prior_merged_h5 : str, optional
        Only with ``ip_range_list``, when the posteriors use different priors:
        output path for the merged prior. Default ``'PRIOR_merged_N{N}.h5'``.
    shared_prior : bool, optional
        Only with ``ip_range_list``, when the posteriors use different priors:
        assume that realization j has the same model in all priors (e.g.
        copies of one prior that differ only in the simulated flight height),
        and let the merged posterior refer to the first prior instead of a
        merged prior. No merged prior is made. Default False. See Notes.

    Returns
    -------
    tuple
        Tuple containing (merged_posterior_path, merged_data_path) where:
        - merged_posterior_path : str, path to merged posterior HDF5 file
        - merged_data_path : str, path to merged observational data HDF5 file

    Raises
    ------
    ValueError
        If f_data_h5_files and f_post_h5_files have different lengths, or if the
        posteriors use priors with different models (without ``ip_range_list``).
    FileNotFoundError
        If any input files do not exist or cannot be accessed.

    Notes
    -----
    The merging process combines:
    - Model parameter statistics (Mean, Median, Mode, Std, Entropy)
    - Temperature and evidence fields from sampling
    - Geometry and observational data from all survey areas
    - Metadata and file references for traceability
    
    Spatial coordinates are preserved to maintain geographic relationships
    between different survey areas. The merged files retain full compatibility
    with INTEGRATE analysis and visualization functions.
    
    If f_post_merged_h5 is not provided, the output uses the format
    ``'POST_merged_N{N}.h5'`` and the data file uses ``'DATA_merged_N{N}.h5'``.
    Everything with one row per sounding that is in all posterior files, with the
    same number of columns, is merged. All posteriors must use the same prior, or
    copies of one prior that differ only in the data (e.g. one per system); the
    merged posterior refers to the first of these, so posterior *data* recomputed
    from it are only correct for the soundings of the first posterior.

    With ``ip_range_list`` the data file is not merged (it is returned as
    is). Sounding ``ip_range_list[k]`` of the merged posterior is taken from
    posterior ``k``. If the posteriors use different priors, they are merged
    in order (``merge_prior(..., shuffle=False)``, which adds a source-file
    model parameter) and the posterior sample indices are offset to point into
    the merged prior. The posterior statistics (``/M1/Median``, ...) of
    sounding ``ip_range_list[k]`` are copied from posterior ``k``, and those
    of the source-file parameter are set directly, so the (possibly very
    large) merged prior is not read. Only if a posterior has no statistics
    for a model parameter, all statistics are computed from the merged prior.

    With ``shared_prior=True`` the priors are not merged: the merged posterior
    refers to the first prior, ``f_prior_h5_files[0]``, and the sample indices
    are not offset. The posterior statistics are still correct for all
    soundings and all model parameters, as they are copied from each
    posterior. But anything recomputed later from the sample indices and the
    prior (e.g. the posterior data in ``plot_data_prior_post``, or
    ``integrate_posterior_stats``) is only correct for the model parameters
    that are the same in all priors, and for the data and other model
    parameters only for the soundings of the first posterior. Model
    parameters that differ between the priors (checked on a few
    realizations) are printed. The actual priors are stored in the
    ``f5_prior_files`` attribute of the merged posterior.

    Examples
    --------
    >>> # one data file, one prior and one posterior per flight-height subset
    >>> f_post, f_data = ig.merge_posterior(
    ...     ['POST_subset_1.h5', 'POST_subset_2.h5'], 'DATA.h5',
    ...     f_post_merged_h5='POST_merged.h5', ip_range_list=[ii_1, ii_2])
    """
    import h5py
    import integrate as ig

    if ip_range_list is not None:
        return _merge_posterior_ip_range(f_post_h5_files, f_data_h5_files, ip_range_list,
                                         f_post_merged_h5=f_post_merged_h5,
                                         f_prior_merged_h5=f_prior_merged_h5,
                                         shared_prior=shared_prior, showInfo=showInfo)

    nf = len(f_post_h5_files)
    # Check that legth of f_data_h5_files is the same as f_post_h5_files
    if len(f_data_h5_files) != nf:
        raise ValueError('Length of f_data_h5_files must be the same as f_post_h5_files')

    if len(f_post_merged_h5) == 0:
        f_post_merged_h5 = 'POST_merged_N%d.h5' % nf

    f_data_merged_h5 = 'DATA_merged_N%d.h5' % nf
    _check_output_not_input(f_post_merged_h5, f_post_h5_files, 'merge_posterior')

    if showInfo>0:
        print('Merging %d posterior files to %s' % (nf, f_post_merged_h5))
        print('Merging %d data files to %s' % (nf, f_data_merged_h5))

    f_prior_h5_files = []
    paths = None      # datasets with one row per sounding, in all posteriors
    attrs = None      # attributes that are the same in all posteriors
    for f_post_h5, f_data_h5 in zip(f_post_h5_files, f_data_h5_files):
        with h5py.File(f_post_h5, 'r') as f, h5py.File(f_data_h5, 'r') as f_data:
            n_data = f_data['UTMX'].shape[0]
            if f['i_use'].shape[0] != n_data:
                raise ValueError('merge_posterior: %s has %d soundings, but %s has %d'
                                 % (f_post_h5, f['i_use'].shape[0], f_data_h5, n_data))
            f_prior_h5_files.append(f.attrs['f5_prior'])
            shapes = {key: f[key].shape[1:] for key in _POST_SOUNDING_KEYS if key in f}
            shapes.update({path: f[path].shape[1:] for path in _posterior_stat_paths(f)})
            settings = {name: f.attrs[name] for name in _POST_SETTINGS if name in f.attrs}
        if paths is None:
            paths, attrs = shapes, settings
        if shapes['i_use'] != paths['i_use']:
            raise ValueError('merge_posterior: %s has %d posterior samples per sounding, %s has %d'
                             % (f_post_h5, shapes['i_use'][0], f_post_h5_files[0], paths['i_use'][0]))
        paths = {path: shape for path, shape in paths.items() if shapes.get(path) == shape}
        attrs = {name: value for name, value in attrs.items()
                 if name in settings and np.array_equal(value, settings[name])}

    # The sample indices of all posteriors must refer to the same realizations
    if len(set(f_prior_h5_files)) > 1:
        differ = _prior_models_that_differ(f_prior_h5_files)
        if len(differ) > 0:
            raise ValueError('merge_posterior: the posteriors use priors with different models (%s differ): %s. '
                             'Invert all data with the same prior models, or invert one merged data file '
                             'and use ip_range_list.' % (', '.join(sorted(differ)), ', '.join(f_prior_h5_files)))

    # Columns of CHI2_all, T_all, EV_all are the data types in id_use
    if 'id_use' not in attrs:
        paths = {path: shape for path, shape in paths.items() if not path.endswith('_all')}

    f_data_merged_h5 = ig.merge_data(f_data_h5_files, f_data_merged_h5=f_data_merged_h5)

    # Write the merged data
    with h5py.File(f_post_merged_h5, 'w') as f_out:
        for path in paths:
            data = []
            for f_post_h5 in f_post_h5_files:
                with h5py.File(f_post_h5, 'r') as f:
                    data.append(f[path][:])
            write_hdf5_dataset(f_out, path, np.concatenate(data))
        with h5py.File(f_data_merged_h5, 'r') as f_data:
            for key in ['UTMX', 'UTMY', 'LINE', 'ELEVATION']:
                if key in f_data:
                    f_data.copy(key, f_out)
        for name, value in attrs.items():
            f_out.attrs[name] = value
        f_out.attrs['f5_prior'] = f_prior_h5_files[0]
        f_out.attrs['f5_data'] = f_data_merged_h5
        if len(set(f_prior_h5_files)) > 1:
            f_out.attrs['shared_prior'] = 1
            f_out.attrs['f5_prior_files'] = [str(f_prior) for f_prior in f_prior_h5_files]

    return f_post_merged_h5, f_data_merged_h5


# Datasets of integrate_rejection with one row per sounding, and its settings
_POST_SOUNDING_KEYS = ('i_use', 'T', 'T_all', 'EV', 'EV_all', 'EV_post', 'EV_post_mean',
                       'CHI2', 'CHI2_all', 'N_UNIQUE')
_POST_SETTINGS = ('id_use', 'autoT', 'T_base', 'per_type_T')


def _posterior_stat_paths(f_post):
    """Paths of the posterior statistics ('M1/Median', ...) in an open posterior file."""
    return ['%s/%s' % (name, stat) for name, group in f_post.items()
            if name.startswith('M') and isinstance(group, h5py.Group)
            for stat, dset in group.items() if isinstance(dset, h5py.Dataset)]


def _prior_models_that_differ(f_prior_h5_files):
    """
    Names (set of str) of the model parameters that are not the same in all prior files.

    The first and last 50 realizations are compared with those of the first file. Raises
    ValueError if the files have different numbers of realizations.
    """
    # contiguous rows: scattered rows are slow to read from datasets chunked by column
    def read_check(dset):
        return np.concatenate((dset[:50], dset[max(50, dset.shape[0] - 50):]))

    def read_models(f_prior_h5):
        with h5py.File(f_prior_h5, 'r') as f:
            return f['M1'].shape[0], {name: read_check(dset) for name, dset in f.items()
                                      if name.startswith('M') and isinstance(dset, h5py.Dataset)}

    n_real, M_check = read_models(f_prior_h5_files[0])
    differ = set()
    for f_prior_h5 in f_prior_h5_files[1:]:
        n, M = read_models(f_prior_h5)
        if n != n_real:
            raise ValueError('The priors must have the same number of realizations: '
                             '%s has %d, %s has %d' % (f_prior_h5_files[0], n_real, f_prior_h5, n))
        differ |= set(M) ^ set(M_check)
        differ |= {name for name in set(M) & set(M_check)
                   if not np.array_equal(M_check[name], M[name], equal_nan=True)}
    return differ


def _merge_posterior_ip_range(f_post_h5_files, f_data_h5_files, ip_range_list,
                              f_post_merged_h5='', f_prior_merged_h5='', shared_prior=False,
                              showInfo=0):
    """
    Merge posteriors that share one data file and each cover a sounding subset.

    See :func:`merge_posterior` (``ip_range_list``). Returns
    ``(f_post_merged_h5, f_data_h5)``.
    """
    import h5py
    import integrate as ig

    nf = len(f_post_h5_files)
    if len(ip_range_list) != nf:
        raise ValueError('Length of ip_range_list must be the same as f_post_h5_files')
    if isinstance(f_data_h5_files, str):
        f_data_h5_files = [f_data_h5_files] * nf
    if len(set(f_data_h5_files)) != 1:
        raise ValueError('With ip_range_list all posteriors must use the same data file')
    f_data_h5 = f_data_h5_files[0]

    if len(f_post_merged_h5) == 0:
        f_post_merged_h5 = 'POST_merged_N%d.h5' % nf

    f_prior_h5_files = []
    for f_post_h5 in f_post_h5_files:
        with h5py.File(f_post_h5, 'r') as f:
            f_prior_h5_files.append(f.attrs['f5_prior'])
            f_data_post = f.attrs['f5_data']
            if os.path.abspath(f_data_post) != os.path.abspath(f_data_h5):
                raise ValueError('%s was inverted with %s, not %s' % (f_post_h5, f_data_post, f_data_h5))

    # offset of each posterior's sample indices into the (merged) prior
    if len(set(f_prior_h5_files)) == 1:
        f_prior_h5 = f_prior_h5_files[0]
        offsets = np.zeros(nf, dtype=np.int64)
    elif shared_prior:
        # realization j is assumed to be the same in all priors: use the first prior
        f_prior_h5 = f_prior_h5_files[0]
        offsets = np.zeros(nf, dtype=np.int64)
        if showInfo > 0:
            print('Using the prior of the first posterior for all posteriors: %s' % f_prior_h5)
            if len(f_prior_merged_h5) > 0:
                print('shared_prior=True: no merged prior is made, %s is not used' % f_prior_merged_h5)
        im_differ = _prior_models_that_differ(f_prior_h5_files)
        if len(im_differ) > 0:
            print('shared_prior=True: %s differ between the priors. Posterior data, and statistics of these, '
                  'recomputed from the prior %s are only correct for the soundings of the first posterior'
                  % (', '.join(sorted(im_differ)), f_prior_h5))
    else:
        if len(f_prior_merged_h5) == 0:
            f_prior_merged_h5 = 'PRIOR_merged_N%d.h5' % nf
        f_prior_h5 = ig.merge_prior(f_prior_h5_files, f_prior_merged_h5=f_prior_merged_h5,
                                    shuffle=False, showInfo=showInfo)
        n_samples = []
        for f_prior_h5_i in f_prior_h5_files:
            with h5py.File(f_prior_h5_i, 'r') as f:
                n_samples.append(f['M1'].shape[0])
        offsets = np.concatenate(([0], np.cumsum(n_samples)[:-1])).astype(np.int64)

    if showInfo > 0:
        print('Merging %d posterior files to %s' % (nf, f_post_merged_h5))

    # Posterior statistics (/M1/Median, ...) written by integrate_rejection,
    # present in all posteriors. These are copied, so the merged prior is
    # not read (a merged prior of many large priors does not fit in memory).
    stat_paths = None
    for f_post_h5 in f_post_h5_files:
        with h5py.File(f_post_h5, 'r') as f:
            paths = _posterior_stat_paths(f)
        stat_paths = paths if stat_paths is None else [p for p in stat_paths if p in paths]

    # Model parameters of the (merged) prior: the source-file parameter added
    # by merge_prior has no statistics in the posteriors, they are computed
    # here. Any other parameter without statistics: compute all statistics.
    with h5py.File(f_prior_h5, 'r') as f:
        im_prior = [name for name, dset in f.items() if name.startswith('M') and 'is_discrete' in dset.attrs]
    if offsets.any():
        with h5py.File(f_prior_h5_files[0], 'r') as f:
            im_source = [name for name in im_prior if name not in f]
    else:
        im_source = []
    im_stats = set(p.split('/')[0] for p in stat_paths)
    copy_stats = all(name in im_stats for name in im_prior if name not in im_source)

    merged = {}
    for k, f_post_h5 in enumerate(f_post_h5_files):
        ip = np.asarray(ip_range_list[k], dtype=np.int64)
        with h5py.File(f_post_h5, 'r') as f:
            for key in _POST_SOUNDING_KEYS:
                if key not in f:
                    continue
                data = f[key][:]
                if key == 'i_use':
                    data = data.astype(np.int64) + offsets[k]
                if key not in merged:
                    # soundings not in any ip_range keep the first file's values
                    merged[key] = data.copy()
                merged[key][ip] = data[ip]
            if copy_stats:
                for path in stat_paths:
                    data = f[path][:]
                    if path not in merged:
                        # soundings not in any ip_range are NaN, as in integrate_posterior_stats
                        merged[path] = np.full(data.shape, np.nan, dtype=data.dtype)
                    merged[path][ip] = data[ip]
            if showInfo > 1:
                print('.. %s: %d soundings, prior %s' % (f_post_h5, len(ip), f_prior_h5_files[k]))

    ip_all = np.unique(np.concatenate([np.asarray(ip, dtype=np.int64) for ip in ip_range_list]))
    if copy_stats:
        # Source-file parameter: all posterior samples of sounding ip_range_list[k]
        # are from prior k (class k+1)
        nsounding = merged['i_use'].shape[0]
        for name in im_source:
            mode = np.full((nsounding, 1), np.nan, dtype=np.float32)
            P = np.full((nsounding, nf, 1), np.nan, dtype=np.float32)
            P[ip_all] = 0
            for k in range(nf):
                ip = np.asarray(ip_range_list[k], dtype=np.int64)
                mode[ip] = k + 1
                P[ip, k] = 1
            entropy = np.full((nsounding, 1), np.nan, dtype=np.float32)
            entropy[ip_all] = 0
            merged['%s/Mode' % name] = mode
            merged['%s/Entropy' % name] = entropy
            merged['%s/P' % name] = P

    with h5py.File(f_post_merged_h5, 'w') as f:
        for key, data in merged.items():
            write_hdf5_dataset(f, key, data)
        f.attrs['f5_prior'] = f_prior_h5
        f.attrs['f5_data'] = f_data_h5
        # data types and temperature settings (columns of T_all/EV_all/CHI2_all)
        with h5py.File(f_post_h5_files[0], 'r') as f0:
            for name in _POST_SETTINGS:
                if name in f0.attrs:
                    f.attrs[name] = f0.attrs[name]
        if shared_prior and len(set(f_prior_h5_files)) > 1:
            f.attrs['shared_prior'] = 1
            f.attrs['f5_prior_files'] = [str(f_prior) for f_prior in f_prior_h5_files]

    if copy_stats:
        if showInfo > 0:
            print('Copied posterior statistics from %d posterior files' % nf)
        # Geometry, as integrate_posterior_stats
        with h5py.File(f_data_h5, 'r') as f_data, h5py.File(f_post_merged_h5, 'a') as f_post:
            for key in ['UTMX', 'UTMY', 'LINE', 'ELEVATION']:
                if key in f_data and key not in f_post:
                    f_data.copy(key, f_post)
    else:
        if shared_prior and len(set(f_prior_h5_files)) > 1:
            print('shared_prior=True: the posteriors have no statistics for all model parameters, '
                  'so they are computed from %s' % f_prior_h5)
        ig.integrate_posterior_stats(f_post_merged_h5, ip_range=ip_all, showInfo=showInfo)

    return f_post_merged_h5, f_data_h5


def merge_prior(f_prior_h5_files, f_prior_merged_h5='', shuffle=True, showInfo=0,
                max_block_mb=256, compression=None, compression_opts=None, float_bits=None):
    """
    Merge multiple prior model files into a single combined HDF5 file.

    Combines prior model parameters and forward-modeled data from multiple
    HDF5 files into a unified dataset. Creates a new model parameter (MX where
    X is the next available number) that tracks the source file index for each
    sample, enabling traceability of merged data origins.

    Parameters
    ----------
    f_prior_h5_files : list of str
        List of paths to prior HDF5 files to merge. Each file must contain
        compatible model parameters (M1, M2, M3, ...) and data arrays (D1, D2, ...).
    f_prior_merged_h5 : str, optional
        Output path for the merged prior file. If empty, generates default
        name 'PRIOR_merged_N{number_of_files}.h5' (default is '').
    shuffle : bool, optional
        If True (default), randomly shuffle the order of realizations in the merged
        output. The same permutation is applied to all datasets (M1, M2, D1, D2, etc.)
        to maintain consistency. This is useful for ensuring realizations from different
        source files are well-mixed. If False, realizations are concatenated in order.
    showInfo : int, optional
        Verbosity level for progress information. Higher values provide more
        detailed output (default is 0).
    max_block_mb : float, optional
        The files are copied in blocks of rows of at most this size [MB], so
        the memory use does not depend on the number of samples. Peak memory
        is a few times this (default is 256).
    compression, compression_opts, float_bits : optional
        Storage of the merged arrays, see :func:`get_hdf5_settings`
        (default: env vars, else gzip level 1 and float32). Floating point
        arrays are never stored with more bits than the input files have.

    Returns
    -------
    str
        Path to the merged prior HDF5 file.

    Raises
    ------
    ValueError
        If f_prior_h5_files is not a list or is empty.
    FileNotFoundError
        If any input files do not exist or cannot be accessed.

    Notes
    -----
    The merging process:
    - Concatenates all model parameters (M1, M2, M3, ...) across files
    - Concatenates all data arrays (D1, D2, D3, ...) across files
    - Creates new MX parameter (where X is next available number) containing source file indices (1-based)
    - Optionally shuffles realizations using a consistent permutation across all arrays
    - Preserves HDF5 attributes that are identical across all input files
    - Updates metadata to reflect merged status

    **Shuffling Behavior:**
    When shuffle=True (default), a random permutation is applied to all realizations:
    - A single permutation is generated and applied to ALL datasets (M1, M2, D1, D2, etc.)
    - This ensures realizations remain synchronized across all parameters
    - Uses fixed random seed (42) for reproducibility
    - Useful for mixing realizations from different source files
    - The source file tracking parameter (MX) is also shuffled to maintain traceability

    **Attribute Preservation:**
    The function intelligently copies dataset attributes from input files to the merged file:
    - Only attributes that are **identical** across all input files are copied
    - This includes important attributes like `class_name`, `class_id`, `is_discrete`, `clim`, `cmap`, etc.
    - Attributes for data arrays (D1, D2, ...) like `method`, `type`, `Nfreq`, etc. are preserved
    - Special handling for `x` and `z` attributes to match potentially padded dimensions

    **Source File Tracking:**
    The new MX parameter is a DISCRETE integer array with shape (Ntotal, 1) where
    each value indicates which input file the corresponding sample originated from:
    - 1: samples from first file in f_prior_h5_files
    - 2: samples from second file in f_prior_h5_files
    - etc.
    
    The MX parameter is properly marked with:
    - is_discrete = 1 (discrete parameter type)
    - shape = (Ntotal, 1) (consistent with other model parameters)
    - class_name = meaningful names derived from filenames
    - class_id = [1, 2, 3, ...] (class identifiers)

    **File Compatibility:**
    Input files can have different model parameter dimensions (e.g., different
    numbers of layers). Arrays with fewer parameters will be padded with NaN
    values to match the maximum dimensions. Data arrays should ideally have
    the same dimensions, but padding is applied if they differ.

    Examples
    --------
    >>> # Default: merge with shuffling
    >>> f_files = ['prior1.h5', 'prior2.h5', 'prior3.h5']
    >>> merged_file = merge_prior(f_files, 'combined_prior.h5')
    >>> print(f"Merged {len(f_files)} files into {merged_file}")

    >>> # Merge without shuffling (preserves original order)
    >>> merged_file = merge_prior(f_files, 'combined_prior.h5', shuffle=False)

    >>> # Merge with verbose output
    >>> merged_file = merge_prior(f_files, 'combined_prior.h5', showInfo=1)
    """
    import h5py
    import numpy as np

    # Input validation
    if not isinstance(f_prior_h5_files, list):
        raise ValueError('f_prior_h5_files must be a list of strings')

    if len(f_prior_h5_files) == 0:
        raise ValueError('f_prior_h5_files cannot be empty')

    nf = len(f_prior_h5_files)

    # Generate output filename if not provided
    if len(f_prior_merged_h5) == 0:
        f_prior_merged_h5 = 'PRIOR_merged_N%d.h5' % nf
    _check_output_not_input(f_prior_merged_h5, f_prior_h5_files, 'merge_prior')

    if showInfo > 0:
        print('Merging %d prior files to %s' % (nf, f_prior_merged_h5))

    # First pass: number of samples, and shape and dtype of each model
    # parameter (M1, M2, ...) and data array (D1, D2, ...). No data is read.
    sample_counts = []  # Track samples per file
    n_cols_file = {}  # key -> number of columns in each file (None: not in file)
    dtypes = {}  # key -> dtypes in the files
    for i, f_prior_h5 in enumerate(f_prior_h5_files):
        with h5py.File(f_prior_h5, 'r') as f:
            if 'M1' not in f:
                raise ValueError(f'File {f_prior_h5} does not contain M1 dataset')
            sample_counts.append(f['M1'].shape[0])
            for key, dset in f.items():
                if not (key.startswith('M') or key.startswith('D')) or not isinstance(dset, h5py.Dataset):
                    continue
                if key not in n_cols_file:
                    n_cols_file[key] = [None] * nf
                    dtypes[key] = []
                n_cols_file[key][i] = dset.shape[1]
                dtypes[key].append(dset.dtype)
    keys = ([key for key in n_cols_file if key.startswith('M')] +
            [key for key in n_cols_file if key.startswith('D')])

    # Arrays with fewer columns (or missing in a file) are padded with NaN
    n_cols = {}
    dtype_out = {}
    for key in keys:
        n_cols[key] = max(nc for nc in n_cols_file[key] if nc is not None)
        dtype_out[key] = np.result_type(*dtypes[key])
        if any(nc != n_cols[key] for nc in n_cols_file[key]):
            if showInfo > 0 and key.startswith('D'):
                print(f'Warning: Data arrays for {key} have different dimensions: {n_cols_file[key]}')
            if not np.issubdtype(dtype_out[key], np.floating):
                dtype_out[key] = np.result_type(dtype_out[key], np.float32)

    # Storage dtype (at most float_bits; float16/int32 only if the values fit)
    compression, compression_opts, float_bits = get_hdf5_settings(
        compression, compression_opts, float_bits)
    for key in keys:
        stats = None
        if _h5_needs_stats(dtype_out[key], float_bits):
            stats = (None, None, None)
            for i, f_prior_h5 in enumerate(f_prior_h5_files):
                if n_cols_file[key][i] is None:
                    continue
                with h5py.File(f_prior_h5, 'r') as f:
                    n_block = max(1, int(max_block_mb * 1e6 // (n_cols_file[key][i] * f[key].dtype.itemsize)))
                    for r in range(0, sample_counts[i], n_block):
                        stats = _h5_merge_stats(stats, _h5_stats(f[key][r:r + n_block]))
        dtype_out[key] = _h5_storage_dtype(dtype_out[key], float_bits, stats, name=key)

    # Determine next available model parameter number
    existing_m_params = [key for key in keys if key.startswith('M') and key[1:].isdigit()]
    if existing_m_params:
        param_numbers = [int(key[1:]) for key in existing_m_params]
        next_param_num = max(param_numbers) + 1
    else:
        next_param_num = 1

    next_param_key = f'M{next_param_num}'

    total_samples = sum(sample_counts)
    sample_offsets = np.concatenate(([0], np.cumsum(sample_counts)[:-1])).astype(np.int64)

    # Apply shuffling if requested: row j of the merged file is row
    # shuffle_indices[j] of the concatenated input, so input row r is
    # written to row i_dest[r]
    if shuffle:
        rng = np.random.RandomState(42)  # Fixed seed for reproducibility
        shuffle_indices = rng.permutation(total_samples)
        i_dest = np.empty(total_samples, dtype=np.int64)
        i_dest[shuffle_indices] = np.arange(total_samples)
        del shuffle_indices
        if showInfo > 0:
            print(f'Shuffling {total_samples} realizations (seed=42 for reproducibility)')

    def write_rows(dset_out, r0, data):
        """Write rows r0:r0+len(data) of the concatenated input to dset_out."""
        if shuffle:
            d = i_dest[r0:r0 + len(data)]
            order = np.argsort(d)
            dset_out[d[order]] = data[order]  # h5py needs increasing indices
        else:
            dset_out[r0:r0 + len(data)] = data

    # Write merged file, one block of rows at a time, so that the memory use
    # does not depend on the number of samples
    if showInfo > 1:
        print('.. Writing merged file')

    with h5py.File(f_prior_merged_h5, 'w') as f_out:
        # Write all model parameters and data arrays
        for key in keys:
            nc = n_cols[key]
            dtype = dtype_out[key]
            dset_out = f_out.create_dataset(key, (total_samples, nc), dtype=dtype,
                                            **_h5_filter_kwargs((total_samples, nc), dtype,
                                                                compression, compression_opts))
            n_block = max(1, int(max_block_mb * 1e6 // (nc * dtype.itemsize)))
            for i, f_prior_h5 in enumerate(f_prior_h5_files):
                if showInfo > 1:
                    print('.. %s: file %d/%d: %s' % (key, i + 1, nf, f_prior_h5))
                with h5py.File(f_prior_h5, 'r') as f:
                    for r in range(0, sample_counts[i], n_block):
                        r1 = min(sample_counts[i], r + n_block)
                        data = np.full((r1 - r, nc), np.nan if dtype.kind == 'f' else 0, dtype=dtype)
                        if n_cols_file[key][i] is not None:
                            data[:, :n_cols_file[key][i]] = f[key][r:r1]
                        write_rows(dset_out, sample_offsets[i] + r, data)

        # The new model parameter (source file indices, 1-based for discrete
        # compatibility) - must be shape (Ntotal, 1)
        dset_out = f_out.create_dataset(next_param_key, (total_samples, 1), dtype=np.int32,
                                        **_h5_filter_kwargs((total_samples, 1), np.int32,
                                                            compression, compression_opts))
        n_block = max(1, int(max_block_mb * 1e6 // 4))
        for i in range(nf):
            for r in range(0, sample_counts[i], n_block):
                r1 = min(sample_counts[i], r + n_block)
                write_rows(dset_out, sample_offsets[i] + r, np.full((r1 - r, 1), i + 1, dtype=np.int32))

        # Copy attributes from first file and update
        with h5py.File(f_prior_h5_files[0], 'r') as f_first:
            for attr_name, attr_value in f_first.attrs.items():
                f_out.attrs[attr_name] = attr_value
        
        # Set the new model parameter as discrete parameter with proper attributes
        if next_param_key in f_out:
            f_out[next_param_key].attrs['is_discrete'] = 1  # Mark as discrete
            f_out[next_param_key].attrs['name'] = 'Source File Index'
            f_out[next_param_key].attrs['x'] = np.array([0])  # Single feature dimension (like morrill example)
            f_out[next_param_key].attrs['clim'] = [0.5, nf + 0.5]  # Colormap limits for 1-based indexing
            
            # Create class names from filenames
            class_names = []
            for f_name in f_prior_h5_files:
                # Extract meaningful name from filename
                base_name = f_name.replace('.h5', '').replace('PRIOR_', '')
                class_names.append(base_name)
            
            f_out[next_param_key].attrs['class_name'] = [name.encode('utf-8') for name in class_names]
            f_out[next_param_key].attrs['class_id'] = np.arange(1, nf + 1)  # 1-based class IDs
        
        # Copy attributes from existing model parameters to maintain consistency
        # First, check which attributes are identical across all files
        common_attrs = {}  # key -> {attr_name: attr_value}

        for key in keys:
            common_attrs[key] = {}

            # Collect attributes from first file
            with h5py.File(f_prior_h5_files[0], 'r') as f_first:
                if key not in f_first:
                    continue

                for attr_name, attr_value in f_first[key].attrs.items():
                    # Check if this attribute is the same in all files
                    is_common = True

                    for f_path in f_prior_h5_files[1:]:
                        with h5py.File(f_path, 'r') as f_other:
                            if key not in f_other or attr_name not in f_other[key].attrs:
                                is_common = False
                                break

                            other_value = f_other[key].attrs[attr_name]

                            # Compare values (handle arrays and scalars)
                            try:
                                if isinstance(attr_value, np.ndarray) and isinstance(other_value, np.ndarray):
                                    if not np.array_equal(attr_value, other_value):
                                        is_common = False
                                        break
                                else:
                                    if attr_value != other_value:
                                        is_common = False
                                        break
                            except (ValueError, TypeError):
                                # If comparison fails, don't include this attribute
                                is_common = False
                                break

                    if is_common:
                        common_attrs[key][attr_name] = attr_value

        # Depths (x, z) of a model parameter with different numbers of layers: take
        # them from the file with most layers
        for key in keys:
            if not key.startswith('M'):
                continue
            for attr_name in ('x', 'z'):
                values = []
                for i, f_path in enumerate(f_prior_h5_files):
                    if n_cols_file[key][i] is not None:
                        with h5py.File(f_path, 'r') as f:
                            if attr_name in f[key].attrs:
                                values.append(np.asarray(f[key].attrs[attr_name]))
                longest = [v for v in values if v.size == n_cols[key]]
                if attr_name in common_attrs[key] or len(longest) == 0:
                    continue
                common_attrs[key][attr_name] = longest[0]
                if any(not np.allclose(v.ravel(), longest[0].ravel()[:v.size]) for v in values):
                    print("merge_prior: Warning: /%s has different depths ('%s') in the files; "
                          "those of the file with most layers are used" % (key, attr_name))

        # Now copy the common attributes to the merged file
        for key, attrs in common_attrs.items():
            if key in f_out:
                for attr_name, attr_value in attrs.items():
                    # Special handling for x/z attributes - update to match padded dimensions
                    if attr_name in ['x', 'z'] and key.startswith('M'):
                        new_dim = n_cols[key]
                        if np.size(attr_value) != new_dim:
                            attr_value = np.arange(new_dim)
                    f_out[key].attrs[attr_name] = attr_value

        # Add merge-specific attributes
        f_out.attrs['merged_from_files'] = [f.encode('utf-8') for f in f_prior_h5_files]
        f_out.attrs['n_merged_files'] = nf
        f_out.attrs['samples_per_file'] = sample_counts
        f_out.attrs[f'{next_param_key}_description'] = 'Source file index (1-based) - DISCRETE parameter'
    
    if showInfo > 0:
        total_samples = sum(sample_counts)
        print('Successfully merged %d samples from %d files' % (total_samples, nf))
        print(f'Added {next_param_key} parameter tracking source file indices')
    
    return f_prior_merged_h5


def read_usf(file_path: str) -> Dict[str, Any]:
    """
    Parse Universal Sounding Format (USF) electromagnetic data file.

    Reads and parses USF files containing electromagnetic survey data including
    measurement sweeps, timing information, and system parameters. USF is a
    standard format for time-domain electromagnetic data exchange.

    Parameters
    ----------
    file_path : str
        Path to the USF file to be parsed.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing parsed USF file contents with keys:
        - 'sweeps' : list of dict, measurement sweep data with timing and values
        - 'header' : dict, file header information and metadata
        - 'parameters' : dict, system and acquisition parameters
        - 'dummy_value' : float, placeholder value for missing data
        - Additional keys for file-specific parameters and settings

    Notes
    -----
    USF files contain structured electromagnetic data with sections for:
    - Header information (file version, date, system type)
    - Acquisition parameters (timing, frequencies, coordinates)
    - Measurement sweeps with data points and uncertainties
    - System configuration and processing parameters
    
    The parser handles various USF format variations and automatically
    converts numeric data while preserving text metadata. Sweep data
    includes timing gates, measured values, and quality indicators.
    
    This function is compatible with USF files from various electromagnetic
    systems and processing software, following standard format specifications
    for time-domain electromagnetic data exchange.
    """
    # Initialize result dictionary
    usf_data = {}
    # Current sweep being processed
    current_sweep = None
    # List to store all sweeps
    sweeps = []
    # Flag to indicate if we're reading data points
    reading_points = False
    # Store data points for current sweep
    data_points = []
    # Store the dummy value
    dummy_value = None
    
    try:
        with open(file_path, 'r') as file:
            lines = file.readlines()
    except Exception as e:
        raise ValueError(f"Error reading file: {e}")
    
    # Process each line in the file
    for line in lines:
        line = line.strip()
        
        # Skip empty lines
        if not line:
            continue
            
        # Process variable declarations in comment lines (//XXX: YYY)
        if line.startswith('//') and ': ' in line and not line.startswith('//USF:'):
            # Extract variable name and value
            var_match = re.match(r"//([^:]+):\s*(.+)", line)
            if var_match:
                var_name, var_value = var_match.groups()
                var_name = var_name.strip()
                var_value = var_value.strip()
                
                # Process dummy value
                if var_name == 'DUMMY':
                    try:
                        dummy_value = float(var_value)
                    except ValueError:
                        dummy_value = var_value
                    usf_data[var_name] = dummy_value
                else:
                    # Try to convert to numeric if possible
                    try:
                        usf_data[var_name] = float(var_value)
                    except ValueError:
                        usf_data[var_name] = var_value
        
        # Process lines starting with a single '/'
        elif line.startswith('/') and not line.startswith('//'):
            # Check if it's an END marker
            if line == '/END':
                # This doesn't actually end the data reading - it just marks the end of the sweep header
                # We'll now be expecting a header line followed by data points
                reading_points = True
                continue
                
            # Check if it's a SWEEP_NUMBER marker
            if line.startswith('/SWEEP_NUMBER:'):
                # If we already have a sweep, add it to our list
                if current_sweep is not None:
                    sweeps.append(current_sweep)
                
                # Start a new sweep
                current_sweep = {}
                reading_points = False
                data_points = []
                
                # Extract sweep number
                sweep_match = re.match(r"/SWEEP_NUMBER:\s*(\d+)", line)
                if sweep_match:
                    sweep_number = int(sweep_match.group(1))
                    current_sweep['SWEEP_NUMBER'] = sweep_number
                continue
            
            # Check if it's a POINTS marker
            if line.startswith('/POINTS:'):
                points_match = re.match(r"/POINTS:\s*(\d+)", line)
                if points_match and current_sweep is not None:
                    current_sweep['POINTS'] = int(points_match.group(1))
                continue
                
            # Process other parameters
            param_match = re.match(r"/([^:]+):\s*(.+)", line)
            if param_match:
                param_name, param_value = param_match.groups()
                param_name = param_name.strip()
                param_value = param_value.strip()
                
                # Check if this is TX_RAMP which contains a complex list
                if param_name == 'TX_RAMP':
                    values = []
                    pairs = param_value.split(',')
                    for i in range(0, len(pairs), 2):
                        if i+1 < len(pairs):
                            try:
                                time_val = float(pairs[i].strip())
                                amp_val = float(pairs[i+1].strip())
                                values.append((time_val, amp_val))
                            except ValueError:
                                pass
                    if current_sweep is not None:
                        current_sweep[param_name] = values
                # Check if parameter contains multiple values
                elif ',' in param_value:
                    values = []
                    for val in param_value.split(','):
                        val = val.strip()
                        try:
                            values.append(float(val))
                        except ValueError:
                            values.append(val)
                    
                    if current_sweep is not None:
                        current_sweep[param_name] = values
                    else:
                        usf_data[param_name] = values
                else:
                    # Try to convert to numeric if possible
                    try:
                        value = float(param_value)
                        if current_sweep is not None:
                            current_sweep[param_name] = value
                        else:
                            usf_data[param_name] = value
                    except ValueError:
                        if current_sweep is not None:
                            current_sweep[param_name] = param_value
                        else:
                            usf_data[param_name] = param_value
            
            # Check if we should start reading data points
            if line == '/CHANNEL: 1' or line == '/CHANNEL: 2':
                reading_points = True
                channel_match = re.match(r"/CHANNEL:\s*(\d+)", line)
                if channel_match and current_sweep is not None:
                    current_sweep['CHANNEL'] = int(channel_match.group(1))
                continue
                
        # Process data points
        elif reading_points and current_sweep is not None:
            # Check for the header line that comes after /END
            if line.strip().startswith('TIME,'):
                # Store the header names for this data block
                headers = [h.strip() for h in line.split(',')]
                current_sweep['DATA_HEADERS'] = headers
                
                # Initialize arrays for each data column
                for header in headers:
                    current_sweep[header] = []
                
                continue
                
            # Parse data point values
            values = line.split(',')
            if len(values) >= 6:
                try:
                    # Add each value to the corresponding array
                    for i, val in enumerate(values):
                        if i < len(headers):
                            # Try to convert to appropriate type
                            try:
                                if headers[i] == 'QUALITY':
                                    current_sweep[headers[i]].append(int(val.strip()))
                                else:
                                    current_sweep[headers[i]].append(float(val.strip()))
                            except ValueError:
                                current_sweep[headers[i]].append(val.strip())
                                
                except (ValueError, IndexError, NameError) as e:
                    # Skip problematic lines
                    pass
    
    # Add the last sweep if there is one
    if current_sweep is not None:
        sweeps.append(current_sweep)
    
    # Add sweeps to the result
    usf_data['SWEEP'] = sweeps


    # Extract d_obs as an array of usf_data['SWEEP'][0]['VOLTAGE'],usf_data['SWEEP'][1]['VOLTAGE'] ...
    # and store it a single 1D numpy array
    d_obs = np.concatenate([sweep['VOLTAGE'] for sweep in usf_data['SWEEP']])
    d_obs = np.array(d_obs)
    usf_data['d_obs'] = d_obs
    d_rel_err = np.concatenate([sweep['ERROR_BAR'] for sweep in usf_data['SWEEP']])
    d_rel_err = np.array(d_rel_err)
    usf_data['d_rel_err'] = d_rel_err
    time = np.concatenate([sweep['TIME'] for sweep in usf_data['SWEEP']])
    time = np.array(time)   
    usf_data['time'] = time
    # Add usf_data['id'] that is '0' for SWEEP1 and '1' for SWEEP2  etc
    # so, usf_data['id'] = [0,0,0,0,1,1,1,1,1] for 2 sweeps with 4 and 5 data points
    usf_data['id'] = np.concatenate([[i] * sweep['POINTS'] for i, sweep in enumerate(usf_data['SWEEP'])])
    usf_data['id'] = 1+np.array(usf_data['id'])
    # Add usf_data['dummy'] that is the dummy value
    usf_data['dummy'] = dummy_value
    # Add usf_data['file_name'] that is the file name
    usf_data['file_name'] = file_path.split('/')[-1]
    # Add usf_data['file_path'] that is the file path
    usf_data['file_path'] = file_path
    
    
    return usf_data


def test_read_usf(file_path: str) -> None:
    """
    Test function to read a USF file and print some key values.
    
    Args:
        file_path: Path to the USF file
    """
    usf = read_usf(file_path)
    
    print(f"DUMMY: {usf.get('DUMMY')}")
    print(f"SWEEPS: {usf.get('SWEEPS')}")
    
    for i, sweep in enumerate(usf.get('SWEEP', [])):
        print(f"\nSWEEP {i}:")
        print(f"CURRENT: {sweep.get('CURRENT')}")
        print(f"FREQUENCY: {sweep.get('FREQUENCY')}")
        print(f"POINTS: {sweep.get('POINTS')}")
        
        if 'TIME' in sweep and len(sweep['TIME']) > 0:
            print(f"First TIME value: {sweep['TIME'][0]}")
            print(f"First VOLTAGE value: {sweep['VOLTAGE'][0]}")
            print(f"Number of data points: {len(sweep['TIME'])}")
            print(f"Data headers: {sweep.get('DATA_HEADERS', [])}")
    



    return usf


def read_usf_mul(directory: str = ".", ext: str = ".usf") -> List[Dict[str, Any]]:
    """
    Read all USF files in a specified directory and return a list of USF data structures.
    
    Args:
        directory: Path to the directory containing USF files (default: current directory)
        ext: File extension to look for (default: ".usf")
        
    Returns:
        tuple containing:
            - np.ndarray: Array of observed data (d_obs) from all USF files
            - np.ndarray: Array of relative errors (d_rel_err) from all USF files
            - List[Dict[str, Any]]: List of USF data structures, each representing a single USF file

    """
    import os
    import glob
    from typing import List, Dict, Any

    # Make sure the extension starts with a period
    if not ext.startswith('.'):
        ext = '.' + ext
    
    # Get all matching files in the directory
    file_pattern = os.path.join(directory, f"*{ext}")
    usf_files = sorted(glob.glob(file_pattern))
    
    if not usf_files:
        print(f"No files with extension '{ext}' found in '{directory}'")
        return []
    
    # List to hold all USF data structures
    usf_list = []


    D_obs = []
    D_rel_err = []
    # Process each file
    for file_path in usf_files:
        try:
            # Read the USF file
            usf_data = read_usf(file_path)
            
            # Add the file name to the USF data structure
            usf_data['FILE_NAME'] = os.path.basename(file_path)

            D_obs.append(usf_data['d_obs'])
            D_rel_err.append(usf_data['d_rel_err'])

            # Add to the list
            usf_list.append(usf_data)
            
            print(f"Successfully read: {file_path}")
        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
    
    D_obs = np.array(D_obs)
    D_rel_err = np.array(D_rel_err)

    print(f"Read {len(usf_list)} out of {len(usf_files)} files.")
    return D_obs, D_rel_err, usf_list


# ============================================================================
# DEPRECATED FUNCTIONS - Maintained for backward compatibility
# ============================================================================

def write_data_gaussian(*args, **kwargs):
    """
    [DEPRECATED] Use save_data_gaussian() instead.

    This function has been renamed to save_data_gaussian() to maintain consistency
    with the HDF5 I/O naming convention (load_* / save_* for HDF5 operations).

    The write_data_gaussian() function will be removed in a future version.
    Please update your code to use save_data_gaussian() instead.

    See Also
    --------
    save_data_gaussian : The new function name for this functionality
    """
    import warnings
    warnings.warn(
        "write_data_gaussian() is deprecated and will be removed in a future version. "
        "Please use save_data_gaussian() instead. "
        "This change maintains consistency with HDF5 I/O naming conventions (load_*/save_*).",
        DeprecationWarning,
        stacklevel=2
    )
    return save_data_gaussian(*args, **kwargs)


def write_data_multinomial(*args, **kwargs):
    """
    [DEPRECATED] Use save_data_multinomial() instead.

    This function has been renamed to save_data_multinomial() to maintain consistency
    with the HDF5 I/O naming convention (load_* / save_* for HDF5 operations).

    The write_data_multinomial() function will be removed in a future version.
    Please update your code to use save_data_multinomial() instead.

    See Also
    --------
    save_data_multinomial : The new function name for this functionality
    """
    import warnings
    warnings.warn(
        "write_data_multinomial() is deprecated and will be removed in a future version. "
        "Please use save_data_multinomial() instead. "
        "This change maintains consistency with HDF5 I/O naming conventions (load_*/save_*).",
        DeprecationWarning,
        stacklevel=2
    )
    return save_data_multinomial(*args, **kwargs)


def hdf5_info(f_h5, verbose=True, load_data=False):
    """
    Get and print comprehensive information about an HDF5 file.

    This function reads an HDF5 file (DATA, PRIOR, POST, or FORWARD) and prints
    detailed information about its contents, including datasets, dimensions,
    attributes, and file-type-specific metadata.

    By default, only metadata (shapes, dtypes, attributes) is read for fast
    analysis. Set load_data=True to also compute data ranges and statistics.

    Parameters
    ----------
    f_h5 : str
        Path to the HDF5 file to analyze.
    verbose : bool, optional
        If True, prints detailed information. If False, returns dictionary only
        (default is True).
    load_data : bool, optional
        If True, loads actual data to compute ranges and statistics. If False,
        only reads metadata (much faster, default is False).

    Returns
    -------
    info : dict
        Dictionary containing file information with keys:
        - 'file_type': Detected file type ('DATA', 'PRIOR', 'POST', 'FORWARD', or 'UNKNOWN')
        - 'datasets': List of dataset paths
        - 'attributes': Dictionary of root-level attributes
        - 'structure': Nested dictionary of file structure

    Examples
    --------
    >>> hdf5_info('PRIOR.h5')
    >>> info = hdf5_info('DATA.h5', verbose=False)
    >>> info = hdf5_info('POST.h5', load_data=True)  # Include data ranges

    Notes
    -----
    The function determines file type based on the presence of characteristic
    datasets:
    - DATA files: contain /UTMX, /UTMY, /ELEVATION, /LINE and /D1/, /D2/, etc.
    - PRIOR files: contain /M1, /M2, /D1, /D2 arrays
    - POST files: contain /i_use, /T, /EV attributes
    - FORWARD files: contain /method attribute

    Performance:
    - With load_data=False (default): Very fast, only reads file metadata
    - With load_data=True: Slower, reads all data to compute ranges/statistics

    See Also
    --------
    load_prior : Load prior model and data
    load_data : Load observational data
    """
    import os

    if not os.path.exists(f_h5):
        print(f"ERROR: File not found: {f_h5}")
        return None

    info = {
        'file_type': 'UNKNOWN',
        'datasets': [],
        'attributes': {},
        'structure': {},
        'load_data': load_data
    }

    def print_line(text='', indent=0):
        """Helper function to print with indentation."""
        if verbose:
            print('  ' * indent + text)

    def get_attrs_dict(h5_obj):
        """Convert HDF5 attributes to dictionary."""
        attrs = {}
        for key, val in h5_obj.attrs.items():
            if isinstance(val, bytes):
                attrs[key] = val.decode('utf-8')
            else:
                attrs[key] = val
        return attrs

    def visit_item(name, obj):
        """Visitor function to catalog all datasets."""
        if isinstance(obj, h5py.Dataset):
            info['datasets'].append(name)

    try:
        with h5py.File(f_h5, 'r') as f:
            # Get root attributes
            info['attributes'] = get_attrs_dict(f)

            # Catalog all datasets
            f.visititems(visit_item)

            # Determine file type
            file_type = _detect_file_type(f, info['datasets'])
            info['file_type'] = file_type

            # Print header
            print_line()
            print_line("=" * 80)
            print_line(f"HDF5 FILE ANALYSIS: {os.path.basename(f_h5)}")
            print_line("=" * 80)
            print_line(f"File path: {f_h5}")
            print_line(f"File type: {file_type}")
            print_line(f"File size: {os.path.getsize(f_h5) / (1024**2):.2f} MB")
            if not load_data:
                print_line("Mode: Metadata only (use load_data=True for data ranges)")
            else:
                print_line("Mode: Full analysis with data ranges")
            print_line()

            # Root-level attributes
            if info['attributes']:
                print_line("Root Attributes:")
                print_line("-" * 80)
                for key, val in info['attributes'].items():
                    print_line(f"  {key}: {val}", 0)
                print_line()

            # Type-specific analysis
            if file_type == 'DATA':
                _analyze_data_file(f, print_line, load_data)
            elif file_type == 'PRIOR':
                _analyze_prior_file(f, print_line, load_data)
            elif file_type == 'POST':
                _analyze_post_file(f, print_line, load_data)
            elif file_type == 'FORWARD':
                _analyze_forward_file(f, print_line, load_data)
            else:
                _analyze_unknown_file(f, print_line, load_data)

            print_line("=" * 80)
            print_line()

    except Exception as e:
        print(f"ERROR analyzing file: {e}")
        import traceback
        traceback.print_exc()
        return None

    return info


def _detect_file_type(f, datasets):
    """Detect the type of HDF5 file (DATA, PRIOR, POST, FORWARD)."""
    # Check for DATA file characteristics
    has_geometry = any(ds in datasets for ds in ['UTMX', 'UTMY', 'ELEVATION', 'LINE'])
    has_data_groups = any(ds.startswith('D') and '/' in ds for ds in datasets)

    # Check for PRIOR file characteristics
    has_model = any(re.fullmatch(r'M\d+', ds) for ds in datasets)

    # Check for POST file characteristics
    has_post = any(ds in datasets for ds in ['i_use', 'T', 'EV'])

    # Check for FORWARD file characteristics
    has_forward_method = 'method' in f.attrs

    if has_post:
        return 'POST'
    elif has_model:
        # PRIOR files can have model parameters with or without forward data
        return 'PRIOR'
    elif has_geometry and has_data_groups:
        return 'DATA'
    elif has_forward_method:
        return 'FORWARD'
    else:
        return 'UNKNOWN'


def hdf5_file_type(f_h5):
    """
    Identify the type of an INTEGRATE HDF5 file.

    Parameters
    ----------
    f_h5 : str or h5py.File
        File name, or an open HDF5 file.

    Returns
    -------
    str
        One of

        - ``'POST'``: posterior file (root dataset ``i_use``)
        - ``'PRIOR_DATA'``: prior realizations ``/M*`` and forward data ``/D*``
        - ``'PRIOR'``: prior realizations ``/M*`` only
        - ``'DATA'``: observed data (groups ``/D*/d_obs``, geometry ``UTMX`` ...)
        - ``'FORWARD'`` or ``'UNKNOWN'``
    """
    if not isinstance(f_h5, (h5py.File, h5py.Group)):
        with h5py.File(f_h5, 'r') as f:
            return hdf5_file_type(f)
    f = f_h5

    def is_dataset(key):
        return f.get(key, getclass=True) is h5py.Dataset

    root = list(f.keys())
    if 'i_use' in root and is_dataset('i_use'):
        return 'POST'
    has_m = any(re.fullmatch(r'M\d+', k) and is_dataset(k) for k in root)
    has_d = any(re.fullmatch(r'D\d+', k) and is_dataset(k) for k in root)
    if has_m or has_d:
        return 'PRIOR_DATA' if has_d else 'PRIOR'
    if 'UTMX' in root or any(re.fullmatch(r'D\d+', k) for k in root):
        return 'DATA'
    datasets = []
    f.visititems(lambda name, obj: datasets.append(name) if isinstance(obj, h5py.Dataset) else None)
    return _detect_file_type(f, datasets)



def hdf5_compress(f_h5, f_out_h5=None, compression=None, compression_opts=None,
                  float_bits=None, file_type=None, keep_precision=HDF5_KEEP_PRECISION,
                  max_block_mb=256, showInfo=1):
    """
    Compress an existing PRIOR, PRIOR_DATA, POST or DATA HDF5 file.

    Rewrites every dataset of the file with compression and at most
    ``float_bits`` floating point precision, which is how INTEGRATE writes new
    files. Use it to shrink files written by older versions or other tools
    (uncompressed float64 files are typically 3-6 times larger), or to compress
    more strongly than the default (``compression_opts=9``,
    ``float_bits=16``). Groups, attributes and all other content are kept.

    The file is rewritten to a temporary file, which then replaces ``f_h5``
    (or is saved as ``f_out_h5``). Rewriting is needed, as HDF5 does not give
    back the space of deleted or replaced datasets.

    Parameters
    ----------
    f_h5 : str
        HDF5 file to compress.
    f_out_h5 : str, optional
        Output file. Default None compresses ``f_h5`` in place.
    compression : str, bool or None, optional
        'gzip', 'lzf' or False/'none'. Default None uses
        :func:`get_hdf5_settings` (env var ``INTEGRATE_H5_COMPRESSION``,
        else 'gzip').
    compression_opts : int, optional
        gzip level 0-9; 9 is the strongest. Default None uses env var
        ``INTEGRATE_H5_COMPRESSION_OPTS``, else 1.
    float_bits : int, optional
        Maximum floating point precision: 64, 32 (default, via env var
        ``INTEGRATE_H5_FLOAT_BITS``) or 16. Arrays are never upcast.
        float16 (about 3 significant digits) is only used for arrays whose
        values all fit its range (``|x| <= 65504``, nonzero ``|x| >= 6.1e-5``),
        e.g. log10 data and resistivities; others are stored as float32.
        The precision of DATA files is never reduced.
    file_type : str, optional
        'PRIOR', 'PRIOR_DATA', 'POST' or 'DATA'. Default None detects it
        with :func:`hdf5_file_type`.
    keep_precision : sequence of str, optional
        Dataset names (last path component) whose floating point precision
        is kept. Default ``HDF5_KEEP_PRECISION``: map coordinates (UTMX,
        UTMY, ELEVATION, LINE) and POST diagnostics (T, EV, CHI2, ...).
    max_block_mb : float, optional
        Datasets are copied in blocks of rows of at most this size [MB], so
        the memory use does not depend on the file size (default 256).
    showInfo : int, optional
        0: silent, 1: summary (default), 2: one line per dataset.

    Returns
    -------
    str
        The compressed file name.

    Examples
    --------
    >>> ig.hdf5_compress('PRIOR_DATA.h5')                     # default: gzip 1, float32
    >>> ig.hdf5_compress('PRIOR_DATA.h5', compression_opts=9, float_bits=16)
    >>> ig.hdf5_compress('POST.h5', f_out_h5='POST_small.h5')
    """
    compression, compression_opts, float_bits = get_hdf5_settings(
        compression, compression_opts, float_bits)
    if file_type is None:
        file_type = hdf5_file_type(f_h5)
    file_type = str(file_type).upper()
    if file_type not in ('PRIOR', 'PRIOR_DATA', 'POST', 'DATA'):
        raise ValueError("%s: file type '%s' is not PRIOR, PRIOR_DATA, POST or DATA; "
                         "set file_type to compress it anyway" % (f_h5, file_type))
    # Observed data are small, and their coordinates need float64
    float_bits_use = 64 if file_type == 'DATA' else float_bits
    keep_precision = set(keep_precision or ())

    f_out_h5 = f_h5 if f_out_h5 is None else f_out_h5
    f_tmp = f_out_h5 + '.compress_tmp'
    size_in = os.path.getsize(f_h5)
    if showInfo > 0:
        print('hdf5_compress: %s (%s, %.1f MB): compression=%s, level=%s, float_bits=%d'
              % (f_h5, file_type, size_in / 1e6, compression, compression_opts, float_bits_use))

    def copy_attrs(src, dst):
        for k, v in src.attrs.items():
            dst.attrs[k] = v

    def copy_dataset(name, src, f_in, f_out):
        fb = 64 if name.split('/')[-1] in keep_precision else float_bits_use
        if src.ndim == 0 or src.size == 0 or src.dtype.kind not in 'fiub':
            # scalars, strings, compound, ...: copied unchanged
            f_in.copy(src, f_out, name=name)
            return
        row_bytes = src.dtype.itemsize * int(np.prod(src.shape[1:]))
        n_block = max(1, int(max_block_mb * 1e6 // max(1, row_bytes)))
        stats = None
        if _h5_needs_stats(src.dtype, fb):
            stats = (None, None, None)
            for r in range(0, src.shape[0], n_block):
                stats = _h5_merge_stats(stats, _h5_stats(src[r:r + n_block]))
        dtype = _h5_storage_dtype(src.dtype, fb, stats, name=name)
        dst = f_out.create_dataset(name, shape=src.shape, dtype=dtype,
                                   **_h5_filter_kwargs(src.shape, dtype, compression, compression_opts))
        for r in range(0, src.shape[0], n_block):
            dst[r:r + n_block] = src[r:r + n_block].astype(dtype, copy=False)
        copy_attrs(src, dst)
        if showInfo > 1:
            print('  %-24s %-18s %-8s %-6s -> %-8s %s' % (
                name, src.shape, src.dtype, src.compression or 'none',
                dtype, compression or 'none'))

    try:
        with h5py.File(f_h5, 'r') as f_in, h5py.File(f_tmp, 'w') as f_out:
            copy_attrs(f_in, f_out)

            def visit(name, obj):
                if isinstance(obj, h5py.Group):
                    copy_attrs(obj, f_out.require_group(name))
                elif isinstance(obj, h5py.Dataset):
                    copy_dataset(name, obj, f_in, f_out)
            f_in.visititems(visit)
        os.replace(f_tmp, f_out_h5)
    except BaseException:
        if os.path.exists(f_tmp):
            os.remove(f_tmp)
        raise

    size_out = os.path.getsize(f_out_h5)
    if showInfo > 0:
        print('hdf5_compress: %s: %.1f MB -> %.1f MB (%.1fx smaller)'
              % (f_out_h5, size_in / 1e6, size_out / 1e6, size_in / max(size_out, 1)))
    return f_out_h5


def _analyze_data_file(f, print_line, load_data=False):
    """Analyze DATA.h5 file structure."""
    print_line("DATA FILE CONTENTS:")
    print_line("-" * 80)

    # Geometry datasets
    print_line("Geometry Information:", 0)
    for ds_name in ['UTMX', 'UTMY', 'ELEVATION', 'LINE']:
        if ds_name in f:
            ds = f[ds_name]
            print_line(f"  /{ds_name}: shape={ds.shape}, dtype={ds.dtype}", 1)
            if load_data and ds.size > 0:
                print_line(f"    Range: [{np.min(ds[...]):.2f}, {np.max(ds[...]):.2f}]", 1)

    Np = f['UTMX'].shape[0] if 'UTMX' in f else 0
    print_line(f"  Number of data locations (Np): {Np}", 1)
    print_line()

    # Data groups
    data_groups = sorted([key for key in f.keys() if key.startswith('D') and key[1:].isdigit()], key=lambda k: int(k[1:]))
    print_line(f"Data Groups: {len(data_groups)} found", 0)
    print_line()

    for dg in data_groups:
        print_line(f"/{dg}/ - Data Type {dg}", 0)
        group = f[dg]

        # Attributes
        attrs = dict(group.attrs)
        if attrs:
            print_line("  Attributes:", 1)
            for key, val in attrs.items():
                if isinstance(val, bytes):
                    val = val.decode('utf-8')
                print_line(f"    {key}: {val}", 1)

        # Datasets in group
        print_line("  Datasets:", 1)
        for ds_name in sorted(group.keys()):
            ds = group[ds_name]
            if isinstance(ds, h5py.Dataset):
                print_line(f"    {ds_name}: shape={ds.shape}, dtype={ds.dtype}", 1)

                # Show attributes of dataset
                ds_attrs = dict(ds.attrs)
                if ds_attrs:
                    for key, val in ds_attrs.items():
                        if isinstance(val, bytes):
                            val = val.decode('utf-8')
                        print_line(f"      @{key}: {val}", 1)
        print_line()


def _analyze_prior_file(f, print_line, load_data=False):
    """Analyze PRIOR.h5 file structure."""
    print_line("PRIOR FILE CONTENTS:")
    print_line("-" * 80)

    # Determine number of realizations
    N = None
    model_keys = sorted([key for key in f.keys() if key.startswith('M') and key[1:].isdigit()], key=lambda k: int(k[1:]))
    if model_keys:
        N = f[model_keys[0]].shape[0]

    print_line(f"Number of realizations (N): {N}", 0)
    print_line()

    # Model parameters
    print_line(f"Model Parameters: {len(model_keys)} found", 0)
    print_line()

    for mk in model_keys:
        dataset = f[mk]
        print_line(f"/{mk}/ - Model Parameter", 0)
        print_line(f"  Shape: {dataset.shape} (N x Nm{mk[1:]})", 1)
        print_line(f"  Dtype: {dataset.dtype}", 1)

        # Attributes
        attrs = dict(dataset.attrs)
        if 'name' in attrs:
            name = attrs['name']
            if isinstance(name, bytes):
                name = name.decode('utf-8')
            print_line(f"  name: {name}", 1)

        if 'is_discrete' in attrs:
            is_discrete = attrs['is_discrete']
            print_line(f"  is_discrete: {is_discrete}", 1)

            if is_discrete:
                if 'class_id' in attrs:
                    class_ids = attrs['class_id']
                    print_line(f"  class_id: {class_ids}", 1)

                if 'class_name' in attrs:
                    class_names = attrs['class_name']
                    if isinstance(class_names, bytes):
                        class_names = class_names.decode('utf-8')
                    print_line(f"  class_name: {class_names}", 1)

        if 'x' in attrs:
            x = attrs['x']
            if hasattr(x, '__len__'):
                print_line(f"  x: {len(x)} values, range=[{np.min(x):.2f}, {np.max(x):.2f}]", 1)
            else:
                print_line(f"  x: {x}", 1)

        if 'clim' in attrs:
            clim = attrs['clim']
            print_line(f"  clim: {clim}", 1)

        # Show data range only if load_data=True
        if load_data and dataset.size > 0:
            data_min = np.min(dataset[...])
            data_max = np.max(dataset[...])
            print_line(f"  Data range: [{data_min:.4f}, {data_max:.4f}]", 1)

        print_line()

    # Data groups
    data_groups = sorted([key for key in f.keys() if key.startswith('D') and key[1:].isdigit()], key=lambda k: int(k[1:]))
    print_line(f"Data Realizations: {len(data_groups)} found", 0)
    print_line()

    for dg in data_groups:
        dataset = f[dg]
        print_line(f"/{dg}/ - Forward Data", 0)
        print_line(f"  Shape: {dataset.shape} (N x Nd{dg[1:]})", 1)
        print_line(f"  Dtype: {dataset.dtype}", 1)

        # Attributes
        attrs = dict(dataset.attrs)
        if 'f5_forward' in attrs:
            forward_file = attrs['f5_forward']
            if isinstance(forward_file, bytes):
                forward_file = forward_file.decode('utf-8')
            print_line(f"  f5_forward: {forward_file}", 1)

        if 'with_noise' in attrs:
            with_noise = attrs['with_noise']
            print_line(f"  with_noise: {with_noise}", 1)

        # Show data range only if load_data=True
        if load_data and dataset.size > 0:
            data_min = np.min(dataset[...])
            data_max = np.max(dataset[...])
            print_line(f"  Data range: [{data_min:.4e}, {data_max:.4e}]", 1)

        print_line()

    timing = _collect_prior_timing(f)
    if any(v['compute_time'] is not None for v in timing['datasets'].values()):
        print_line("Computation time (attrs compute_time):", 0)
        _print_prior_timing(timing, print_line)
        print_line()


def _analyze_post_file(f, print_line, load_data=False):
    """Analyze POST.h5 file structure."""
    print_line("POSTERIOR FILE CONTENTS:")
    print_line("-" * 80)

    # Core posterior datasets
    print_line("Core Posterior Information:", 0)

    if 'i_use' in f:
        i_use = f['i_use']
        N, Nr = i_use.shape
        print_line(f"  Posterior indices (/i_use): shape={i_use.shape}", 1)
        print_line(f"    Number of data locations (N): {N}", 1)
        print_line(f"    Number of realizations per location (Nr): {Nr}", 1)

    if 'T' in f:
        print_line(f"  Temperature (/T): shape={f['T'].shape}", 1)
        if load_data:
            T = f['T'][...]
            if T.size > 0:
                print_line(f"    Range: [{np.min(T):.4f}, {np.max(T):.4f}]", 1)

    if 'EV' in f:
        print_line(f"  Evidence (/EV): shape={f['EV'].shape}", 1)
        if load_data:
            EV = f['EV'][...]
            if EV.size > 0:
                print_line(f"    Range: [{np.min(EV):.4e}, {np.max(EV):.4e}]", 1)

    if 'CHI2' in f:
        print_line(f"  Reduced Chi-Squared (/CHI2): shape={f['CHI2'].shape}", 1)
        if load_data:
            chi2 = f['CHI2'][...]
            if chi2.size > 0:
                print_line(f"    CHI2 range: [{np.nanmin(chi2):.3f}, {np.nanmax(chi2):.3f}]", 1)
                print_line(f"    CHI2 mean: {np.nanmean(chi2):.3f}", 1)
                print_line(f"    (CHI2≈1 indicates good fit)", 1)

    # Attributes
    attrs = dict(f.attrs)
    if 'f5_data' in attrs:
        data_file = attrs['f5_data']
        if isinstance(data_file, bytes):
            data_file = data_file.decode('utf-8')
        print_line(f"  f5_data: {data_file}", 1)

    if 'f5_prior' in attrs:
        prior_file = attrs['f5_prior']
        if isinstance(prior_file, bytes):
            prior_file = prior_file.decode('utf-8')
        print_line(f"  f5_prior: {prior_file}", 1)

    print_line()

    # Model statistics
    model_keys = sorted([key for key in f.keys() if key.startswith('M') and key[1:].isdigit()], key=lambda k: int(k[1:]))
    print_line(f"Model Parameter Statistics: {len(model_keys)} found", 0)
    print_line()

    for mk in model_keys:
        group = f[mk]
        print_line(f"/{mk}/ - Model Parameter Statistics", 0)

        # Check if discrete or continuous
        has_mode = 'Mode' in group
        has_mean = 'Mean' in group

        if has_mode:
            print_line("  Type: Discrete parameter", 1)

            for stat_name in ['Mode', 'Entropy', 'P', 'M_N']:
                if stat_name in group:
                    ds = group[stat_name]
                    print_line(f"  {stat_name}: shape={ds.shape}, dtype={ds.dtype}", 1)
                    if load_data and ds.size > 0 and stat_name != 'P':  # P is 3D, skip range
                        data = ds[...]
                        print_line(f"    Range: [{np.min(data):.4f}, {np.max(data):.4f}]", 1)

        elif has_mean:
            print_line("  Type: Continuous parameter", 1)

            for stat_name in ['Mean', 'Median', 'Std']:
                if stat_name in group:
                    ds = group[stat_name]
                    print_line(f"  {stat_name}: shape={ds.shape}, dtype={ds.dtype}", 1)
                    if load_data and ds.size > 0:
                        data = ds[...]
                        print_line(f"    Range: [{np.min(data):.4f}, {np.max(data):.4f}]", 1)

        # Check for attributes
        attrs = dict(group.attrs)
        if attrs:
            print_line("  Attributes:", 1)
            for key, val in attrs.items():
                if isinstance(val, bytes):
                    val = val.decode('utf-8')
                print_line(f"    {key}: {val}", 1)

        print_line()


def _analyze_forward_file(f, print_line, load_data=False):
    """Analyze FORWARD.h5 file structure."""
    print_line("FORWARD FILE CONTENTS:")
    print_line("-" * 80)

    # Method and type
    attrs = dict(f.attrs)
    if 'method' in attrs:
        method = attrs['method']
        if isinstance(method, bytes):
            method = method.decode('utf-8')
        print_line(f"Forward method: {method}", 0)

    if 'type' in attrs:
        fwd_type = attrs['type']
        if isinstance(fwd_type, bytes):
            fwd_type = fwd_type.decode('utf-8')
        print_line(f"Forward type: {fwd_type}", 0)

    print_line()

    # List all datasets
    print_line("Datasets:", 0)
    for key in sorted(f.keys()):
        obj = f[key]
        if isinstance(obj, h5py.Dataset):
            print_line(f"  /{key}: shape={obj.shape}, dtype={obj.dtype}", 1)
        elif isinstance(obj, h5py.Group):
            print_line(f"  /{key}/ [Group]", 1)

    print_line()

    # All attributes
    if attrs:
        print_line("All Attributes:", 0)
        for key, val in sorted(attrs.items()):
            if isinstance(val, bytes):
                val = val.decode('utf-8')
            print_line(f"  {key}: {val}", 1)


def _analyze_unknown_file(f, print_line, load_data=False):
    """Analyze unknown HDF5 file structure."""
    print_line("UNKNOWN FILE TYPE - GENERIC STRUCTURE:")
    print_line("-" * 80)

    def print_structure(name, obj, indent=0):
        """Recursively print HDF5 structure."""
        if isinstance(obj, h5py.Dataset):
            print_line(f"/{name} [Dataset]: shape={obj.shape}, dtype={obj.dtype}", indent)

            # Show attributes
            attrs = dict(obj.attrs)
            if attrs:
                for key, val in attrs.items():
                    if isinstance(val, bytes):
                        val = val.decode('utf-8')
                    print_line(f"  @{key}: {val}", indent)

        elif isinstance(obj, h5py.Group):
            print_line(f"/{name}/ [Group]", indent)

            # Show attributes
            attrs = dict(obj.attrs)
            if attrs:
                for key, val in attrs.items():
                    if isinstance(val, bytes):
                        val = val.decode('utf-8')
                    print_line(f"  @{key}: {val}", indent)

            # Recursively show contents
            for key in sorted(obj.keys()):
                print_structure(name + '/' + key if name else key, obj[key], indent + 1)

    # Print full structure
    for key in sorted(f.keys()):
        print_structure(key, f[key], 0)


def write_borehole(W, filename, **kwargs):
    """
    Write one or more borehole dictionaries to a JSON file.

    Parameters
    ----------
    W : dict or list of dict
        A single borehole dict, or a list of borehole dicts.
        Each dict may contain any combination of the standard borehole
        fields:

        * ``name`` (str) – identifier
        * ``X``, ``Y`` (float) – UTM coordinates
        * ``depth_top``, ``depth_bottom`` (list of float) – interval boundaries (m)
        * ``class_obs`` (list of int) – observed lithology class per interval
        * ``class_prob`` (list of float) – confidence per interval (0–1)
        * ``method`` (str, optional) – likelihood method (default ``'mode_probability'``)
        * ``elevation`` (float, optional) – ground-surface elevation (m a.s.l.).
          Used only by :func:`plot_boreholes` to place the well on a shared
          elevation axis.  Has no effect on inversion.
        * ``range_data`` (float, optional) – data-space similarity radius used by
          :func:`save_borehole_data` when ``range_data`` is not passed explicitly.
          Only used if present and non-negative, otherwise the default applies.
          Default: 1,000,000 (no cutoff).
        * ``range_xyz`` (float, optional) – geographic XY fade-out distance [m]
          used by :func:`save_borehole_data` when ``range_xyz`` is not passed
          explicitly. Only used if present and non-negative, otherwise the
          default applies. Default: 300 m.
        * ``range_data_nan_freq`` (float, optional) – NaN-frequency threshold for automatic
          data-gate selection in :func:`save_borehole_data`. Default: 0.8.
        * ``range_data_i_use`` (list of int, optional) – explicit gate/channel indices
          for data-distance computation; overrides ``range_data_nan_freq`` when provided.

        numpy arrays and scalars are automatically converted to plain
        Python lists/numbers so the file is human-readable JSON.
    filename : str
        Output JSON file path (e.g. ``'borehole.json'``).
    **kwargs
        showInfo : int, optional
            Verbosity level. Default is 0.

    Returns
    -------
    str
        The filename written.

    Examples
    --------
    >>> W = {'name': 'BH1', 'X': 498832.5, 'Y': 6250843.1,
    ...      'depth_top': [0, 10], 'depth_bottom': [10, 20],
    ...      'class_obs': [1, 2], 'class_prob': [0.9, 0.9]}
    >>> ig.write_borehole(W, 'borehole.json')
    'borehole.json'

    >>> WELLS = [W1, W2, W3]
    >>> ig.write_borehole(WELLS, 'all_boreholes.json')
    'all_boreholes.json'
    """
    import json
    import numpy as np

    def _convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_convert(v) for v in obj]
        return obj

    showInfo = kwargs.get('showInfo', 0)
    data = _convert(W)

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

    if showInfo > 0:
        n = len(data) if isinstance(data, list) else 1
        print(f'write_borehole: wrote {n} borehole(s) to {filename}')

    return filename


def read_borehole(filename, **kwargs) -> Any:
    """
    Read one or more borehole dictionaries from a JSON file.

    The file must have been written by :func:`write_borehole`.
    If the file contains a single borehole (JSON object) a single dict
    is returned.  If it contains many boreholes (JSON array) a list of
    dicts is returned.

    The returned dict(s) preserve all fields that were written, including
    the optional ``elevation`` key (ground-surface elevation in m a.s.l.)
    used by :func:`plot_boreholes` for elevation-axis plotting.

    Parameters
    ----------
    filename : str
        JSON file path to read.
    **kwargs
        showInfo : int, optional
            Verbosity level. Default is 0.

    Returns
    -------
    dict or list of dict
        Single borehole dict, or list of borehole dicts.

    Examples
    --------
    >>> W = ig.read_borehole('borehole.json')
    >>> print(W['name'], W['depth_top'])

    >>> WELLS = ig.read_borehole('all_boreholes.json')
    >>> for W in WELLS:
    ...     print(W['name'])
    """
    import json

    showInfo = kwargs.get('showInfo', 0)

    with open(filename, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for W in (data if isinstance(data, list) else [data]):
        _borehole_drop_invalid_class(W)

    if showInfo > 0:
        n = len(data) if isinstance(data, list) else 1
        print(f'read_borehole: read {n} borehole(s) from {filename}')

    return data


def _borehole_drop_invalid_class(W):
    """
    Remove layers whose ``class_obs`` is not an integer (e.g. ``null``) from
    borehole dict ``W`` in place, with a warning per removed layer.

    The lists with one entry per layer (``class_obs``, ``depth_top``,
    ``depth_bottom``, ``class_prob``) are trimmed, so they stay aligned.
    Integer-valued floats (``3.0``) are kept and converted to ``int``.
    """
    import warnings
    class_obs = W.get('class_obs')
    if not isinstance(class_obs, list):
        return
    n = len(class_obs)
    keep = []
    for i, c in enumerate(class_obs):
        ok = (isinstance(c, int) and not isinstance(c, bool)) or \
             (isinstance(c, float) and c.is_integer())
        if ok:
            keep.append(i)
            continue
        top, bot = (W[k][i] if len(W.get(k, [])) == n else None
                    for k in ('depth_top', 'depth_bottom'))
        warnings.warn(f"read_borehole: borehole {W.get('name', '?')!r}: layer {i} "
                      f"({top}-{bot} m) has class_obs={c!r}, which is not an "
                      f"integer; layer removed", RuntimeWarning, stacklevel=3)
    if len(keep) < n:
        for k in ('class_obs', 'depth_top', 'depth_bottom', 'class_prob'):
            v = W.get(k)
            if isinstance(v, list) and len(v) == n:
                W[k] = [v[i] for i in keep]
    W['class_obs'] = [int(c) for c in W['class_obs']]


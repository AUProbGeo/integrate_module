"""
Rejection Sampling Module for INTEGRATE

This module contains functions for Bayesian inversion using rejection sampling methodology.
It includes the main rejection sampling algorithm, likelihood calculations, and parallel 
processing support for efficient posterior sampling.

Key Functions:

- integrate_rejection(): Main rejection sampling function
- integrate_rejection_em_height(): EM forward modelling and rejection sampling
  with a varying flight height (one prior per flight-height interval)
- em_height_bins(): Flight-height intervals with similar numbers of soundings
- integrate_rejection_range(): Core rejection sampling for data point ranges  
- likelihood_*(): Various likelihood calculation functions
- Shared memory functions for parallel processing
"""

import numpy as np
import h5py
import os
import re
import time
import multiprocessing
from multiprocessing import shared_memory
from threadpoolctl import threadpool_limits
from datetime import datetime
from tqdm import tqdm
import logging

# Set up logging
logger = logging.getLogger(__name__)

def integrate_rejection(f_prior_h5='prior.h5', 
                              f_data_h5='DAUGAAD_AVG_inout.h5',
                              f_post_h5='',                              
                              N_use=100000000000,
                              id_use=[],
                              id_prior=None,
                              ip_range=[],
                              nr=1000,
                              autoT=1,
                              T_base = 1,
                              Nchunks=0,
                              Ncpu=0,
                              parallel=True,
                              use_N_best=0,
                              T_N_above=None,
                              T_P_acc_level=None,
                              progress_callback=None,
                              console_progress=None,
                              backend=None,
                              **kwargs):
    """
    Perform probabilistic inversion using rejection sampling.
    
    This is the main function for Bayesian inversion using rejection sampling methodology.
    It samples the posterior distribution by rejecting prior samples that are inconsistent 
    with observed data within a temperature-controlled tolerance. Supports parallel processing
    and automatic temperature estimation for efficient sampling.
    
    Parameters
    ----------
    f_prior_h5 : str, optional
        Path to HDF5 file containing prior model and data samples.
        Default is 'prior.h5'.
    f_data_h5 : str, optional
        Path to HDF5 file containing observed data for inversion.
        Default is 'DAUGAAD_AVG_inout.h5'.
    f_post_h5 : str, optional
        Output path for posterior samples. If empty, auto-generated from prior filename.
        Default is empty string.
    N_use : int, optional
        Maximum number of prior samples to use for inversion.
        Default is 100000000000.
    id_use : list, optional
        List of data identifiers to use for inversion. If empty, uses all available data.
        Default is empty list.
    id_prior : int, dict, or None, optional
        Override which prior dataset(s) each observed dataset in ``id_use`` is
        compared against, without needing to change ``/D{id}/id_prior`` in
        ``f_data_h5``. Default is None (no override -- use whatever
        ``load_data`` resolves from the data file, i.e. ``/D{id}/id_prior`` if
        present, else ``id`` itself; identical to the pre-existing behaviour).
        If an int, that prior id is used for every id in ``id_use`` (e.g.
        ``id_use=[1], id_prior=2`` compares observed ``/D1`` against prior
        ``/D2``). If a dict, it maps ``{data_id: prior_id}`` and only
        overrides the listed data ids; any id in ``id_use`` not present as a
        dict key keeps its normally-resolved prior id. Any other type raises
        ``ValueError``.
    ip_range : list, optional
        List of data point indices to invert. If empty, inverts all data points.
        Default is empty list.
    nr : int, optional
        Number of posterior samples to retain per data point.
        Default is 1000.
    autoT : int, list or dict, optional
        Automatic estimation of the annealing temperature (1=enabled,
        0=disabled, then T=T_base).

        - scalar (legacy): one temperature T for the summed log-likelihood of
          all data types, P_acc = exp((sum_i L_i - max)/T).
        - list with one value per data type in ``id_use`` (same order), or
          dict ``{data_id: 0/1}`` (data ids not listed get 1): one
          temperature per data type. T_i is estimated from L_i alone
          (autoT[i]=1) or set to T_base[i] (autoT[i]=0), and
          P_acc = exp(L_T - max(L_T)) with L_T = sum_i L_i/T_i.

        For example, with ``id_use=[1,2,3]`` (tTEM, borehole 1, borehole 2),
        ``autoT=[1,0,0], T_base=1`` anneals the tTEM data and uses no
        annealing (T=1) for the borehole data. Note that ``autoT=[1,1,1]``
        (one T per data type) differs from ``autoT=1`` (one T for all data
        types). Default is 1.
    T_base : float, list or dict, optional
        Temperature used when autoT=0 (T_base=1 is no annealing), as a scalar
        or per data type (list in the order of ``id_use``, or dict
        ``{data_id: T}``; data ids not listed get 1), e.g.
        ``autoT=0, T_base=[4,1,1]``. If either autoT or T_base is given per
        data type, the temperature is per data type. Default is 1.

        The posterior file holds, per data point, the combined values
        ``/T`` (largest T_i in per-type mode), ``/EV`` (log-evidence of all
        data types) and ``/CHI2`` (reduced chi-squared of all data), and per
        data type (column k is ``/D{id_use[k]}``, NaN where a data type is
        not used) ``/T_all``, ``/EV_all`` (log-evidence of each data type
        alone) and ``/CHI2_all``. The attributes ``id_use``, ``autoT`` and
        ``T_base`` hold the per-data-type settings.
    Nchunks : int, optional
        Number of chunks for parallel processing. If 0, auto-determined.
        Default is 0.
    Ncpu : int, optional
        Number of CPU cores to use. If 0, auto-determined from system.
        Default is 0.
    parallel : bool, optional
        Enable parallel processing if environment supports it.
        Default is True.
    use_N_best : int, optional
        Use only the N realizations with the largest likelihood of all data types
        combined (0=disabled); the likelihood of the others is set to zero, also in
        the evidence EV. Default is 0.
    T_N_above : int, optional
        Number of top samples used by ``logl_T_est`` to estimate the annealing
        temperature. Passed as ``N_above`` to :func:`logl_T_est`.
        Default is None (uses ``logl_T_est`` default of 10).
    T_P_acc_level : float, optional
        Target acceptance probability level used by ``logl_T_est`` to estimate
        the annealing temperature. Passed as ``P_acc_lev`` to :func:`logl_T_est`.
        Default is None (uses ``logl_T_est`` default of 0.2).
    progress_callback : callable, optional
        Callback function for progress updates. Called as progress_callback(current, total, info_dict).
        Default is None (no callback).
    console_progress : bool, optional
        Whether to show console TQDM progress bar. If None, auto-detects based on progress_callback.
        Default is None.
    backend : str or None, optional
        Computation backend to use.  ``'numpy'`` uses the original
        NumPy/multiprocessing implementation.  ``'jax'`` uses a JIT-compiled,
        vmapped JAX implementation that processes data points in batches; pass
        ``Nbatch=<int>`` (via ``**kwargs``) to set the batch size; if not set,
        it is guessed from the free GPU (or CPU) memory, at most 64.
        JAX must be installed separately: ``pip install jax``.
        Default is None, in which case the backend is taken from the
        ``REJECTION_BACKEND`` environment variable if set (e.g.
        ``os.environ['REJECTION_BACKEND'] = 'jax'``), else ``'numpy'``.
        Passing ``backend`` explicitly always overrides the environment
        variable.
    **kwargs : dict
        Additional keyword arguments including showInfo, updatePostStat, post_dir,
        Nbatch (batch size for backend='jax'; default None = guessed from
        free memory), normalize_likelihood (bool,
        default True; if True, Gaussian likelihoods include the full
        normalization constant, giving a properly comparable EV/entropy across
        data points and hypotheses, without changing P_acc/T/CHI2), and
        dtype (str or numpy dtype, default 'float64'; floating point precision
        of the likelihood computation for backend='numpy'. 'float32' is
        ~1.7x faster and changes EV/T by ~1e-7 relative. Temperature,
        sampling and EV are always computed in float64. Ignored by
        backend='jax', whose precision is set by JAX_ENABLE_X64).

    Returns
    -------
    str
        Path to the output HDF5 file containing posterior samples and statistics.
    
    Notes
    -----
    The function automatically determines optimal processing parameters based on data size
    and system capabilities. Temperature annealing is used to improve sampling efficiency.
    
    Large datasets may require significant memory and processing time. Monitor system
    resources during execution.
    
    Examples
    --------
    >>> import integrate as ig
    >>> f_post = ig.integrate_rejection('prior.h5', 'data.h5', N_use=10000)
    >>> print(f"Results saved to: {f_post}")

    >>> # compare the same observed D1 against a different prior id, no DATA.h5 edits
    >>> ig.integrate_rejection('prior1.h5', 'data.h5', id_use=[1])
    >>> ig.integrate_rejection('prior2.h5', 'data.h5', id_use=[1], id_prior=2)
    """
    # Safety guard: if somehow called from a worker process, do nothing.
    if multiprocessing.current_process().name != 'MainProcess':
        return None

    import integrate as ig

    # Resolve backend: explicit argument wins, else REJECTION_BACKEND env
    # var, else the 'numpy' default.
    if backend is None:
        backend = os.environ.get('REJECTION_BACKEND', 'numpy')
    if backend not in ('numpy', 'jax'):
        raise ValueError("Unknown rejection sampling backend %r: use 'numpy' or 'jax' "
                         "(argument backend, or environment variable REJECTION_BACKEND)" % (backend,))

    # get optional arguments
    showInfo = kwargs.get('showInfo', 0)
    updatePostStat = kwargs.get('updatePostStat', True)
    # If set, Nproc will be used as the number of processors
    Ncpu = kwargs.get('Nproc', Ncpu)
    Ncpu = kwargs.get('N_cpu', Ncpu) # Allow using N_cpu instead of Ncpu
    Nchunks = kwargs.get('N_chunks', Nchunks) # Allow using N_chunks instead of Nchunks
    posterior_output_path = kwargs.get('post_dir', os.getcwd())
    # The parallel (multiprocessing) path below does not forward **kwargs, so
    # this needs to be extracted here and threaded explicitly into
    # integrate_posterior_main. The backend='jax' and non-parallel branches
    # already forward **kwargs and pick this up on their own.
    normalize_likelihood = kwargs.get('normalize_likelihood', True)
    # Precision of the numpy likelihood computation (same threading as above).
    dtype = np.dtype(kwargs.get('dtype', 'float64'))
    
    # Setup progress callback functionality
    if console_progress is None:
        # Auto-detect: disable console if callback provided
        console_progress = (progress_callback is None)
    
    def update_progress(current, total, extra_info=None):
        """Update both TQDM and GUI callback"""
        if progress_callback:
            try:
                info = {
                    'data_point': current,
                    'total_points': total,
                    'phase': extra_info.get('phase', 'processing') if extra_info else 'processing',
                    'status': extra_info.get('status', '') if extra_info else ''
                }
                if extra_info:
                    info.update(extra_info)
                progress_callback(current, total, info)
            except Exception as e:
                # Don't break main process on callback error
                if showInfo > 0:
                    print(f"Progress callback error: {e}")
                    import traceback
                    traceback.print_exc()
    
    # Note: TQDM disabling is handled in individual tqdm() calls via disable parameter

    Ncpu_stats = Ncpu   # posterior statistics: all cores unless Ncpu is given
    if Ncpu < 1 :
        Ncpu =  int(multiprocessing.cpu_count())
        # Set Ncpu to be min of Ncpu and 8
        # as no gain is expected from using more than 8 processors
        Ncpu = min(Ncpu, 8)
    
    # Initial progress update - starting process
    if progress_callback:
        update_progress(0, 1, {'phase': 'initializing', 'status': 'Starting rejection sampling'})

    # Set default f_post_h5 filename if not set    
    if len(f_post_h5)==0:
        # Extract the base name of f_prior_h5 without its path or extension
        f_prior_basename = os.path.splitext(os.path.basename(f_prior_h5))[0]
        
        # Construct the new filename
        f_post_h5 = os.path.join(posterior_output_path, "POST_%s_Nu%d_%s.h5" % (f_prior_basename, N_use, _autoT_tag(autoT)))

    # Check that f_post_h5 already exists, and warn the user   
    if os.path.isfile(f_post_h5):
        if (showInfo>0):    
            print('File %s already exists' % f_post_h5)
            print('Overwriting...')    

    
    # Load ALL observed data from f_data_h5, mostly to find out how many data types there are
    # This could be more efficient.
    #DATA = ig.load_data(f_data_h5, showInfo=showInfo)
    #Ndt = len(DATA['d_obs']) # Number of data types
    Ndt_total = ig.get_number_of_datasets(f_data_h5)
    Ndt = ig.get_number_of_datasets(f_data_h5)

    
    id_use = [int(i) for i in np.atleast_1d(id_use)]
    if len(id_use)==0:
        with h5py.File(f_data_h5, 'r') as f_data:
            id_use = sorted(int(key[1:]) for key in f_data.keys() if re.fullmatch(r'D\d+', key))


    Ndt = len(id_use) # Number of data types used

    # Check autoT/T_base (scalar, or one value per data type) before loading data
    per_type_T, autoT_arr, T_base_arr = _resolve_temperature(autoT, T_base, id_use)

    if showInfo>1:
        print('-- Number of data types: %d' % Ndt_total)

        print('-- Using these data types: %s' % str(id_use))
        if per_type_T:
            print('-- Temperature per data type: autoT=%s, T_base=%s' % (autoT_arr, T_base_arr))

    
    # Load the observed data from the h5 files
    DATA = ig.load_data(f_data_h5, id_arr=id_use, showInfo=showInfo)

    _check_noise_models(DATA['noise_model'], id_use)

    # Load the prior data from the h5 files
    id_data_prior = DATA['id_prior']
    if id_prior is not None:
        # Call-time override of which prior dataset each observed dataset is
        # compared against -- does NOT touch f_data_h5. id_prior=None (the
        # default) leaves id_data_prior exactly as resolved above.
        if isinstance(id_prior, dict):
            id_data_prior = [id_prior.get(id_, id_data_prior[i])
                             for i, id_ in enumerate(id_use)]
            unused = set(id_prior) - set(id_use)
            if unused and showInfo > 0:
                print('  -- id_prior override key(s) %s not in id_use=%s, ignored'
                      % (sorted(unused), id_use))
        elif isinstance(id_prior, (int, np.integer)):
            id_data_prior = [int(id_prior)] * len(id_use)
        else:
            raise ValueError(
                "id_prior must be None, an int, or a dict of {data_id: prior_id}, "
                "got %r" % (id_prior,))
        if showInfo > 1:
            print('  -- id_prior override applied: id_use=%s -> prior ids=%s'
                  % (id_use, id_data_prior))
    D, idx = ig.load_prior_data(f_prior_h5, id_use=id_data_prior, N_use=N_use, Randomize=True, showInfo=showInfo)

    # Class id of each row of the multinomial observed data
    DATA['class_id'] = [
        _prior_class_id(f_prior_h5, id_data_prior[i], DATA['d_obs'][i].shape[1])
        if DATA['noise_model'][i] == 'multinomial' else None
        for i in range(len(id_use))]
    
    
    if showInfo>1:
        for i in range(len(D)):
            print('Memory size of /D%d: %s' % (id_use[i], str(np.array(D[i]).nbytes)))

        # Print infomration about DATA and D, and make sure the same data types are used in both D and DATA
        print('  Number of data types in DATA: %d' % len(DATA['d_obs']))
        print('  Number of data types in D: %d' % len(D))
        for i in range(len(id_use)):
            print('  Size of data in DATA:/D%d: (%d, %d)' % (id_use[i], DATA['d_obs'][i].shape[0], DATA['d_obs'][i].shape[1]))
            print('  Size of prior data PRIOR:/D%d: (%d, %d)' % (id_use[i], D[i].shape[0], D[i].shape[1]))


    #D, idx = load_prior_data(f_prior_h5, id_use = id_use, N_use = N_use, Randomize=True)
    # M, idx = load_prior_model(f_prior_h5, idx=idx, N_use=N_use, Randomize=True)

    # Get sample size N from f_prior_h5
    N = D[0].shape[0]
    if N_use>N:
        N_use = N

    # Get number of data points from, f_data_h5
    Ndp = DATA['d_obs'][0].shape[0]
    
    # if ip_range is empty then use all data points
    if len(ip_range)==0:
        ip_range = np.arange(Ndp)
    Ndp_invert = len(ip_range)

    # Store the ip_range for later use in integrate_posterior_stats
    ip_range_for_stats = np.copy(ip_range)

    if Ncpu ==1:
        parallel = False
    
    if showInfo>0:
        print('<--INTEGRATE_REJECTION-->')
        print('f_prior_h5=%s, f_data_h5=%s\nf_post_h5=%s' % (f_prior_h5, f_data_h5, f_post_h5))
    
    if showInfo>1:
        print('Number of data points: %d (available), %d (used). Nchunks=%s, Ncpu=%d,use_N_best=%d' % (Ndp,Ndp_invert,Nchunks,Ncpu,use_N_best))    
        print('N_use = %d' % (N_use))
        print('Ndp to invert = %d, ip_range=%s' % (len(ip_range),str(ip_range)))
        print('use_N_best=%d' % use_N_best)
        print('Number of data types: %d' % Ndt)
        print('Using these data types: %s' % str(id_use))
        print('Loaded these prior data model types:', str(id_data_prior))
        
    # set i_use_all to be a 2d Matrix of size (nump,nr) of random integers in range(N)
    i_use_all = np.random.randint(0, N, (Ndp, nr))
    N_UNIQUE_all = np.zeros(Ndp)*np.nan
    T_all = np.zeros(Ndp)*np.nan
    EV_all = np.zeros(Ndp)*np.nan
    # 'posterior' evience - mean posterior likelihood TODO
    EV_post_all  = np.zeros(Ndp)*np.nan
    EV_post_all_mean = np.zeros(Ndp)*np.nan
    # Per data type: reduced chi-squared, temperature and log-evidence
    CHI2_all = np.zeros((Ndp, Ndt))*np.nan
    T_types_all = np.zeros((Ndp, Ndt))*np.nan
    EV_types_all = np.zeros((Ndp, Ndt))*np.nan
    # Combined reduced chi-squared of all data types
    CHI2_comb_all = np.zeros(Ndp)*np.nan

    date_start = str(datetime.now())
    t_start = datetime.now()
    
    
    # Resolve None to logl_T_est defaults before forwarding into parallel/serial paths
    _T_N_above     = T_N_above     if T_N_above     is not None else 10
    _T_P_acc_level = T_P_acc_level if T_P_acc_level is not None else 0.2

    # Depending in whether parallel processing is used or not,
    # two function are implemented to perform the inversion directly on the loaded data.
    # A third option, backend='jax', uses JAX for likelihood computation.

    def store(ip_range, i_use, T, EV, EV_post, EV_post_mean, CHI2, N_UNIQUE, per_type):
        ip = np.asarray(ip_range, dtype=np.int64)
        i_use_all[ip] = i_use
        T_all[ip] = T
        EV_all[ip] = EV
        EV_post_all[ip] = EV_post
        EV_post_all_mean[ip] = EV_post_mean
        CHI2_all[ip, :] = CHI2
        N_UNIQUE_all[ip] = N_UNIQUE
        T_types_all[ip, :] = per_type['T_types']
        EV_types_all[ip, :] = per_type['EV_types']
        CHI2_comb_all[ip] = per_type['CHI2_comb']

    if backend == 'jax':
        from integrate.integrate_rejection_jax import integrate_rejection_range_jax
        Nbatch = kwargs.pop('Nbatch', None)
        i_use, T, EV, EV_post, EV_post_mean, CHI2, N_UNIQUE, ip_range, per_type = integrate_rejection_range_jax(
            D=D,
            DATA=DATA,
            idx=idx,
            N_use=N_use,
            id_use=id_use,
            ip_range=ip_range,
            autoT=autoT,
            T_base=T_base,
            nr=nr,
            use_N_best=use_N_best,
            T_N_above=_T_N_above,
            T_P_acc_level=_T_P_acc_level,
            progress_callback=update_progress if progress_callback else None,
            console_progress=console_progress,
            Nbatch=Nbatch,
            return_per_type=True,
            **kwargs,
        )
        store(ip_range, i_use, T, EV, EV_post, EV_post_mean, CHI2, N_UNIQUE, per_type)

    elif parallel:
        # Split the ip_range into Nchunks
        if Nchunks==0:
            if parallel:
                if progress_callback is not None:
                    # Finer chunking gives smoother live progress updates
                    Nchunks = min(len(ip_range), Ncpu * 4)
                else:
                    Nchunks = Ncpu
            else:
                Nchunks = 1
        # No empty chunks: an empty ip_range means 'all data points'
        Nchunks = min(Nchunks, len(ip_range))
        ip_range_shuffled = np.array(ip_range)
        np.random.shuffle(ip_range_shuffled)
        ip_chunks = np.array_split(ip_range_shuffled, Nchunks)

        if showInfo>1:
            print('Ncpu = %d\nNchunks=%d' % (Ncpu, Nchunks))

        i_use_all, T_all, EV_all, EV_post_all, EV_post_all_mean, CHI2_all, N_UNIQUE_all, per_type = integrate_posterior_main(
            ip_chunks=ip_chunks,
            D=D,
            DATA = DATA,
            idx = idx,
            N_use=N_use,
            id_use=id_use,
            autoT=autoT,
            T_base=T_base,
            nr=nr,
            Ncpu=Ncpu,
            use_N_best=use_N_best,
            T_N_above=_T_N_above,
            T_P_acc_level=_T_P_acc_level,
            normalize_likelihood=normalize_likelihood,
            dtype=dtype,
            progress_callback=update_progress if progress_callback else None,
            showInfo=showInfo,
            console_progress=console_progress,
        )
        T_types_all = per_type['T_types']
        EV_types_all = per_type['EV_types']
        CHI2_comb_all = per_type['CHI2_comb']


    else:

            i_use, T, EV, EV_post, EV_post_mean, CHI2, N_UNIQUE, ip_range, per_type = integrate_rejection_range(D=D,
                                        DATA = DATA,
                                        idx = idx,
                                        N_use=N_use,
                                        id_use=id_use,
                                        ip_range=ip_range,
                                        autoT=autoT,
                                        T_base = T_base,
                                        nr=nr,
                                        use_N_best=use_N_best,
                                        T_N_above=_T_N_above,
                                        T_P_acc_level=_T_P_acc_level,
                                        progress_callback=update_progress if progress_callback else None,
                                        console_progress=console_progress,
                                        return_per_type=True,
                                        **kwargs
                                        )
            store(ip_range, i_use, T, EV, EV_post, EV_post_mean, CHI2, N_UNIQUE, per_type)

    # WHere T_all is Inf set it to Nan
    T_all[T_all==np.inf] = np.nan
    EV_all[EV_all==np.inf] = np.nan
    T_types_all[T_types_all==np.inf] = np.nan
    EV_types_all[EV_types_all==np.inf] = np.nan
    
    date_end = str(datetime.now())
    t_end = datetime.now()
    t_elapsed = (t_end - t_start).total_seconds()
    t_per_sounding = t_elapsed / Ndp_invert
    if (showInfo>-1):
        print('integrate_rejection: Time=%5.1fs/%d soundings, %4.1fms/sounding, %3.1fit/s. ' % (t_elapsed,Ndp_invert,t_per_sounding*1000,Ndp_invert/t_elapsed), end='')
        print('T_av=%3.1f, EV_av=%3.1f' % (np.nanmean(T_all), np.nanmean(EV_all)))
        if per_type_T:
            T_av_types = [np.nanmean(c) if np.any(~np.isnan(c)) else np.nan for c in T_types_all.T]
            print('  T_av per data type: %s' % ', '.join(
                'D%d=%3.1f' % (id_, T_av) for id_, T_av in zip(id_use, T_av_types)))

    # SAVE THE RESULTS to f_post_h5
    #  /T, /EV, /CHI2      : (Ndp,)      all data types combined
    #  /T_all, /EV_all,
    #  /CHI2_all           : (Ndp, Ndt)  per data type, column k is data type /D{id_use[k]}
    #  Stored compressed, with at most float_bits precision (ig.write_hdf5_dataset)
    with h5py.File(f_post_h5, 'w') as f_post:
        for key, data in (('i_use', i_use_all), ('T', T_all), ('T_all', T_types_all),
                          ('EV', EV_all), ('EV_all', EV_types_all),
                          ('EV_post', EV_post_all), ('EV_post_mean', EV_post_all_mean),
                          ('CHI2', CHI2_comb_all), ('CHI2_all', CHI2_all),
                          ('N_UNIQUE', N_UNIQUE_all)):
            ig.write_hdf5_dataset(f_post, key, data)
        #f_post.create_dataset('ip_range', data=ip_range)
        f_post.attrs['date_start'] = date_start
        f_post.attrs['date_end'] = date_end
        f_post.attrs['inv_time'] = t_elapsed
        f_post.attrs['f5_prior'] = f_prior_h5
        f_post.attrs['f5_data'] = f_data_h5
        f_post.attrs['N_use'] = N_use
        f_post.attrs['id_use'] = np.asarray(id_use, dtype=np.int64)
        f_post.attrs['autoT'] = autoT_arr
        f_post.attrs['T_base'] = T_base_arr
        f_post.attrs['per_type_T'] = int(per_type_T)
    
    # Update progress - saving results
    if progress_callback:
        update_progress(len(ip_range), len(ip_range), {'phase': 'saving', 'status': 'Results saved to HDF5 file'})

    if updatePostStat:
        if progress_callback:
            update_progress(len(ip_range), len(ip_range), {'phase': 'post_processing', 'status': 'Computing posterior statistics'})
        if Ncpu_stats > 0:
            kwargs['Ncpu'] = Ncpu_stats
        ig.integrate_posterior_stats(f_post_h5, ip_range=ip_range_for_stats, **kwargs)
    
    # Final progress update - completion
    if progress_callback:
        update_progress(len(ip_range), len(ip_range), {'phase': 'completed', 'status': 'Integration completed successfully'})

    #return f_post_h5 T_all, EV_all, i_use_all
    return f_post_h5


def em_height_bins(height, n_bins=10, dh_max=20, dh_round=0.5, n_min_bin=200, showInfo=0):
    """
    Split flight heights into intervals with similar numbers of soundings.

    Used by :func:`integrate_rejection_em_height` to set up one prior per
    flight-height interval. The intervals are found in three steps:

    1. ``n_bins`` intervals with an equal number of soundings (quantiles of
       ``height``), with edges rounded to ``dh_round`` (the first edge
       down, the last edge up).
    2. Intervals wider than ``dh_max`` (typically the rare high and low
       flight heights) are split into equal parts at most ``dh_max`` wide.
    3. Neighbouring intervals are joined until each has at least
       ``n_min_bin`` soundings. Remaining soundings join the last interval.

    Parameters
    ----------
    height : array-like
        Flight heights [m] of the soundings to split. Must be finite.
    n_bins : int, optional
        Number of equal-count (quantile) intervals in step 1. With
        ``n_bins<=1`` one interval covering all heights is returned. The final
        number of intervals can differ after steps 2 and 3. Default is 10.
    dh_max : float, optional
        Maximum width [m] of an interval (step 2). None or 0 disables the
        split. Default is 20.
    dh_round : float, optional
        Interval edges are rounded to multiples of ``dh_round`` [m].
        Default is 0.5.
    n_min_bin : int, optional
        Minimum number of soundings per interval (step 3). Default is 200.
    showInfo : int, optional
        Verbosity level. Default is 0.

    Returns
    -------
    edges : numpy.ndarray
        Interval edges [m], shape (n_bin+1,), increasing.
    i_bin : numpy.ndarray
        Interval index of each height, shape (len(height),), in
        ``range(n_bin)``. Interval k is ``edges[k] <= h < edges[k+1]``; the
        last interval includes its upper edge.

    Examples
    --------
    >>> edges, i_bin = ig.em_height_bins(height, n_bins=10, dh_max=20)
    >>> ii_bin = [np.where(i_bin == k)[0] for k in range(len(edges) - 1)]
    """
    h = np.asarray(height, dtype=float).ravel()
    if h.size == 0:
        raise ValueError('em_height_bins: no heights given')
    if not np.all(np.isfinite(h)):
        raise ValueError('em_height_bins: heights must be finite (remove NaN first)')

    lo = np.floor(h.min() / dh_round) * dh_round
    hi = np.ceil(h.max() / dh_round) * dh_round
    if hi <= lo:
        hi = lo + dh_round

    if n_bins <= 1:
        edges = np.array([lo, hi])
    else:
        # 1. Equal-count (quantile) edges, rounded to dh_round
        q = np.quantile(h, np.linspace(0, 1, n_bins + 1))
        edges_q = np.unique(np.r_[lo, np.round(q[1:-1] / dh_round) * dh_round, hi])

        # 2. Split intervals wider than dh_max
        if dh_max is not None and dh_max > 0:
            edges_q = np.unique(np.concatenate(
                [np.round(np.linspace(a, b, int(np.ceil((b - a) / dh_max)) + 1) / dh_round) * dh_round
                 for a, b in zip(edges_q[:-1], edges_q[1:])]))

        # 3. Join neighbouring intervals until each has at least n_min_bin soundings
        counts, _ = np.histogram(h, edges_q)
        edges = [edges_q[0]]
        n_acc = 0
        for i, c in enumerate(counts):
            n_acc += c
            if n_acc >= n_min_bin:
                edges.append(edges_q[i + 1])
                n_acc = 0
        if n_acc > 0:
            # the remaining soundings join the last interval
            if len(edges) > 1:
                edges[-1] = edges_q[-1]
            else:
                edges.append(edges_q[-1])
        edges = np.array(edges)

    n_bin = len(edges) - 1
    i_bin = np.clip(np.searchsorted(edges, h, side='right') - 1, 0, n_bin - 1)

    if showInfo > 0:
        print('em_height_bins: %d soundings in %d flight-height interval(s)' % (len(h), n_bin))
        for k in range(n_bin):
            print('  Interval %2d: %6.1f-%6.1f m, %7d soundings'
                  % (k + 1, edges[k], edges[k + 1], np.sum(i_bin == k)))

    return edges, i_bin


def integrate_rejection_em_height(f_prior_h5='prior.h5',
                                  f_data_h5='DATA.h5',
                                  f_post_h5='',
                                  N_use=100000000000,
                                  id_use=[],
                                  ip_range=[],
                                  nr=1000,
                                  autoT=1,
                                  T_base=1,
                                  Nchunks=0,
                                  Ncpu=0,
                                  parallel=True,
                                  use_N_best=0,
                                  T_N_above=None,
                                  T_P_acc_level=None,
                                  progress_callback=None,
                                  console_progress=None,
                                  backend=None,
                                  forward_kwargs=None,
                                  prior_data_fn=None,
                                  id_em=1,
                                  id_height=None,
                                  height=None,
                                  im_height=None,
                                  Nbins=1,
                                  dh_max=20,
                                  dh_round=0.5,
                                  n_min_bin=200,
                                  dh_pad=2.5,
                                  dh_std=2,
                                  height_min=5,
                                  seed=1,
                                  reuse_prior_data=True,
                                  f_prior_data_base='',
                                  shared_prior=True,
                                  f_prior_merged_h5='',
                                  **kwargs):
    """
    EM forward modelling and rejection sampling with a varying flight height.

    An airborne EM specific variant of :func:`integrate_rejection`: it computes
    the EM prior data with the flight height as a model parameter, and samples
    the posterior. The flight height is handled automatically:

    - ``Nbins=1``: one prior for all soundings. The flight height of each
      prior realization is drawn from the observed flight heights, smoothed by
      ``N(0, dh_std)``.
    - ``Nbins>1``: the soundings are split into flight-height intervals with
      similar numbers of soundings (:func:`em_height_bins`). Each interval gets
      its own prior data, with the flight height uniform within the interval
      (+- ``dh_pad``), so many more prior realizations are near the flight
      height of each sounding. The soundings of each interval are inverted
      with the prior of that interval, and the posteriors are merged
      (:func:`integrate.merge_posterior`).

    For each interval, the prior ``f_prior_h5`` is copied, the simulated
    flight height is stored as ``M{im_height}``, the EM data ``D{id_em}`` are
    computed with that flight height, and (if ``id_height`` is given) the
    flight-height data ``D{id_height}`` as the identity of ``M{im_height}``.

    Parameters
    ----------
    f_prior_h5 : str, optional
        Path to the prior HDF5 file with the model parameters (e.g. from
        ``prior_model_layered``), without the flight height. Default is
        'prior.h5'.
    f_data_h5 : str, optional
        Path to the observed data HDF5 file. Default is 'DATA.h5'.
    f_post_h5 : str, optional
        Path to the output posterior HDF5 file. If empty, it is
        ``POST_{prior}_Nu{N_use}_aT{autoT}_EMh{n_bin}.h5`` in ``post_dir``
        (default the current directory). Default is ''.
    N_use, id_use, ip_range, nr, autoT, T_base, Nchunks, Ncpu, parallel, use_N_best, T_N_above, T_P_acc_level, progress_callback, console_progress, backend
        Passed on to :func:`integrate_rejection` for each flight-height
        interval (see there). ``ip_range`` selects the soundings to invert
        (default all); within an interval only its soundings are inverted.
    forward_kwargs : dict, optional
        EM forward settings passed to :func:`integrate.prior_data_em`, e.g.
        ``dict(file_gex=file_gex, method='anemone', rescale_height=True)``.
        ``id``, ``im_height``, ``f_prior_data_h5`` and ``doMakePriorCopy`` are
        set by this function. Default is None.
    prior_data_fn : callable, optional
        Instead of ``forward_kwargs``: a function ``prior_data_fn(f_prior_data_h5)``
        that computes the EM prior data ``D{id_em}`` in the given prior file,
        using the flight height in ``M{im_height}``. Use it for special cases,
        e.g. moving the prior data to other gates. Default is None.
    id_em : int, optional
        Id of the EM data, both in ``f_data_h5`` and in the prior data.
        Default is 1.
    id_height : int, optional
        Id of the flight-height data in ``f_data_h5`` (``/D{id_height}/d_obs``).
        If given, the flight heights are read from it, and the prior data
        ``D{id_height}`` are computed as the identity of ``M{im_height}``, so
        the measured flight height is used as data. Default is None.
    height : array-like, optional
        Flight heights [m] of all soundings, shape (Ndp,), used instead of
        ``id_height`` (the flight height is then not used as data, so if
        ``f_data_h5`` also holds flight-height data, leave it out with
        ``id_use``, e.g. ``id_use=[1]``). Default is None.
    im_height : int, optional
        Model id of the flight height in the prior. None uses the next free
        model id of ``f_prior_h5``. Default is None.
    Nbins : int, optional
        Number of equal-count flight-height intervals (``n_bins`` of
        :func:`em_height_bins`). 1 uses one prior for all soundings. The final
        number of intervals can differ (see ``dh_max``, ``n_min_bin``).
        Default is 1.
    dh_max, dh_round, n_min_bin : optional
        Interval options, see :func:`em_height_bins`. Defaults are 20 m,
        0.5 m and 200.
    dh_pad : float, optional
        ``Nbins>1``: the prior flight height of an interval is uniform within
        the interval extended by ``dh_pad`` [m] on both sides. Default is 2.5.
    dh_std : float, optional
        ``Nbins=1``: std [m] of the smoothing added to the flight heights drawn
        from the observed flight heights. Default is 2.
    height_min : float, optional
        Minimum prior flight height [m]. Default is 5.
    seed : int, optional
        Seed of the simulated flight heights; interval k uses ``seed + k``.
        Default is 1.
    reuse_prior_data : bool, optional
        Reuse an existing prior data file of an interval if it has ``D{id_em}``,
        ``M{im_height}`` (and ``D{id_height}``). Delete the files, or set
        False, after changing the prior or the forward settings. Default is
        True.
    f_prior_data_base : str, optional
        Base path of the prior data files of the intervals:
        ``{f_prior_data_base}_h{lo}-{hi}.h5``. Default is '', which uses
        ``PRIOR_DATA_{prior}`` next to ``f_prior_h5``.
    shared_prior : bool, optional
        ``Nbins>1``: passed to :func:`integrate.merge_posterior`. True lets the
        merged posterior refer to the prior data of the first interval instead
        of a merged prior (all priors share the realizations of
        ``f_prior_h5``, and differ only in the flight height and the prior
        data). See Notes. Default is True.
    f_prior_merged_h5 : str, optional
        ``Nbins>1`` and ``shared_prior=False``: path to the merged prior, see
        :func:`integrate.merge_posterior`. Default is ''.
    **kwargs : dict
        Passed on to :func:`integrate_rejection` (e.g. showInfo,
        updatePostStat, post_dir, Nbatch, dtype, normalize_likelihood).

    Returns
    -------
    str
        Path to the posterior HDF5 file.

    Notes
    -----
    The prior data of interval k are written to
    ``PRIOR_DATA_{prior}_h{lo}-{hi}.h5`` next to ``f_prior_h5`` (see
    ``f_prior_data_base``), and with more
    than one interval its posterior to ``{f_post_h5 without .h5}_h{lo}-{hi}.h5``.
    The final posterior has the attributes ``height_edges`` (the lower and
    upper edge of each interval), ``im_height``, ``id_height`` (0: none),
    ``id_em``, ``f5_prior_data_bin`` and ``f5_post_bin``.

    With ``shared_prior=True`` the posterior statistics are correct for all
    soundings, but anything recomputed later from the merged posterior and the
    prior (e.g. posterior data in ``plot_data_prior_post``) is correct only for
    the soundings of the first interval. Use the posterior of the interval
    (``f5_post_bin``) for the others.

    Examples
    --------
    >>> # flight height in DATA.h5:/D2, 10 flight-height intervals
    >>> f_post = ig.integrate_rejection_em_height(
    ...     f_prior_h5, 'DATA.h5', id_height=2, Nbins=10,
    ...     forward_kwargs=dict(file_gex=file_gex, method='anemone',
    ...                         rescale_height=True),
    ...     backend='jax')

    >>> # one prior for all flight heights, flight heights given as an array
    >>> f_post = ig.integrate_rejection_em_height(
    ...     f_prior_h5, 'DATA.h5', height=alt_obs, Nbins=1,
    ...     forward_kwargs=dict(file_gex=file_gex, method='ga-aem'))
    """
    # Safety guard: if somehow called from a worker process, do nothing.
    if multiprocessing.current_process().name != 'MainProcess':
        return None

    import integrate as ig

    showInfo = kwargs.get('showInfo', 0)
    posterior_output_path = kwargs.get('post_dir', os.getcwd())

    # Number of soundings, from the EM data
    Ndp = ig.load_data(f_data_h5, id_arr=[id_em], showInfo=-1)['d_obs'][0].shape[0]

    # Flight height of all soundings: from an array, or from DATA.h5:/D{id_height}
    if height is not None:
        h_all = np.asarray(height, dtype=float).ravel()
        if len(h_all) != Ndp:
            raise ValueError('height has %d values, but %s has %d soundings'
                             % (len(h_all), f_data_h5, Ndp))
    elif id_height is not None:
        h_all = ig.load_data(f_data_h5, id_arr=[id_height], showInfo=-1)['d_obs'][0][:, 0].astype(float)
    else:
        raise ValueError('Give the flight height as id_height (data id in f_data_h5) or as height (array)')

    # Soundings to invert; soundings without a flight height are not inverted
    if len(ip_range) == 0:
        ip_range = np.arange(Ndp)
    ip_range = np.asarray(ip_range, dtype=int)
    i_nan = ~np.isfinite(h_all[ip_range])
    if np.any(i_nan):
        if showInfo > -1:
            print('integrate_rejection_em_height: %d soundings without flight height are not inverted'
                  % np.sum(i_nan))
        ip_range = ip_range[~i_nan]
    h_use = h_all[ip_range]

    # Prior size, and the model id of the flight height
    with h5py.File(f_prior_h5, 'r') as f_prior:
        N = f_prior['/M1'].shape[0]
        if im_height is None:
            im_height = sum(1 for key in f_prior.keys() if key[0] == 'M') + 1

    # Flight-height intervals
    if Nbins <= 1:
        edges, i_bin = em_height_bins(h_use, n_bins=1, dh_round=dh_round)
    else:
        edges, i_bin = em_height_bins(h_use, n_bins=Nbins, dh_max=dh_max, dh_round=dh_round,
                                      n_min_bin=n_min_bin)
    n_bin = len(edges) - 1
    ii_bin = [ip_range[i_bin == k] for k in range(n_bin)]
    k_use = [k for k in range(n_bin) if len(ii_bin[k]) > 0]

    if showInfo > 0:
        print('<--INTEGRATE_REJECTION_EM_HEIGHT-->')
        print('%d soundings, flight height %3.1f-%3.1f m, %d interval(s), N=%d, M%d = flight height'
              % (len(ip_range), h_use.min(), h_use.max(), n_bin, N, im_height))
        for k in range(n_bin):
            print('  Interval %2d: %6.1f-%6.1f m, %7d soundings'
                  % (k + 1, edges[k], edges[k + 1], len(ii_bin[k])))

        # Histogram of the flight heights (1 m bins), with the interval edges
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(h_use, bins=np.arange(np.floor(h_use.min()), h_use.max() + 1, 1), color='0.6')
        for e in edges:
            ax.axvline(e, color='C3', lw=0.8)
        ax.set_xlabel('Flight height [m]')
        ax.set_ylabel('Number of soundings')
        ax.set_title('%d flight-height interval(s) (red), %d soundings' % (n_bin, len(ip_range)))
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

    # File names
    f_prior_dir = os.path.dirname(f_prior_h5)
    f_prior_base = os.path.splitext(os.path.basename(f_prior_h5))[0]
    if len(f_post_h5) == 0:
        f_post_h5 = os.path.join(posterior_output_path, 'POST_%s_Nu%d_%s_EMh%d.h5'
                                 % (f_prior_base, N_use, _autoT_tag(autoT), n_bin))
    txt_bin = ['_h%05.1f-%05.1f' % (edges[k], edges[k + 1]) for k in range(n_bin)]
    if len(f_prior_data_base) == 0:
        f_prior_data_base = os.path.join(f_prior_dir, 'PRIOR_DATA_%s' % f_prior_base)
    f_prior_data_bin = ['%s%s.h5' % (f_prior_data_base, txt_bin[k]) for k in range(n_bin)]
    if len(k_use) == 1:
        f_post_bin = [f_post_h5] * n_bin
    else:
        f_post_bin = ['%s%s.h5' % (os.path.splitext(f_post_h5)[0], txt_bin[k]) for k in range(n_bin)]

    def has_prior_data(f_prior_data_h5):
        if not os.path.exists(f_prior_data_h5):
            return False
        keys = ['/D%d' % id_em, '/M%d' % im_height]
        if id_height is not None:
            keys.append('/D%d' % id_height)
        with h5py.File(f_prior_data_h5, 'r') as f:
            return all(key in f for key in keys)

    # Prior data and posterior of each interval
    for k in k_use:
        reuse = reuse_prior_data and has_prior_data(f_prior_data_bin[k])
        if showInfo > -1:
            print('integrate_rejection_em_height: interval %d/%d (%6.1f-%6.1f m): %d soundings, %s prior data'
                  % (k + 1, n_bin, edges[k], edges[k + 1], len(ii_bin[k]),
                     'existing' if reuse else 'computing'))

        if reuse:
            if showInfo > 0:
                print('  Using existing prior data file: %s' % f_prior_data_bin[k])
        else:
            if prior_data_fn is None and forward_kwargs is None:
                raise ValueError('Give forward_kwargs or prior_data_fn to compute the EM prior data')
            if showInfo > 0:
                print('  Computing prior data: %s' % f_prior_data_bin[k])
            ig.copy_prior(f_prior_h5, f_prior_data_bin[k])

            # Simulated flight height
            rng = np.random.default_rng(seed + k)
            if n_bin == 1:
                h_sim = rng.choice(h_use, N) + rng.normal(0, dh_std, N)
            else:
                h_sim = rng.uniform(edges[k] - dh_pad, edges[k + 1] + dh_pad, N)
            h_sim = np.clip(h_sim, height_min, None)
            ig.save_prior_model(f_prior_data_bin[k], h_sim, im=im_height, name='Tx_altitude',
                                unit='m', force_replace=True, showInfo=showInfo)

            # EM data D{id_em}, with the flight height in M{im_height}
            if prior_data_fn is not None:
                prior_data_fn(f_prior_data_bin[k])
            else:
                fk = {'showInfo': showInfo, 'force_replace': True}
                fk.update(forward_kwargs)
                fk.update(id=id_em, im_height=im_height, doMakePriorCopy=False,
                          f_prior_data_h5=f_prior_data_bin[k])
                ig.prior_data_em(f_prior_data_bin[k], **fk)

            # Flight-height data D{id_height}, the identity of M{im_height}
            if id_height is not None:
                ig.prior_data_identity(f_prior_data_bin[k], id=id_height, im=im_height,
                                       showInfo=showInfo)

        ig.integrate_rejection(f_prior_data_bin[k], f_data_h5,
                               f_post_h5=f_post_bin[k],
                               N_use=N_use,
                               id_use=id_use,
                               ip_range=ii_bin[k],
                               nr=nr,
                               autoT=autoT,
                               T_base=T_base,
                               Nchunks=Nchunks,
                               Ncpu=Ncpu,
                               parallel=parallel,
                               use_N_best=use_N_best,
                               T_N_above=T_N_above,
                               T_P_acc_level=T_P_acc_level,
                               progress_callback=progress_callback,
                               console_progress=console_progress,
                               backend=backend,
                               **kwargs)

    # Merge the posteriors of the intervals
    if len(k_use) > 1:
        f_post_h5, _ = ig.merge_posterior([f_post_bin[k] for k in k_use], f_data_h5,
                                          f_post_merged_h5=f_post_h5,
                                          ip_range_list=[ii_bin[k] for k in k_use],
                                          f_prior_merged_h5=f_prior_merged_h5,
                                          shared_prior=shared_prior,
                                          showInfo=showInfo)

    # Record the flight-height setup in the posterior
    with h5py.File(f_post_h5, 'a') as f_post:
        f_post.attrs['height_edges'] = np.array([[edges[k], edges[k + 1]] for k in k_use])
        f_post.attrs['im_height'] = im_height
        f_post.attrs['id_height'] = 0 if id_height is None else id_height
        f_post.attrs['id_em'] = id_em
        f_post.attrs['f5_prior_data_bin'] = [f_prior_data_bin[k] for k in k_use]
        f_post.attrs['f5_post_bin'] = [f_post_bin[k] for k in k_use]

    return f_post_h5


def _resolve_per_type(value, id_use, name, default=1):
    """
    Resolve a per-data-type option (``autoT`` or ``T_base``) to one value per data type.

    Parameters
    ----------
    value : scalar, list, tuple, ndarray or dict
        A scalar applies to all data types (legacy mode). A list/tuple/ndarray
        gives one value per entry of ``id_use`` (same order). A dict
        ``{data_id: value}`` sets the value of the listed data ids; the other
        data types get ``default``.
    id_use : list
        Data ids used in the inversion.
    name : str
        Name of the option, used in error messages.
    default : float, optional
        Value for data ids not given in a dict. Default is 1.

    Returns
    -------
    per_type : bool
        False if ``value`` is a scalar (legacy mode), else True.
    arr : ndarray of float, shape (len(id_use),)
        Value per data type.
    """
    Ndt = len(id_use)
    if isinstance(value, dict):
        ids = [int(i) for i in id_use]
        unknown = set(int(k) for k in value) - set(ids)
        if unknown:
            raise ValueError('%s: data id(s) %s not in id_use=%s' % (name, sorted(unknown), ids))
        arr = np.array([float(value.get(i, default)) for i in ids])
        return True, arr
    if np.ndim(value) == 0:
        return False, np.full(Ndt, float(value))
    arr = np.asarray(value, dtype=float).ravel()
    if arr.size != Ndt:
        raise ValueError('%s has %d values, but %d data types are used (id_use=%s)'
                         % (name, arr.size, Ndt, list(id_use)))
    return True, arr


def _resolve_temperature(autoT, T_base, id_use):
    """
    Resolve ``autoT`` and ``T_base`` to arrays with one value per data type.

    Returns
    -------
    per_type_T : bool
        True if either ``autoT`` or ``T_base`` is given per data type. Then
        each data type is tempered with its own temperature. If False, one
        temperature is used for the summed log-likelihood (legacy mode).
    autoT_arr : ndarray of float, shape (Ndt,)
    T_base_arr : ndarray of float, shape (Ndt,)
    """
    per_type_a, autoT_arr = _resolve_per_type(autoT, id_use, 'autoT', default=1)
    per_type_b, T_base_arr = _resolve_per_type(T_base, id_use, 'T_base', default=1)
    if np.any(~(T_base_arr > 0)):
        raise ValueError('T_base must be > 0, got %s' % T_base_arr)
    return (per_type_a or per_type_b), autoT_arr, T_base_arr


def _autoT_tag(autoT):
    """File name tag for autoT: 'aT1' for a scalar, 'aT1-0-0' for a list, 'aTd1-0' for a dict."""
    if isinstance(autoT, dict):
        return 'aTd' + '-'.join('%d' % int(autoT[k]) for k in sorted(autoT))
    if np.ndim(autoT) == 0:
        return 'aT%d' % int(autoT)
    return 'aT' + '-'.join('%d' % int(a) for a in np.ravel(autoT))


def _logmeanexp(L):
    """Numerically stable log(mean(exp(L))), ignoring NaN (the evidence)."""
    max_L = np.nanmax(L)
    return max_L + np.log(np.nansum(np.exp(L - max_L)) / L.size)


def _check_noise_models(noise_model, id_use):
    """Raise ValueError if a data type has no, or an unknown, noise model."""
    for id_, name in zip(id_use, noise_model):
        if name not in ('gaussian', 'multinomial'):
            raise ValueError(
                "Data type D%s has noise_model=%r, expected 'gaussian' or 'multinomial'. "
                "It is the attribute 'noise_model' of /D%s in the data file, as written by "
                "save_data_gaussian and save_data_multinomial." % (id_, name, id_))


def _drop_all_but_N_best(L_sum, L_types, use_N_best):
    """
    Set all but the ``use_N_best`` largest values of ``L_sum`` to -inf (zero likelihood).

    The same realizations are dropped from each array in ``L_types`` (entries may be
    None). Returns new arrays; the input is not changed.
    """
    N = L_sum.shape[0]
    if use_N_best <= 0 or use_N_best >= N:
        return L_sum, L_types
    # NaN counts as zero likelihood
    order = np.argpartition(np.where(np.isnan(L_sum), -np.inf, L_sum), N - use_N_best)
    drop = order[:N - use_N_best]

    def _drop(L):
        L = np.array(L)
        L[drop] = -np.inf
        return L

    return _drop(L_sum), [None if L is None else _drop(L) for L in L_types]


def _count_data(noise_model, d_obs, d_std=None, Cd=None):
    """
    Number of data used in the likelihood of one data type at one data point.

    Gaussian: channels with both an observation and a noise level (``d_std``, or the
    diagonal of the [Nd,Nd] covariance ``Cd``). Multinomial, ``d_obs`` (nclass, nm):
    observed features, not classes times features.
    """
    if noise_model == 'multinomial':
        return int(np.sum(~np.isnan(d_obs).any(axis=0)))
    used = ~np.isnan(d_obs)
    if Cd is not None:
        used &= ~np.isnan(np.diag(Cd))
    elif d_std is not None:
        used &= ~np.isnan(d_std)
    return int(np.sum(used))


def _combined_chi2(chi2_types, n_types):
    """
    Combined reduced chi-squared of all data types: sum_i chi2_i*n_i / sum_i n_i.

    Works on one data point (1-D input) or many (2-D input, data points in rows).
    Data types without data (n_i=0) or with NaN chi2 are left out. NaN if no
    data type has data.
    """
    chi2_types = np.asarray(chi2_types, dtype=float)
    n_types = np.asarray(n_types, dtype=float)
    ok = (n_types > 0) & np.isfinite(chi2_types)
    num = np.sum(np.where(ok, chi2_types * n_types, 0.0), axis=-1)
    den = np.sum(np.where(ok, n_types, 0.0), axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _temper_sample_stats(L_sum, L_types, active, n_per_type, lnc_per_type, L_types_normalized,
                         autoT_arr, T_base_arr, per_type_T, N_above, P_acc_lev, nr, use_N_best=0):
    """
    Annealing temperature, posterior sampling and statistics for one data point.

    Shared by the numpy backend and the CPU path of the JAX backend.

    Parameters
    ----------
    L_sum : ndarray, shape (N,)
        Summed (untempered) log-likelihood of all data types. Used for EV,
        and for T in legacy mode.
    L_types : sequence of length Ndt
        Log-likelihood (N,) per data type. Entries of inactive types are not
        used (may be None).
    active : array of bool, shape (Ndt,)
        True for the data types used at this data point.
    n_per_type : array, shape (Ndt,)
        Number of data used per data type (see _count_data).
    lnc_per_type : array, shape (Ndt,)
        Gaussian normalization constant per data type (0 if not normalized).
    L_types_normalized : bool
        True if ``L_types`` includes the normalization constant (it is then
        subtracted for CHI2), False if ``L_types`` is de-normalized (it is then
        added for EV).
    autoT_arr, T_base_arr : ndarray, shape (Ndt,)
        Temperature options per data type (see _resolve_temperature).
    per_type_T : bool
        If False (legacy), one temperature T is estimated from (autoT) or set
        for (T_base) ``L_sum``, and P_acc = exp((L_sum - max)/T). If True,
        T_i is estimated from (autoT[i]=1) or set to T_base[i] for each data
        type, and P_acc = exp(L_T - max(L_T)), with L_T = sum_i L_i/T_i.
    N_above, P_acc_lev : passed to logl_T_est.
    nr : int
        Number of posterior samples.
    use_N_best : int
        If > 0, only the realizations with the ``use_N_best`` largest ``L_sum`` are
        used; the likelihood of the others is set to zero.

    Returns
    -------
    i_use : ndarray (nr,)
        Index (0..N-1) of the posterior samples in the likelihood arrays.
    T : float
        Temperature (per-type mode: the largest T_i).
    T_types : ndarray (Ndt,)
        Temperature per data type (NaN for inactive types).
    EV : float
        Log-evidence of all data types (from the untempered ``L_sum``).
    EV_types : ndarray (Ndt,)
        Log-evidence of each data type alone (NaN for inactive types).
    CHI2_types : ndarray (Ndt,)
        Reduced chi-squared of the posterior samples per data type.
    """
    import integrate as ig

    Ndt = len(active)
    N = L_sum.shape[0]
    T_types = np.full(Ndt, np.nan)
    L_sum, L_types = _drop_all_but_N_best(L_sum, L_types, use_N_best)

    if per_type_T:
        L_T = np.zeros(N)
        for i in range(Ndt):
            if not active[i]:
                continue
            L_i = np.asarray(L_types[i], dtype=np.float64)
            if autoT_arr[i] == 1:
                T_i = ig.logl_T_est(L_i, N_above=N_above, P_acc_lev=P_acc_lev)
            else:
                T_i = float(T_base_arr[i])
            T_types[i] = T_i
            # T_i is inf only if no L_i is finite: then data type i is left out
            if np.isfinite(T_i):
                L_T += L_i / T_i
        T = np.nanmax(T_types) if np.any(~np.isnan(T_types)) else np.nan
        P_acc = np.exp(L_T - np.nanmax(L_T))
    else:
        if autoT_arr[0] == 1:
            T = ig.logl_T_est(L_sum, N_above=N_above, P_acc_lev=P_acc_lev)
        else:
            T = float(T_base_arr[0])
        T_types[np.asarray(active, dtype=bool)] = T
        P_acc = np.exp((1/T) * (L_sum - np.nanmax(L_sum)))
    P_acc[np.isnan(P_acc)] = 0

    # Draw nr samples with probability proportional to P_acc
    p_sum = np.sum(P_acc)
    i_use = None
    if p_sum > 0 and np.isfinite(p_sum):
        try:
            i_use = np.random.choice(N, nr, p=P_acc/p_sum)
        except ValueError:
            i_use = None
    if i_use is None:
        logger.warning('All acceptance probabilities are zero or NaN: using random prior samples')
        i_use = np.random.choice(N, nr)

    # Reduced chi-squared per data type: mean(-2*logL) / n_data of the posterior
    # samples. De-normalized so CHI2 is a pure misfit statistic (~1 for a good fit).
    CHI2_types = np.full(Ndt, np.nan)
    EV_types = np.full(Ndt, np.nan)
    for i in range(Ndt):
        if not active[i]:
            continue
        if n_per_type[i] > 0:
            if L_types_normalized:
                L_accepted = L_types[i][i_use] - lnc_per_type[i]
            else:
                L_accepted = L_types[i][i_use]
            CHI2_types[i] = np.nanmean(-2.0 * L_accepted) / n_per_type[i]
        EV_i = _logmeanexp(np.asarray(L_types[i], dtype=np.float64))
        EV_types[i] = EV_i if L_types_normalized else EV_i + lnc_per_type[i]

    EV = _logmeanexp(L_sum)

    return i_use, T, T_types, EV, EV_types, CHI2_types


def _prior_class_id(f_prior_h5, id_prior, nclass):
    """
    Class ids of the rows of multinomial observed data compared to /D{id_prior}.

    Row ``k`` of ``d_obs`` (nclass, nm) is the probability of class
    ``class_id[k]``. The ids must come from the definition of the classes, not
    from the classes that happen to occur in the prior data: if one class never
    occurs there, the remaining ones would be matched to the wrong rows.

    Uses the attribute ``/D{id_prior}.attrs['class_id']``. For files without it,
    ``class_id`` is taken from the discrete model (/M1, /M2, ...) that has
    ``nclass`` classes including all those in /D{id_prior}, and otherwise from
    the classes in /D{id_prior} if there are exactly ``nclass`` of them.

    Raises
    ------
    ValueError
        If ``class_id`` does not have ``nclass`` entries or cannot be determined.
    """
    key = '/D%d' % id_prior
    with h5py.File(f_prior_h5, 'r') as f:
        if 'class_id' in f[key].attrs:
            class_id = np.asarray(f[key].attrs['class_id']).flatten()
            if len(class_id) != nclass:
                raise ValueError(
                    "%s:%s has %d classes (class_id=%s), but the observed multinomial "
                    "data have %d" % (f_prior_h5, key, len(class_id), class_id, nclass))
            return class_id

        D = f[key][:]
        present = np.unique(D[~np.isnan(D)])
        candidates = set()
        for name in f.keys():
            if name[0] == 'M' and 'class_id' in f[name].attrs:
                c = np.asarray(f[name].attrs['class_id']).flatten()
                if len(c) == nclass and np.all(np.isin(present, c)):
                    candidates.add(tuple(c.tolist()))
    if len(candidates) == 1:
        return np.array(candidates.pop())
    if len(present) == nclass:
        return present
    raise ValueError(
        "Cannot match the %d classes of the observed multinomial data to %s:%s, which "
        "contains the classes %s. Set the attribute 'class_id' on %s (one id per row of "
        "d_obs), e.g. ig.save_prior_data(..., attrs={'class_id': class_id})."
        % (nclass, f_prior_h5, key, present, key))


def _multinomial_to_idx(D_i, DATA, i):
    """
    Convert the class ids in prior data ``D_i`` to row indices of ``DATA['d_obs'][i]``.

    Uses ``DATA['class_id'][i]``, as set by :func:`integrate_rejection`. Without it
    (``integrate_rejection_range`` called directly), the classes in ``D_i`` are used
    if there is one for each row of the observed data.

    Returns
    -------
    D_idx : numpy.ndarray
        Row indices, -1 for NaN and for classes not in ``class_id``.
    class_id : numpy.ndarray
        Class id of each row.
    """
    import integrate as ig

    class_id = DATA.get('class_id')
    class_id = None if class_id is None else class_id[i]
    D_idx, class_id, _ = ig.class_id_to_idx(D_i, class_id)
    nclass = DATA['d_obs'][i].shape[1]
    if len(class_id) != nclass:
        raise ValueError(
            "Multinomial data type %d has %d classes, but the prior data contain the "
            "classes %s. Set DATA['class_id'][%d] to the class id of each row of d_obs."
            % (i, nclass, class_id, i))
    return D_idx, class_id


def integrate_rejection_range(D,
                              DATA,
                              idx = [],
                              N_use=None, 
                              id_use=[], 
                              ip_range=[], 
                              nr=1000,
                              autoT=1,
                              T_base = 1,
                              T_N_above=10,
                              T_P_acc_level=0.2,
                              progress_callback=None,
                              return_per_type=False,
                              **kwargs):
    """
    Perform rejection sampling for a specific range of data points.
    
    This function implements the core rejection sampling algorithm for a subset of data points.
    It evaluates likelihood for each data point in the range and accepts/rejects prior samples
    based on temperature-controlled criteria. Used internally by integrate_rejection for
    both serial and parallel processing.
    
    Parameters
    ----------
    D : list
        List of forward modeled data arrays for each data type.
    DATA : dict
        Dictionary containing observed data including 'd_obs', 'd_std', and other data arrays.
    idx : list, optional
        Indices of prior samples to use. If empty, uses sequential indexing.
        Default is empty list.
    N_use : int, optional
        Maximum number of prior samples to evaluate.
        Default is None, which uses all.
    id_use : list, optional
        List of data identifiers to use for likelihood calculation.
        Default is [] which use all data types available.
    ip_range : list, optional
        Range of data point indices to process. If empty, processes all data points.
        Default is empty list.
    nr : int, optional
        Number of posterior samples to retain per data point.
        Default is 1000.
    autoT : int, list or dict, optional
        Automatic temperature estimation (1=enabled, 0=disabled). A scalar
        gives one temperature for the summed log-likelihood of all data types.
        A list (one value per data type in ``id_use``) or dict
        ``{data_id: 0/1}`` gives a temperature per data type, see
        :func:`integrate_rejection`. Default is 1.
    T_base : float, list or dict, optional
        Temperature used when autoT=0, as a scalar or per data type (list or
        dict). Default is 1.
    T_N_above : int, optional
        Number of top samples used by ``logl_T_est`` to estimate the annealing
        temperature. Passed as ``N_above`` to :func:`logl_T_est`.
        Default is 10.
    T_P_acc_level : float, optional
        Target acceptance probability level used by ``logl_T_est`` to estimate
        the annealing temperature. Passed as ``P_acc_lev`` to :func:`logl_T_est`.
        Default is 0.2.
    progress_callback : callable, optional
        Optional callback function for progress updates, called as
        ``progress_callback(current, total, info_dict)`` with 'phase' and 'status' in
        ``info_dict``. Errors it raises are ignored. Default is None (no callbacks).
    return_per_type : bool, optional
        If True, a dict with per-data-type results is returned as a 9th
        element: 'T_types' (nump, Ndt) temperature per data type, 'EV_types'
        (nump, Ndt) log-evidence of each data type alone and 'CHI2_comb'
        (nump,) combined reduced chi-squared. Default is False (8 elements,
        as before).
    **kwargs : dict
        Additional arguments including showInfo, use_N_best, and
        normalize_likelihood (bool, default True; use the full normalized
        Gaussian log-pdf. Inert for P_acc/T; CHI2 is de-normalized back out;
        EV becomes a properly comparable evidence across data points/hypotheses).
    
    Returns
    -------
    i_use_all : ndarray, shape (nump, nr)
        Indices of accepted posterior samples for each data point.
    T_all : ndarray, shape (nump,)
        Temperature values used for each data point.
    EV_all : ndarray, shape (nump,)
        Evidence values for each data point.
    EV_post_all : ndarray, shape (nump,)
        Not computed at present: NaN.
    EV_post_all_mean : ndarray, shape (nump,)
        Not computed at present: NaN.
    CHI2_all : ndarray, shape (nump, Ndt)
        Reduced chi-squared per data type for each data point.
    N_UNIQUE_all : ndarray, shape (nump,)
        Number of unique samples for each data point.
    ip_range : ndarray
        Range of data point indices that were processed.
    per_type : dict
        Only if ``return_per_type=True``, see above.

    Notes
    -----
    This function is the computational core of the rejection sampling algorithm.
    It handles temperature annealing and likelihood evaluation for efficient sampling.
    
    The algorithm evaluates the likelihood of observed data given forward modeled data
    for each prior sample, then uses temperature-controlled acceptance criteria to
    select posterior samples that are consistent with observations.
    """
    
    import integrate as ig

    # get optional arguments
    use_N_best = kwargs.get('use_N_best', 0)
    showInfo = kwargs.get('showInfo', 0)
    console_progress = kwargs.get('console_progress', True)
    if (showInfo<0):
        disableTqdm=True
    else:
        disableTqdm=not console_progress
    
    # If True, Gaussian likelihoods include the full normalization constant
    # (-0.5*(n*log(2*pi) + log|Cov|)). This is inert for P_acc/T (a constant
    # shift cancels in L - max(L)), but makes EV a properly comparable
    # evidence across data points/hypotheses with differing noise or valid
    # channel counts. CHI2 is de-normalized back out below so it stays a
    # pure misfit statistic.
    normalize_likelihood = kwargs.get('normalize_likelihood', True)

    # Floating point precision of the likelihood computation. The prior data D
    # is stored as float32, so casting the observed data to dtype sets the
    # precision of D - d_obs. 'float32' is ~1.7x faster; temperature, sampling
    # and EV below are always done in float64.
    dtype = np.dtype(kwargs.get('dtype', 'float64'))


    # Get number of data points
    Ndp = DATA['d_obs'][0].shape[0]
    # if ip_range is empty then use all data points
    if len(ip_range)==0:
        ip_range = np.arange(Ndp)

    nump=len(ip_range)
        
    # Get number of data types used - needed for array initialization
    if len(id_use)==0:
        # Get nmumber of data points from
        Ndt=len(DATA['d_obs'])
        id_use = DATA.get('id_arr', np.arange(1, Ndt+1))
    Ndt = len(id_use)

    # Temperature per data type (per_type_T) or for the summed likelihood (legacy)
    per_type_T, autoT_arr, T_base_arr = _resolve_temperature(autoT, T_base, id_use)

    i_use_all = np.zeros((nump, nr), dtype=np.int32)
    T_all = np.zeros(nump)*np.nan
    EV_all = np.zeros(nump)*np.nan
    EV_post_all = np.zeros(nump)*np.nan
    EV_post_all_mean = np.zeros(nump)*np.nan
    CHI2_all = np.zeros((nump, Ndt))*np.nan
    N_UNIQUE_all = np.zeros(nump)*np.nan
    T_types_all = np.zeros((nump, Ndt))*np.nan
    EV_types_all = np.zeros((nump, Ndt))*np.nan
    CHI2_comb_all = np.zeros(nump)*np.nan
    
    
    # Get the lookup sample size
    N = D[0].shape[0]
    if not N_use or N_use > N:
        N_use = N
    if N_use < N:
        D = [D_i[:N_use] for D_i in D]

    # Index in the prior of each row of D
    idx = np.arange(N_use) if len(idx)==0 else np.asarray(idx)
    
    noise_model = DATA['noise_model']
    _check_noise_models(noise_model, id_use)
    i_use_data = DATA['i_use']
    
    if showInfo>1:
        print('Number of data points to invert: %d' % nump)
        print('Number of data type(s) used, Ndt=%d' % Ndt)
        print('Noise model(s):', noise_model)
        
    # Convert the class ids of multinomial prior data to row indices of d_obs
    # (much faster than converting for every data point). The list is copied, so
    # that the caller's D is not changed.
    class_is_idx = True
    D = list(D)
    class_id_list = []
    for i in range(Ndt):
        if noise_model[i] == 'multinomial':
            D[i], class_id = _multinomial_to_idx(D[i], DATA, i)
            class_id_list.append(class_id)
        else:
            class_id_list.append([])

    if showInfo>2:
        print('class_id_list',class_id_list)
        print('len(class_id_list)',len(class_id_list))

    #print(ip_range)
    # Throttle callback to ~100 updates so it does not dominate runtime
    progress_step = max(1, nump // 100)
    #tqdm(range(nd), mininterval=1, disable=disableTqdm, desc='gatdaem1d', leave=False):
    for j in tqdm(range(len(ip_range)), disable=disableTqdm, desc='Rejection Sampling', leave=False):
        if progress_callback and ((j + 1) % progress_step == 0 or j + 1 == nump):
            try:
                progress_callback(j + 1, nump,
                                  {'phase': 'sampling',
                                   'status': 'Rejection sampling (%d/%d data points)' % (j + 1, nump)})
            except Exception:
                pass
        ip = ip_range[j] # This is the index of the data point to invert
  
        t=[]
        N = D[0].shape[0]
        # Get number of data types used - needed for array initialization
        NDsets = len(id_use)
        L = np.zeros((NDsets, N), dtype=dtype)

        if showInfo>3:
            print('Ndt=%d, ip=%d/%d, N=%d' % (Ndt, ip, nump, N))

        # Loop over the number of data types Ndt
        n_data_per_type = np.zeros(Ndt)  # Track data count per data type
        log_norm_const_per_type = np.zeros(Ndt)  # Gaussian normalization constant used per data type (0 unless normalize_likelihood)
        active = np.zeros(Ndt, dtype=bool)  # data types used at this data point

        for i in range(Ndt):
            use_data_point = i_use_data[i][ip]
            #print(j)
            #print(ip)
            #print('..')
            #print('i=%g, j=%g, ip=%g' % (i,j,ip))
            #print(use_data_point)
            #use_data_point = 1 # FORCE USE OF DATA POINT
            #use_data_point = 0 # FORCE NOT TO USE DATA POINT
            if showInfo>3:    
                print("-i=%d, Using data type %d" % (i,Ndt))
                print("len(D)",len(D))
                
            if (use_data_point==1):
                #if i_use_data[i]==1:
                #    print('Using data %d' % i)
                #
                if showInfo>3:    
                    print('j=%4d Using data %d --> %d' % (j,i,use_data_point))

                # ONLY PERFORM CALUCATION IF I_USE_DATA = 1.. UPDATE LOAD_DATA, TO ALWAY PROVIDE I_USE 
                # Select the proper data types. It is give, the integer in 'D1/', 'D2/' etc, so we need to subtract 1
                # as D1 is the first data types D[0]
                
                i_prior = i 
                
                t0=time.time()
                #id = id_use[i_prior]
                if noise_model[i]=='gaussian':
                    d_obs = DATA['d_obs'][i][ip].astype(dtype, copy=False)
                    Cd = d_std = None

                    if DATA['Cd'][i] is not None:
                        # if Cd is 3 dimensional, take the slice for this data point
                        if len(DATA['Cd'][i].shape) == 3:
                            Cd = DATA['Cd'][i][ip]
                        else:
                            Cd = DATA['Cd'][i][:]

                        L_single, log_norm_const_per_type[i] = likelihood_gaussian_full(
                            D[i_prior], d_obs, Cd,
                            normalize=normalize_likelihood, return_norm_const=True)

                    elif DATA['d_std'][i] is not None:
                        d_std = DATA['d_std'][i][ip].astype(dtype, copy=False)
                        #print(d_obs)
                        #print(d_std)
                        #print(D[i_prior][0])
                        L_single, log_norm_const_per_type[i] = likelihood_gaussian_diagonal(
                            D[i_prior], d_obs, d_std,
                            normalize=normalize_likelihood, return_norm_const=True)
                        #print(L_single[0:3])
                    else:
                        raise ValueError('Gaussian data type %d has neither d_std or Cd' % i)

                    n_data_per_type[i] = _count_data('gaussian', d_obs, d_std, Cd)
                    L[i] = L_single
                    active[i] = True
                    t.append(time.time()-t0)
                elif noise_model[i]=='multinomial':
                    d_obs = DATA['d_obs'][i][ip].astype(dtype, copy=False)
                    n_data_per_type[i] = _count_data('multinomial', d_obs)

                    if showInfo>3:
                        print(D[i])
                    
                    class_id = class_id_list[i]
                    #print(class_id)
                    useMultiNomal = True
                    if useMultiNomal:
                        
                        L_single = likelihood_multinomial(D[i_prior],d_obs, np.array(class_id), class_is_idx=class_is_idx)
                        #print(L_single[0])
                    L[i] = L_single
                    active[i] = True
                    t.append(time.time()-t0)

            else:
                L[i] = np.zeros(N)
                    
        # Now we have all the likelihoods for all data types, L of shape (Ndt, N).
        # Sum them (untempered) for EV and, in legacy mode, for the temperature.
        L_single = L
        if Ndt>1:
            L = np.sum(L_single, axis=0)
        # Temperature, acceptance probabilities, sampling and EV in float64
        # (one length-N vector, cheap). L_single keeps dtype, used for CHI2.
        L = L.astype(np.float64, copy=False).reshape(-1)

        # Annealing temperature (autoT=1: estimated, else T=T_base; T_base=1 is
        # no annealing), either one T for the summed likelihood (legacy) or one
        # T per data type (per_type_T), posterior sampling, EV and CHI2.
        t0=time.time()
        i_use, T, T_types, EV, EV_types, CHI2_current = _temper_sample_stats(
            L, L_single, active, n_data_per_type, log_norm_const_per_type, True,
            autoT_arr, T_base_arr, per_type_T, T_N_above, T_P_acc_level, nr, use_N_best)

        # from row of D to index in the prior
        i_use = idx[i_use]

        t.append(time.time()-t0)

        # BUG !!!
        # Compute log-'posterior evidence' - mean posterior log-likelihood
        EV_post = np.nan # np.nanmean(exp_logL)
        #EV_post = maxlogL + np.log(np.nansum(exp_logL[i_use])/len(L[i_use]))
        
        # Compute normalized posterior evidence per data point
        if np.sum(n_data_per_type) > 0:
            EV_post_mean = EV_post / np.sum(n_data_per_type)
        else:
            EV_post_mean = np.nan

        i_use_all[j] = i_use
        T_all[j] = T
        EV_all[j] = EV
        EV_post_all[j] = EV_post
        EV_post_all_mean[j] = EV_post_mean
        CHI2_all[j, :] = CHI2_current
        T_types_all[j, :] = T_types
        EV_types_all[j, :] = EV_types
        CHI2_comb_all[j] = _combined_chi2(CHI2_current, n_data_per_type)
        # find the number of unique indexes
        N_UNIQUE_all[j] = len(np.unique(i_use))

        if showInfo>2:
            for i in range(len(t)):
                if i<Ndt:
                    print(' Time id%d: %f - %s' % (i,t[i],noise_model[i]))
                else:
                    print(' Time id%d, sampling: %f' % (i,t[i]))
            print('Time total: %f' % np.sum(t))

    if return_per_type:
        per_type = {'T_types': T_types_all, 'EV_types': EV_types_all, 'CHI2_comb': CHI2_comb_all}
        return i_use_all, T_all, EV_all, EV_post_all, EV_post_all_mean, CHI2_all, N_UNIQUE_all, ip_range, per_type
    return i_use_all, T_all, EV_all, EV_post_all, EV_post_all_mean, CHI2_all, N_UNIQUE_all, ip_range



def integrate_posterior_main(ip_chunks, D, DATA, idx, N_use, id_use, autoT, T_base, nr, Ncpu, use_N_best, T_N_above=10, T_P_acc_level=0.2, normalize_likelihood=True, dtype=np.float64, progress_callback=None, showInfo=0, console_progress=True):
    """
    Coordinate parallel processing of posterior sampling across multiple chunks.
    
    This function manages the parallel execution of rejection sampling by distributing
    data point chunks across multiple CPU cores. It handles shared memory management
    for efficient data transfer between processes and aggregates results from all chunks.
    
    Parameters
    ----------
    ip_chunks : list
        List of data point index chunks for parallel processing.
    D : list
        List of forward modeled data arrays shared across processes.
    DATA : dict
        Dictionary containing observed data structures.
    idx : list
        Indices of prior samples to use for inversion.
    N_use : int
        Maximum number of prior samples per chunk.
    id_use : list
        List of data identifiers for likelihood calculation.
    autoT : int, list or dict
        Automatic temperature estimation flag (scalar or per data type).
    T_base : float, list or dict
        Base temperature for rejection sampling (scalar or per data type).
    nr : int
        Number of posterior samples to retain per data point.
    Ncpu : int
        Number of CPU cores to use for parallel processing.
    use_N_best : int
        Flag to use only the N best-fitting samples.
    T_N_above : int, optional
        Passed through to ``integrate_rejection_range`` / ``logl_T_est``. Default is 10.
    T_P_acc_level : float, optional
        Passed through to ``integrate_rejection_range`` / ``logl_T_est``. Default is 0.2.
    progress_callback : callable, optional
        Called in the main process, after each finished chunk, see ``integrate_rejection``.
    showInfo : int, optional
        Level of verbosity. Only the first chunk prints. Default is 0.
    console_progress : bool, optional
        Show the progress bar of the first chunk; all chunks are about equally large.
        Default is True.

    Returns
    -------
    i_use_all : ndarray, shape (Ndp, nr)
        Indices of accepted posterior samples for all data points.
    T_all : ndarray, shape (Ndp,)
        Temperature values used for all data points.
    EV_all : ndarray, shape (Ndp,)
        Evidence values for all data points.
    EV_post_all : ndarray, shape (Ndp,)
        Posterior evidence values for all data points.
    EV_post_all_mean : ndarray, shape (Ndp,)
    CHI2_all : ndarray, shape (Ndp, Ndt)
        Reduced chi-squared per data type.
    N_UNIQUE_all : ndarray, shape (Ndp,)
        Number of unique samples for all data points.
    per_type : dict
        'T_types' and 'EV_types' (Ndp, Ndt) and 'CHI2_comb' (Ndp,), see
        ``integrate_rejection_range(return_per_type=True)``.

    Notes
    -----
    This function uses shared memory to minimize data copying overhead during parallel processing.
    Shared memory is automatically cleaned up after processing completion.
    
    The function creates a process pool with the specified number of CPUs and distributes
    the work chunks across them. Each worker process operates on a subset of data points
    and returns its results, which are then aggregated by the main process.
    """
    #import integrate as ig
    import multiprocessing
    import os

    #shared_memory_refs = create_shared_memory(D)
    shared_memory_refs, shm_objects = create_shared_memory(D)
    #reconstructed_arrays = reconstruct_shared_arrays(shared_memory_refs)

    # Use spawn on Windows and macOS (required for correctness);
    # fork on Linux for performance
    if os.name == 'nt' or (os.name == 'posix' and os.uname().sysname == 'Darwin'):
        ctx = multiprocessing.get_context('spawn')
    else:
        ctx = multiprocessing.get_context('fork')

    # Prevent spawned workers from re-executing the user's __main__ script.
    # See prior_data_gaaem for a full explanation of this mechanism.
    import sys
    import types as _types
    _main_module = sys.modules.get('__main__')
    _spec_patched = _main_module is not None and getattr(_main_module, '__spec__', None) is None
    if _spec_patched:
        _main_module.__spec__ = _types.SimpleNamespace(name='__main__')

    # An empty ip_range means 'all data points' in integrate_rejection_range
    ip_chunks = [c for c in ip_chunks if len(c) > 0]

    # One random stream per chunk. Without it, forked workers all start from the same
    # copy of the parent's random state, so the chunks would draw the same numbers.
    # Derived from np.random, so a seed set by the user gives reproducible results.
    seed_sequence = np.random.SeedSequence(np.random.randint(0, 2**31 - 1, size=4).tolist())
    seeds = [child.generate_state(4) for child in seed_sequence.spawn(len(ip_chunks))]

    try:
        with ctx.Pool(Ncpu) as p:
            # New implementation with shared memory
            chunk_args = [(i, ip_chunks, DATA, idx,  N_use, id_use, shared_memory_refs, autoT, T_base, nr, use_N_best, T_N_above, T_P_acc_level, normalize_likelihood, dtype, seeds[i], showInfo, console_progress) for i in range(len(ip_chunks))]
            if progress_callback is None:
                results = p.map(integrate_posterior_chunk, chunk_args)
            else:
                # imap_unordered yields per finished chunk, enabling live
                # progress. Result order does not matter: each result carries
                # its own ip_range used for aggregation below.
                results = []
                total_dp = sum(len(c) for c in ip_chunks)
                done_dp = 0
                for res in p.imap_unordered(integrate_posterior_chunk, chunk_args):
                    results.append(res)
                    done_dp += len(res[7])  # element 7 is the chunk's ip_range
                    progress_callback(done_dp, total_dp,
                                      {'phase': 'sampling',
                                       'status': 'Rejection sampling (%d/%d data points)' % (done_dp, total_dp)})
            # Old implementation where D was copied to each process
            #results = p.map(integrate_posterior_chunk, [(i, ip_chunks, D, DATA, idx,  N_use, id_use, shared_memory_refs, autoT, T_base, nr, use_N_best) for i in range(len(ip_chunks))])
    finally:
        # Always clean up shared memory
        if shm_objects:
            cleanup_shared_memory(shm_objects)
        if _spec_patched:
            _main_module.__spec__ = None

    # Cleanup shared memory
    #cleanup_shared_memory(shared_memory_refs)
    cleanup_shared_memory(shm_objects)
    

    # Get sample size N from f_prior_h5
    N=D[0].shape[0]
    
    # Get number of data points from, f_data_h5
    Ndp = DATA['d_obs'][0].shape[0]
    
    # Get number of data types
    Ndt = len(id_use)

    i_use_all = np.random.randint(0, N, (Ndp, nr))
    T_all = np.zeros(Ndp)*np.nan
    EV_all = np.zeros(Ndp)*np.nan
    EV_post_all = np.zeros(Ndp)*np.nan
    EV_post_all_mean = np.zeros(Ndp)*np.nan
    CHI2_all = np.zeros((Ndp, Ndt))*np.nan
    N_UNIQUE_all = np.zeros(Ndp)*np.nan
    T_types_all = np.zeros((Ndp, Ndt))*np.nan
    EV_types_all = np.zeros((Ndp, Ndt))*np.nan
    CHI2_comb_all = np.zeros(Ndp)*np.nan

    for (i_use, T, EV, EV_post, EV_post_mean, CHI2, N_UNIQUE, ip_range, per_type) in results:
        ip = np.asarray(ip_range, dtype=np.int64)
        i_use_all[ip] = i_use
        T_all[ip] = T
        EV_all[ip] = EV
        EV_post_all[ip] = EV_post
        EV_post_all_mean[ip] = EV_post_mean
        CHI2_all[ip, :] = CHI2
        N_UNIQUE_all[ip] = N_UNIQUE
        T_types_all[ip, :] = per_type['T_types']
        EV_types_all[ip, :] = per_type['EV_types']
        CHI2_comb_all[ip] = per_type['CHI2_comb']

    per_type_all = {'T_types': T_types_all, 'EV_types': EV_types_all, 'CHI2_comb': CHI2_comb_all}
    return i_use_all, T_all, EV_all, EV_post_all, EV_post_all_mean, CHI2_all, N_UNIQUE_all, per_type_all



def integrate_posterior_chunk(args):
    """
    Process a single chunk of data points for parallel rejection sampling.
    
    This function is called by each worker process in the parallel processing pool.
    It reconstructs shared data arrays, processes the assigned chunk of data points
    using rejection sampling, and returns results for aggregation by the main process.
    
    Parameters
    ----------
    args : tuple
        Packed arguments: (i_chunk, ip_chunks, DATA, idx, N_use, id_use,
        shared_memory_refs, autoT, T_base, nr, use_N_best, T_N_above, T_P_acc_level,
        normalize_likelihood, dtype, seed, showInfo, console_progress). See ``integrate_rejection_range`` for
        descriptions of individual fields. ``seed`` is the seed of ``np.random``
        for this chunk.

    Returns
    -------
    tuple
        The 9-tuple of ``integrate_rejection_range(..., return_per_type=True)``
        for the chunk: (i_use, T, EV, EV_post, EV_post_mean, CHI2, N_UNIQUE,
        ip_range, per_type).
    
    Notes
    -----
    This function runs in a separate process and communicates with the main process
    through shared memory for data arrays and return values through the process pool.
    
    The function first reconstructs the shared data arrays from memory references,
    then calls integrate_rejection_range to perform the actual rejection sampling
    on the assigned chunk of data points.
    """
    #import integrate as ig
    
    # New implementation with shared memory
    i_chunk, ip_chunks, DATA, idx, N_use, id_use, shared_memory_refs, autoT, T_base, nr, use_N_best, T_N_above, T_P_acc_level, normalize_likelihood, dtype, seed, showInfo, console_progress = args
    if i_chunk > 0:
        # one progress bar and one set of messages, not one per worker
        showInfo, console_progress = min(showInfo, 0), False
    np.random.seed(seed)
    # Old implementation where D was copied to each process
    #i_chunk, ip_chunks, D, DATA, idx, N_use, id_use, shared_memory_refs, autoT, T_base, nr, use_N_best = args
    #D=reconstruct_shared_arrays(shared_memory_refs)
    
    # Reconstruct shared arrays without copying - returns tuple (arrays, shm_objects)
    D, worker_shm_objects = reconstruct_shared_arrays(shared_memory_refs)

    try:
        # Perhaps truncat according to N_use
        #for i in len(D)
        #    D[i] = D[i][:N_use]

        ip_range = ip_chunks[i_chunk]

        #print(f'Chunk {i_chunk+1}/{len(ip_chunks)}, ndp={len(ip_range)}')

        # Limit BLAS to one thread per worker: Ncpu workers each spawning a
        # full multithreaded BLAS pool oversubscribe the cores, making the
        # parallel run slower than the serial one (~7x speedup measured).
        with threadpool_limits(limits=1):
            # 9-tuple: (..., N_UNIQUE, ip_range, per_type)
            return integrate_rejection_range(
                D,
                DATA,
                idx,
                N_use=N_use,
                id_use=id_use,
                ip_range=ip_range,
                autoT=autoT,
                T_base=T_base,
                nr=nr,
                use_N_best=use_N_best,
                T_N_above=T_N_above,
                T_P_acc_level=T_P_acc_level,
                normalize_likelihood=normalize_likelihood,
                dtype=dtype,
                return_per_type=True,
                showInfo=showInfo,
                console_progress=console_progress,
            )
    
    finally:
        # Clean up worker's shared memory references
        for shm in worker_shm_objects:
            try:
                shm.close()
            except Exception as e:
                logger.debug(f"Error closing shared memory in worker: {e}")


def select_subset_for_inversion(dd, N_app):
    """
    Select a subset of indices for inversion based on the sum of squared residuals.

    This function calculates the sum of squared values along the specified axis
    for each row in the input array `dd`. It then selects the indices of the 
    `N_app` smallest sums for fastest performance.

    Parameters
    ----------
    dd : numpy.ndarray
        A 2D array (n_samples, n_data) of residuals, divided by the noise standard
        deviation if the data have different noise levels.
    N_app : int
        The number of indices to select based on the smallest sums. All are
        selected if it is n_samples or more.

    Returns
    -------
    idx : numpy.ndarray
        An array of indices corresponding to the `N_app` smallest L2 norms.

    Notes
    -----
    This function uses squared residuals (L2 norm) for optimal performance,
    avoiding expensive absolute value operations. Uses `np.argpartition` 
    for efficient selection of the smallest sums.
    """
    N = dd.shape[0]
    if N_app >= N:
        return np.arange(N)
    norms = np.sum(dd**2, axis=1)
    idx = np.argpartition(norms, N_app)[:N_app]
    return idx


def likelihood_gaussian_diagonal(D, d_obs, d_std, N_app=0, normalize=False,
                                  log_norm_const=None, return_norm_const=False):
    """
    Compute the Gaussian likelihood for a diagonal covariance matrix.

    This function calculates the likelihood of observed data given a set of predicted data
    and standard deviations, assuming a Gaussian distribution with a diagonal covariance matrix.

    Parameters
    ----------
    D : ndarray, shape (n_samples, n_features)
        Predicted data array containing forward model predictions.
    d_obs : ndarray, shape (n_features,)
        Observed data array containing measured values.
    d_std : ndarray, shape (n_features)
        Standard deviation array containing measurement uncertainties.
    N_app : int, optional
        Keep only the ``N_app`` samples (rows of D) with the largest likelihood.
        If 0 (default), all samples are kept.
    normalize : bool, optional
        If True, include the Gaussian normalization constant
        -0.5*sum(log(2*pi*d_std**2)) in the returned log-likelihood, giving
        the full (normalized) Gaussian log-pdf instead of just the quadratic
        form. Default is False (preserves prior behavior).
    log_norm_const : float, optional
        Precomputed normalization constant to use instead of recomputing it
        from d_std. Only used when normalize=True. Default is None.
    return_norm_const : bool, optional
        If True, return (L, log_norm_const) instead of just L. Default is False.

    Returns
    -------
    ndarray, shape (n_samples,)
        Log-likelihood values for each sample, computed as:
        L[i] = -0.5 * sum((D[i] - d_obs)**2 / d_std**2)
        plus the normalization constant when normalize=True.

    Notes
    -----
    The function assumes independent Gaussian errors with diagonal covariance matrix.
    The log-likelihood is computed using vectorized operations for efficiency.

    When N_app > 0, all but the N_app samples with the largest likelihood are
    assigned a very low log-likelihood (-1e15).

    This implementation is already well-optimized. Micro-optimizations like pre-computing
    inverse variance do not improve performance with modern NumPy.
    """

    # Missing observations (NaN in d_obs or d_std) are ignored. NaN in the
    # prior data D, where the observation exists, means an infinitely poor
    # fit: L = 0, i.e. logL = -inf (issue #47).
    ok = ~np.isnan(d_obs) & ~np.isnan(d_std)

    if normalize:
        if log_norm_const is None:
            # Only the observed channels: the likelihood of data with missing
            # channels is the marginal over the valid channels (as in
            # likelihood_gaussian_full). float64: d_std**2 of tiny EM noise
            # can underflow in float32.
            d_std64 = np.asarray(d_std, dtype=np.float64)[ok]
            log_norm_const = -0.5 * np.sum(np.log(2*np.pi*d_std64**2))
    else:
        log_norm_const = 0.0

    if ok.all():
        dd, s = D - d_obs, d_std
    else:
        # not an in-place subtraction: D[:, ok] has D's dtype (float32 on
        # disk) and would force float32 regardless of d_obs's dtype
        dd, s = D[:, ok] - d_obs[ok], d_std[ok]

    # Vectorized computation, in place on the (fresh) residual array
    dd /= s
    if N_app > 0:
        # select on the weighted residual, i.e. on the likelihood
        idx = select_subset_for_inversion(dd, N_app)
        dd = dd[idx]
    np.square(dd, out=dd)
    L = -0.5 * dd.sum(axis=1) + log_norm_const
    L[np.isnan(L)] = -np.inf
    if N_app > 0:
        L_small = L
        L = np.ones(D.shape[0])*-1e+15
        L[idx] = L_small

    if return_norm_const:
        return L, log_norm_const
    return L


def likelihood_gaussian_diagonal_old(D, d_obs, d_std, N_app=0):
    """
    Compute the Gaussian likelihood for a diagonal covariance matrix (original version).

    This is the original implementation kept for reference and backwards compatibility.
    For better performance, use likelihood_gaussian_diagonal() instead.

    Parameters
    ----------
    D : ndarray, shape (n_samples, n_features)
        Predicted data array containing forward model predictions.
    d_obs : ndarray, shape (n_features,)
        Observed data array containing measured values.
    d_std : ndarray, shape (n_features,)
        Standard deviation array containing measurement uncertainties.
    N_app : int, optional
        Number of data points to use for approximation. If 0, uses all data.
        Default is 0.

    Returns
    -------
    ndarray, shape (n_samples,)
        Log-likelihood values for each sample, computed as:
        L[i] = -0.5 * sum((D[i] - d_obs)**2 / d_std**2)

    Notes
    -----
    This is the original implementation. It has been replaced by an optimized
    version that is ~15-25% faster. This function is kept for reference and validation.
    """

    # Compute the likelihood
    dd = D - d_obs

    if N_app > 0:
       L = np.ones(D.shape[0])*-1e+15
       idx = select_subset_for_inversion(dd, N_app)
       L_small = likelihood_gaussian_diagonal_old(D[idx], d_obs, d_std,0)
       L[idx]=L_small

    else:
        # Explicit broadcasting
        L = -0.5 * np.nansum((dd / d_std)**2, axis=1)

    return L

_log_det_cache = {}


def _cached_slogdet(Cd_sub):
    """
    Return log|Cd_sub|, memoized by content so repeated calls with the same
    (typically re-sliced but byte-identical) covariance matrix skip the
    O(n^3) slogdet recomputation.
    """
    key = (Cd_sub.shape, Cd_sub.dtype.str, Cd_sub.tobytes())
    if key not in _log_det_cache:
        if len(_log_det_cache) > 64:
            _log_det_cache.clear()
        _log_det_cache[key] = np.linalg.slogdet(Cd_sub)[1]
    return _log_det_cache[key]


def likelihood_gaussian_full(D, d_obs, Cd, N_app=0, checkNaN=True, useVectorized=True,
                              normalize=False, log_det_Cd=None, return_norm_const=False):
    """
    Calculate the Gaussian likelihood with full covariance matrix.

    This function computes likelihood values for model predictions given observed data
    and a full covariance matrix, handling NaN values appropriately.

    Parameters
    ----------
    D : ndarray, shape (n_samples, n_features)
        Model predictions containing forward model results.
    d_obs : ndarray, shape (n_features,)
        Observed data containing measured values.
    Cd : ndarray, shape (n_features, n_features)
        Full covariance matrix of observed data uncertainties.
    N_app : int, optional
        Keep only the ``N_app`` samples (rows of D) with the largest likelihood.
        If 0 (default), all samples are kept.
    checkNaN : bool, optional
        If True, channels with NaN in d_obs or on the diagonal of Cd are left
        out. Default is True.
    useVectorized : bool, optional
        If True, uses vectorized computation for better performance.
        Default is True.
    normalize : bool, optional
        If True, include the Gaussian normalization constant
        -0.5*(n*log(2*pi) + log|Cd|) in the returned log-likelihood, giving
        the full (normalized) Gaussian log-pdf instead of just the quadratic
        form. The log-determinant is memoized (see _cached_slogdet) so it is
        only recomputed when the covariance (or the valid-channel subset)
        actually changes. Default is False (preserves prior behavior).
    log_det_Cd : float, optional
        Precomputed log|Cd| (of the same valid-channel subset used internally)
        to use instead of recomputing/looking it up. Only used when
        normalize=True. Default is None.
    return_norm_const : bool, optional
        If True, return (L, log_norm_const) instead of just L. Default is False.

    Returns
    -------
    ndarray, shape (n_samples,)
        Log-likelihood values for each sample, computed as:
        L[i] = -0.5 * (D[i] - d_obs)^T * Cd^(-1) * (D[i] - d_obs)
        plus the normalization constant when normalize=True.

    Notes
    -----
    The function handles full covariance matrices accounting for correlated errors.
    When checkNaN=True, only non-NaN data points are used in the likelihood calculation.

    The vectorized implementation uses einsum for efficient matrix operations.
    When N_app > 0, all but the N_app samples with the largest likelihood are
    assigned a very low log-likelihood (-1e15).
    """

    if checkNaN:
        # Use the channels with an observation and a variance. A channel with NaN in
        # its whole row and column of Cd is missing; the others are still used.
        # NaN in D (where d_obs exists) is NOT removed here; such realizations
        # get logL = -inf below (issue #47).
        ind = np.where(~np.isnan(d_obs) & ~np.isnan(np.diag(Cd)))[0]
        dd = D[:,ind] - d_obs[ind]
        Cd_sub = Cd[np.ix_(ind, ind)]
        if np.isnan(Cd_sub).any():
            raise ValueError("Cd has NaN covariances between channels that have a variance. "
                             "Set the diagonal to NaN for the channels that should not be used.")
        iCd = np.linalg.inv(Cd_sub)
    else:
        dd = D - d_obs
        Cd_sub = Cd
        iCd = np.linalg.inv(Cd)
    # Invert (and slogdet below) in Cd's precision; only the large dd @ iCd
    # product follows the precision of dd (float32 if d_obs is float32).
    iCd = iCd.astype(dd.dtype, copy=False)

    if normalize:
        if log_det_Cd is None:
            log_det_Cd = _cached_slogdet(Cd_sub)
        log_norm_const = -0.5 * (Cd_sub.shape[0] * np.log(2*np.pi) + log_det_Cd)
    else:
        log_norm_const = 0.0

    if useVectorized:
        # vectorized
        #print('Using vectorized likelihood calculation')
        L = -.5 * np.einsum('ij,ij->i', dd @ iCd, dd) + log_norm_const
    else:
        # non-vectorized
        L = np.zeros(D.shape[0])
        for i in range(D.shape[0]):
            L[i] = -.5 * (dd[i].T @ iCd @ dd[i]) + log_norm_const
    L[np.isnan(L)] = -np.inf

    if 0 < N_app < L.size:
        L[np.argpartition(L, L.size - N_app)[:L.size - N_app]] = -1e+15

    if return_norm_const:
        return L, log_norm_const
    return L




def likelihood_multinomial(D, P_obs, class_id=None, class_is_idx=False, entropyFilter=False, entropyThreshold=0.99):
    """
    Calculate log-likelihood of multinomial distribution for discrete data.

    This function computes the log-likelihood of multinomial distribution for discrete data
    using fully vectorized array operations for efficient computation.

    Parameters
    ----------
    D : ndarray, shape (N, n_features)
        Matrix of observed discrete data, where each element represents a class ID.
    P_obs : ndarray, shape (n_classes, n_features)
        Matrix of probabilities, where each column represents probability distribution over classes.
    class_id : ndarray, optional
        Array of unique class IDs corresponding to rows in P_obs.
        If None, extracted from unique values in D.
        Default is None.
    class_is_idx : bool, optional
        If True, class_id is already an index. If False, computes index from class_id array.
        Default is False.
    entropyFilter : bool, optional
        If True, applies entropy filtering to select features.
        Default is False.
    entropyThreshold : float, optional
        Threshold for entropy filtering. Features with entropy below this value are selected.
        Default is 0.99.

    Returns
    -------
    ndarray, shape (N,)
        Log-likelihood values for each sample, computed using natural logarithm.
        For each sample i: logL[i] = sum(log(p[i,j])) over all features j.

    Notes
    -----
    This vectorized implementation eliminates Python loops for significant performance gains.
    The log-likelihood is calculated as the sum of natural logarithms of probabilities:
    logL[i] = sum(log(p[i,j])) for all features j

    This means exp(logL[i]) equals the product of probabilities across features.
    For single-feature cases, exp(logL) directly equals the observed probability.

    NaN handling (issue #47): features with NaN in P_obs (not observed) are
    ignored; if no feature is observed, logL = 0. A NaN prior class value, or a
    class without a row in P_obs, where the feature is observed gives
    probability 0, i.e. logL = -inf.

    When entropyFilter is True, only features with entropy below the threshold
    are used in the likelihood calculation, which can improve computational efficiency
    for datasets with many uninformative features.

    Performance: This vectorized version is approximately 5-10x faster than the loop-based
    implementation for large datasets (N > 10,000). The log is taken of the small
    (n_classes, n_features) P_obs before the lookup, not of the (N, n_features)
    extracted probabilities. With class_is_idx=True and integer D (as returned by
    class_id_to_idx, which uses int8), D is used as index array without a copy.

    Examples
    --------
    >>> D = np.array([[1, 2], [2, 1]])  # Sample data with class IDs
    >>> P_obs = np.array([[0.3, 0.7], [0.7, 0.3]])  # Class probabilities
    >>> logL = likelihood_multinomial(D, P_obs)
    """

    from scipy.stats import entropy

    D = np.atleast_2d(D)

    if class_id is None:
        class_id = np.unique(D[~np.isnan(D)]).astype(int)

    # Filter out columns with NaN values in P_obs before any processing
    valid_features = ~np.any(np.isnan(P_obs), axis=0)

    if not np.any(valid_features):
        # No observed features: no information, logL = 0 (as for Gaussian data
        # with all d_obs NaN)
        return np.zeros(D.shape[0])

    # Apply NaN filtering to both D and P_obs
    D = D[:, valid_features]
    P_obs = P_obs[:, valid_features]

    if entropyFilter:
        H = entropy(P_obs.T)
        used = np.where(H < entropyThreshold)[0]
        if len(used) == 0:
            used = np.arange(1)
        D = D[:, used]
        P_obs = P_obs[:, used]

    N, nm = D.shape

    # Convert D to integer indices. NaN (and, below, unknown class ids) become
    # -1: no valid class, i.e. probability 0 and logL = -inf (issue #47).
    if class_is_idx and D.dtype.kind in 'iu':
        # Integer indices (int8 from class_id_to_idx, -1 for no valid class):
        # used as is, no copy
        indices = D
    elif class_is_idx:
        # D already contains indices (-1 for no valid class), but as floats
        indices = np.where(np.isnan(D), -1, D).astype(int)
    else:
        nan_D = np.isnan(D) if D.dtype.kind == 'f' else np.zeros(D.shape, dtype=bool)
        # Create vectorized mapping from class_id to indices
        class_id = class_id.astype(int)

        # Create a lookup array for fast vectorized conversion
        # This assumes class IDs are reasonably bounded
        max_class_id = np.max(class_id)
        min_class_id = np.min(class_id)

        # Use a lookup table approach for efficiency
        lookup = np.full(max_class_id + 1, -1, dtype=int)
        lookup[class_id] = np.arange(len(class_id))

        # Vectorized conversion of all class IDs to indices
        ids = np.where(nan_D, -1, D).astype(int)
        in_table = (ids >= 0) & (ids <= max_class_id)
        indices = np.where(in_table, lookup[np.where(in_table, ids, 0)], -1)

    # Create column indices for advanced indexing
    col_indices = np.arange(nm)

    # Take the log of the small (n_classes, nm) P_obs once, rather than of the
    # (N, nm) extracted probabilities. Use np.errstate to suppress
    # divide-by-zero warnings: log(0) = -inf is mathematically correct
    # (zero probability events)
    with np.errstate(divide='ignore'):
        logP_obs = np.log(P_obs)

    # Vectorized log-probability extraction using advanced indexing
    # indices has shape (N, nm), col_indices has shape (nm,)
    # Broadcasting: indices[:, j] selects row, col_indices[j] selects column
    # Samples with no valid class (NaN prior value or a class without a row in
    # P_obs) get probability 0, i.e. logL = -inf.
    invalid = (indices < 0) | (indices >= P_obs.shape[0])
    logp = logP_obs[np.where(invalid, 0, indices), col_indices]
    logp[invalid] = -np.inf

    # Sum log probabilities along features axis
    logL = np.sum(logp, axis=1)

    return logL


def likelihood_multinomial_old(D, P_obs, class_id=None, class_is_idx=False, entropyFilter=False, entropyThreshold=0.99):
    """
    Calculate log-likelihood of multinomial distribution for discrete data (old loop-based version).

    This is the original loop-based implementation kept for reference and backwards compatibility.
    For better performance, use likelihood_multinomial() instead.

    Parameters
    ----------
    D : ndarray, shape (N, n_features)
        Matrix of observed discrete data, where each element represents a class ID.
    P_obs : ndarray, shape (n_classes, n_features)
        Matrix of probabilities, where each column represents probability distribution over classes.
    class_id : ndarray, optional
        Array of unique class IDs corresponding to rows in P_obs.
        If None, extracted from unique values in D.
        Default is None.
    class_is_idx : bool, optional
        If True, class_id is already an index. If False, computes index from class_id array.
        Default is False.
    entropyFilter : bool, optional
        If True, applies entropy filtering to select features.
        Default is False.
    entropyThreshold : float, optional
        Threshold for entropy filtering. Features with entropy below this value are selected.
        Default is 0.99.

    Returns
    -------
    ndarray, shape (N,)
        Log-likelihood values for each sample, computed using natural logarithm.
        For each sample i: logL[i] = sum(log(p[i,j])) over all features j.

    Notes
    -----
    This is the original loop-based implementation. It has been replaced by a vectorized
    version that is 5-10x faster. This function is kept for reference and validation.

    Examples
    --------
    >>> D = np.array([[1, 2], [2, 1]])  # Sample data with class IDs
    >>> P_obs = np.array([[0.3, 0.7], [0.7, 0.3]])  # Class probabilities
    >>> logL = likelihood_multinomial_old(D, P_obs)
    """

    from scipy.stats import entropy

    if class_id is None:
        class_id =  np.arange(len(np.unique(D))).astype(int)
        class_id =  np.unique(D).astype(int)

    D=np.atleast_2d(D)

    # Filter out columns with NaN values in P_obs before any processing
    # Check each column (feature) for NaN values
    valid_features = ~np.any(np.isnan(P_obs), axis=0)

    if not np.any(valid_features):
        # If all features have NaN, return array of NaN
        return np.full(D.shape[0], np.nan)

    # Apply NaN filtering to both D and P_obs
    D = D[:, valid_features]
    P_obs = P_obs[:, valid_features]

    if entropyFilter:
        H=entropy(P_obs.T)
        used = np.where(H<entropyThreshold)[0]
        if len(used)==0:
            used = np.arange(1)
        D = D[:,used]
        P_obs = P_obs[:,used]

    N, nm = D.shape
    logL = np.zeros((N))
    class_id = class_id.astype(int)

    # Create mapping from class_id to index
    class_to_idx = {cid: idx for idx, cid in enumerate(class_id)}

    for i in range(N):
        # Convert test data to indices using the mapping
        if class_is_idx:
            i_test = D[i]
        else:
            i_test = np.array([class_to_idx[cls] for cls in D[i]])

        # Get probabilities directly using advanced indexing
        p = P_obs[i_test, np.arange(nm)]
        # Calculate log likelihood (natural log of probabilities)
        logL[i] = np.sum(np.log(p))


    return logL


def create_shared_memory(arrays):
    """
    Create shared memory segments for arrays.
    
    This function creates shared memory segments for a list of numpy arrays,
    allowing them to be accessed efficiently across multiple processes without
    copying data. Returns both memory references and objects for cleanup.
    
    Parameters
    ----------
    arrays : list
        List of numpy arrays to place in shared memory.
    
    Returns
    -------
    shared_memories : list
        List of ``(name, shape, dtype)`` tuples identifying shared memory segments.
    shm_objects : list
        List of SharedMemory objects for cleanup.
    
    Notes
    -----
    The returned shm_objects must be cleaned up using cleanup_shared_memory()
    to prevent memory leaks. This should be done in a finally block.
    
    If an error occurs during creation, any successfully created memory segments
    are automatically cleaned up before raising the exception.
    """
    shared_memories = []
    shm_objects = []
    
    try:
        for array in arrays:
            shm = shared_memory.SharedMemory(create=True, size=array.nbytes)
            shared_array = np.ndarray(array.shape, dtype=array.dtype, buffer=shm.buf)
            shared_array[:] = array[:]
            shared_memories.append((shm.name, array.shape, array.dtype))
            shm_objects.append(shm)
            logger.debug(f"Created shared memory: {shm.name}")
        return shared_memories, shm_objects
    except Exception as e:
        logger.error(f"Error creating shared memory: {e}")
        # Clean up any created memory segments before raising
        for shm in shm_objects:
            shm.close()
            shm.unlink()
        raise

def reconstruct_shared_arrays(shared_memory_refs):
    """
    Reconstruct arrays from shared memory references.
    
    This function takes shared memory references (created by create_shared_memory)
    and reconstructs the original numpy arrays by accessing the shared memory
    segments. Used by worker processes to access shared data.
    
    Parameters
    ----------
    shared_memory_refs : list
        List of (name, shape, dtype) tuples identifying shared memory segments.
    
    Returns
    -------
    reconstructed_arrays : list
        List of numpy arrays reconstructed from shared memory.
    shm_objects : list
        List of shared memory objects that must be closed after use.
    
    Warnings
    --------
    The reconstructed arrays are views into shared memory. Modifications
    will affect the shared data across all processes. Do NOT modify these arrays.
    The shared memory objects must be closed after use to prevent leaks.
    
    Notes
    -----
    If an error occurs during reconstruction, any successfully opened shared memory
    objects are automatically closed before raising the exception.
    """
    reconstructed_arrays = []
    shm_objects = []
    for shm_name, shape, dtype in shared_memory_refs:
        try:
            shm = shared_memory.SharedMemory(name=shm_name)
            array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            reconstructed_arrays.append(array)
            shm_objects.append(shm)
        except Exception as e:
            logger.error(f"Error reconstructing array: {e}")
            # Clean up any successfully opened shared memory objects
            for opened_shm in shm_objects:
                opened_shm.close()
            raise
    return reconstructed_arrays, shm_objects

def cleanup_shared_memory(shm_objects):
    """
    Clean up shared memory segments.
    
    This function properly closes and unlinks shared memory objects created during
    parallel processing to prevent memory leaks and system resource exhaustion.
    It handles cleanup gracefully by catching and ignoring errors for objects
    that may have already been cleaned up.
    
    Parameters
    ----------
    shm_objects : list
        List of shared memory objects to clean up.
    
    Returns
    -------
    None
    
    Notes
    -----
    This function should always be called in a finally block or similar
    error-safe context to ensure cleanup occurs even if exceptions are raised.
    
    Each shared memory object is both closed (to release the local reference)
    and unlinked (to remove it from the system). Errors during cleanup are
    silently ignored to prevent cascading failures.
    
    Examples
    --------
    >>> shared_memories, shm_objects = create_shared_memory(arrays)
    >>> try:
    ...     # Use shared memory
    ...     pass
    ... finally:
    ...     cleanup_shared_memory(shm_objects)
    """
    if not shm_objects:
        return
    
    for shm in shm_objects:
        try:
            shm.close()
            shm.unlink()
            logger.debug(f"Cleaned up shared memory: {shm.name}")

        except Exception as e:
            #logger.error(f"Error cleaning up shared memory: {e}")
            pass


def compute_hypothesis_probability(f_post_h5_list, **kwargs):
    """
    Compute hypothesis probabilities from evidence values in posterior files.

    This function reads evidence (EV) values from multiple posterior HDF5 files,
    each representing a different hypothesis/prior model, and computes the
    probability of each hypothesis at each data point using Bayesian model averaging.

    The probability is computed using Bayes' theorem for model selection with the
    assumption of equal prior probabilities for all hypotheses.

    Parameters
    ----------
    f_post_h5_list : list of str
        List of paths to posterior HDF5 files, one for each hypothesis.
        Each file must contain an '/EV' dataset with log-evidence values (natural log).
    showInfo : int, optional
        Level of verbosity for output. Default is 0.

    Returns
    -------
    P : ndarray, shape (n_data_points, n_hypotheses)
        Probability of each hypothesis at each data point.
        P[i, j] is the probability of hypothesis j at data point i.
        Each row sums to 1.0 (within numerical precision).
    mode : ndarray, shape (n_data_points,)
        Index of the most probable hypothesis for each data point.
        Values are 0-based indices in range [0, n_hypotheses-1], and -1 where a
        hypothesis has no evidence (EV is NaN, e.g. a sounding that was not
        inverted). P and entropy are NaN there.
    entropy_values : ndarray, shape (n_data_points,)
        Entropy (uncertainty measure) for each data point.
        Values are in range [0, log_base(n_hypotheses)], where base=n_hypotheses.
        0 = certain (one hypothesis has probability 1), higher values = more uncertain.

    Notes
    -----
    The probability is computed using Bayes' theorem for model selection:

        P(hypothesis_i | data) = P(data | hypothesis_i) * P(hypothesis_i) / P(data)

    Where P(data | hypothesis_i) is the marginal likelihood (evidence), stored
    as log-evidence (EV, natural log) in the HDF5 files. Assuming equal prior
    probabilities for all hypotheses:

        P(hypothesis_i | data) = exp(EV_i) / sum_j(exp(EV_j))

    For numerical stability, the log-sum-exp trick is used:

        P(hypothesis_i | data) = exp(EV_i - log_sum_exp(all EVs))

    where log_sum_exp is computed using np.logaddexp.reduce() for arbitrary
    number of hypotheses.

    The evidence (EV) values are stored as natural logarithms (ln, not log10)
    as computed by integrate_rejection_range().

    Examples
    --------
    >>> import integrate as ig
    >>> # Create three posterior files from different prior models
    >>> f_post_list = ['post_valley.h5', 'post_standard.h5', 'post_merged.h5']
    >>> P, mode, entropy = ig.compute_hypothesis_probability(f_post_list)
    >>> print(P.shape)  # (n_data_points, 3)
    >>> print(P[0])  # Probabilities for first data point: [0.3, 0.5, 0.2]
    >>> print(np.sum(P[0]))  # Should be 1.0
    >>> print(mode[0])  # Most probable hypothesis index: 1 (0-based)
    >>> print(entropy[0])  # Uncertainty measure: ~0.96

    >>> # For two hypotheses (e.g., valley vs standard lithology)
    >>> f_post_list = ['post_valley.h5', 'post_standard.h5']
    >>> P, mode, entropy = ig.compute_hypothesis_probability(f_post_list, showInfo=1)
    >>> P_valley = P[:, 0]  # Probability of valley hypothesis
    >>> P_standard = P[:, 1]  # Probability of standard hypothesis
    >>> most_probable_hypothesis = mode  # Index of most probable hypothesis per data point
    >>> uncertainty = entropy  # Entropy values indicating uncertainty

    See Also
    --------
    integrate_rejection : Main rejection sampling function that creates posterior files
    integrate_rejection_range : Core rejection sampling that computes EV values
    """
    import h5py
    import numpy as np
    import integrate as ig

    showInfo = kwargs.get('showInfo', 0)

    n_hypotheses = len(f_post_h5_list)

    if n_hypotheses < 2:
        raise ValueError("At least two posterior files are required for hypothesis comparison. "
                        f"Received {n_hypotheses} file(s).")

    # Read EV from all files
    EV_list = []
    n_data_points = None

    for i, f_post_h5 in enumerate(f_post_h5_list):
        try:
            with h5py.File(f_post_h5, 'r') as f:
                if '/EV' not in f:
                    raise KeyError(f"'/EV' dataset not found in {f_post_h5}")

                EV = f['/EV'][:]
                EV_list.append(EV)

                if n_data_points is None:
                    n_data_points = len(EV)
                elif len(EV) != n_data_points:
                    raise ValueError(f"Inconsistent number of data points: file '{f_post_h5}' "
                                   f"has {len(EV)} data points, expected {n_data_points}")

                if showInfo > 0:
                    print(f"Hypothesis {i+1}: Loaded EV from {os.path.basename(f_post_h5)}")
                    if showInfo > 1:
                        print(f"  - Data points: {len(EV)}")
                        print(f"  - EV range: [{np.nanmin(EV):.2f}, {np.nanmax(EV):.2f}]")

        except FileNotFoundError:
            raise FileNotFoundError(f"Posterior file not found: {f_post_h5}")

    # Stack EV values: shape (n_data_points, n_hypotheses)
    EV_all = np.stack(EV_list, axis=1)

    if showInfo > 1:
        print(f"\nCombined EV array shape: {EV_all.shape}")
        print(f"Overall EV range: [{np.nanmin(EV_all):.2f}, {np.nanmax(EV_all):.2f}]")

    # Compute probabilities using log-sum-exp trick for numerical stability
    # P(hypothesis_i | data) = exp(EV_i) / sum_j(exp(EV_j))
    #                        = exp(EV_i - log_sum_exp(all EVs))

    # Compute log_sum_exp across hypotheses for each data point
    # np.logaddexp.reduce handles arbitrary number of hypotheses
    log_sum = np.logaddexp.reduce(EV_all, axis=1, keepdims=True)

    # Compute probabilities
    P = np.exp(EV_all - log_sum)

    # Compute mode (most probable hypothesis index for each data point)
    missing = np.isnan(P).any(axis=1)
    mode = np.where(missing, -1, np.argmax(P, axis=1))

    # Compute entropy for each data point using the entropy function from integrate
    entropy_values = ig.entropy(P, base=n_hypotheses)

    if showInfo > 0:
        print(f"\nComputed hypothesis probabilities:")
        print(f"  - Output shape: {P.shape} (n_data_points × n_hypotheses)")
        print(f"  - Probability range: [{np.nanmin(P):.4f}, {np.nanmax(P):.4f}]")
        row_sums = np.sum(P, axis=1)
        print(f"  - Row sums (should be 1.0): mean={np.nanmean(row_sums):.6f}, "
              f"std={np.nanstd(row_sums):.2e}")

        # Print mode and entropy statistics
        print(f"\nMode and entropy statistics:")
        mode_counts = np.bincount(mode[~missing], minlength=n_hypotheses)
        print(f"  - Mode distribution:")
        for i in range(n_hypotheses):
            percentage = (mode_counts[i] / n_data_points) * 100
            print(f"    Hypothesis {i+1}: {mode_counts[i]} data points ({percentage:.1f}%)")
        print(f"  - Entropy range: [{np.nanmin(entropy_values):.4f}, {np.nanmax(entropy_values):.4f}]")
        print(f"  - Mean entropy: {np.nanmean(entropy_values):.4f}, Std entropy: {np.nanstd(entropy_values):.4f}")

        if showInfo > 1:
            # Print summary statistics for each hypothesis
            for i in range(n_hypotheses):
                print(f"  - Hypothesis {i+1}: mean P = {np.nanmean(P[:, i]):.4f}, "
                      f"median P = {np.nanmedian(P[:, i]):.4f}")

    return P, mode, entropy_values

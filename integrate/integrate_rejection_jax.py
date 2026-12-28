"""
JAX backend for integrate_rejection likelihood calculations.

All computation — likelihood evaluation AND post-processing (temperature
estimation, weighted sampling, evidence, CHI2) — is performed on-device.
Only the tiny final arrays are transferred back to the host:

    Old:  (bsz, N) likelihood matrix → ~256 MB per batch  (N=1 M, bsz=64)
    New:  i_use + scalars            → ~52 KB  per batch  (~5000× less)

This eliminates the PCIe bottleneck that made the old GPU path ~49× slower
than CPU despite the faster kernel.

Usage
-----
    from integrate.integrate_rejection_jax import integrate_rejection_range_jax
    # or via integrate_rejection(backend='jax', ...)
"""

import os
import functools
import numpy as np
from tqdm import tqdm

# Disable JAX's default behaviour of pre-allocating ~75 % of GPU VRAM upfront.
# Without this, JAX tries to grab ~18 GB on a 24 GB card at import time, which
# fails when the display driver or other processes already occupy some VRAM.
# Must be set before `import jax`.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _ensure_bundled_ptxas():
    """
    Point XLA at the pip-installed CUDA toolkit (ptxas) if JAX cannot find it.

    Works around a bug in jax._src.lib._cuda_path() (seen in jax 0.11.1): it
    tries ``import nvidia.cu13`` before ``nvidia.cuda_nvcc`` and, when the
    cu13 namespace exists but has no ``bin/ptxas`` (e.g. a cu12 JAX installed
    next to a cu13 torch), returns the *string* ``'None'`` instead of falling
    back.  XLA then silently uses whatever ``ptxas`` is on $PATH -- typically
    an old system CUDA -- and compiling the large rejection kernels can take
    10+ minutes and >10 GB RAM instead of ~40 s.

    ``CUDA_ROOT`` is the first thing _cuda_path() honours, so set it to the
    first nvidia package dir that actually contains ``bin/ptxas``.  A user-set
    CUDA_ROOT is left untouched.  Must run before ``import jax``.
    """
    if os.environ.get("CUDA_ROOT"):
        return
    import importlib.util
    for mod in ("nvidia.cu13", "nvidia.cuda_nvcc"):
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            continue
        for p in (spec.submodule_search_locations or []):
            if os.path.exists(os.path.join(p, "bin", "ptxas")):
                os.environ["CUDA_ROOT"] = p
                return


_ensure_bundled_ptxas()

# Importing jax draws from numpy's global random stream (jax 0.12). Restore it, so
# that a seed set with np.random.seed gives the same result whether or not jax was
# imported before.
_np_random_state = np.random.get_state()
try:
    import jax
    import jax.numpy as jnp
    # Cache compiled GPU kernels to disk.  GPU kernel compilation for large
    # static shapes (N=1M sort, cumsum, searchsorted) takes ~40s on first run.
    # (If it takes many minutes, XLA is most likely using the wrong ptxas --
    # see _ensure_bundled_ptxas above.)
    # With the cache, every subsequent run reloads compiled kernels and warmup
    # drops to ~1s.  Must be set via jax.config.update (not an env var) in
    # JAX 0.10+; the cache is keyed on kernel + GPU arch so it is safe to share.
    _cache_dir = os.path.expanduser("~/.cache/jax_xla_gpu")
    os.makedirs(_cache_dir, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", _cache_dir)
    _JAX_AVAILABLE = True
except ImportError:
    _JAX_AVAILABLE = False
finally:
    np.random.set_state(_np_random_state)


def _check_jax():
    if not _JAX_AVAILABLE:
        raise ImportError(
            "JAX is required for backend='jax'.\n"
            "Install with:  uv pip install jax                (CPU)\n"
            "           or: uv pip install 'jax[cuda13]'      (GPU)"
        )


# ---------------------------------------------------------------------------
# JAX likelihood kernels (built lazily on first use)
# ---------------------------------------------------------------------------

_single_kernel = None
_batch_kernel = None


def _get_jax_kernels():
    """Return (single, batch) JIT-compiled Gaussian-diagonal likelihood fns."""
    global _single_kernel, _batch_kernel
    if _single_kernel is not None:
        return _single_kernel, _batch_kernel

    @jax.jit
    def _likelihood_gaussian_diagonal_jax(D, d_obs, d_std):
        """
        JIT-compiled Gaussian diagonal log-likelihood for one data point.

        Parameters
        ----------
        D     : jax array (N, Nf)  — prior forward-model predictions
        d_obs : jax array (Nf,)    — observed data (may contain NaN)
        d_std : jax array (Nf,)    — per-feature standard deviation

        Returns
        -------
        jax array (N,) — log-likelihood for each prior sample
        """
        valid = ~(jnp.isnan(d_obs) | jnp.isnan(d_std))
        d_obs_s = jnp.where(valid, d_obs, 0.0)
        d_std_s = jnp.where(valid, d_std, 1.0)
        dd = D - d_obs_s
        # NaN in D where d_obs is valid -> logL = -inf (issue #47)
        L = -0.5 * jnp.sum(jnp.where(valid, (dd / d_std_s) ** 2, 0.0), axis=1)
        return jnp.where(jnp.isnan(L), -jnp.inf, L)

    # Batch over data points with lax.map (a sequential on-device loop), NOT
    # jax.vmap.  vmap fuses the whole (bsz, N, Nf) reduction into one giant
    # unrolled XLA kernel that takes many minutes to compile for N~1e5-1e6
    # (XLA even emits "Very slow compile?"), whereas lax.map compiles the
    # single (N, Nf) -> (N,) kernel once (<1 s) and each iteration already
    # saturates the GPU.  Measured at N=1e5, Nf=70, bsz=64: vmap >5 min
    # compile vs. lax.map 0.3 s, identical results, 2 ms per batch.
    @jax.jit
    def _likelihood_gaussian_diagonal_batch_jax(D, d_obs_batch, d_std_batch):
        """Batched log-likelihood: D (N, Nf), d_obs/d_std (bsz, Nf) -> (bsz, N)."""
        return jax.lax.map(
            lambda od: _likelihood_gaussian_diagonal_jax(D, od[0], od[1]),
            (d_obs_batch, d_std_batch),
        )

    _single_kernel = _likelihood_gaussian_diagonal_jax
    _batch_kernel = _likelihood_gaussian_diagonal_batch_jax
    return _single_kernel, _batch_kernel


# ---------------------------------------------------------------------------
# JAX post-processing kernels — temperature, sampling, EV, CHI2 on-device
# ---------------------------------------------------------------------------

def _logl_T_est_jax(L, N_above, P_acc_lev):
    """
    JAX port of integrate.logl_T_est.

    Estimates an annealing temperature from the log-likelihood vector L.
    Uses jax.lax.dynamic_index_in_dim for a data-dependent index that is
    still JIT-safe.  Only finite values are used (see logl_T_est).  Returns
    jnp.inf when there are none, enforces T>=1 otherwise.
    """
    L_finite = jnp.where(jnp.isfinite(L), L, jnp.nan)
    L_norm = L_finite - jnp.nanmax(L_finite)              # shift so max = 0
    sorted_L = jnp.sort(L_norm)                           # NaN sorts to end in XLA
    n_valid = jnp.sum(jnp.isfinite(L)).astype(jnp.int32)
    idx = jnp.maximum(jnp.array(0, jnp.int32), n_valid - N_above - 1)
    logL_lev = jax.lax.dynamic_index_in_dim(sorted_L, idx, axis=0, keepdims=False)
    T_est = logL_lev / jnp.log(P_acc_lev)
    T_est = jnp.maximum(jnp.array(1.0), T_est)
    return jnp.where(n_valid > 0, T_est, jnp.inf)


@functools.lru_cache(maxsize=8)
def _get_postprocess_kernel(nr, per_type_T=False):
    """
    Build and cache a JIT-compiled post-processing kernel for nr samples.

    Keyed on `nr` because it determines the output shape of the uniform draws,
    and on `per_type_T`, which selects one temperature for the summed
    log-likelihood (False, legacy) or one temperature per data type (True).
    Called once per data point in a Python loop — compiles for (N,) shaped
    tensors rather than (bsz, N), which avoids the minutes-long XLA fusion that
    vmap over large N would trigger.
    """

    def _postprocess_single(key, L, L_per_type_b, n_data_b, lnc_b, active_b, idx_jax,
                            N_above, P_acc_lev, autoT, T_base):
        """
        Full post-processing for one data point.

        Parameters
        ----------
        key            : (2,)      — PRNG key
        L              : (N,)      — combined log-likelihood
        L_per_type_b   : (Nact, N) — per-type log-likelihoods (de-normalized)
        n_data_b       : (Nact,)   — non-NaN observation count per type
        lnc_b          : (Nact,)   — Gaussian normalization constant per type
        active_b       : (Nact,)   — True if the type is used at this point
        idx_jax        : (N,)      — maps sample position → original prior idx
        autoT, T_base  : scalars (legacy) or (Nact,) arrays (per_type_T)
        """
        N = L.shape[0]

        # 1. Temperature estimation and acceptance probabilities
        if per_type_T:
            # T_i per data type; tempered log-likelihood L_T = sum_i L_i/T_i.
            # L_i is de-normalized: a constant shift per type, so P_acc and
            # T_i are unchanged.
            T_auto = jax.vmap(lambda l: _logl_T_est_jax(l, N_above, P_acc_lev))(L_per_type_b)
            T_types = jnp.where(autoT == 1, T_auto, T_base)
            T_types = jnp.where(active_b, T_types, jnp.nan)
            use = active_b & jnp.isfinite(T_types)
            T_safe = jnp.where(use, T_types, 1.0)
            L_T = jnp.sum(jnp.where(use[:, None], L_per_type_b / T_safe[:, None], 0.0), axis=0)
            # largest T_i (NaN if no type is used; the appended NaN avoids an empty max)
            T = jnp.nanmax(jnp.concatenate([T_types, jnp.full((1,), jnp.nan, T_types.dtype)]))
            P_acc = jnp.exp(L_T - jnp.nanmax(L_T))
        else:
            T_auto = _logl_T_est_jax(L, N_above, P_acc_lev)
            T = jnp.where(autoT == 1, T_auto, T_base)
            T_types = jnp.where(active_b, T, jnp.nan)
            max_L = jnp.nanmax(L)
            P_acc = jnp.exp((1.0 / T) * (L - max_L))
        P_acc = jnp.where(jnp.isnan(P_acc), 0.0, P_acc)
        p_sum = jnp.sum(P_acc)
        # Fall back to uniform when all weights collapse to zero
        p = jnp.where(p_sum > 0.0,
                      P_acc / jnp.maximum(p_sum, 1e-300),
                      jnp.ones(N) / N)

        # 3. Weighted sampling with replacement — inverse-CDF method.
        # jax.random.choice(p=p) uses gumbel-max + top_k, which generates a
        # huge XLA graph for N=1M and is very slow to compile.  The inverse-CDF
        # approach (cumsum + searchsorted) uses only two efficient GPU primitives
        # and compiles in milliseconds regardless of N.
        cdf = jnp.cumsum(p)                                    # (N,) prefix sum
        u = jax.random.uniform(key, shape=(nr,))               # (nr,) uniform draws
        i_use_raw = jnp.searchsorted(cdf, u, side='right')    # (nr,) via binary search
        i_use_raw = jnp.clip(i_use_raw, 0, N - 1)

        # 4. Evidence (log-mean-exp trick for numerical stability), of all
        # data types and of each data type alone
        max_L = jnp.nanmax(L)
        EV = max_L + jnp.log(jnp.nansum(jnp.exp(L - max_L)) / N)
        max_Li = jnp.nanmax(L_per_type_b, axis=1, keepdims=True)          # (Nact, 1)
        EV_types = (max_Li[:, 0]
                    + jnp.log(jnp.nansum(jnp.exp(L_per_type_b - max_Li), axis=1) / N)
                    + lnc_b)
        EV_types = jnp.where(active_b, EV_types, jnp.nan)

        # 5. Reduced chi-squared per data type
        L_accepted = L_per_type_b[:, i_use_raw]           # (Ndt, nr)
        n_data_safe = jnp.where(n_data_b > 0, n_data_b, 1.0)
        chi2_vals = jnp.nanmean(-2.0 * L_accepted, axis=1) / n_data_safe
        CHI2 = jnp.where(n_data_b > 0, chi2_vals, jnp.nan)

        # 6. Unique sample count (sort-diff avoids np.unique's dynamic shape)
        sorted_use = jnp.sort(i_use_raw)
        N_UNIQUE = (jnp.array(1, jnp.int32)
                    + jnp.sum(sorted_use[1:] != sorted_use[:-1]))

        # 7. Remap sample positions to original prior indices
        i_use = idx_jax[i_use_raw]

        return i_use, T, EV, CHI2, N_UNIQUE.astype(jnp.float32), T_types, EV_types

    return jax.jit(_postprocess_single)


def _auto_Nbatch(N, Ndt, D_jax, Nbatch_max=64):
    """
    Guess the number of data points per batch from the free device memory.

    Per batch, the loop holds a few (Nbatch, N) float32 arrays (the combined
    likelihood and its temporaries) plus one per active data type, so the
    memory per data point is taken as (Ndt + 4) * N * 4 bytes, using all Ndt
    types as an upper bound on the active ones. Free memory is the JAX
    allocator limit minus what is in use (on CPU: the available RAM). Twice
    the size of the largest prior data array is reserved for the likelihood
    kernel, and only 80% of the rest is used.

    Only memory used by this process is known on the GPU, so if another
    process (e.g. a crashed notebook kernel) holds GPU memory, set Nbatch
    explicitly.

    Returns an int in [1, Nbatch_max].
    """
    free = None
    try:
        stats = jax.local_devices()[0].memory_stats()
        if stats and 'bytes_limit' in stats:
            free = stats['bytes_limit'] - stats.get('bytes_in_use', 0)
    except Exception:
        pass
    if free is None:
        import psutil
        free = psutil.virtual_memory().available
    nbytes_D = max((d.nbytes for d in D_jax if d is not None), default=0)
    free = free - 2 * nbytes_D
    bytes_per_point = (Ndt + 4) * N * 4
    return int(np.clip(0.8 * free // bytes_per_point, 1, Nbatch_max))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def integrate_rejection_range_jax(
    D,
    DATA,
    idx=[],
    N_use=None,
    id_use=[],
    ip_range=[],
    nr=1000,
    autoT=1,
    T_base=1,
    T_N_above=10,
    T_P_acc_level=0.2,
    progress_callback=None,
    Nbatch=None,
    return_per_type=False,
    **kwargs,
):
    """
    GPU-efficient JAX replacement for integrate_rejection_range.

    Likelihood computation and all post-processing (temperature estimation,
    weighted sampling, evidence, CHI2) run on-device.  Only the tiny final
    arrays are transferred back to the host per batch:

        i_use  (bsz × nr)  ≈ 51 KB   [was 256 MB for the likelihood matrix]
        T, EV, N_UNIQUE    ≈  1 KB
        CHI2   (bsz × Ndt) ≈  1 KB

    Full-covariance Gaussian and multinomial noise models fall back to the
    original NumPy implementations (their likelihoods are converted to JAX
    arrays once per batch before the on-device post-processing step).

    Only data types with at least one active data point (DATA['i_use']) in a
    batch are evaluated and kept; the per-type likelihoods (needed for CHI2)
    are kept as a list of Nact (Nbatch, N) arrays, where Nact is the number
    of active types in the batch. Inactive types contribute L=0 and CHI2=NaN,
    so results are unchanged, but memory scales with Nact rather than the
    total number of data types. This matters for many sparse data types,
    such as one multinomial data type per borehole, that each only affect
    soundings near the borehole.

    Parameters
    ----------
    D             : list of ndarray   — forward-modeled data per data type
    DATA          : dict              — observed data (same format as load_data)
    idx           : list              — prior sample indices (empty = sequential)
    N_use         : int or None       — max prior samples to evaluate
    id_use        : list              — data-type identifiers to include
    ip_range      : list              — data-point indices to invert
    nr            : int               — posterior samples per data point
    autoT         : int, list, dict   — 1 = auto temperature, 0 = use T_base;
                    scalar (one T for all types) or per data type, see
                    integrate_rejection
    T_base        : float, list, dict — temperature when autoT=0 (scalar or
                    per data type)
    T_N_above     : int               — passed to logl_T_est (top-k for T est.)
    T_P_acc_level : float             — passed to logl_T_est (target P_acc)
    progress_callback : callable      — optional callback(current, total, info_dict),
                    as in integrate_rejection_range
    Nbatch        : int or None       — data points per JAX batch. If None
                    (default), it is guessed from the free device memory (see
                    _auto_Nbatch), at most 64. If set, it is used as given.
    **kwargs      : use_N_best, showInfo, console_progress,
                    normalize_likelihood (bool, default True — include the
                    full Gaussian normalization constant; inert for
                    P_acc/T/EV weighting, CHI2 is de-normalized back out), …

    return_per_type : bool            — also return the per-type dict

    Returns
    -------
    Same 6-tuple as integrate_rejection_range:
    (i_use_all, T_all, EV_all,
     CHI2_all, N_UNIQUE_all, ip_range), plus the per-type dict if
    return_per_type=True.
    """
    _check_jax()

    from integrate.integrate_rejection import (
        likelihood_gaussian_full,
        likelihood_multinomial,
        _multinomial_to_idx,
        _resolve_temperature,
        _temper_sample_stats,
        _combined_chi2,
        _count_data,
        _check_noise_models,
    )

    _, likelihood_gauss_diag_batch = _get_jax_kernels()

    # --- Setup (mirrors integrate_rejection_range) --------------------------

    use_N_best = kwargs.get('use_N_best', 0)
    showInfo = kwargs.get('showInfo', 0)
    console_progress = kwargs.get('console_progress', True)
    disableTqdm = not console_progress if showInfo >= 0 else True
    # If True, Gaussian likelihoods include the full normalization constant.
    # Inert for P_acc/T/EV weighting (constant shift); CHI2 is de-normalized
    # back out below so it stays a pure misfit statistic. See
    # integrate_rejection_range (NumPy backend) for the full rationale.
    normalize_likelihood = kwargs.get('normalize_likelihood', True)

    Ndp = DATA['d_obs'][0].shape[0]
    if len(ip_range) == 0:
        ip_range = np.arange(Ndp)
    nump = len(ip_range)

    if len(id_use) == 0:
        Ndt = len(DATA['d_obs'])
        id_use = DATA.get('id_arr', np.arange(1, Ndt + 1))
    Ndt = len(id_use)

    # Temperature per data type (per_type_T) or for the summed likelihood (legacy)
    per_type_T, autoT_arr, T_base_arr = _resolve_temperature(autoT, T_base, id_use)
    postprocess_single = _get_postprocess_kernel(nr, per_type_T)

    noise_model = DATA['noise_model']
    i_use_data = DATA['i_use']
    _check_noise_models(noise_model, id_use)

    N = D[0].shape[0]
    if not N_use or N_use > N:
        N_use = N
    if N_use < N:
        D = [D_i[:N_use] for D_i in D]
        N = N_use
    # Index in the prior of each row of D
    idx = np.arange(N) if len(idx) == 0 else np.asarray(idx)

    # Convert the class ids of multinomial prior data to row indices of d_obs
    # (same as the NumPy backend; the list is copied to keep the caller's D)
    class_is_idx = True
    D = list(D)
    class_id_list = []
    for i in range(Ndt):
        if noise_model[i] == 'multinomial':
            D[i], class_id = _multinomial_to_idx(D[i], DATA, i)
            class_id_list.append(class_id)
        else:
            class_id_list.append([])

    # Floating point type of the likelihoods: float64 only if JAX has x64 enabled
    L_dtype = jnp.result_type(float)

    # Pre-allocate output arrays
    i_use_all = np.zeros((nump, nr), dtype=np.int32)
    T_all = np.zeros(nump) * np.nan
    EV_all = np.zeros(nump) * np.nan
    CHI2_all = np.zeros((nump, Ndt)) * np.nan
    N_UNIQUE_all = np.zeros(nump) * np.nan
    T_types_all = np.zeros((nump, Ndt)) * np.nan
    EV_types_all = np.zeros((nump, Ndt)) * np.nan
    CHI2_comb_all = np.zeros(nump) * np.nan

    # Transfer D to device once per data type (diagonal-Gaussian only)
    use_jax_diag = [
        noise_model[i] == 'gaussian'
        and DATA['Cd'][i] is None
        and DATA['d_std'][i] is not None
        for i in range(Ndt)
    ]
    D_jax = [jnp.asarray(D[i]) if use_jax_diag[i] else None for i in range(Ndt)]

    if Nbatch is None:
        Nbatch = _auto_Nbatch(N, Ndt, D_jax)
    if showInfo > 0:
        print('JAX backend: Nbatch=%d' % Nbatch)

    # On CPU, jnp.sort(N=1M) is ~54× slower than np.sort — the JAX on-device
    # post-processing path that is fast on GPU becomes a bottleneck on CPU.
    # Detect platform once and fall back to NumPy post-processing on CPU.
    _on_gpu = jax.local_devices()[0].platform != 'cpu'

    if _on_gpu:
        # GPU path: transfer shared scalars and idx to device once.
        idx_jax = jnp.asarray(idx)
        N_above_jax   = jnp.array(T_N_above,     dtype=jnp.int32)
        P_acc_lev_jax = jnp.array(T_P_acc_level, dtype=jnp.float32)
        if not per_type_T:
            autoT_jax     = jnp.array(int(autoT_arr[0]),   dtype=jnp.int32)
            T_base_jax    = jnp.array(float(T_base_arr[0]), dtype=jnp.float32)
        rng_key = jax.random.PRNGKey(np.random.randint(0, 2**31))

    # --- Batch loop ---------------------------------------------------------

    for batch_start in tqdm(
        range(0, nump, Nbatch),
        disable=disableTqdm,
        desc='Rejection Sampling (JAX)',
        leave=False,
        mininterval=1,       # at most one redraw per second (as the other progress bars)
        dynamic_ncols=True,  # follow the terminal width, so the bar does not wrap onto a new line
    ):
        batch_end = min(batch_start + Nbatch, nump)
        batch_js = range(batch_start, batch_end)
        ip_batch = [ip_range[j] for j in batch_js]
        bsz = len(ip_batch)

        # Build per-type log-likelihoods.
        # Diagonal-Gaussian: computed in JAX (no GPU→CPU round-trip on GPU).
        # Fallbacks (full-Cd, multinomial): computed in NumPy, then converted.
        # Only data types with at least one active data point in the batch are
        # evaluated and kept (e.g. a borehole only affects nearby soundings), so
        # memory scales with Nact (active types), not Ndt. An inactive type
        # contributes L=0 and CHI2=NaN, exactly as if it was evaluated.
        L_combined = jnp.zeros((bsz, N), dtype=L_dtype)  # (bsz, N)
        L_raw_list = []                                    # Nact × (bsz, N), de-normalized, for CHI2
        i_active_types = []                                # data type index of each L_raw_list entry
        n_data_per_type = np.zeros((bsz, Ndt), dtype=np.float32)
        active_mat = np.zeros((bsz, Ndt), dtype=bool)  # type used at data point
        # Gaussian normalization constant used per (data point, data type),
        # 0 unless normalize_likelihood — tracked so CHI2 can be de-normalized.
        log_norm_const_b = np.zeros((bsz, Ndt))

        for i in range(Ndt):
            # active[b]=1 means data point ip_batch[b] has valid data for type i
            active = np.array([i_use_data[i][ip] for ip in ip_batch]).ravel()  # (bsz,)
            if not np.any(active):
                continue
            active_mat[:, i] = active > 0

            if noise_model[i] == 'gaussian':
                if DATA['Cd'][i] is not None:
                    # Full-covariance fallback — NumPy, converted once per batch
                    L_np = np.zeros((bsz, N), dtype=L_dtype)
                    for b, ip in enumerate(ip_batch):
                        if active[b]:
                            Cd = (DATA['Cd'][i][ip]
                                  if len(DATA['Cd'][i].shape) == 3
                                  else DATA['Cd'][i][:])
                            n_data_per_type[b, i] = _count_data(
                                'gaussian', DATA['d_obs'][i][ip], Cd=Cd)
                            L_np[b], log_norm_const_b[b, i] = likelihood_gaussian_full(
                                D[i], DATA['d_obs'][i][ip], Cd,
                                normalize=normalize_likelihood, return_norm_const=True,
                            )
                    L_i = jnp.asarray(L_np)

                elif DATA['d_std'][i] is not None:
                    # Diagonal case: batched JAX kernel (fast on both CPU and GPU)
                    d_obs_batch = np.array([DATA['d_obs'][i][ip] for ip in ip_batch])
                    d_std_batch = np.array([DATA['d_std'][i][ip] for ip in ip_batch])
                    for b in np.where(active)[0]:
                        n_data_per_type[b, i] = _count_data(
                            'gaussian', d_obs_batch[b], d_std_batch[b])
                    L_jax = likelihood_gauss_diag_batch(
                        D_jax[i],
                        jnp.asarray(d_obs_batch),
                        jnp.asarray(d_std_batch),
                    )  # (bsz, N)
                    if normalize_likelihood:
                        # only the observed channels (same mask as the
                        # misfit in the kernel), as in likelihood_gaussian_full
                        valid_b = ~(np.isnan(d_obs_batch) | np.isnan(d_std_batch))
                        lnc_batch = -0.5 * np.sum(
                            np.where(valid_b, np.log(2*np.pi*d_std_batch.astype(np.float64)**2), 0.0),
                            axis=1,
                        ) * active
                        log_norm_const_b[:, i] = lnc_batch
                        L_jax = L_jax + jnp.asarray(lnc_batch)[:, None]
                    L_i = jnp.where(jnp.asarray(active[:, None]) > 0, L_jax, 0.0)

                else:
                    raise ValueError('Gaussian data type %d has neither d_std or Cd' % i)

            elif noise_model[i] == 'multinomial':
                # Multinomial fallback — NumPy, converted once per batch
                L_np = np.zeros((bsz, N), dtype=L_dtype)
                for b, ip in enumerate(ip_batch):
                    if active[b]:
                        d_obs_ip = DATA['d_obs'][i][ip]
                        n_data_per_type[b, i] = _count_data('multinomial', d_obs_ip)
                        L_np[b] = likelihood_multinomial(
                            D[i], d_obs_ip,
                            np.array(class_id_list[i]),
                            class_is_idx=class_is_idx,
                        )
                L_i = jnp.asarray(L_np)

            # Combine. De-normalized per-type likelihoods are used only for CHI2
            # (a pure misfit statistic); L_combined (used for P_acc/T/EV) stays
            # normalized when normalize_likelihood is set.
            L_combined = L_combined + L_i
            L_raw_list.append(L_i - jnp.asarray(log_norm_const_b[:, i])[:, None])
            i_active_types.append(i)

        if _on_gpu:
            # GPU path: all post-processing on-device, one point at a time.
            # Avoids the ~256 MB PCIe transfer per batch that the CPU path pays
            # for free (same-memory transfer).  A Python loop rather than vmap
            # avoids minutes-long XLA fusion for (bsz, N) shaped kernels.
            rng_key, batch_key = jax.random.split(rng_key)
            keys = jax.random.split(batch_key, bsz)               # (bsz, 2)
            n_data_jax = jnp.asarray(n_data_per_type[:, i_active_types])  # (bsz, Nact)
            lnc_jax = jnp.asarray(log_norm_const_b[:, i_active_types], dtype=L_dtype)  # (bsz, Nact)
            active_jax = jnp.asarray(active_mat[:, i_active_types])        # (bsz, Nact)
            if per_type_T:
                # temperature options of the active types in this batch
                autoT_jax = jnp.asarray(autoT_arr[i_active_types].astype(np.int32))
                T_base_jax = jnp.asarray(T_base_arr[i_active_types], dtype=jnp.float32)

            for b in range(bsz):
                # (Nact, N) per-type likelihoods for this point; stacked per point
                # to avoid a (Nact, bsz, N) copy of L_raw_list
                if len(L_raw_list) > 0:
                    L_raw_b = jnp.stack([L_raw[b] for L_raw in L_raw_list])
                else:
                    L_raw_b = jnp.zeros((0, N), dtype=L_dtype)
                L_b = L_combined[b]
                if 0 < use_N_best < N:
                    # as _drop_all_but_N_best
                    drop = jnp.ones(N, dtype=bool).at[jax.lax.top_k(L_b, use_N_best)[1]].set(False)
                    L_b = jnp.where(drop, -jnp.inf, L_b)
                    L_raw_b = jnp.where(drop, -jnp.inf, L_raw_b)
                i_use_b, T_b, EV_b, CHI2_b, N_UNIQUE_b, T_types_b, EV_types_b = postprocess_single(
                    keys[b],
                    L_b,
                    L_raw_b,
                    n_data_jax[b],
                    lnc_jax[b],
                    active_jax[b],
                    idx_jax,
                    N_above_jax,
                    P_acc_lev_jax,
                    autoT_jax,
                    T_base_jax,
                )
                j = batch_start + b
                i_use_all[j]    = np.asarray(i_use_b)
                T_all[j]        = float(T_b)
                EV_all[j]       = float(EV_b)
                # inactive types stay NaN
                CHI2_all[j, i_active_types] = np.asarray(CHI2_b)
                T_types_all[j, i_active_types] = np.asarray(T_types_b)
                EV_types_all[j, i_active_types] = np.asarray(EV_types_b)
                CHI2_comb_all[j] = _combined_chi2(CHI2_all[j], n_data_per_type[b])
                N_UNIQUE_all[j] = float(N_UNIQUE_b)
        else:
            # CPU path: transfer combined likelihoods to NumPy once per batch,
            # then post-process with NumPy (shared with the numpy backend).
            # Avoids jnp.sort(N=1M) which is ~54× slower than np.sort on CPU
            # and dominates wall-clock time.
            L_combined_np    = np.asarray(L_combined)              # (bsz, N)
            L_per_type_raw_np = [np.asarray(L_raw) for L_raw in L_raw_list]  # Nact × (bsz, N), de-normalized

            for b, j in enumerate(batch_js):
                L_types_b = [None] * Ndt
                for k, i in enumerate(i_active_types):
                    L_types_b[i] = L_per_type_raw_np[k][b]

                i_use, T, T_types, EV, EV_types, CHI2_current = _temper_sample_stats(
                    L_combined_np[b], L_types_b, active_mat[b], n_data_per_type[b],
                    log_norm_const_b[b], False,
                    autoT_arr, T_base_arr, per_type_T, T_N_above, T_P_acc_level, nr, use_N_best)

                i_use = idx[i_use]

                i_use_all[j]    = i_use
                T_all[j]        = T
                EV_all[j]       = EV
                CHI2_all[j]     = CHI2_current
                T_types_all[j]  = T_types
                EV_types_all[j] = EV_types
                CHI2_comb_all[j] = _combined_chi2(CHI2_current, n_data_per_type[b])
                N_UNIQUE_all[j] = len(np.unique(i_use))

        if progress_callback is not None:
            try:
                progress_callback(batch_end, nump,
                                  {'phase': 'sampling',
                                   'status': 'Rejection sampling (%d/%d data points)' % (batch_end, nump)})
            except Exception:
                pass

    out = (
        i_use_all, T_all, EV_all,
        CHI2_all, N_UNIQUE_all, ip_range,
    )
    if return_per_type:
        out = out + ({'T_types': T_types_all, 'EV_types': EV_types_all,
                      'CHI2_comb': CHI2_comb_all},)
    return out

# Fixes that change results (after 1.0.6)

Bugs fixed on the branch `cleanup` that change numbers, files, figures or behaviour. The IDs refer to
`CLAUDE_FINDINGS.md`. Most fixes have a regression test.

A default inversion (`use_N_best=0`, Gaussian or multinomial data written by this library) gives the same posterior
as before.

## Inversion

| ID | Before | Now |
|---|---|---|
| S1 | `use_N_best` ranked realizations on the unweighted misfit, separately for each data type, and could drop the best one. | The N realizations with the largest likelihood of all data types combined are kept. |
| new | With `autoT=1` and `use_N_best` <= `T_N_above` (default 10) the temperature became about 1e14, and all prior realizations were accepted. | The temperature is estimated from the N best. |
| S2 | `use_N_best` was ignored with `backend='jax'`. | Works as with NumPy, on CPU and GPU. |
| S4 | `use_N_best` equal to the prior size or larger raised an error. | All realizations are used. |
| S3 | A data type without `noise_model`, or with an unknown one, was ignored. The "posterior" was then random prior realizations. | `ValueError`. |
| S5 | `integrate_rejection_range(useRandomData=False)` returned row numbers instead of prior indices. | `i_use` always refers to the prior; `useRandomData` has no effect. |
| S8-S10 | `integrate_rejection_range`: `N_use` < N or a list `idx` failed; default data ids started at 0. | Both work; default ids are those of the data (1, 2, ...). |
| S11 | JAX in 64-bit mode still used float32 for full covariance and multinomial data. | float64. |
| H30 | One `d_std` row for all soundings (`[1, Nd]`, as documented) failed. | Works. |
| S15 | `compute_hypothesis_probability` returned mode 0 for soundings without evidence. | Mode -1. |

## Statistics

| ID | Before | Now |
|---|---|---|
| A2 | `entropy` was NaN if a probability was 0. | 0 log 0 = 0, so a certain outcome has entropy 0. |
| A3 | `posterior_cumulative_thickness` gave values for soundings that were not inverted. | NaN. |

## Forward modelling

| ID | Before | Now |
|---|---|---|
| F1 | anemone with a GEX *dictionary* (or if libaarhusxyz could not read the file) left out `GateTimeShift` and `MeaTimeDelay`, about 1 microsecond for tTEM. | Same gate times as from the file; a warning if the fallback reader is used. |
| F2 | anemone and SimPEG rounded a varying flight height to 1 m, so heights below 0.5 m became 0 (errors up to 9 %). | 0.1 m bins below 5 m (`altitude_bin_width / 10` below `5 * altitude_bin_width`). More setups, so a slower first call, when heights below 5 m vary. |
| F3 | `forward_em(is_log=True, method='ga-aem')` returned linear data. | log10, as the other backends. |
| F4 | GA-AEM returned `(1, n_gates)` for one model in `forward_em`. | `(n_gates,)`, as the other backends. |
| F5-F8 | GA-AEM: a GEX dictionary failed, STM files without GEX needed 41 gates, no system returned -1, a wrong number of heights was accepted. | The first two work, the last two raise `ValueError`. |

## Files

| ID | Before | Now |
|---|---|---|
| A1 | `/M2` of `prior_model_smooth` and `prior_model_blocky` held the layer tops from the surface, i.e. each interface one layer too high. | The interface depths, as in `prior_model_layered`. `/M1`, used for the forward model, is unchanged. |
| A41 | `/M2` of `prior_model_sharp` had NaN between depths and resistivities. | NaN only at the end, as in `prior_model_layered`. |
| A4 | `prior_set(cmap=array)` stored a (4, N) array transposed. | Stored as given; (N, 4) is still accepted. |
| H1 | `merge_posterior` kept only the last prior, also if the priors differed. | `ValueError` if the model parameters differ; the first prior is used if only the data differ. |
| H2 | `merge_posterior` wrote only `i_use`, `T` and `EV`. | Also CHI2, N_UNIQUE, the posterior statistics, geometry and settings. |
| H3 | `merge_prior` dropped the depths `x` if the numbers of layers differed. | From the file with most layers; a warning if the depths do not agree. |
| H4 | `load_data(ii=...)` returned the covariances of all soundings, and needed sorted `ii`. | Those of `ii`, in any order. |
| H7 | A 1-D `i_use` was stored as (N,) by `save_data_multinomial`. | (N, 1). |
| H9 | `xyz_to_h5` wrote negative `d_std` for negative data. | Positive. Inversion results are not affected. |

## Figures

| ID | Before | Now |
|---|---|---|
| P1 | `plot_profile(i_plot_realization=...)` could draw realizations at the wrong soundings with `xaxis='x'` or `'y'`. | Sorted with the soundings. |
| P2 | `plot_data_xy(uselog=True)` drew missing data as 1e-12, which also set the colour scale. | Left out. |
| P3 | `gap_threshold` also hid the sounding after each gap. | Only the column drawn across the gap is hidden. |
| P4 | `plot_data_prior_post` ignored `Dkey` and failed for ids such as 1 and 3. It did not use `id_prior`. | All three work. |
| P5, P6 | Error bars were wrong or missing for data with a covariance; `plot_data` failed. | Standard deviations from the diagonal of `Cd`. |
| P7 | `plot_data` always drew D2-D5 as lines. | `plType` is used, except for data with one channel. |
| P8 | Without `/M1/LogStd` (old files) `Std` was shown as `LogStd`. | Labelled `Std`, with its own colour scale. |
| P9 | `plot_prior_stats` and `plot_post_stats` assumed class ids 1..n in histograms and colour bars. | Any class ids. |
| Q2 | One sounding that was not inverted saturated `query_percentile_plot`. | NaN is ignored. |
| P11 | The stats panel of `plot_profile` was wider than the profile if the entropy/std panel was off. | Same width. |
| P12 | Without a colormap in the prior, boreholes had other colours than the classes in the profile. | Same colours. |
| P16 | `plot_profile` of a scalar parameter was empty for `['realization']`, and had no axes for `['value']`. | Both are drawn. |
| P17 | `plot_prior_stats`/`plot_post_stats` drew scalar parameters with the value axis upside down. | Values increase upwards. |
| P24 | `post_to_voronoi_columns`: `key='KL'` used the resistivity limits, `key='P'` showed only the first class. | Own limits for KL; `ValueError` for P. |
| P25 | `plot_prior_stats(panels=['stats'])` of a class model had no legend. | Legend with the classes. |

## Errors instead of silent failures

These calls printed a message, or nothing, and continued. They now raise an exception.

| ID | Call | Now |
|---|---|---|
| A6 | `integrate_update_prior_attributes` with a missing file (it ended the Python session). | `FileNotFoundError` |
| A14 | `synthetic_case` with an unknown `case`. | `ValueError` |
| A16 | `integrate_posterior_stats` on a file without `f5_prior`. | `ValueError` |
| S17 | An unknown `backend` or `REJECTION_BACKEND` (NumPy was used). | `ValueError` |
| Q1 | An LLM answer without constraints or metric (gave probability 1 everywhere). | `ValueError` |
| Q4 | `query_plot` with a percentile query. | `ValueError` naming `query_percentile_plot` |
| Q6 | Misspelled keys in a query (the default value was used). | `ValueError` |
| H5 | `post_to_csv` without posterior statistics. | `KeyError` |
| H15 | `copy_hdf5_file(N=...)` smaller than a DATA or POST file (gave an inconsistent file). | `ValueError` |
| F14 | `prior_data_*` with a GEX or STM file that does not exist. | `FileNotFoundError` |
| F15 | GA-AEM or SimPEG called directly with a GEX that needs a system response (the placeholder waveform was used). | `ValueError`; `forward_em` and `prior_data_em` handle it |
| P13, P14 | `plot_profile` with unknown panel names or `key`, or the function for the other type of model. | `ValueError` |

## Other changes in behaviour

| ID | Now |
|---|---|
| S6, S7 | `progress_callback(current, total, info)` always has three arguments. Before, JAX used two. |
| S12, S13 | `Ncpu` also limits the posterior statistics. Parallel runs show one progress bar. |
| S16 | `id_use` may be a tuple or an array. By default the data ids in the file are used, also if they are not 1, 2, 3, ... |
| H6 | `save_data_gaussian` accepts one number for `d_std` or `D_std`. |
| H8 | `save_data_multinomial` never overwrites `/D99`. |
| H10 | `download_file(use_checksum=...)` is removed: it always deleted the file. |
| H11, A12 | File names with dots are no longer cut at the first dot (`merge_data`, `timing_plot`). |
| H16-H18 | `load_prior_model` limits `N_use` to the prior size; `copy_prior` accepts indices in any order. |
| F11 | anemone could reuse the setup of another system if the waveforms had more than 1000 values and differed only in the middle. |
| F13 | An existing `/D{id}` is found before the forward computation, not after it. |
| F16 | GA-AEM prior data have the attributes `id` and `is_log`. |
| A10, H44 | The lithology prior and the geometry are compressed as other arrays. Coordinates are still stored as float64. |
| A13 | Benchmarks compute the posterior statistics with the tested number of processors. |
| - | `integrate_rejection` uses `backend='auto'` by default: JAX if there is a GPU and it suits the data, else NumPy as before. On such a computer the posterior samples differ from before (other random numbers); T and EV are the same. `backend='numpy'` or `REJECTION_BACKEND=numpy` gives the old behaviour. |
| - | With `backend='jax'`, the result for a given `np.random.seed` no longer depends on whether JAX was imported before. |
| - | On Linux, the workers of the NumPy backend and GA-AEM are started with 'spawn' instead of 'fork' once JAX is running, since forking could deadlock. |
| X59 | The default LLM of `query_from_text`, `title_from_json` and `query_test_llm` is `claude-sonnet-5-6` (was 4-6), so a text can be translated to another query. The token limits are higher, since this model always thinks first. |

## Removed and deprecated

| ID | Change |
|---|---|
| S20 | `/EV_post` and `/EV_post_mean` (always NaN) are no longer written to POST files. `integrate_rejection_range`, `integrate_rejection_range_jax` and `integrate_posterior_main` return two values fewer. |
| - | Removed: `likelihood_gaussian_diagonal_old`, `likelihood_multinomial_old`, `test_read_usf`, `prior_data` (always raised an error). |
| A18, A19, H19, F18, F19 | Removed functions that were not exported and never called: `sample_from_posterior`, `comb_cprob`, `allocate_large_page`, `compute_P_obs_from_log`, `download_file_old`, `get_process_handle_count`, `used_gate_count`, and the second copy of `rescale_P_obs_temperature` in `integrate.integrate`. |
| A20, H20, F20 | Give a `DeprecationWarning`: `get_hypothesis_probability` (use `compute_hypothesis_probability`), `hdf5_scan` (use `hdf5_info`), `read_usf_mul` (use `read_usf`), `read_gex2` (use `read_gex`), `sample_posterior_multiple_hypotheses`, `describe_gex2`. |

## Plot defaults

| ID | Before | Now |
|---|---|---|
| P52 | `plot_data`, `plot_data_prior`, `plot_prior_stats`, `plot_post_stats` and `plot_cumulative_probability_profile` saved a PNG by default. | `hardcopy=False` in all plots. |
| P48 | A continuous model without `clim` and `cmap` had other colours in maps and statistics (jet, 10-500) than in profiles. | The resistivity colours and 0.1-2600 in all plots (`h5_get_clim_cmap`). |
| P49 | Colour bars of class models were padded twice, so the bands had different heights. | Half a class outside the first and last class. |
| P50 | In class profiles, `clim` was only used if the prior had none, and `cmap` was ignored. | The arguments are used, as in continuous profiles. |
| P55 | Profiles used the depth attribute `z`, other plots `x`. KL had three colour scales. | `z` if it exists, else `x`. KL from 0 to its 99th percentile. |
| P56 | `plot_data_xy` used km. The continuous profile was always logarithmic. | Metres, as other maps. Linear if the lower colour limit is not positive. |
| P54 | `plot_posterior_cumulative_thickness(property='relstd')` was labelled in metres. | Labelled as a relative standard deviation. |

`i1`/`i2` (P51), return values and `plt.show()` (P53) are unchanged.

## Examples

| ID | Example | Change |
|---|---|---|
| X1 | 7 examples with noise inflation | The GEX file name is stored in the new data file (`f_gex=`; `file_gex=` was ignored). |
| X2 | `integrate_daugaard_multi_prior.py` | Compares the valley prior with the standard prior. It compared two halves of the valley prior. |
| X3 | `integrate_paper_daugaard_supp.py` | The WorkBench profiles show the WorkBench standard deviation. They showed the one from INTEGRATE. |
| X4 | Sdr. Felding (two) and Daugaard with two priors | Overburden is the thickness above the first raw material, not all other material, so the volumes are smaller. |
| X17 | `integrate_query.py` | Clay is class 4. Class 2 is sand. |
| X54 | The two Daugaard raw-material examples | The classes come from an LLM only if `useLLM = True`, not whenever an API key is set. |
| X55 | Daugaard with two priors | Only the tTEM data are annealed, as in the other raw-material examples. |
| - | `integrate_synthetic_case.py` | The Std panel shows the standard deviation of log10(resistivity), which its colour scale is made for. |

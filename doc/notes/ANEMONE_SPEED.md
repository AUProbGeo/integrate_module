# anemone speed: what comes from anemone, what from INTEGRATE

Status (2026-12-19): anemone-core 0.1.1 (GitHub rev 60ad16a),
`integrate/anemone_forward.py` on `develop`. Timings on a laptop GPU (NVIDIA
RTX PRO 2000 Blackwell Laptop, 8 GB), the device `ig.forward_em` picks by
default when CUDA is available, unless stated otherwise.

## Where the time goes

Each anemone setup is made for one GEX, one Tx height, one device and one
tolerance. Measured on the SKYTEM_REF system (SkyTEM dual moment, 40 layers),
one fixed height, GPU:

| models at one height | `gate_integration='centre'` | `'boxcar'` |
|---|---|---|
| 20    | 2.4 s | 7.9 s  |
| 1 000 | 2.9 s | 8.2 s  |
| 5 000 | 4.9 s | 10.3 s |

- **Setup per height:** about 2.4 s for centre and 7.7 s for boxcar.
- **Each extra model at that height:** about 0.5 ms.
- One setup costs as much as computing 5 000–15 000 models, so the total time
  is mostly the number of setups.

The first call in a Python session also has about 4 s of one-time start-up.

On the CPU of the same laptop a model costs about 5–6.5 ms (boxcar, 20 000
models), so roughly 10–15 times more than on the GPU.

## Why a small test is slow and a large data set is fast

| | SKYTEM_REF test | Large survey (about 67 000 soundings) |
|---|---|---|
| models | 20 | 66 870 |
| distinct heights | 20 (exact heights) | about 135 (1 m bins, 12–148 m) |
| models per setup | 1 | about 500 |
| setup time | 20 × 2.4 s = 48 s | 135 × 2.4 s ≈ 5 min |
| model time | about 0 | 66 870 × 0.5 ms ≈ 33 s |
| **time per sounding** | **about 3 s** | **about 5 ms** |

- **The wall times in `skytem_forward_test.py` and
  `skytem_variable_flight_height.py` measure setup cost, not model cost.** Each
  model has its own height, and so its own setup. They say nothing about speed
  on a real prior.
- **GA-AEM looks fastest in those examples only because it has almost no
  setup.** At scale anemone, at about 0.5 ms per model, is likely faster. GA-AEM's
  cost per model at scale was not measured here.
- **SimPEG behaves like anemone:** most of its cost is a setup per height.
- **The accuracy results are unaffected.** Every model's response is computed
  in full regardless of how setups are shared.

## `batch_size`

20 000 models, boxcar, on the GPU above:

| `batch_size` | fixed height | `rescale_height=True` | peak GPU memory |
|---|---|---|---|
| 100            | 0.34 ms/model | 0.53 ms/model | 0.15 GB |
| 500            | 0.43          | 0.68          | 0.22–0.29 GB |
| 1000 (default) | 0.45          | 0.69          | 0.43–0.55 GB |
| 4000           | 0.46          | 0.73          | 1.7–2.1 GB |
| 20000          | out of memory | out of memory | – |

- A larger batch does not help on this GPU, and the smallest was the fastest.
- anemone computes in float64, which laptop and consumer GPUs run far slower
  than float32. The GPU is therefore limited by arithmetic already at 100
  models, and a larger batch only adds memory traffic.
- Memory grows by about 0.5 GB per 1000 models in a batch.
- Without `rescale_height`, models are grouped per height bin first, and a bin
  with fewer models than `batch_size` is one batch anyway.
- Only this GPU was tested. On a GPU with full float64 speed (such as an A100
  or H100), larger batches may pay off.

## Speed-ups in anemone-core (the physics engine)

| speed-up | what it does |
|---|---|
| Precomputed transform matrix (`H2t`) | Builds the waveform, gate integration, Fourier and Hankel transforms into one matrix during setup. Each model then costs one layered-earth kernel evaluation and one matrix multiply. This is why a model costs only about 0.5 ms. |
| Kernel pruning (`tolerance`, default 1e-6) | Drops wavenumber/frequency terms that don't matter for the result. A larger tolerance is faster but less accurate. |
| Vectorized PyTorch | Many models are evaluated together in one tensor operation, on CPU or GPU (`cuda`/`mps`). |
| Merged moments | LM and HM share one set of wavenumbers and frequencies, so a dual-moment system needs one kernel evaluation. |

## Speed-ups in INTEGRATE (`integrate/anemone_forward.py`)

| speed-up | what it does |
|---|---|
| `rescale_height=True` | One setup for all flight heights, at the lowest height. The kernel is shifted to each model's height with `exp(-2·dh·λ)`, using anemone's internals. |
| `altitude_bin_width` (default 1 m) | Rounds heights into bins and makes one setup per bin instead of one per height. `0` gives one setup per distinct height. |
| Grouping models by height | Runs all models with the same height (or bin) through one setup. |
| Setup cache | Keeps setups between calls, so a second call with the same GEX, height and device doesn't rebuild them. On GPU it drops the least recently used setups when memory runs low. |
| Layer compression | Merges adjacent layers with identical resistivity before forwarding. The result is the same, with fewer layers to compute. |
| Batching (`batch_size`, default 1000) | Sends models to anemone in blocks to limit memory, especially on GPU. |
| Device selection | Uses `cuda`, then `mps`, then `cpu`, whichever is available, unless you set `device` or `EM_FORWARD_DEVICE`. |

Summary:

- **anemone** makes each model cheap, about 0.5 ms once a setup exists.
- **INTEGRATE** makes sure as few setups as possible are needed, and reuses
  them.
- A large survey is fast because of both. In a small test with one model per
  height, only anemone's part helps. INTEGRATE's grouping has nothing to group
  except with `rescale_height=True`.

## `rescale_height=True`

`rescale_height` is an INTEGRATE option. anemone-core knows nothing about it.

**Where you can use it:**
- `ig.forward_em(..., method='anemone', rescale_height=True)`
- `ig.prior_data_em(f_prior_h5, file_gex, method='anemone', rescale_height=True)`.
  This also records `rescale_height` as an attribute in the prior-data HDF5
  file.
- With `method='ga-aem'` or `method='simpeg'` the option is ignored.

**How it works** (`_forward_rescaled_height` in `anemone_forward.py`):
1. It builds one anemone setup at the lowest flight height, with
   `tolerance/10` to keep enough kernel terms for the higher heights.
2. For each model it computes the layered-earth response for that setup's
   wavenumbers.
3. It multiplies that response by `exp(-2·dh·λ)`, where `dh` is the model's
   height above the lowest height. Tx and Rx both move up by `dh`, so the signal
   travels `2·dh` further.
4. The primary field depends only on the Tx–Rx offset, so it is added
   unchanged.

**Accuracy:**
- The height shift is exact for a 1D layered earth. The only approximation is
  that the setup's internal choices are made at the lowest height.
- On SKYTEM_REF, with a height spread of 67 m, it matched one setup per exact
  height to within 0.003 %, and had the same error against AarhusInv
  (median |err| 0.48 %).
- That difference does not grow with `dh`: it is as large at `dh = 0`, where
  nothing is rescaled, as at `dh = 67 m` (median 4e-6 %, max 0.0034 %). It
  comes from the `tolerance/10` of the single setup, not from the rescaling.
  `skytem_variable_flight_height.py` (section 7) shows this per sounding.
- **The accuracy depends on the lowest height, not on the spread.** Rescaled
  against exact, max difference relative to the peak (tTEM system file, 8-layer
  test models; the 20–120 m case is `test_varying_height_rescale` in
  `tests/test_anemone_core.py`):

  | heights | max diff / peak |
  |---|---|
  | 20–120 m (lowest 20 m) | 3e-7, falling with height |
  | 0–40 m (lowest 0 m) | 1e-2 at 5–10 m, 1e-3 at 20 m, 2e-4 at 40 m |

  SkyTEM (lowest 26 m, spread 67 m) and Diamond (lowest 20 m, spread 45 m)
  behave like the airborne tTEM case. On the DIAMOND_REF soundings (lowest
  9.5 m, spread 32 m) the rescaled run matches exact heights to at most 0.004 %
  at any gate (median 6e-6 %), see `diamond_variable_flight_height.py`.
- The old `UserWarning` for a height spread over 30 m ("a few percent of the
  peak at 45 m") was removed (2026-12-19): it could not be reproduced and
  pointed at the wrong cause.
- `rescale_check=True` (off by default) makes exact setups at about 10 %, 50 %
  and 100 % of the height range, forwards the nearest model at each, and warns
  if the rescaled response differs by more than 1e-3 of the peak of a moment.
  It costs three extra setups (1–8 s each). The result is in
  `forward_anemone.last_rescale_check`. The worst error sits just above a low
  reference height, which is why the check doesn't look at the top only.

**Speed on SKYTEM_REF** (boxcar, 20 soundings at 20 heights): 12 s with
`rescale_height=True` against 243 s with one setup per height.

**Caveat:** it relies on anemone internals (`rte_raiche1999`, `Forward.H2t`,
`Forward.lamda`, `Forward.primary`). Every call first checks that the
rescaled path reproduces anemone's own result at `dh=0`, and raises a
`RuntimeError` if it doesn't. A change in anemone therefore fails loudly
instead of giving wrong numbers. Re-check after each anemone-core update (see
`ANEMONE_UPDATE.md`).

## Related examples

- `examples/gallery/45_forward/skytem_forward_test.py`
- `examples/gallery/45_forward/skytem_variable_flight_height.py`
- `examples/gallery/45_forward/ttem_forward_test.py`

# Changes that affect `integrate_ui`

Changes on the branch `cleanup` that `integrate_ui` needs to follow. `integrate_ui` itself is not changed.

| Change in `integrate_module` | Where in `integrate_ui` | Effect |
|---|---|---|
| New POST files have no `/EV_post` and `/EV_post_mean` (they were always NaN). | `adapter/data_arrays.py:98`, `adapter/post_arrays.py:109` and `:1457`, `adapter/library.py:131` | The two names can be removed from the lists of maps. |
| `use_N_best` ranks by the total likelihood, not by the unweighted misfit. | Help text of `use_N_best` | The text is out of date. |
| New plot defaults: `h5_get_clim_cmap` returns the resistivity colours and [0.1, 2600] for a continuous model without `clim` and `cmap` (was jet and [10, 500]), and at least half a class outside the first and last class for a class model. KL is shown from 0 to its 99th percentile. `plot_data_xy` is in metres. | `adapter/post_arrays.py`, and golden references of these plots | The interactive plots may differ from the library figures. |
| `hardcopy=False` is the default in all plots. | `adapter/render_worker.py` passes it already | None expected. |
| Profiles mask gaps by the distance along the profile. | Profile golden reference with `gap_threshold=100` | May have to be made again. |

After stage 2 the backend tests of `integrate_ui` gave the same 14 failures as before the clean-up. They have not been
run since.

"""ig.query_volume: totals of a query over a set of soundings, per sounding
('sounding') or per realization ('realization'), from any i_use-like dataset."""
import h5py
import numpy as np
import pytest

pytest.importorskip("shapely")
import integrate as ig  # noqa: E402

# Prior M1: 3 layers of 10 m (z = 0, 10, 20, 30), lithology classes.
#   row 0: [5, 5, 5]  -> 30 m of class 5
#   row 1: [1, 5, 5]  -> 20 m of class 5, 10 m overburden (class 1)
#   row 2: [1, 1, 1]  ->  0 m of class 5
M1 = np.array([[5, 5, 5, 5],
               [1, 5, 5, 5],
               [1, 1, 1, 1]], dtype=float)
Z = np.array([0.0, 10.0, 20.0, 30.0])
Q_RAW = {"metric": {"im": 1, "classes": [5], "thickness_mode": "cumulative"}}
Q_THIN_OVB = [{"im": 1, "classes": [1], "thickness_mode": "cumulative",
               "thickness_comparison": "<", "thickness_threshold": 5.0}]
AREA = {'mask': np.array([True, True]), 'cell_area': np.array([100.0, 200.0])}


@pytest.fixture
def f_post(tmp_path):
    f_prior = tmp_path / "prior.h5"
    with h5py.File(f_prior, "w") as f:
        d = f.create_dataset("M1", data=M1)
        d.attrs["x"] = Z
        d.attrs["is_discrete"] = 1
    f_post = tmp_path / "post.h5"
    with h5py.File(f_post, "w") as f:
        f.attrs["f5_prior"] = str(f_prior)
        f["i_use"] = np.array([[0, 1], [1, 2]])          # 2 soundings x 2 realizations
        f["i_use_3d"] = np.array([[0, 2], [0, 2]])       # fully correlated realizations
        f["UTMX"] = np.array([0.0, 10.0])
        f["UTMY"] = np.array([0.0, 0.0])
    return str(f_post)


def test_realization_sums_each_column(f_post):
    # columns: r0 = 30*100 + 20*200 = 7000, r1 = 20*100 + 0*200 = 2000
    V, meta = ig.query_volume(f_post, Q_RAW, area=AREA, method='realization',
                              percentiles=[0, 100], showInfo=0)
    assert np.allclose(meta['V_real'], [7000.0, 2000.0])
    assert np.allclose(V, [2000.0, 7000.0])
    assert meta['unit'] == 'm3' and meta['area_m2'] == 300.0


def test_i_use_key_selects_dataset(f_post):
    # i_use_3d: r0 = 30*300 = 9000, r1 = 0
    _, meta = ig.query_volume(f_post, Q_RAW, area=AREA, method='realization',
                              i_use_key='i_use_3d', showInfo=0)
    assert np.allclose(meta['V_real'], [9000.0, 0.0])
    with pytest.raises(KeyError, match="i_3d_real"):
        ig.query_volume(f_post, Q_RAW, area=AREA, i_use_key='i_3d_real', showInfo=0)


def test_sounding_matches_region_volumes_and_same_mean(f_post):
    pct, _ = ig.query(f_post, Q_RAW)
    V_s, meta_s = ig.query_volume(f_post, Q_RAW, area=AREA, showInfo=0)
    assert meta_s['method'] == 'sounding' and meta_s['V_real'] is None
    assert np.allclose(V_s, ig.region_volumes(pct, AREA))
    _, meta_r = ig.query_volume(f_post, Q_RAW, area=AREA, method='realization', showInfo=0)
    assert meta_s['mean'] == pytest.approx(meta_r['mean'])     # 4500 both ways


def test_constraints_only_gives_area(f_post):
    # overburden < 5 m only in prior row 0: sounding 0 r0 -> 100 m^2; sounding 1 never
    _, meta = ig.query_volume(f_post, {"constraints": Q_THIN_OVB}, area=AREA,
                              method='realization', showInfo=0)
    assert meta['unit'] == 'm2'
    assert np.allclose(meta['V_real'], [100.0, 0.0])


def test_metric_gated_by_constraints(f_post):
    # producible: class-5 thickness only where overburden < 5 m -> only row 0 counts
    q = dict(Q_RAW, constraints=Q_THIN_OVB)
    _, meta = ig.query_volume(f_post, q, area=AREA, method='realization', showInfo=0)
    assert np.allclose(meta['V_real'], [3000.0, 0.0])
    pct, _ = ig.query(f_post, dict(q, percentiles=[0, 100]))     # same gating per sounding
    assert np.allclose(pct, [[0.0, 30.0], [0.0, 0.0]])


def test_sounding_cell_area_grid():
    from shapely.geometry import box
    X, Y = [a.ravel().astype(float) for a in np.meshgrid(np.arange(5) * 10, np.arange(5) * 10)]
    A, cells, boundary = ig.sounding_cell_area(X, Y)
    assert A.sum() == pytest.approx(boundary.area)               # cells tile the outline
    assert A[12] == pytest.approx(100.0)                         # interior 10 x 10 cell
    A_poly, _, _ = ig.sounding_cell_area(X, Y, polygon=box(0, 0, 20, 20))
    assert A_poly.sum() == pytest.approx(400.0)


def test_area_selection_default_and_by_index(tmp_path, f_post):
    # 3 x 3 grid of soundings, all realizations = prior row 0 (30 m of class 5)
    X, Y = [a.ravel().astype(float) for a in np.meshgrid([0, 10, 20], [0, 10, 20])]
    with h5py.File(f_post) as f:
        f_prior = f.attrs["f5_prior"]
    f_grid = str(tmp_path / "post_grid.h5")
    with h5py.File(f_grid, "w") as f:
        f.attrs["f5_prior"] = f_prior
        f["i_use"] = np.zeros((9, 3), dtype=int)
        f["UTMX"], f["UTMY"] = X, Y
    V_all, meta = ig.query_volume(f_grid, Q_RAW, showInfo=0)
    assert meta['n_sounding'] == 9
    assert V_all[1] == pytest.approx(30.0 * meta['area_m2'])
    _, meta4 = ig.query_volume(f_grid, Q_RAW, area=[4], showInfo=0)
    assert meta4['n_sounding'] == 1 and meta4['mean'] == pytest.approx(30.0 * 100.0)


def test_query_probability_unchanged(f_post):
    P, meta = ig.query(f_post, {"constraints": Q_THIN_OVB})
    assert np.allclose(P, [0.5, 0.0])
    assert meta['i_use_key'] == 'i_use'


# --- LLM translation: volume queries (no LLM call; the parsed response is mocked) ---

from integrate.integrate_query import _build_llm_system_prompt, _normalize_llm_query  # noqa: E402

METRIC = {"im": 1, "classes": [5], "thickness_mode": "cumulative"}


def test_normalize_volume_metric_and_constraints():
    q, interp = _normalize_llm_query({"interpretation": "producible", "query_type": "volume",
                                      "metric": METRIC, "constraints": Q_THIN_OVB})
    assert interp == "producible"
    assert q == {"query_type": "volume", "metric": METRIC, "constraints": Q_THIN_OVB,
                 "percentiles": [5, 50, 95]}


def test_normalize_volume_area_only_and_empty():
    q, _ = _normalize_llm_query({"query_type": "volume", "constraints": Q_THIN_OVB,
                                 "percentiles": [10, 90]})
    assert q == {"query_type": "volume", "constraints": Q_THIN_OVB, "percentiles": [10, 90]}
    with pytest.raises(ValueError):
        _normalize_llm_query({"query_type": "volume", "percentiles": [50]})


def test_normalize_percentile_keeps_constraints_probability_unchanged():
    q, _ = _normalize_llm_query({"query_type": "percentile", "metric": METRIC,
                                 "constraints": Q_THIN_OVB})
    assert q == {"metric": METRIC, "percentiles": [5, 50, 95], "constraints": Q_THIN_OVB}
    q, _ = _normalize_llm_query({"query_type": "percentile", "metric": METRIC})
    assert "constraints" not in q
    q, _ = _normalize_llm_query({"query_type": "probability", "constraints": Q_THIN_OVB})
    assert q == {"constraints": Q_THIN_OVB}


def test_query_routes_volume_dict(f_post):
    q, _ = _normalize_llm_query({"query_type": "volume", "metric": METRIC})
    V, meta = ig.query(f_post, q, area=AREA, method='realization', showInfo=0)
    assert meta['method'] == 'realization' and np.allclose(meta['V_real'], [7000.0, 2000.0])
    _, meta3 = ig.query(f_post, q, area=AREA, method='realization', i_use_key='i_use_3d',
                        showInfo=0)
    assert np.allclose(meta3['V_real'], [9000.0, 0.0])
    with pytest.raises(TypeError, match="volume"):
        ig.query(f_post, Q_RAW, area=AREA)          # volume-only kwargs on a percentile query


def test_prompt_describes_volume(f_post):
    with h5py.File(f_post) as f:
        f_prior = f.attrs["f5_prior"]
    prompt = _build_llm_system_prompt(f_prior)
    assert '"volume"' in prompt and '"query_type": "volume"' in prompt
    assert prompt.index("## Metric fields") < prompt.index("## Examples") < prompt.index("Example 9")

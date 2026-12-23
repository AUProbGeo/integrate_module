"""filter_data: outliers, soundings with few data and noise inflation, in a new data file."""
import os

import h5py
import numpy as np
import pytest

import integrate as ig

NAN = np.nan


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def save(d_obs, std=1.0, line=None, f_data_h5="DATA.h5", id=1, **kwargs):
    d_obs = np.array(d_obs, dtype=float)
    ns = len(d_obs)
    if "Cd" not in kwargs:
        kwargs["D_std"] = np.where(np.isnan(d_obs), NAN, np.broadcast_to(std, d_obs.shape))
    ig.save_data_gaussian(d_obs, id=id, f_data_h5=f_data_h5, f_gex="A.gex",
                          UTMX=500000.25 + np.arange(ns), UTMY=np.zeros(ns),
                          LINE=np.ones(ns) if line is None else np.array(line),
                          ELEVATION=np.zeros(ns), showInfo=-1, **kwargs)
    return f_data_h5


def read(f_h5, key):
    with h5py.File(f_h5, "r") as f:
        return f[key][()]


def outliers(values, k=3, **kwargs):
    """Indices of the soundings where the (single) channel is removed."""
    f_out = ig.filter_data(save(np.reshape(values, (-1, 1)), **kwargs), outlier_std=k, showInfo=-1)
    removed = np.isnan(read(f_out, "D1/d_obs")[:, 0])
    if "Cd" not in kwargs:
        np.testing.assert_array_equal(np.isnan(read(f_out, "D1/d_std")[:, 0]), removed)
    return list(np.where(removed & ~np.isnan(values))[0])


@pytest.mark.parametrize("values, expected", [
    ([10, 10, 20, 10, 10], [2]),          # above both neighbours
    ([10, 10, 0, 10, 10], [2]),           # below both neighbours
    ([10, 10, 20, 20, 20], []),           # a step: differs from one neighbour only
    ([0, 10, 20, 30, 40], []),            # a steady trend differs from both, but is no spike
    ([10, 10, 14, 10, 10], []),           # 4 is less than 3*sqrt(2)
    ([10, 10, 14.3, 10, 10], [2]),        # 4.3 is more
    ([20, 10, 10, 10, 20], []),           # the ends of the line
    ([10, 10, 20, NAN, 10], []),          # a NaN neighbour
    ([10, 20], []),                       # too few soundings
])
def test_outlier(values, expected):
    assert outliers(values) == expected


def test_outlier_needs_neighbours_on_the_same_line():
    assert outliers([10, 10, 20, 10, 10], line=[1, 1, 1, 2, 2]) == []


def test_outlier_is_relative_to_the_noise():
    d_obs = np.full((5, 2), 10.0)
    d_obs[2] = 20
    f_out = ig.filter_data(save(d_obs, std=[1.0, 5.0]), outlier_std=3, showInfo=-1)
    removed = np.isnan(read(f_out, "D1/d_obs"))
    assert removed[2, 0] and np.sum(removed) == 1   # only the value, only the precise gate


def test_outlier_uses_the_noise_before_inflation():
    f_out = ig.filter_data(save([[10], [20], [10]]), outlier_std=3, noise_inflate=100, showInfo=-1)
    assert np.isnan(read(f_out, "D1/d_obs")[1, 0])


@pytest.mark.parametrize("per_sounding", [False, True])
def test_covariance(per_sounding):
    Cd = np.array([[1.0, 0.5], [0.5, 25.0]])
    if per_sounding:
        Cd = np.tile(Cd, (5, 1, 1)) * np.arange(1, 6)[:, None, None] / 3
    d_obs = np.full((5, 2), 10.0)
    d_obs[2] = 20
    d_obs[4] = NAN
    f_out = ig.filter_data(save(d_obs, Cd=Cd), outlier_std=3, Ndata_min=1, noise_inflate=2, showInfo=-1)
    np.testing.assert_array_equal(np.isnan(read(f_out, "D1/d_obs")),
                                  [[0, 0], [0, 0], [1, 0], [0, 0]])
    np.testing.assert_allclose(read(f_out, "D1/Cd"), 4 * (Cd[:4] if per_sounding else Cd))


def test_ndata_min():
    f_h5 = save([[1, 1, 1], [1, 1, NAN], [1, NAN, NAN], [NAN, NAN, NAN]])
    f_out = ig.filter_data(f_h5, Ndata_min=2, showInfo=-1)
    np.testing.assert_array_equal(read(f_out, "D1/d_obs"), [[1, 1, 1], [1, 1, NAN]])
    np.testing.assert_array_equal(read(f_out, "UTMX")[:, 0], [500000.25, 500001.25])
    assert len(read(f_out, "D1/i_use")) == len(read(f_out, "LINE")) == 2


def test_ndata_min_after_outliers():
    f_h5 = save([[10, 1], [20, 1], [10, 1]])
    f_out = ig.filter_data(f_h5, Ndata_min=2, outlier_std=3, showInfo=-1)
    np.testing.assert_array_equal(read(f_out, "UTMX")[:, 0], [500000.25, 500002.25])


def test_ndata_min_counts_all_data_types():
    f_h5 = save([[1, 1], [1, 1], [1, NAN], [NAN, NAN]])
    save([[1], [NAN], [1], [NAN]], id=2)
    P_obs = np.full((4, 2, 3), 0.5)        # 2 classes, 3 features
    P_obs[:3] = NAN
    ig.save_data_multinomial(P_obs, id=3, f_data_h5=f_h5, showInfo=-1)
    f_out = ig.filter_data(f_h5, Ndata_min=3, noise_inflate=2, outlier_std=1, showInfo=-1)
    np.testing.assert_array_equal(read(f_out, "UTMX")[:, 0], [500000.25, 500003.25])
    np.testing.assert_array_equal(read(f_out, "D3/d_obs"), P_obs[[0, 3]])


def test_noise_inflate():
    f_h5 = save([[1, 2], [3, NAN]], std=[0.5, 0.25])
    f_out = ig.filter_data(f_h5, noise_inflate=2, showInfo=-1)
    np.testing.assert_array_equal(read(f_out, "D1/d_std"), [[1, 0.5], [1, NAN]])
    np.testing.assert_array_equal(read(f_out, "D1/d_obs"), [[1, 2], [3, NAN]])


def test_the_rest_is_kept_and_the_input_is_unchanged():
    f_h5 = save([[1, 1], [1, NAN], [1, 1]], name="dBdT")
    with h5py.File(f_h5, "r+") as f:
        f["D1/i_lm"] = [0, 1, 2]           # as many as there are soundings: still not per sounding
        f["note"] = "text"
        f.attrs["survey"] = "X"
        f["UTMX"].attrs["unit"] = "m"
    with open(f_h5, "rb") as f:
        before = f.read()
    f_out = ig.filter_data(f_h5, Ndata_min=2, noise_inflate=2, outlier_std=3, showInfo=-1)
    with open(f_h5, "rb") as f:
        assert f.read() == before
    with h5py.File(f_h5, "r") as f, h5py.File(f_out, "r") as g:
        assert sorted(f) == sorted(g) and sorted(f["D1"]) == sorted(g["D1"])
        assert dict(f["D1"].attrs) == dict(g["D1"].attrs)
        assert g.attrs["survey"] == "X" and g["UTMX"].attrs["unit"] == "m"
        assert g["note"][()] == b"text"
        np.testing.assert_array_equal(g["D1/i_lm"][:], [0, 1, 2])
        assert g["D1/d_obs"].shape == (2, 2)
    assert ig.get_gex_file_from_data(f_out) == "A.gex"


@pytest.mark.parametrize("options, name", [
    ({}, "DATA_filtered.h5"),
    ({"noise_inflate": 2}, "DATA_NOISE2.h5"),
    ({"noise_inflate": 1.5, "Ndata_min": 1, "outlier_std": 3}, "DATA_OUTLIER3_NDATA1_NOISE1.5.h5"),
    ({"noise_inflate": 2, "f_data_out_h5": "new.h5"}, "new.h5"),
])
def test_output_name(options, name):
    assert ig.filter_data(save([[1], [1]]), showInfo=-1, **options) == name
    assert os.path.exists(name)


@pytest.mark.parametrize("options, match", [
    ({"noise_inflate": 0}, "noise_inflate"),
    ({"outlier_std": -1}, "outlier_std"),
    ({"Ndata_min": 2}, "at most 1"),
    ({"f_data_out_h5": "DATA.h5"}, "also an input file"),
])
def test_errors_write_nothing(options, match):
    save([[1], [1]])
    with pytest.raises(ValueError, match=match):
        ig.filter_data("DATA.h5", showInfo=-1, **options)
    assert os.listdir() == ["DATA.h5"]


def test_summary(capsys):
    d_obs = np.full((6, 2), 10.0)
    d_obs[1, 1] = 20          # an outlier in channel 1
    d_obs[5] = [10, NAN]      # too few data, and the only sounding on line 2
    f_h5 = save(d_obs, line=[1, 1, 1, 1, 1, 2])
    capsys.readouterr()
    ig.filter_data(f_h5, outlier_std=3, Ndata_min=1, noise_inflate=2, showInfo=-1)
    assert capsys.readouterr().out == ""
    ig.filter_data(f_h5, outlier_std=3, Ndata_min=2, noise_inflate=2, showInfo=1)
    out = capsys.readouterr().out
    for text in ("outlier_std=3, Ndata_min=2, noise_inflate=2",
                 "Soundings : 6 -> 4 (2 removed, 33.3%)",
                 "Lines     : 2 -> 1 (1 removed, 50.0%)",
                 "Values           : 11 -> 8 (3 removed, 27.3%)",
                 "as outliers    : 1, in 1 soundings",
                 "per channel    : 1: 1\n",
                 "with soundings : 2",
                 "Median noise std : 10% -> 20%"):
        assert text in out


def test_summary_other_data(capsys):
    f_h5 = save([[1, 2], [3, NAN]], Cd=np.eye(2))
    ig.save_data_multinomial(np.full((2, 2, 3), 0.5), id=2, f_data_h5=f_h5, showInfo=-1)
    ig.filter_data(f_h5, showInfo=1)
    out = capsys.readouterr().out
    assert "none (a copy)" in out and "D2 (multinomial)" in out
    assert "Values           : 6 -> 6 (unchanged)" in out


def save_em_height_borehole():
    """D1: EM (3 gates), D2: flight height, D3: borehole. Outliers in D1 and D2 of sounding 2."""
    d_em = np.full((6, 3), 10.0)
    d_em[2, 0] = 20
    d_em[4] = [10, 10, NAN]
    d_em[5] = NAN
    height = np.full((6, 1), 30.0)
    height[2] = 50
    P_obs = np.full((6, 2, 4), 0.5)
    f_h5 = save(d_em)
    save(height, id=2)
    ig.save_data_multinomial(P_obs, id=3, f_data_h5=f_h5, showInfo=-1)
    return f_h5, height, P_obs


@pytest.mark.parametrize("id_use", [1, [1], np.array([1])])
def test_id_use(id_use):
    f_h5, height, P_obs = save_em_height_borehole()
    f_out = ig.filter_data(f_h5, outlier_std=3, Ndata_min=2, noise_inflate=2, id_use=id_use, showInfo=-1)
    assert f_out == "DATA_ID1_OUTLIER3_NDATA2_NOISE2.h5"
    # Only the EM data count, and only they are changed
    np.testing.assert_array_equal(read(f_out, "UTMX")[:, 0], 500000.25 + np.arange(5))
    np.testing.assert_array_equal(np.isnan(read(f_out, "D1/d_obs")).sum(axis=1), [0, 0, 1, 0, 1])
    assert np.nanmin(read(f_out, "D1/d_std")) == 2
    # The rest loses the same sounding, and is otherwise as it was
    np.testing.assert_array_equal(read(f_out, "D2/d_obs"), height[:5])
    assert np.all(read(f_out, "D2/d_std") == 1)
    np.testing.assert_array_equal(read(f_out, "D3/d_obs"), P_obs[:5])


@pytest.mark.parametrize("id_use", [None, [], [1, 2, 3]])
def test_id_use_all(id_use):
    f_h5 = save_em_height_borehole()[0]
    f_out = ig.filter_data(f_h5, outlier_std=3, Ndata_min=2, noise_inflate=2, id_use=id_use, showInfo=-1)
    assert len(read(f_out, "UTMX")) == 6     # the height and the borehole count too
    np.testing.assert_array_equal(np.isnan(read(f_out, "D2/d_obs"))[:, 0], [0, 0, 1, 0, 0, 0])
    assert np.nanmin(read(f_out, "D2/d_std")) == 2


def test_id_use_summary_and_error(capsys):
    f_h5 = save_em_height_borehole()[0]
    ig.filter_data(f_h5, outlier_std=3, id_use=[1, 3], showInfo=1)
    out = capsys.readouterr().out
    assert "outlier_std=3, id_use=[1, 3]" in out
    assert "D1 (gaussian)" in out and "D2 (gaussian, not in id_use)" in out and "D3 (multinomial)" in out
    with pytest.raises(ValueError, match="only the data types"):
        ig.filter_data(f_h5, id_use=4)

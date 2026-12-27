"""System input, output shape and flight height handling of the EM backends."""
import numpy as np
import pytest

import integrate as ig
from integrate.em_system import bin_heights
from test_anemone_core import N_GATES, TTEM_GEX

M = np.array([[100.0, 30.0, 300.0], [20.0, 200.0, 50.0]])
TH = np.array([10.0, 20.0])
METHODS = ["ga-aem", "anemone"]


@pytest.fixture
def file_gex(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # GA-AEM writes STM files to the current folder
    (tmp_path / "system.gex").write_text(TTEM_GEX)
    return "system.gex"


def _need(method):
    if not ig.em_forward_available(method):
        pytest.skip("%s is not installed" % method)


@pytest.mark.parametrize("method", METHODS)
def test_gex_dictionary_gives_the_same_data_as_the_file(file_gex, method):
    _need(method)
    ref = ig.forward_em(M, TH, file_gex=file_gex, method=method, showInfo=-1)
    assert ref.shape == (2, N_GATES)
    for read in (ig.read_gex, ig.read_gex_workbench):
        D = ig.forward_em(M, TH, file_gex=read(file_gex), method=method, showInfo=-1)
        np.testing.assert_allclose(D, ref, rtol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_single_model_and_log(file_gex, method):
    _need(method)
    kw = dict(file_gex=file_gex, method=method, showInfo=-1)
    D = ig.forward_em(M, TH, **kw)
    d = ig.forward_em(M[0], TH, **kw)
    assert d.shape == (N_GATES,)
    np.testing.assert_allclose(d, D[0], rtol=1e-6)
    np.testing.assert_allclose(ig.forward_em(M, TH, is_log=True, **kw), np.log10(D), rtol=1e-6)


@pytest.mark.parametrize("parallel", [False, True])
def test_prior_data_gaaem_log(file_gex, parallel):
    _need("ga-aem")
    ig.save_prior_model("PRIOR.h5", M, im=1, z=np.array([0.0, 10.0, 30.0]), x=np.array([0.0, 10.0, 30.0]), showInfo=-1)
    D = []
    for is_log in (False, True):
        f = ig.prior_data_gaaem("PRIOR.h5", file_gex, is_log=is_log, parallel=parallel, Ncpu=3,
                                f_prior_data_h5="PRIOR_%d.h5" % is_log, showInfo=-1)
        D.append(ig.load_prior_data(f, showInfo=-1)[0][0])
    np.testing.assert_allclose(D[1], np.log10(D[0]), rtol=1e-6)


def test_gaaem_stm_files_without_gex(file_gex):
    """The number of gates comes from the STM files."""
    _need("ga-aem")
    stm, _ = ig.gex_to_stm(file_gex)
    D = ig.forward_gaaem(C=1 / M, thickness=TH, stmfiles=stm, tx_height=[0.36], showInfo=-1)
    assert D.shape == (2, N_GATES)
    D_lm = ig.forward_gaaem(C=1 / M, thickness=TH, stmfiles=stm[:1], tx_height=[0.36], showInfo=-1)
    np.testing.assert_allclose(D_lm, D[:, :D_lm.shape[1]])


def test_gaaem_invalid_input_raises(file_gex):
    _need("ga-aem")
    with pytest.raises(ValueError, match="no GEX"):
        ig.forward_gaaem(C=1 / M, thickness=TH)
    with pytest.raises(ValueError, match="tx_height"):
        ig.forward_gaaem(C=1 / M, thickness=TH, file_gex=file_gex, tx_height=[1.0, 2.0, 3.0], showInfo=-1)


def test_bin_heights():
    h = np.array([0.30, 0.36, 0.45, 4.94, 5.3, 40.4])
    np.testing.assert_allclose(bin_heights(h, 1.0), [0.3, 0.4, 0.4, 4.9, 5.0, 40.0], atol=0.051)
    np.testing.assert_array_equal(bin_heights(h, 0), h)
    np.testing.assert_array_equal(bin_heights(h, None), h)
    h = np.linspace(0, 20, 2001)
    b = bin_heights(h, 1.0)
    assert np.all(np.diff(b) >= 0)
    assert np.abs(b - h)[h < 5].max() < 0.0501 and np.abs(b - h).max() < 0.501
    assert np.unique(b).size == 66


def test_low_flight_heights_are_not_rounded_to_the_ground(file_gex):
    _need("anemone")
    m, h = np.repeat(M[:1], 3, axis=0), np.array([0.30, 0.36, 0.45])
    kw = dict(M=m, thickness=TH, file_gex=file_gex, tx_height=h, showInfo=-1)
    D, ref = ig.forward_anemone(**kw), ig.forward_anemone(altitude_bin_width=0, **kw)
    assert np.abs(D / ref - 1).max() < 0.02


# --- checks before the computation, attributes and progress ---------------------

def _save_prior():
    ig.save_prior_model("PRIOR.h5", M, im=1, z=np.array([0.0, 10.0, 30.0]), x=np.array([0.0, 10.0, 30.0]), showInfo=-1)


@pytest.mark.parametrize("method", METHODS + ["simpeg"])
def test_missing_gex_raises(tmp_path, monkeypatch, method):
    _need(method)
    monkeypatch.chdir(tmp_path)
    _save_prior()
    prior_data = {"ga-aem": ig.prior_data_gaaem, "anemone": ig.prior_data_anemone, "simpeg": ig.prior_data_simpeg}
    with pytest.raises(FileNotFoundError, match="nothing.gex"):
        prior_data[method]("PRIOR.h5", "nothing.gex", showInfo=-1)


@pytest.mark.parametrize("method", METHODS)
def test_existing_data_are_found_before_the_computation(file_gex, monkeypatch, method, capsys):
    _need(method)
    from pathlib import Path
    _save_prior()
    kw = dict(method=method, doMakePriorCopy=False, showInfo=-1, parallel=False)
    if method == "anemone":
        kw.pop("parallel")
    capsys.readouterr()
    f = ig.prior_data_em("PRIOR.h5", Path(file_gex), is_log=True, **kw)
    import h5py
    with h5py.File(f, "r") as h:
        assert h["D1"].attrs["id"] == 1 and bool(h["D1"].attrs["is_log"])
        if method == "anemone":
            assert h["D1"].attrs["anemone_version"][0].isdigit()

    def fail(*a, **k):
        raise AssertionError("computed")

    import integrate.anemone_forward
    monkeypatch.setattr(ig, "forward_gaaem", fail)
    monkeypatch.setattr(integrate.anemone_forward, "forward_anemone", fail)
    assert ig.prior_data_em("PRIOR.h5", file_gex, **kw) == f
    assert "already exists" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="computed"):
        ig.prior_data_em("PRIOR.h5", file_gex, force_replace=True, **kw)


def test_anemone_progress_at_a_fixed_height(file_gex):
    _need("anemone")
    calls = []
    ig.forward_anemone(M=np.repeat(M, 3, axis=0), thickness=TH, file_gex=file_gex, batch_size=2, device="cpu",
                       showInfo=-1, progress_callback=lambda i, n, info: calls.append((i, n)))
    assert calls == [(2, 6), (4, 6), (6, 6)]


def test_silent(file_gex, capsys):
    from integrate.em_system import gex_to_em_system
    gex_to_em_system(file_gex, showInfo=-1)
    assert capsys.readouterr().out == ""


def test_gex_signature_uses_all_values():
    from integrate.anemone_forward import _DictGex, _gex_signature
    w = np.zeros((2000, 2))
    w2 = w.copy()
    w2[1000, 1] = 1.0
    a, b, c = (_gex_signature(_DictGex({"General": {"WaveformLM": x}})) for x in (w, w2, w.copy()))
    assert a == c != b


@pytest.mark.parametrize("method", ["ga-aem", "simpeg"])
def test_system_response_is_not_ignored(file_gex, method):
    """Direct calls cannot use the SR2 file, so the placeholder waveform must not be used."""
    _need(method)
    gex = ig.read_gex_workbench(file_gex)
    gex["Channel1"]["SystemResponseConvolution"] = 1
    with pytest.raises(ValueError, match="prior_data_em"):
        if method == "ga-aem":
            ig.forward_gaaem(C=1 / M, thickness=TH, file_gex=gex, showInfo=-1)
        else:
            ig.forward_simpeg(M=M, thickness=TH, GEX=gex, showInfo=-1)

"""Clear errors instead of silent failures, progress callbacks, command line options."""
import json
import subprocess
import sys
import types

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

import integrate as ig
from plot_case import ND, build


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    plt.close("all")


BACKENDS = ["numpy", pytest.param("jax", marks=pytest.mark.skipif(
    __import__("importlib.util").util.find_spec("jax") is None, reason="needs jax"))]


# --- priors and statistics ---------------------------------------------------

def test_update_prior_attributes(capsys):
    with pytest.raises(FileNotFoundError):
        ig.integrate_update_prior_attributes("nothing.h5")
    with h5py.File("P.h5", "w") as f:
        f["M1"] = np.array([[1, 2], [2, 1]])
    ig.integrate_update_prior_attributes("P.h5")
    assert capsys.readouterr().out == ""
    with h5py.File("P.h5") as f:
        assert f["M1"].attrs["is_discrete"] == 1


def test_synthetic_case_unknown():
    with pytest.raises(ValueError, match="Wedge"):
        ig.synthetic_case(case="wegde")


def test_posterior_stats_without_prior():
    build()
    with h5py.File("POST.h5", "a") as f:
        del f.attrs["f5_prior"]
    with pytest.raises(ValueError, match="f5_prior"):
        ig.integrate_posterior_stats("POST.h5", showInfo=-1)


def test_timing_plot_names_and_interactive_backend(tmp_path, monkeypatch):
    import matplotlib
    monkeypatch.setattr(plt, "get_backend", lambda: "TkAgg")
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))
    t = np.ones((2, 2))
    np.savez("timing_host.dk-1.5.npz", T_prior=t, T_forward=t, T_rejection=t, T_poststat=t,
             N_arr=[1000, 10000], Nproc_arr=[1, 2], nobs=100)
    with matplotlib.rc_context():
        ig.timing_plot(str(tmp_path / "timing_host.dk-1.5.npz"))
    assert shown
    assert list(tmp_path.glob("timing_host.dk-1.5_total_sec_CPU*"))


# --- rejection sampling ------------------------------------------------------

@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("parallel", [False, True])
def test_progress_callback_signature(backend, parallel):
    build()
    calls = []

    def callback(current, total, info):
        calls.append((current, total, info["phase"]))
        raise RuntimeError("errors in the callback are ignored")

    ig.integrate_rejection("PRIOR.h5", "DATA.h5", f_post_h5="P2.h5", nr=5, Ncpu=2, parallel=parallel,
                           backend=backend, showInfo=-1, progress_callback=callback)
    assert (ND, ND, "sampling") in calls
    assert calls[-1][2] == "completed"


def test_ncpu_reaches_the_statistics(monkeypatch):
    build()
    seen = []
    monkeypatch.setattr(ig, "integrate_posterior_stats", lambda f, **kw: seen.append(kw.get("Ncpu")))
    for kw in (dict(Ncpu=1), dict(N_cpu=2), {}):
        ig.integrate_rejection("PRIOR.h5", "DATA.h5", f_post_h5="P2.h5", nr=5, parallel=False, showInfo=-1, **kw)
    assert seen == [1, 2, None]


@pytest.mark.parametrize("console_progress, bars", [(True, 1), (False, 0)])
def test_one_progress_bar_for_all_workers(console_progress, bars):
    build()
    code = ("import integrate as ig\n"
            "ig.integrate_rejection('PRIOR.h5', 'DATA.h5', f_post_h5='P2.h5', nr=5, Ncpu=4, parallel=True, "
            "backend='numpy', updatePostStat=False, console_progress=%s)" % console_progress)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert r.stderr.count("Rejection Sampling:   0%") == bars


def test_id_use_types_and_default():
    build()
    ig.save_data_gaussian(np.ones((ND, 4)), D_std=np.ones((ND, 4)), id=3, id_prior=1, f_data_h5="DATA.h5", showInfo=-1)
    for id_use, expected in (((1, 3), [1, 3]), (np.array([3]), [3]), (3, [3]), ([], [1, 3])):
        ig.integrate_rejection("PRIOR.h5", "DATA.h5", f_post_h5="P2.h5", nr=5, id_use=id_use,
                               parallel=False, updatePostStat=False, showInfo=-1)
        with h5py.File("P2.h5") as f:
            np.testing.assert_array_equal(f.attrs["id_use"], expected)


def test_unknown_backend(monkeypatch):
    build()
    monkeypatch.setenv("REJECTION_BACKEND", "jaxx")
    with pytest.raises(ValueError, match="jaxx"):
        ig.integrate_rejection("PRIOR.h5", "DATA.h5", showInfo=-1)


# --- command line ------------------------------------------------------------

@pytest.mark.parametrize("module", ["integrate_rejection_cli", "integrate_hdf5_info_cli", "integrate_timing_cli"])
def test_version_option(module):
    r = subprocess.run([sys.executable, "-m", "integrate." + module, "--version"], capture_output=True, text=True)
    assert r.returncode == 0 and ig.__version__ in r.stdout
    assert ig.__version__[0].isdigit()


def test_hdf5_info_exit_code(monkeypatch):
    from integrate import integrate_hdf5_info_cli as cli
    build()
    with open("broken.h5", "w") as f:
        f.write("not hdf5")
    for name, code in (("DATA.h5", 0), ("broken.h5", 1)):
        monkeypatch.setattr(sys, "argv", ["hdf5_info", "-q", name])
        assert cli.main() == code


# --- queries -----------------------------------------------------------------

def test_misspelled_query_key():
    build()
    with pytest.raises(ValueError, match="value_treshold"):
        ig.query_probability("POST.h5", {"constraints": [{"im": 1, "value_treshold": 10}]})
    with pytest.raises(ValueError, match="'im'"):
        ig.query_percentile("POST.h5", {"metric": {"classes": [1]}})


def test_query_plot_of_a_percentile_query():
    build()
    q = {"metric": {"im": 2, "classes": [1]}, "percentiles": [50]}
    values, meta = ig.query("POST.h5", q)
    with pytest.raises(ValueError, match="query_percentile_plot"):
        ig.query_plot(values, meta, ip=2, query_dict=q, f_post_h5="POST.h5")


@pytest.fixture
def llm(monkeypatch):
    """Fake litellm that gives the listed answers in turn."""
    answers = []
    calls = []

    def completion(**kw):
        calls.append(kw)
        msg = types.SimpleNamespace(content=answers.pop(0))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion, calls=calls))
    return answers


GOOD = json.dumps({"interpretation": "x", "constraints": [{"im": 2, "classes": [1]}]})


@pytest.mark.parametrize("answers, message", [
    (["{bad", None], "empty content"),
    (["{bad", "UNSUPPORTED: no time"], "no time"),
    (["{bad", "{bad"], "after retry"),
    (['{"interpretation": "x"}'], "constraints"),
    (['{"query_type": "percentile"}'], "metric"),
])
def test_unusable_llm_answers(llm, answers, message):
    llm += answers
    with pytest.raises(ValueError, match=message):
        ig.query_from_text("clay", "PRIOR.h5", system_prompt="s")


def test_llm_retry(llm):
    llm += ["{bad", GOOD]
    assert ig.query_from_text("clay", "PRIOR.h5", system_prompt="s")[0]["constraints"][0]["im"] == 2


def test_default_llm(llm):
    """All LLM functions use one default model, with room for its thinking."""
    llm += [GOOD, "Title", '{"status": "ok"}']
    ig.query_from_text("clay", "PRIOR.h5", system_prompt="s")
    assert ig.title_from_json({"constraints": [{"im": 2, "classes": [1]}]}) == "Title"
    assert ig.query_test_llm(verbose=0)["ok"]
    calls = sys.modules["litellm"].calls
    assert [c["model"] for c in calls] == [ig.integrate_query.DEFAULT_LLM] * 3
    assert min(c["max_tokens"] for c in calls) >= 4096


def test_title_of_an_incomplete_query(llm, capsys):
    assert ig.title_from_json({"constraints": [{"classes": [1]}]}) == ""
    assert "Invalid query" in capsys.readouterr().out


# --- removed and deprecated --------------------------------------------------

@pytest.mark.parametrize("name", ["likelihood_gaussian_diagonal_old", "likelihood_multinomial_old", "test_read_usf",
                                  "prior_data"])
def test_removed_functions(name):
    assert not hasattr(ig, name)


@pytest.mark.parametrize("call", [
    lambda: ig.hdf5_scan("POST.h5"),
    lambda: ig.read_usf_mul("."),
    lambda: ig.get_hypothesis_probability(["POST.h5", "POST.h5"]),
    lambda: ig.sample_posterior_multiple_hypotheses(["POST.h5", "POST.h5"]),
    lambda: ig.describe_gex2({}, []),
])
def test_deprecated_functions_warn(call, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build()
    with pytest.warns(DeprecationWarning, match="deprecated"):
        try:
            call()
        except (KeyError, IndexError, ValueError):
            pass


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_post_file_has_no_empty_evidence(backend, tmp_path, monkeypatch):
    if backend == "jax":
        pytest.importorskip("jax")
    monkeypatch.chdir(tmp_path)
    build()
    f_post = ig.integrate_rejection("PRIOR.h5", "DATA.h5", backend=backend, parallel=False, showInfo=-1)
    with h5py.File(f_post, "r") as f:
        assert "EV" in f and not [k for k in f if k.startswith("EV_post")]

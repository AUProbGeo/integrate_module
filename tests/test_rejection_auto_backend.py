"""backend='auto' (the default): JAX if there is a GPU and it suits the data, else numpy."""
import importlib
import subprocess
import sys

import h5py
import numpy as np
import pytest

import integrate as ig

# ig.integrate_rejection is the function; this is the module
rejection = importlib.import_module("integrate.integrate_rejection")

N_MIN = rejection.AUTO_JAX_N_MIN
GAUSS = dict(noise_model=["gaussian"], Cd=[None], d_std=[np.ones((3, 2))])


@pytest.fixture
def gpu(monkeypatch):
    """Pretend that JAX can use a GPU, also for the small test cases."""
    monkeypatch.delenv("REJECTION_BACKEND", raising=False)
    monkeypatch.setattr(rejection, "_jax_gpu_available", lambda: True)
    monkeypatch.setattr(rejection, "AUTO_JAX_N_MIN", 1)


def _run(case, f_post, **kw):
    np.random.seed(1)
    ig.integrate_rejection(case.f_prior_h5, case.f_data_h5, f_post_h5=str(f_post), nr=50, showInfo=-1,
                           console_progress=False, updatePostStat=False, **kw)
    with h5py.File(f_post, "r") as f:
        return {k: f[k][:] for k in ("i_use", "T", "EV")}, f.attrs["backend"], f.attrs["device"]


# --- the choice ---------------------------------------------------------------

def test_choice_with_a_gpu(monkeypatch):
    monkeypatch.setattr(rejection, "_jax_gpu_available", lambda: True)
    choose = lambda DATA, N=N_MIN, opt=(): rejection._auto_backend(DATA, N, opt)[0]   # noqa: E731
    assert choose(GAUSS) == "jax"
    assert choose(GAUSS, N=N_MIN - 1) == "numpy"
    assert choose(GAUSS, opt=["Ncpu"]) == "numpy"
    assert choose(dict(GAUSS, Cd=[np.eye(2)])) == "numpy"
    # one unsuited data type is enough
    assert choose(dict(noise_model=["gaussian", "multinomial"], Cd=[None, None],
                       d_std=[np.ones((3, 2)), None])) == "numpy"


def test_choice_without_a_gpu(monkeypatch):
    monkeypatch.setattr(rejection, "_jax_gpu_available", lambda: False)
    assert rejection._auto_backend(GAUSS, N_MIN)[0] == "numpy"


@pytest.mark.parametrize("name, value", [("JAX_PLATFORMS", "cpu"), ("CUDA_VISIBLE_DEVICES", ""),
                                         ("CUDA_VISIBLE_DEVICES", "-1")])
def test_gpu_disabled_by_environment(name, value, monkeypatch):
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setenv(name, value)
    assert not rejection._jax_gpu_available()


# --- integrate_rejection ------------------------------------------------------

@pytest.mark.jax
def test_auto_is_the_default(gpu, build_case, tmp_path):
    case = build_case("gauss_diag")
    assert _run(case, tmp_path / "P.h5")[1:] == ("jax", _device())
    # explicit argument and options of the numpy backend win
    assert _run(case, tmp_path / "P.h5", backend="numpy", Ncpu=1)[1:] == ("numpy", "cpu")
    for kw in (dict(parallel=False), dict(Ncpu=1), dict(Nproc=1), dict(parallel=False, dtype="float32")):
        assert _run(case, tmp_path / "P.h5", **kw)[1] == "numpy", kw


@pytest.mark.jax
def test_environment_variable_wins_over_auto(gpu, build_case, tmp_path, monkeypatch):
    monkeypatch.setenv("REJECTION_BACKEND", "numpy")
    assert _run(build_case("gauss_diag"), tmp_path / "P.h5")[1] == "numpy"


def _device():
    import jax
    return jax.local_devices()[0].platform


@pytest.mark.jax
def test_out_of_memory(gpu, build_case, tmp_path, monkeypatch):
    """auto falls back to numpy, with the result of numpy; an explicit 'jax' fails."""
    case = build_case("gauss_diag")
    ref, _, _ = _run(case, tmp_path / "REF.h5", backend="numpy")

    def full(**kw):
        np.random.rand(3)
        raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate 1 bytes.")

    monkeypatch.setattr("integrate.integrate_rejection_jax.integrate_rejection_range_jax", full)
    with pytest.warns(RuntimeWarning, match="ran out of memory"):
        out, backend, device = _run(case, tmp_path / "P.h5")
    assert (backend, device) == ("numpy", "cpu")
    for k in ref:
        np.testing.assert_array_equal(out[k], ref[k], err_msg=k)
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        _run(case, tmp_path / "P.h5", backend="jax")


@pytest.mark.jax
def test_other_jax_errors_are_raised(gpu, build_case, tmp_path, monkeypatch):
    def fail(**kw):
        raise RuntimeError("something else")

    monkeypatch.setattr("integrate.integrate_rejection_jax.integrate_rejection_range_jax", fail)
    with pytest.raises(RuntimeError, match="something else"):
        _run(build_case("gauss_diag"), tmp_path / "P.h5")


@pytest.mark.gpu
def test_auto_uses_the_gpu(build_case, tmp_path, monkeypatch):
    monkeypatch.delenv("REJECTION_BACKEND", raising=False)
    monkeypatch.setattr(rejection, "AUTO_JAX_N_MIN", 1)
    assert _run(build_case("gauss_diag"), tmp_path / "P.h5")[1:] == ("jax", "gpu")


# --- side effects of JAX (in a new process, where JAX is not imported yet) ----

def _python(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    return r


@pytest.mark.jax
def test_importing_jax_keeps_the_random_state():
    _python("import sys, numpy as np\n"
            "import integrate\n"
            "assert 'jax' not in sys.modules\n"
            "np.random.seed(0); a = np.random.rand(3)\n"
            "np.random.seed(0); import integrate.integrate_rejection_jax\n"
            "assert 'jax' in sys.modules\n"
            "assert np.array_equal(a, np.random.rand(3))\n")


@pytest.mark.jax
def test_numpy_workers_after_jax(build_case, tmp_path):
    """Once JAX is running the workers are not forked, and the result is the same."""
    case = build_case("gauss_diag")
    r = _python("import numpy as np, h5py\n"
                "import integrate as ig\n"
                "from integrate._mp import pool_start_method\n"
                "def run():\n"
                "    np.random.seed(1)\n"
                "    ig.integrate_rejection(%r, %r, f_post_h5=%r, backend='numpy', Ncpu=2, nr=50,\n"
                "                           showInfo=-1, console_progress=False, updatePostStat=False)\n"
                "    with h5py.File(%r) as f:\n"
                "        return f['i_use'][:]\n"
                "a = run()\n"
                "import jax; jax.devices()\n"
                "assert pool_start_method() == 'spawn'\n"
                "assert np.array_equal(a, run())\n"
                % (case.f_prior_h5, case.f_data_h5, str(tmp_path / "P.h5"), str(tmp_path / "P.h5")))
    assert "os.fork() was called" not in r.stderr
    assert "leaked" not in r.stderr

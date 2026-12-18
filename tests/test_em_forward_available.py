"""ig.em_forward_available reports what forward_em can actually use."""
import pytest

import integrate as ig
import integrate.integrate as igi


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        ig.em_forward_available('aarhusinv')


@pytest.mark.parametrize('method', ['anemone', 'ga-aem', 'gaaem', 'simpeg'])
def test_returns_bool(method):
    assert isinstance(ig.em_forward_available(method), bool)


def test_backend_that_fails_to_import_is_not_available(monkeypatch):
    # e.g. the package is installed, but importing it fails (missing torch/CUDA library)
    monkeypatch.setitem(igi._EM_METHOD_AVAILABLE, 'anemone', (False, 'import failed'))
    assert ig.em_forward_available('anemone') is False

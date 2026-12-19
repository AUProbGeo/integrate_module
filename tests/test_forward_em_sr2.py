"""ig.forward_em uses the system response (SR2) for GA-AEM and SimPEG too.

anemone reads an SR2 itself. GA-AEM and SimPEG cannot, so forward_em folds it
into a combined GEX first, found as anemone does: an explicit ``file_sr2``, or
``<gex stem>.sr2`` when the GEX sets ``SystemResponseConvolution=1``.
These tests check the wiring only (the backends are replaced by stubs).
"""
import numpy as np
import pytest

import integrate as ig
import integrate.sr2_gex
import integrate.gaaem_forward
import integrate.simpeg_forward
import integrate.integrate as ig_core

GEX = """/test GEX

[General]

Description=test system
RxCoilPosition1= -2.0 0.0 1.0
TxLoopArea=16.0
TxLoopPoint1= -2.0 -2.0
TxLoopPoint2=  2.0 -2.0
TxLoopPoint3=  2.0  2.0
TxLoopPoint4= -2.0  2.0
WaveformLMPoint01= -1.0E-03 0.0
WaveformLMPoint02= -0.9E-03 1.0
GateTime01= 1.0E-05 0.9E-05 1.1E-05
GateTime02= 2.0E-05 1.9E-05 2.1E-05

[Channel1]
RxCoilNumber=1
GateFactor=1.0
SystemResponseConvolution=%d
RemoveInitialGates=0
NoGates=2
RepFreq=375
MeaTimeDelay=0.0
TransmitterMoment=LM
"""


@pytest.fixture
def stubs(monkeypatch):
    """Record which GEX and kwargs reach the folding step and the backends."""
    calls = {}

    def fake_apply(file_gex, file_sr2, **kw):
        calls['apply'] = (file_gex, file_sr2)
        return 'folded.gex'

    def fake_backend(name):
        def f(**kw):
            calls[name] = kw
            return np.zeros((1, 2))
        return f

    monkeypatch.setattr(integrate.sr2_gex, 'gex_apply_sr2', fake_apply)
    monkeypatch.setattr(integrate.gaaem_forward, 'forward_gaaem', fake_backend('ga-aem'))
    monkeypatch.setattr(integrate.simpeg_forward, 'forward_simpeg', fake_backend('simpeg'))
    monkeypatch.setattr(ig_core, '_em_method', lambda m: m)  # no install check
    return calls


def _write(tmp_path, sr_conv, sr2=True):
    f_gex = tmp_path / 'sys.gex'
    f_gex.write_text(GEX % sr_conv)
    if sr2:
        (tmp_path / 'sys.sr2').write_text('1 1 2\n0.0 0.0\n1.0e-6 1.0\n')
    return str(f_gex)


@pytest.mark.parametrize('method', ['ga-aem', 'simpeg'])
def test_sr2_found_next_to_gex_is_folded(tmp_path, stubs, method):
    f_gex = _write(tmp_path, sr_conv=1)
    ig.forward_em(np.full((1, 3), 100.0), np.full(2, 5.0), file_gex=f_gex, method=method)
    assert stubs['apply'] == (f_gex, str(tmp_path / 'sys.sr2'))
    assert stubs[method]['file_gex'] == 'folded.gex'
    assert 'file_sr2' not in stubs[method]


def test_explicit_file_sr2_is_folded(tmp_path, stubs):
    f_gex = _write(tmp_path, sr_conv=0)
    f_sr2 = str(tmp_path / 'sys.sr2')
    ig.forward_em(np.full((1, 3), 100.0), np.full(2, 5.0), file_gex=f_gex,
                  method='ga-aem', file_sr2=f_sr2)
    assert stubs['apply'] == (f_gex, f_sr2)
    assert stubs['ga-aem']['file_gex'] == 'folded.gex'


def test_no_system_response_leaves_gex_alone(tmp_path, stubs):
    f_gex = _write(tmp_path, sr_conv=0)
    ig.forward_em(np.full((1, 3), 100.0), np.full(2, 5.0), file_gex=f_gex, method='ga-aem')
    assert 'apply' not in stubs
    assert stubs['ga-aem']['file_gex'] == f_gex


def test_missing_sr2_raises(tmp_path, stubs):
    f_gex = _write(tmp_path, sr_conv=1, sr2=False)
    with pytest.raises(FileNotFoundError, match='SystemResponseConvolution'):
        ig.forward_em(np.full((1, 3), 100.0), np.full(2, 5.0), file_gex=f_gex, method='ga-aem')

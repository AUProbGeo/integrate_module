"""xyz_to_h5: dummy values in the altitude and extra data columns are missing data."""
import h5py
import numpy as np
import pytest

import integrate as ig

pd = pytest.importorskip("pandas")
aarhus = pytest.importorskip("libaarhusxyz")


@pytest.fixture
def xyz(tmp_path, monkeypatch):
    """Stand-in for the XYZ and GEX readers: 4 soundings, one channel, 3 gates."""
    monkeypatch.chdir(tmp_path)
    open("sys.gex", "w").close()
    gates = pd.DataFrame(np.full((4, 3), 1e-9))

    class XYZ:
        dummy = 9999

        def __init__(self, f):
            d = self.dummy
            self.model_info = {"dummy": d}
            self.flightlines = pd.DataFrame(dict(
                utmx=[0., 1, 2, 3], utmy=[0.] * 4, line_no=[1.] * 4, elevation=[10.] * 4,
                alt=[2.5, d, 3.0, 2.0], alt_std=[0.1, 0.1, d, 0.1], mag=[1.0, 2.0, d, 4.0]))
            self.layer_data = dict(dbdt_ch1gt=gates.copy(), dbdt_std_ch1gt=gates * 0 + 0.05)

    class GEX:
        number_channels = 1

        def __init__(self, f): pass
        def remove_initial_gates(self, ch): return 0
        def no_gates(self, ch): return 3

    monkeypatch.setattr(aarhus, "XYZ", XYZ)
    monkeypatch.setattr(aarhus, "GEX", GEX)
    return XYZ


@pytest.mark.parametrize("dummy", [9999, -99.9])
def test_dummy_is_nan(xyz, dummy):
    xyz.dummy = dummy
    f = ig.xyz_to_h5("a.xyz", "sys.gex", "D.h5", altitude="ALT", altitude_std="ALT_STD",
                     data_obs=["MAG"], showInfo=-1)
    with h5py.File(f, "r") as h:
        np.testing.assert_array_equal(h["D2/d_obs"][:, 0], [2.5, np.nan, 3.0, 2.0])
        np.testing.assert_array_equal(h["D2/d_std"][:, 0], [0.1, 0.1, np.nan, 0.1])
        np.testing.assert_array_equal(h["D3/d_obs"][:, 0], [1, 2, np.nan, 4])
        np.testing.assert_allclose(h["D3/d_std"][:, 0], [0.05, 0.1, np.nan, 0.2])
        assert h["D1/d_obs"].shape == (4, 3)
        assert h["UTMX"][:].ravel().tolist() == [0, 1, 2, 3]

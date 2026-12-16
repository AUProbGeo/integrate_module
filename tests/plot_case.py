"""Small PRIOR/DATA/POST set for the plotting tests: class ids are easy to recognise in the figures."""
import h5py
import numpy as np

import integrate as ig

ND, NZ = 12, 4
Z = np.arange(NZ) * 5.0        # cell tops 0, 5, 10, 15 m: the model ends at 20 m


def build(ip_range=None, nd=ND, **prior_kw):
    """M1: resistivity, M2: class (ids 1..3). Returns the POST file name."""
    rng = np.random.default_rng(0)
    cls = rng.integers(1, 4, (400, NZ))
    rho = 10.0 ** (cls - 0.5 + 0.2 * rng.normal(size=cls.shape))
    ig.save_prior_model("PRIOR.h5", rho, im=1, x=Z, clim=[1, 1000], name="Resistivity",
                        showInfo=-1, force_replace=True)
    ig.save_prior_model("PRIOR.h5", cls, im=2, x=Z, is_discrete=1, class_id=[1, 2, 3],
                        class_name=["clay", "till", "sand"], name="Lithology", showInfo=-1,
                        force_replace=True, **prior_kw)
    ig.save_prior_data("PRIOR.h5", np.log10(rho), id=1, showInfo=-1, force_replace=True)
    ig.save_data_gaussian(np.log10(rho[:nd]), D_std=np.full((nd, NZ), 0.3), f_data_h5="DATA.h5", id=1,
                          UTMX=np.arange(nd) * 10.0, UTMY=np.arange(nd) % 3 * 10.0, LINE=np.ones(nd),
                          ELEVATION=50.7 + np.arange(nd), showInfo=-1)
    np.random.seed(1)
    kw = {} if ip_range is None else dict(ip_range=ip_range)
    ig.integrate_rejection("PRIOR.h5", "DATA.h5", f_post_h5="POST.h5", nr=30, parallel=False,
                           backend="numpy", showInfo=-1, **kw)
    return "POST.h5"


def meshes(fig):
    """(panel title, corner coordinates (nz+1, nx+1, 2), values) of each pcolormesh in a figure."""
    out = []
    for ax in fig.axes:
        for c in ax.collections:
            if type(c).__name__ == "QuadMesh" and hasattr(c, "_coordinates") and ax.get_title():
                out.append((ax.get_title(), np.asarray(c.get_coordinates()), np.ma.filled(
                    np.ma.asarray(c.get_array(), dtype=float), np.nan)))
    return out


def post(name):
    with h5py.File("POST.h5", "r") as f:
        return f[name][:]

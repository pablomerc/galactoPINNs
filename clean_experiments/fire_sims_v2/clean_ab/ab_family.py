"""The MW2022 analytic-baseline family shared by fit_ab.py and train_ab.py.

p = [m_disk, h_R, h_z, m_halo, r_s, m_bulge, m_nucleus]  (Msun, kpc), the components of galax's
MilkyWayPotential2022: MN3Sech2 disk (positive_density=True), NFW halo, Hernquist bulge with
r_s = 1 kpc and Hernquist nucleus with r_s = 68.8867 pc (both radii fixed).
"""
from pathlib import Path

import numpy as np

import galax.potential as gp

HERE = Path(__file__).resolve().parent
MW22 = np.array([4.7717e10, 2.6, 0.3, 5.5427e11, 15.626, 5e9, 1.8142e9])
NAMES = ("m_disk", "h_R", "h_z", "m_halo", "r_s", "m_bulge", "m_nucleus")
R_BULGE, R_NUC = 1.0, 0.0688867
ARMS = ("nfw", "mw22", "mw22m12i", "mw22fit")


def make_pot(p):
    """MW2022-family CompositePotential; p may be a traced array (jit-safe)."""
    return gp.CompositePotential(
        disk=gp.MN3Sech2Potential(m_tot=p[0], h_R=p[1], h_z=p[2], positive_density=True,
                                  units="galactic"),
        halo=gp.NFWPotential(m=p[3], r_s=p[4], units="galactic"),
        bulge=gp.HernquistPotential(m_tot=p[5], r_s=R_BULGE, units="galactic"),
        nucleus=gp.HernquistPotential(m_tot=p[6], r_s=R_NUC, units="galactic"))


def arm_params(arm, n=None, cats=None):
    """(n_cat, 7) baseline parameters of `arm` for catalogs `cats` at size n (None for 'nfw')."""
    if arm == "nfw":
        return None
    if arm == "mw22":
        return np.tile(MW22, (len(cats), 1))
    if arm == "mw22m12i":
        import json
        g = json.loads((HERE / "inputs" / "ab_global.json").read_text())
        return np.tile(np.asarray(g["mw22m12i"]["p"]), (len(cats), 1))
    if arm == "mw22fit":
        z = np.load(HERE / "inputs" / "ab_fit" / f"n{n:04d}.npz")
        assert int(z["n"]) == n
        return np.asarray(z["p"])[np.asarray(cats)]
    raise ValueError(arm)

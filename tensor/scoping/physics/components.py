"""Per-component tidal tensor at the Sun (MW2022): who sources trace vs traceless parts; LMC order of magnitude."""
import numpy as np, jax, jax.numpy as jnp
import mwpot
from mwpot import G
R0 = 8.122
x0 = jnp.array([-R0, 0.0, 0.0])
full = dict(mwpot.PARS)
def T_for(keep):
    saved = {k: mwpot.PARS[k] for k in ("mn", "bulge", "nucleus", "halo")}
    for k in ("mn", "bulge", "nucleus", "halo"):
        if k not in keep:
            mwpot.PARS[k] = [] if k == "mn" else (dict(m=0.0, r_s=1.0) if k == "halo" else dict(m=0.0, c=1.0))
    T = -np.array(jax.hessian(mwpot.phi)(x0)); rho = float(mwpot.density(x0))
    mwpot.PARS.update(saved)
    return T, rho
tot = None
for lab, keep in [("disk", ["mn"]), ("bulge+nucleus", ["bulge", "nucleus"]), ("halo", ["halo"]), ("total", ["mn", "bulge", "nucleus", "halo"])]:
    T, rho = T_for(keep)
    tl = T - np.trace(T) / 3 * np.eye(3)
    print(f"{lab:14s} Txx={T[0,0]:8.1f} Tyy={T[1,1]:8.1f} Tzz={T[2,2]:8.1f} tr={np.trace(T):8.1f} rho={rho/1e9:.4f} Msun/pc3 | traceless diag={np.round(np.diag(tl),1)}")
# Oort constants from halo-only vs disk-only rotation curves (A,B are NOT additive, Omega^2 is)
M_lmc, D = 1.5e11, 50.0
print(f"LMC point-mass tide ~ G M/D^3 = {G*M_lmc/D**3:.2f} (km/s/kpc)^2 ; radial eigenvalue 2GM/D^3 = {2*G*M_lmc/D**3:.2f}")
for dS, k in [(5e6, 2*np.pi/2.5), (1e7, 2*np.pi/2.5)]:
    print(f"tight-wound spiral: dSigma={dS/1e6:.0f} Msun/pc2, k={k:.2f}/kpc -> |dT| ~ 2 pi G k dSigma = {2*np.pi*G*k*dS:.0f} (km/s/kpc)^2")

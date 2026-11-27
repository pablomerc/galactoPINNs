"""JAX re-implementation of gala's MilkyWayPotential2022 (MN3 disk + 2 Hernquist + NFW).

Units: kpc, km/s, Msun.  Phi in (km/s)^2, a in (km/s)^2/kpc, Hessian/T in (km/s/kpc)^2.
Galactocentric Cartesian (X,Y,Z): Sun at (-R0, 0, z_sun); Galaxy rotates toward +Y at the Sun.
Local Sun frame used everywhere: x toward GC (=+X), y toward l=90 / rotation (=+Y), z to NGP (=+Z).
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

G = 4.300917270038e-6  # kpc (km/s)^2 / Msun
KPC_M = 3.0856775814913673e19
YR_S = 3.15576e7
# 1 (km/s)^2/kpc in m/s^2 and in mm/s/yr
ACC_SI = 1e6 / KPC_M
ACC_MMSYR = ACC_SI * 1e3 * YR_S


def _params_from_gala():
    try:
        import warnings
        warnings.filterwarnings("ignore")
        import gala.potential as gp
        p = gp.MilkyWayPotential2022()
        mn = [{k: float(v.value) for k, v in c.parameters.items()}
              for c in p["disk"].get_three_potentials().values()]
        bul = {k: float(v.value) for k, v in p["bulge"].parameters.items()}
        nuc = {k: float(v.value) for k, v in p["nucleus"].parameters.items()}
        halo = {k: float(v.value) for k, v in p["halo"].parameters.items()}
        return dict(mn=mn, bulge=bul, nucleus=nuc, halo=halo, source="gala"), p
    except Exception as e:  # fallback: values printed from gala 1.11.0
        mn = [dict(m=7872306998.700792, a=1.5259431976529216, b=0.20663742603550295),
              dict(m=-275625221944.33154, a=6.782764436261113, b=0.20663742603550295),
              dict(m=320618418897.9487, a=5.894799616164217, b=0.20663742603550295)]
        return dict(mn=mn, bulge=dict(m=5e9, c=1.0), nucleus=dict(m=1.8142e9, c=0.0688867),
                    halo=dict(m=5.5427e11, r_s=15.626), source=f"fallback ({e})"), None


PARS, GALA_POT = _params_from_gala()


def phi(x):
    X, Y, Z = x[0], x[1], x[2]
    R2 = X * X + Y * Y
    r = jnp.sqrt(R2 + Z * Z)
    out = 0.0
    for c in PARS["mn"]:
        zeta = jnp.sqrt(Z * Z + c["b"] ** 2)
        out = out - G * c["m"] / jnp.sqrt(R2 + (c["a"] + zeta) ** 2)
    for k in ("bulge", "nucleus"):
        out = out - G * PARS[k]["m"] / (r + PARS[k]["c"])
    h = PARS["halo"]
    out = out - G * h["m"] * jnp.log1p(r / h["r_s"]) / r
    return out


def density(x):
    """Analytic density (Msun/kpc^3), independent of autodiff."""
    X, Y, Z = x[0], x[1], x[2]
    R2 = X * X + Y * Y
    r = jnp.sqrt(R2 + Z * Z)
    rho = 0.0
    for c in PARS["mn"]:
        a, b, M = c["a"], c["b"], c["m"]
        zeta = jnp.sqrt(Z * Z + b * b)
        rho = rho + (b * b * M / (4 * jnp.pi)) * (a * R2 + (a + 3 * zeta) * (a + zeta) ** 2) / (
            (R2 + (a + zeta) ** 2) ** 2.5 * zeta ** 3)
    for k in ("bulge", "nucleus"):
        M, cc = PARS[k]["m"], PARS[k]["c"]
        rho = rho + M * cc / (2 * jnp.pi * r * (r + cc) ** 3)
    h = PARS["halo"]
    rho = rho + h["m"] / (4 * jnp.pi * r * (r + h["r_s"]) ** 2)
    return rho


acc = jax.jit(lambda x: -jax.grad(phi)(x))
hess = jax.jit(jax.hessian(phi))
T_of = jax.jit(lambda x: -jax.hessian(phi)(x))            # tidal tensor T_ij = d a_i / d x_j
dT_of = jax.jit(jax.jacfwd(lambda x: -jax.hessian(phi)(x)))  # d T_ij / d x_k = d^2 a_i/dx_j dx_k
acc_v = jax.jit(jax.vmap(acc))
T_v = jax.jit(jax.vmap(T_of))
rho_v = jax.jit(jax.vmap(density))


def nhat(l_deg, b_deg):
    l = np.deg2rad(l_deg); b = np.deg2rad(b_deg)
    return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b) * np.ones_like(l)], axis=-1)

"""Ball-average identity  <T_ij>_ball(R) = (3/R) < a_i n_j >_sphere(R)  (Gauss/divergence theorem),
its gauge freedom (absolute vs Sun-relative a), what LOS-only (radial) data on the sphere give,
and how <T>_ball(R) differs from the point value T(0).  MilkyWayPotential2022, Sun at (-8.122, 0, z)."""
import json
import numpy as np
import jax, jax.numpy as jnp
from mwpot import phi, acc, acc_v, T_v, T_of, rho_v, G, ACC_MMSYR

np.set_printoptions(precision=2, suppress=True, linewidth=150)
R0 = 8.122
phi_v = jax.jit(jax.vmap(phi))


def composite_gl(breaks, n_each):
    xs, ws = [], []
    g, w = np.polynomial.legendre.leggauss(n_each)
    for a, b in zip(breaks[:-1], breaks[1:]):
        xs.append(0.5 * (b - a) * g + 0.5 * (b + a)); ws.append(0.5 * (b - a) * w)
    return np.concatenate(xs), np.concatenate(ws)


def sphere_grid(n_mu_each, n_phi):
    mu, wmu = composite_gl([-1, -0.5, -0.2, -0.05, 0.05, 0.2, 0.5, 1], n_mu_each)
    ph = np.arange(n_phi) * 2 * np.pi / n_phi
    MU, PH = np.meshgrid(mu, ph, indexing="ij")
    W = np.repeat(wmu[:, None], n_phi, 1) / (2 * n_phi)   # weights sum to 1 (mean over sphere)
    s = np.sqrt(1 - MU ** 2)
    n = np.stack([s * np.cos(PH), s * np.sin(PH), MU], -1).reshape(-1, 3)
    return n, W.ravel()


def batched(f, X, bs=65536):
    return np.concatenate([np.array(f(jnp.array(X[i:i + bs]))) for i in range(0, len(X), bs)])


def run(zs, R, n_mu_each=24, n_phi=64, n_r=48):
    x0 = np.array([-R0, 0.0, zs])
    a0 = np.array(acc(jnp.array(x0)))
    T0 = np.array(T_of(jnp.array(x0)))
    n, w = sphere_grid(n_mu_each, n_phi)
    a_abs = batched(acc_v, x0 + R * n)
    a_rel = a_abs - a0
    surf_rel = (3 / R) * np.einsum("p,pi,pj->ij", w, a_rel, n)
    surf_abs = (3 / R) * np.einsum("p,pi,pj->ij", w, a_abs, n)
    # radial (LOS) data only:  f = n.a_rel ;  M = (<f>/R) I + (15/2) < (f/R)(nn - I/3) >
    f = np.einsum("pi,pi->p", n, a_rel)
    nn = np.einsum("pi,pj->pij", n, n)
    M_los = (np.sum(w * f) / R) * np.eye(3) + 7.5 * np.einsum("p,pij->ij", w * f / R, nn - np.eye(3) / 3)
    # tangential-term identity: <T>_ball = (3/R)[<nn a_r> - (1/R)<Phi_rel (3nn - I)>]
    ph_rel = batched(phi_v, x0 + R * n) - float(phi(jnp.array(x0))) + (R * n) @ a0
    ident = (3 / R) * (np.einsum("p,pij->ij", w * f, nn) - (1 / R) * np.einsum("p,pij->ij", w * ph_rel, 3 * nn - np.eye(3)))
    # volume average of the point Hessian + analytic density
    rg, wr = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * R * (rg + 1); wr = 0.5 * R * wr * 3 * r ** 2 / R ** 3   # sum wr = 1
    P = (x0[None, None, :] + r[:, None, None] * n[None, :, :]).reshape(-1, 3)
    W = (wr[:, None] * w[None, :]).ravel()
    Tv = batched(T_v, P, 32768)
    vol = np.einsum("p,pij->ij", W, Tv)
    rho_mean = float(np.sum(W * batched(rho_v, P)))
    return dict(T0=T0, surf_rel=surf_rel, surf_abs=surf_abs, vol=vol, M_los=M_los, ident=ident,
                rho_mean=rho_mean, rho0=float(rho_v(jnp.array(x0[None]))[0]),
                mean_alos_over_R=float(np.sum(w * f) / R))


out = {}
for zs in [0.0, 0.0208]:
    print(f"\n######## z_sun = {zs*1000:.1f} pc")
    for R in [0.25, 0.5, 1.0, 2.0]:
        r1 = run(zs, R)
        r2 = run(zs, R, n_mu_each=40, n_phi=96, n_r=72)       # convergence
        conv = np.max(np.abs(r2["vol"] - r1["vol"])) ; conv_s = np.max(np.abs(r2["surf_rel"] - r1["surf_rel"]))
        r = r2
        print(f"\nR = {R} kpc   (quadrature convergence: vol {conv:.2e}, surf {conv_s:.2e})")
        print(" max|surf(rel) - vol| =", f"{np.max(np.abs(r['surf_rel']-r['vol'])):.3e}",
              " max|surf(abs) - surf(rel)| =", f"{np.max(np.abs(r['surf_abs']-r['surf_rel'])):.3e}",
              " max|tangential-identity - vol| =", f"{np.max(np.abs(r['ident']-r['vol'])):.3e}")
        print(f" Gauss: -tr<T>/(4piG) = {-np.trace(r['vol'])/(4*np.pi*G)/1e9:.5f} Msun/pc3 ; <rho>_ball analytic = {r['rho_mean']/1e9:.5f} ; rho(0) = {r['rho0']/1e9:.5f}")
        print(f"        sky-mean of a_los/R = {r['mean_alos_over_R']:.2f} vs tr<T>/3 = {np.trace(r['vol'])/3:.2f}  (vs trT(0)/3 = {np.trace(r['T0'])/3:.2f})")
        print(" diag  T(0)      :", np.diag(r["T0"]), " Txz", round(r["T0"][0, 2], 2))
        print(" diag  <T>_ball  :", np.diag(r["vol"]), " Txz", round(r["vol"][0, 2], 2))
        print(" diag  M_LOS-fit :", np.diag(r["M_los"]), " Txz", round(r["M_los"][0, 2], 2))
        out[f"z{int(round(zs*1000))}_R{R}"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} | dict(
            quad_conv_vol=float(conv), surf_minus_vol=float(np.max(np.abs(r['surf_rel'] - r['vol']))),
            abs_minus_rel=float(np.max(np.abs(r['surf_abs'] - r['surf_rel']))),
            tangential_identity_err=float(np.max(np.abs(r['ident'] - r['vol']))))
json.dump(out, open("ball_average_out.json", "w"), indent=1, default=float)

# analytic slab sanity check of the LOS-only aliasing:  a = -2 pi G Sigma sign(z) zhat
n, w = sphere_grid(40, 96)
f = -np.abs(n[:, 2])        # in units of 2 pi G Sigma, R=1
nn = np.einsum("pi,pj->pij", n, n)
M = np.sum(w * f) * np.eye(3) + 7.5 * np.einsum("p,pij->ij", w * f, nn - np.eye(3) / 3)
vol_zz = 3 * np.sum(w * f * n[:, 2])  * 0 + 3 * np.sum(w * (-np.abs(n[:, 2])))  # (3/R)<a_z n_z> = -3<|n_z|>
print(f"\nslab (units 2piG Sigma/R): ball <T> = diag(0,0,{vol_zz:.4f}) ; LOS-fit M = diag{np.round(np.diag(M),4)}  (analytic: -1.5 total; LOS gives xx=yy=-3/16, zz=-9/8)")

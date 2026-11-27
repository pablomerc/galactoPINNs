"""Zero-retraining pilot: tidal tensor at the Sun for trained clean_data PINN IV models.

Rebuilds the model template exactly as clean_data/train_clean.setup(), loads a params shard
(100 stacked models), and computes per model
  (1) point Hessian of the scaled potential at x_sun -> T_point = -H_s * x_fac/a_fac  [Myr^-2]
  (2) the ball-averaged tensor <T>_ball(R=2) = (3/R) <a_i n_j>_sphere (Fibonacci, 2048 pts);
      gate: its trace must reproduce the shard's stored flux_sun[:, 1]
  (3) the LSQ bubble fit from the shard's stored bub_a (no model eval) for comparison.
Read-only on the repo; writes nothing.
"""
import os
import pickle
import sys
import time

import numpy as np

REPO = "/home/pablomer/orcd/pool/galactoPINNs"
V2 = f"{REPO}/clean_experiments/fire_sims_v2"
sys.path.insert(0, f"{V2}/clean_data")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from flax import nnx  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
import train_clean as TC  # noqa: E402  (inserts fire_sims_v2 + clean_experiments on sys.path)
from loo_vs_chi import fibonacci_sphere  # noqa: E402

G = 4.498502151469554e-12
KMSKPC2 = 1.045937e-6
X_OBS = np.array([-8.1, 0.0, 0.0])
N_TAG = sys.argv[1] if len(sys.argv) > 1 else "n2000_c000-009"
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "clean"     # clean | chi | end (noisy)

t0 = time.time()
cfg, x_obs, a_obs, graphdef, rest, geo = TC.setup(TC.DEFAULTS)
x_fac, a_fac = geo["x_fac"], geo["a_fac"]
print(f"setup {time.time()-t0:.1f}s  x_fac={x_fac:.6g} a_fac={a_fac:.6g}  T_conv=x_fac/a_fac={x_fac/a_fac:.6g} Myr^-2")

def run(N_TAG, VARIANT):
    if VARIANT == "clean":
        pk = f"/orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_data/params/{N_TAG}.pkl"
        sh = np.load(f"{V2}/clean_data/results/shards/{N_TAG}.npz")
        P = pickle.load(open(pk, "rb"))["state"]
        bub_a, flux_sun, a_sun = sh["bub_a"], sh["flux_sun"], sh["a_sun"]
    else:
        pk = f"/orcd/data/mki_aryeh/001/pablomer/galactopinns_realistic_noise/params/{N_TAG}.pkl"
        sh = np.load(f"{V2}/aa_realistic_noise/results/shards/{N_TAG}.npz")
        P = pickle.load(open(pk, "rb"))[f"state_{VARIANT}"]
        bub_a, flux_sun, a_sun = sh[f"bub_a_{VARIANT}"], sh[f"flux_sun_{VARIANT}"], sh[f"a_sun_{VARIANT}"]
    B = jax.tree.leaves(P)[0].shape[0]
    print(f"loaded {pk} ({B} models) {time.time()-t0:.1f}s")
    
    R = 2.0
    nh = fibonacci_sphere(2048)
    surf_s = cfg["x_transformer"].transform(jnp.asarray(X_OBS + R * nh))
    nh_j = jnp.asarray(nh)
    x0 = x_obs[0]
    
    
    def one(p):
        m = nnx.merge(graphdef, p, rest)
        f = lambda x: m(x, mode="potential")["potential"].squeeze()   # noqa: E731
        H = jax.hessian(f)(x0)                                         # scaled
        a_s = m(surf_s)["acceleration"]                                # (2048, 3) scaled
        M = jnp.einsum("ki,kj->ij", a_s, nh_j) / nh_j.shape[0]         # <a_i n_j>
        return H, M, jnp.mean(jnp.sum(a_s * nh_j, 1))
    
    
    f_all = jax.jit(lambda P: jax.lax.map(one, P, batch_size=10))
    t1 = time.time()
    H, M, flux = jax.tree.map(np.asarray, f_all(P))
    print(f"hessian + sphere eval for {B} models: {time.time()-t1:.1f}s")
    
    conv = x_fac / a_fac
    T_pt = -H.astype(np.float64) * conv                                 # Myr^-2
    T_ball = (3.0 / R) * M.astype(np.float64) / a_fac                   # <T>_ball, Myr^-2
    gate = np.max(np.abs(flux - flux_sun[:, 1]) / np.abs(flux_sun[:, 1]))
    print(f"GATE flux(2kpc) recomputed vs shard flux_sun[:,1]: max rel diff {gate:.2e}")
    print(f"tr <T>_ball vs (3/R) flux: max rel diff "
          f"{np.max(np.abs(np.trace(T_ball,axis1=1,axis2=2) - 3/R*flux/a_fac)/np.abs(3/R*flux/a_fac)):.2e}")
    
    # LSQ bubble fit from stored predictions
    zb = np.load(f"{V2}/loo_inputs/bubbles_r2.npz")
    xb = zb["x_bubble|2.0"]
    r = xb - X_OBS
    A = np.stack([np.ones(len(r)), r[:, 0], r[:, 1], r[:, 2]], 1)
    pinv = np.linalg.pinv(A)
    T_lsq = np.einsum("pk,mki->mip", pinv, (bub_a.astype(np.float64) - a_sun[:, None, :]) / a_fac)[:, :, 1:4]
    coef_t = pinv @ (zb["a_bubble|2.0"] - np.load(f"{V2}/loo_inputs/truth_old1gyr.npz")["a_obs"][0])
    T_lsq_true = coef_t[1:4].T
    
    
    def summ(tag, T, Tref=None):
        Tk = 0.5 * (T + np.swapaxes(T, -1, -2)) / KMSKPC2
        rho = -np.trace(T, axis1=-2, axis2=-1) / (4 * np.pi * G) * 1e-9
        comp = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
        s = " ".join(f"T{k}={np.median(Tk[:, i, j]):7.0f}[{np.percentile(Tk[:, i, j], 5):6.0f},{np.percentile(Tk[:, i, j], 95):6.0f}]"
                     for k, (i, j) in comp.items())
        print(f"{tag:22s} rho med {np.median(rho):.4f} [{np.percentile(rho,5):.4f},{np.percentile(rho,95):.4f}]  {s}")
        if Tref is not None:
            Tr = 0.5 * (Tref + Tref.T)
            Tm = 0.5 * (T + np.swapaxes(T, -1, -2))
            tl = lambda X: X - np.trace(X, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) / 3   # noqa: E731
            err = np.linalg.norm(tl(Tm) - tl(Tr), axis=(1, 2)) / np.linalg.norm(tl(Tr))
            print(f"{'':22s} traceless-part frac err vs truth (same estimator): median {np.median(err):.3f} "
                  f"[{np.percentile(err,5):.3f},{np.percentile(err,95):.3f}]")
    
    
    print(f"\nunits: T in (km/s/kpc)^2, median [5,95] over {B} models; truth LSQ(R=2): ")
    summ("TRUTH lsq bubble R=2", T_lsq_true[None])
    summ("model lsq bubble R=2", T_lsq, T_lsq_true)
    summ("model ball-avg R=2", T_ball)
    summ("model point Hessian", T_pt)
    asym = np.linalg.norm(H - np.swapaxes(H, 1, 2), axis=(1, 2)) / np.linalg.norm(H, axis=(1, 2))
    print(f"point Hessian asymmetry (should be ~0): max {asym.max():.1e}")
    

for spec in sys.argv[1:]:
    tag, var = spec.split(":")
    print("\n==========", tag, var)
    run(tag, var)
print(f"total {time.time()-t0:.1f}s")

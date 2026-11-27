"""Independent check of T_point = -H_s * x_fac/a_fac against small-R sphere tensors (3/R)<a_i n_j>/a_fac."""
import pickle, sys, time
import numpy as np
REPO = "/home/pablomer/orcd/pool/galactoPINNs"; V2 = f"{REPO}/clean_experiments/fire_sims_v2"
sys.path.insert(0, f"{V2}/clean_data")
import jax, jax.numpy as jnp
from flax import nnx
jax.config.update("jax_enable_x64", False)
jax.config.update("jax_default_matmul_precision", "highest")
import train_clean as TC
from loo_vs_chi import fibonacci_sphere
from run_noise_vmap import take_member
KMS = 1.045937e-6
cfg, x_obs, a_obs, graphdef, rest, geo = TC.setup(TC.DEFAULTS)
x_fac, a_fac = geo["x_fac"], geo["a_fac"]
P = pickle.load(open("/orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_data/params/n2000_c000-009.pkl", "rb"))["state"]
nh = fibonacci_sphere(4096); X = np.array([-8.1, 0, 0])
x0 = x_obs[0]
for i in (0, 37):
    m = nnx.merge(graphdef, take_member(P, i), rest)
    f = lambda x: m(x, mode="potential")["potential"].squeeze()
    H = np.asarray(jax.hessian(f)(x0), dtype=np.float64)
    Tp = -H * x_fac / a_fac / KMS
    # also: Jacobian of the model's own acceleration output (checks a = -grad Phi and the a_fac/x_fac chain)
    J = np.asarray(jax.jacfwd(lambda x: m(x[None])["acceleration"][0])(x0), dtype=np.float64)
    Tj = J * x_fac / a_fac / KMS
    print(f"model {i}: T_point diag {np.round(np.diag(Tp),1)} off {np.round([Tp[0,1],Tp[0,2],Tp[1,2]],1)}")
    print(f"          jac(a) diag {np.round(np.diag(Tj),1)}  max|Tp-Tj| {np.abs(Tp-Tj).max():.2f}  asym {np.abs(Tp-Tp.T).max():.2e}")
    for R in (0.05, 0.2, 0.5, 2.0):
        s = cfg["x_transformer"].transform(jnp.asarray(X + R * nh))
        a = np.asarray(m(s)["acceleration"], dtype=np.float64)
        M = (3.0 / R) * np.einsum("ki,kj->ij", a, nh) / len(nh) / a_fac / KMS
        Ms = 0.5 * (M + M.T)
        print(f"   R={R:4.2f} <T>_ball diag {np.round(np.diag(Ms),1)} off {np.round([Ms[0,1],Ms[0,2],Ms[1,2]],1)}")

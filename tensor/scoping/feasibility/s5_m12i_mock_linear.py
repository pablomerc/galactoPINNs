"""Step 4b: noise-free linear-T fits to m12i MOCK catalogs drawn from the repo's selection pool
(pool_count_t10.npz: truth accelerations at selection-weighted candidate positions, mock l,b = principal frame).
Draw n pulsars per trial pool, sigmas resampled from the real 47-pulsar sigma pool, fit a_los = d n^T T n.
Compare to the m12i smoothed truth (uniform-bubble LS, R=1 and R=2) -> truncation bias in m12i."""
import json
import numpy as np
from common import design_linear, wls, FOURPIG, K, PNAMES

L = "/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/fire_sims_v2/loo_inputs/"
u = np.load(L + "pool_count_t10.npz")
x, a = u["x_union"], u["a_union"] * 977.79222
xo, ao = u["x_obs"], u["a_obs"] * 977.79222
sig_pool = u["sigma_pool_mmsyr"]
r = x - xo
d = np.linalg.norm(r, axis=1)
nh = r / d[:, None]
alos = np.einsum("ni,ni->n", nh, a - ao)
truth = json.load(open("s4_out.json"))["uniform bubble, true"]
T1 = np.array([truth["R=1.0 lin"]["T_sym"][k] for k in PNAMES])
T2 = np.array([truth["R=2.0 lin"]["T_sym"][k] for k in PNAMES])
rng = np.random.default_rng(42)
out = {}
for n in [47, 200, 2000]:
    fits, sigs = [], []
    for t in range(10):
        idx_t = u[f"idx|{t}"]
        for rep in range(100 if n < 2000 else 10):
            idx = rng.choice(idx_t, size=n, replace=False)
            s = rng.choice(sig_pool, size=n, replace=True)
            A = design_linear(nh[idx], d[idx])
            p, cov, _ = wls(A, alos[idx], s)          # noise-free: only truncation + graininess
            fits.append(p); sigs.append(np.sqrt(np.diag(cov)))
    fits, sigs = np.array(fits), np.array(sigs)
    med = np.median(fits, 0)
    rho = -fits[:, :3].sum(1) / FOURPIG
    res = {"median_fit": dict(zip(PNAMES, np.round(med, 0).tolist())),
           "scatter_of_noisefree_fits(16-84 half-width)": dict(zip(PNAMES, np.round(0.5 * (np.percentile(fits, 84, 0) - np.percentile(fits, 16, 0)), 0).tolist())),
           "median_forecast_sigma": dict(zip(PNAMES, np.round(np.median(sigs, 0), 0).tolist())),
           "median_bias_vs_T(R=1)/sigma": dict(zip(PNAMES, np.round((med - T1) / np.median(sigs, 0), 2).tolist())),
           "median_bias_vs_T(R=2)/sigma": dict(zip(PNAMES, np.round((med - T2) / np.median(sigs, 0), 2).tolist())),
           "rho_eff median [16,84]": np.round(np.percentile(rho, [50, 16, 84]), 4).tolist(),
           "d_median_of_draws": round(float(np.median(d[u['idx|0']])), 2)}
    out[f"n={n}"] = res
    print(f"\n## n={n}\n" + json.dumps(res, indent=1))
print("truth R=1:", dict(zip(PNAMES, T1)), "rho", truth["R=1.0 lin"]["rho_trace"])
print("truth R=2:", dict(zip(PNAMES, T2)), "rho", truth["R=2.0 lin"]["rho_trace"])
json.dump(out, open("s5_out.json", "w"), indent=1)

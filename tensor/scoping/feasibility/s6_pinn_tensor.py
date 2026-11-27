"""Step 5 (bonus, zero-training): the PINN's smoothed tidal tensor T_R from EXISTING shard predictions.
Shards store each model's predicted acceleration at the 2048 uniform bubble points (bub_a*), so T_R is the
same LS ball estimator applied to truth in s4. Compared with a direct linear-Taylor fit a_los = d n^T T n
on the SAME training catalogs (clean: truth a_los, unweighted; realistic noise: y_noisy, 1/sigma^2).
Frame: host principal axes (mock l,b frame)."""
import json
import sys
import numpy as np
from common import design_linear, FOURPIG, K, PNAMES

ROOT = "/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/fire_sims_v2/"
CONV = 977.79222                                    # kpc/Myr^2 -> mm/s/yr
zb = np.load(ROOT + "loo_inputs/bubbles_r2.npz")
P = np.load(ROOT + "clean_data/inputs/pool_count_t100.npz")
xo, ao = P["x_obs"], P["a_obs"]
bx = zb["x_bubble|2.0"] - xo
btrue = zb["a_bubble|2.0"] * CONV
N_LIST = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [50, 100, 200, 500, 1000, 2000]
CHUNKS = ["c000-009", "c010-019", "c020-029"]
RS = [1.0, 2.0]


def ball_T(acc_mmsyr, R):
    """acc (..., 2048, 3) -> symmetric T_R as p-vector (..., 6) in (km/s/kpc)^2."""
    m = np.linalg.norm(bx, axis=1) < R
    B = np.column_stack([np.ones(m.sum()), bx[m]])
    pinv = np.linalg.pinv(B)                       # (4, npts)
    coef = np.einsum("kp,...pi->...ki", pinv, acc_mmsyr[..., m, :])   # (..., 4, 3): coef[k, i]
    G = np.swapaxes(coef[..., 1:4, :], -1, -2) / K  # G[i, j] = d a_i / d x_j
    T = 0.5 * (G + np.swapaxes(G, -1, -2))
    return np.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], T[..., 0, 1], T[..., 0, 2], T[..., 1, 2]], -1)


def oort(p):
    Om = np.sqrt(np.clip(-p[..., 1], 1e-9, None)); A = (p[..., 0] - p[..., 1]) / (4 * Om)
    return np.stack([Om, A, A - Om], -1)


truth = {R: ball_T(btrue, R) for R in RS}
for R in RS:
    print(f"truth T_R={R}:", dict(zip(PNAMES, np.round(truth[R], 0))), "rho=%.4f" % (-truth[R][:3].sum() / FOURPIG),
          "Om,A,B=", np.round(oort(truth[R]), 1))


def taylor_fit(xcat, y, s=None):
    r = xcat - xo
    d = np.linalg.norm(r, axis=1); nh = r / d[:, None]
    A = design_linear(nh, d)
    w = np.ones_like(y) if s is None else 1 / s ** 2
    F = A.T @ (A * w[:, None])
    return np.linalg.solve(F, A.T @ (w * y))


def summarize(est, R):
    """est (N, 6) -> median abs error, median signed bias per component, rho rel error, Oort errors"""
    err = est - truth[R][None]
    rho_e = (-est[:, :3].sum(1) + truth[R][:3].sum()) / FOURPIG
    rho_t = -truth[R][:3].sum() / FOURPIG
    oe = oort(est) - oort(truth[R])[None]
    return {"MAE": dict(zip(PNAMES, np.round(np.median(np.abs(err), 0), 0).tolist())),
            "median_bias": dict(zip(PNAMES, np.round(np.median(err, 0), 0).tolist())),
            "rho_rel_err median|.|": round(float(np.median(np.abs(rho_e)) / rho_t), 3),
            "rho_rel_bias": round(float(np.median(rho_e) / rho_t), 3),
            "Om,A,B MAE": np.round(np.median(np.abs(oe), 0), 2).tolist(),
            "Om,A,B bias": np.round(np.median(oe, 0), 2).tolist()}


out = {}
for regime in ["clean", "noisy"]:
    out[regime] = {}
    for n in N_LIST:
        pinn_keys = ["bub_a"] if regime == "clean" else ["bub_a_chi", "bub_a_end"]
        est = {k: {R: [] for R in RS} for k in pinn_keys + [k + "_ens10" for k in pinn_keys] + ["taylor"]}
        for ch in CHUNKS:
            f = ROOT + ("clean_data" if regime == "clean" else "aa_realistic_noise") + f"/results/shards/n{n:04d}_{ch}.npz"
            try:
                z = np.load(f)
            except FileNotFoundError:
                continue
            a_fac = json.loads(str(z["config"]))["a_fac"]
            seeds = z["seeds"]
            for k in pinn_keys:
                acc = z[k].astype(np.float64) / a_fac * CONV            # (M, 2048, 3) mm/s/yr
                for R in RS:
                    TR = ball_T(acc, R)
                    est[k][R].append(TR)
                    ens = np.stack([TR[seeds[:, 0] == c].mean(0) for c in np.unique(seeds[:, 0])])
                    est[k + "_ens10"][R].append(ens)
            for ic, c in enumerate(z["catalogs"]):
                xcat = z["x_cat"][ic].astype(np.float64)
                if regime == "clean":
                    j = P[f"idx|{c}"][z["pool_idx"][ic]]
                    r = P["x_union"][j] - xo
                    nh = r / np.linalg.norm(r, axis=1)[:, None]
                    y = np.einsum("ni,ni->n", nh, P["a_union"][j] - ao) * CONV
                    p = taylor_fit(xcat, y)
                else:
                    y = z["y_noisy"][ic].astype(np.float64) / a_fac * CONV
                    p = taylor_fit(xcat, y, z["sigma_mmsyr"][ic])
                for R in RS:
                    est["taylor"][R].append(p[None])
        res = {}
        for k in est:
            for R in RS:
                if est[k][R]:
                    E = np.concatenate(est[k][R])
                    res[f"{k} vs T_R={R}"] = dict(N=int(len(E)), **summarize(E, R))
        out[regime][n] = res
        print(f"\n===== {regime} n={n}")
        for kk, v in res.items():
            print(f"  {kk:28s} N={v['N']:4d} MAE={v['MAE']} bias={v['median_bias']}\n{'':32s}rho |err|={v['rho_rel_err median|.|']} "
                  f"bias={v['rho_rel_bias']} OmAB MAE={v['Om,A,B MAE']} bias={v['Om,A,B bias']}")
json.dump(out, open("s6_out.json", "w"), indent=1)

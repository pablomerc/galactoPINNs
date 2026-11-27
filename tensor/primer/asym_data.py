"""Asymmetry (off-diagonal tidal tensor) recovery vs n from the EXISTING clean_data / aa_realistic_noise shards.

Zero training: each shard stores every model's predicted acceleration at the 2048 uniform 2-kpc bubble points
(bub_a / bub_a_chi / bub_a_end). The tensor estimator is the least-squares linear fit a = a0 + G x over the bubble
(within R of the Sun), T = sym(G) -- applied identically to truth and to every model. For a uniform ball this is
exactly the (R^2 - r^2)-weighted ball average of grad a. Baseline: a direct linear-Taylor fit a_los = d n^T T n
to each training catalog (noisy: y_noisy with 1/sigma^2 weights; clean: exact labels).
Also: linear Fisher forecast of the off-diagonals for the real S47 catalog geometry, with and without the
D25 intrinsic scatter xi = 1.6 mm/s/yr.

Frame: m12i host principal axes (the mock l,b frame), x toward the GC. Components in (km/s/kpc)^2.
Output: asym_data.npz + asym_summary.json next to this file.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/pablomer/orcd/pool/galactoPINNs")
FS2 = ROOT / "clean_experiments/fire_sims_v2"
CONV = 977.79222                                         # kpc/Myr^2 -> mm/s/yr
K = 1e3 * 3.15576e13 / 3.0856775814913673e19             # (km/s/kpc)^2 * kpc -> mm/s/yr  (1.02271e-3)
FOURPIG = 4 * np.pi * 4.30091e-3 * 1e6                   # (km/s/kpc)^2 per Msun/pc^3
NS = [50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]
CHUNKS = [f"c{c:03d}-{c + 9:03d}" for c in range(0, 100, 10)]
RS = [1.0, 2.0]
PN = ["Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"]

zb = np.load(FS2 / "loo_inputs/bubbles_r2.npz")
P = np.load(FS2 / "clean_data/inputs/pool_count_t100.npz")
xo, ao = P["x_obs"], P["a_obs"]
bx = zb["x_bubble|2.0"] - xo
PINV = {}
for R in RS:
    m = np.linalg.norm(bx, axis=1) < R
    PINV[R] = (m, np.linalg.pinv(np.column_stack([np.ones(m.sum()), bx[m]])))


def ball_T(acc, R):
    """acc (..., 2048, 3) in mm/s/yr -> (..., 6) symmetric LSQ tensor in (km/s/kpc)^2."""
    m, pinv = PINV[R]
    coef = np.einsum("kp,...pi->...ki", pinv, acc[..., m, :])
    G = np.swapaxes(coef[..., 1:4, :], -1, -2) / K
    T = 0.5 * (G + np.swapaxes(G, -1, -2))
    return np.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], T[..., 0, 1], T[..., 0, 2], T[..., 1, 2]], -1)


def design(nh, d):
    nx, ny, nz = nh.T
    return K * d[:, None] * np.stack([nx * nx, ny * ny, nz * nz, 2 * nx * ny, 2 * nx * nz, 2 * ny * nz], 1)


def taylor_fit(xcat, y, s=None):
    r = xcat - xo
    d = np.linalg.norm(r, axis=1)
    A = design(r / d[:, None], d)
    w = np.ones_like(y) if s is None else 1 / s ** 2
    return np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * y))


truth = {R: ball_T(zb["a_bubble|2.0"] * CONV, R) for R in RS}

# ---------------------------------------------------------------- per-model tensors from shards
est = {}   # key -> (n, catalog, member, 6) arrays for R=2 (and R=1)
for regime, keys in (("clean", ["bub_a"]), ("noisy", ["bub_a_chi", "bub_a_end"])):
    sub = "clean_data" if regime == "clean" else "aa_realistic_noise"
    for k in keys:
        for R in RS:
            est[f"{regime}:{k}:R{R:g}"] = np.full((len(NS), 100, 10, 6), np.nan)
    est[f"{regime}:taylor"] = np.full((len(NS), 100, 6), np.nan)
    for i_n, n in enumerate(NS):
        for ch in CHUNKS:
            f = FS2 / sub / f"results/shards/n{n:04d}_{ch}.npz"
            z = np.load(f)
            a_fac = json.loads(str(z["config"]))["a_fac"]
            seeds = z["seeds"]                                  # (100, 4) = (c, k, init, colloc)
            for k in keys:
                acc = z[k].astype(np.float64) / a_fac * CONV    # (100, 2048, 3) mm/s/yr
                for R in RS:
                    TR = ball_T(acc, R)
                    est[f"{regime}:{k}:R{R:g}"][i_n, seeds[:, 0], seeds[:, 1]] = TR
            for ic, c in enumerate(z["catalogs"]):
                xcat = z["x_cat"][ic].astype(np.float64)
                if regime == "clean":
                    j = P[f"idx|{c}"][z["pool_idx"][ic]]
                    r = P["x_union"][j] - xo
                    nh = r / np.linalg.norm(r, axis=1)[:, None]
                    y = np.einsum("ni,ni->n", nh, P["a_union"][j] - ao) * CONV
                    est[f"{regime}:taylor"][i_n, c] = taylor_fit(xcat, y)
                else:
                    y = z["y_noisy"][ic].astype(np.float64) / a_fac * CONV
                    est[f"{regime}:taylor"][i_n, c] = taylor_fit(xcat, y, z["sigma_mmsyr"][ic])
        print(regime, n, "done", flush=True)

for k, v in est.items():
    assert np.isfinite(v).all(), k

# ---------------------------------------------------------------- Fisher forecast, real S47 geometry
cat = pd.read_csv(ROOT / "data/pulsars/data.csv", skiprows=[1])
cat = cat[cat["NAME"].notna()].copy()
cat["NAME"] = cat["NAME"].str.strip()
for c in cat.columns[1:]:
    cat[c] = pd.to_numeric(cat[c], errors="coerce")
drop = {"J0737-3039B"}
cat = cat[~cat["NAME"].isin(drop) & (cat["DIST_ERR"] / cat["DIST"] <= 1)]
has_pb = np.isfinite(cat["ALOS_PB"]) & np.isfinite(cat["ALOS_PB_ERR"])
sig = np.where(has_pb, cat["ALOS_PB_ERR"], cat["ALOS_PS_ERR"]).astype(float)
l, b = np.radians(cat["GL"].to_numpy(float)), np.radians(cat["GB"].to_numpy(float))
nh = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], 1)
dd = cat["DIST"].to_numpy(float)
A = design(nh, dd)
fisher = {}
for xi in (0.0, 1.6):
    w = 1 / (sig ** 2 + xi ** 2)
    C = np.linalg.inv(A.T @ (A * w[:, None]))
    fisher[f"xi={xi}"] = dict(zip(PN, np.sqrt(np.diag(C)).round(0).tolist()))
fisher["n_pulsars"] = int(len(sig))
np.savez(HERE / "asym_data.npz", ns=np.array(NS), truth_R1=truth[1.0], truth_R2=truth[2.0],
         sky_l=np.degrees(l), sky_b=np.degrees(b), sky_d=dd, sky_sigma=sig,
         **{k.replace(":", "__").replace(".", "p"): v for k, v in est.items()})


# ---------------------------------------------------------------- summary
def stats(X, tru):
    """X (n_models, 6): median, 16/84 pct, median bias; X is flattened over catalogs x members."""
    q = np.percentile(X, [16, 50, 84], axis=0)
    return {"p16": q[0].round(1).tolist(), "median": q[1].round(1).tolist(), "p84": q[2].round(1).tolist(),
            "bias": (q[1] - tru).round(1).tolist(), "mae": np.median(np.abs(X - tru), 0).round(1).tolist()}


summ = {"truth_R1": truth[1.0].round(1).tolist(), "truth_R2": truth[2.0].round(1).tolist(), "fisher_S47": fisher,
        "components": PN, "rows": {}}
for key, V in est.items():
    for i_n, n in enumerate(NS):
        if key.endswith("taylor"):
            X, ens = V[i_n], None
        else:
            X, ens = V[i_n].reshape(-1, 6), V[i_n].mean(1)        # ens: 10-member mean per catalog (100, 6)
        tru = truth[1.0] if key.endswith("R1") else truth[2.0]
        row = stats(X, tru)
        cs = (ens if ens is not None else X).std(0, ddof=1)     # across-catalog scatter (honest error bar)
        row["catalog_scatter"] = cs.round(1).tolist()
        row["snr_truth_over_scatter"] = (np.abs(tru) / cs).round(2).tolist()
        summ["rows"][f"{key}|n={n}"] = row
json.dump(summ, open(HERE / "asym_summary.json", "w"), indent=1)
print("truth R2", truth[2.0].round(0), "R1", truth[1.0].round(0))
print("fisher", fisher)
for key in ["noisy:bub_a_chi:R2", "noisy:taylor", "clean:bub_a:R2"]:
    for n in (50, 200, 2000):
        r = summ["rows"][f"{key}|n={n}"]
        print(f"{key:22s} n={n:5d} med(Txy,Txz,Tyz)={r['median'][3:]}  scatter={r['catalog_scatter'][3:]}  "
              f"S/N={r['snr_truth_over_scatter'][3:]}")

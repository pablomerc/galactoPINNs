"""Step 4: smoothed m12i tidal tensor at the 'Sun' (-8.1,0,0) from existing truth caches.
Least-squares a(x) = a0 + T (x - x_sun) [+ quadratic] per component in balls of radius R, using only
truth points. CHECKED: only bubbles_r2 (2048 in 2 kpc) is uniform-in-volume; truth_old1gyr sun4 (4096) and
pool (30000) within 4 kpc are OLD-STAR-weighted (centroid shifted 0.35 R toward the GC, <z^2> compressed), so for
them the lin fit absorbs curvature and only lin+quad is meaningful.
For uniform ball sampling the linear LS coefficient equals the (R^2-r^2)-weighted ball average of grad a,
so tr T -> -4 pi G <rho>_w (paraboloid-weighted mean density). Frame: host principal axes (= mock l,b frame)."""
import json
import numpy as np
from common import FOURPIG, K, PNAMES, p_from_T

L = "/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/fire_sims_v2/loo_inputs/"
KPCMYR2_TO_MMSYR = 977.79222
b = np.load(L + "bubbles_r2.npz")
t = np.load(L + "truth_old1gyr.npz")
dens = json.load(open(L + "density_truth_bubbles.json"))
xo = t["x_obs"][0]
sets_uniform = [("bubble", b["x_bubble|2.0"], b["a_bubble|2.0"], 2.0)]
sets_true = [("sun4", t["x_val|sun4"], t["a_val|sun4"], 4.0),
             ("pool", t["x_pool"], t["a_pool"], 4.0)]
sets_smooth = [("sun4", t["x_val|sun4"], t["a_val_smooth|sun4"], 4.0),
               ("pool", t["x_pool"], t["a_pool_smooth"], 4.0)]


def gather(sets, R):
    X, A = [], []
    for _, x, a, Rmax in sets:
        if R > Rmax + 1e-9:
            continue                     # would break uniformity
        m = np.linalg.norm(x - xo, axis=1) < R
        X.append(x[m] - xo); A.append(a[m] * KPCMYR2_TO_MMSYR)
    return np.vstack(X), np.vstack(A)


def basis(X, quad):
    cols = [np.ones(len(X)), X[:, 0], X[:, 1], X[:, 2]]
    if quad:
        for i in range(3):
            for j in range(i, 3):
                cols.append(X[:, i] * X[:, j])
    return np.stack(cols, 1)


def fit(X, A, quad, nboot=200, seed=0):
    B = basis(X, quad)
    coef, *_ = np.linalg.lstsq(B, A, rcond=None)
    G = coef[1:4].T / K                  # G[i,j] = d a_i / d x_j in (km/s/kpc)^2
    resid = A - B @ coef
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(nboot):
        idx = rng.integers(0, len(X), len(X))
        c, *_ = np.linalg.lstsq(B[idx], A[idx], rcond=None)
        boots.append(c[1:4].T / K)
    boots = np.array(boots)
    Ts = 0.5 * (boots + boots.transpose(0, 2, 1))
    return G, coef[0], resid, Ts


out = {}
for label, sets in [("uniform bubble, true", sets_uniform), ("star-weighted, true", sets_true),
                    ("star-weighted, Plummer-0.5kpc-smoothed", sets_smooth)]:
    out[label] = {}
    print(f"\n######## {label}")
    for R in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
        if R > max(st[3] for st in sets):
            continue
        X, A = gather(sets, R)
        for quad in (False, True):
            if quad and len(X) < 60:
                continue
            G, a0, resid, Tb = fit(X, A, quad)
            T = 0.5 * (G + G.T)
            asym = 0.5 * (G - G.T)
            ev = np.linalg.eigvalsh(T)
            rho = -np.trace(T) / FOURPIG
            srho = np.std(-np.trace(Tb, axis1=1, axis2=2) / FOURPIG)
            sT = np.std(np.array([p_from_T(x) for x in Tb]), axis=0)
            key = f"R={R} {'lin+quad' if quad else 'lin'}"
            r = {"npts": int(len(X)), "T_sym": dict(zip(PNAMES, np.round(p_from_T(T), 0).tolist())),
                 "boot_sigma": dict(zip(PNAMES, np.round(sT, 0).tolist())),
                 "eig": np.round(ev, 0).tolist(), "rho_trace": round(rho, 4), "rho_boot_sigma": round(srho, 4),
                 "|asym|/|sym| (Frobenius)": round(float(np.linalg.norm(asym) / np.linalg.norm(T)), 3),
                 "asym(xy,xz,yz)": np.round([asym[0, 1], asym[0, 2], asym[1, 2]], 0).tolist(),
                 "a0 - a_obs (mm/s/yr)": np.round(a0 - t["a_obs"][0] * KPCMYR2_TO_MMSYR, 3).tolist(),
                 "resid_rms_mmsyr": round(float(np.sqrt(np.mean(resid ** 2))), 3)}
            out[label][key] = r
            print(f"[{key}] n={r['npts']} T={r['T_sym']} +-{r['boot_sigma']}\n     eig={r['eig']} rho={rho:.4f}+-{srho:.4f} "
                  f"asym/sym={r['|asym|/|sym| (Frobenius)']} asym={r['asym(xy,xz,yz)']} resid_rms={r['resid_rms_mmsyr']}")
print("\ndensity_truth_bubbles (ball top-hat mean, Msun/pc^3):",
      {R: dens["R_grid"][R]["total"][0] for R in dens["R_grid"]})
# dynamical Oort-like numbers from the m12i in-plane block (frame caveat on Txy sign)
for label in out:
    for key in [k for k in out[label] if k.endswith(" lin") or k.endswith("lin+quad")]:
        Tp = out[label][key]["T_sym"]
        if Tp["Tyy"] < 0:
            Om = np.sqrt(-Tp["Tyy"]); A_ = (Tp["Txx"] - Tp["Tyy"]) / (4 * Om)
            out[label][key]["dyn(Om,A,B) if axisym"] = [round(Om, 1), round(A_, 1), round(A_ - Om, 1)]
print("\n v_c check: Om from Tyy vs v_c/R0 from vcirc_from_field (~238 km/s at 9 kpc) -> ~29 km/s/kpc")
for label in out:
    print(label, {k: v.get("dyn(Om,A,B) if axisym") for k, v in out[label].items()})
json.dump(out, open("s4_out.json", "w"), indent=1)

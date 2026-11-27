#!/usr/bin/env python
"""Donlon+2024's rotation-curve-slope measurement (arXiv 2401.15808, Sec. V, the '2alpha-beta' model of their Table 2)
applied to the realistic-noise mock catalogs: the same noisy catalogs the chi-stop PINNs were trained on.

Model: Phi = V^2/(2 beta) (R/R0)^(2 beta) + alpha1 z^2/2 + alpha2 z^3/3 (axisymmetric, no a_phi, Sun at z = 0), so
  a_R = -(V^2/R0) (R/R0)^(2 beta - 1),  a_z = -alpha1 z - alpha2 z^2,  a_los = [a(x) - a(x_sun)] . d_hat (their Eq. 8)
  free beta, alpha1, alpha2; V and R0 fixed -> dv_c/dR = beta V/R0 (their Eqs. 15, 26-28).
Fit: chi^2 maximum likelihood with the measurement sigmas only, no intrinsic scatter (their Eq. 9). They minimise with
scipy's differential_evolution; here a_los is linear in (alpha1, alpha2), so the chi^2 profile over beta is exact: a
0.01 grid on [-3, 3] plus a bounded refinement (fits at a grid edge are flagged). Only pulsars within 3 kpc of the Sun
(their local-model cut). Errors: inverse Hessian of -ln L at the optimum (their Eqs. 10-12; their 1/N cancels the 1/N
in their chi^2, so this is the usual covariance, not rescaled by the reduced chi^2). The Hessian is analytic (exact,
including the residual term in beta).
Mock choices: V^2/R0 = -a_R(x_sun) from the TRUE anchor (Omega_c = 29.51 km/s/kpc), R0 = 8.1 kpc: the PINNs get the
same exact anchor. Host frame: Sun at (-8.1, 0, 0), z = host z.
Fits per catalog: 'noisy' (y_noisy, sigma) -- the measurement; 'nonoise' (y_true, same weights) -- model misfit only;
'n26' (26 random pulsars of each n = 50 noisy catalog: Donlon+2024's catalog size).
Gate: injection-recovery on 2alpha-beta-generated labels at the n = 50 and 2000 catalog geometries and sigmas: exact
without noise; with noise, the formal-sigma coverage of beta (10 noise draws per catalog) must be 68% +- 4%.
Output: results/rc_slope/donlon.npz + donlon_gate.json. CPU, ~1 min.
Usage (repo root): .venv/bin/python clean_experiments/fire_sims_v2/aa_realistic_noise/donlon_fit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

OUT = C.RESULTS / "rc_slope"
SHARDS = C.RESULTS / "shards"
POOL = np.load(HERE.parent / "clean_data" / "inputs" / "pool_count_t100.npz")
XO = POOL["x_obs"].astype(np.float64)
TO_MMSYR = 977.79222                       # kpc/Myr^2 -> mm/s/yr ; 1/Myr -> km/s/kpc
R0 = float(np.hypot(*XO[:2]))
RHAT0 = np.array([XO[0], XO[1], 0.0]) / R0
G0 = -(POOL["a_obs"].astype(np.float64) @ RHAT0) * TO_MMSYR   # V^2/R0 = -a_R(x_sun) [mm/s/yr]
OMEGA = np.sqrt(G0 / TO_MMSYR / R0) * TO_MMSYR                # V/R0 [km/s/kpc]
D_CUT = 3.0
BETA_GRID = np.round(np.arange(-3.0, 3.0001, 0.01), 4)


# ---------------------------------------------------------------- the 2alpha-beta model
def geometry(x):
    """x (N, 3) host kpc -> per-pulsar terms of a_los: (ln(R/R0), R_hat.d, Rsun_hat.d, g1, g2, dist)."""
    r = x - XO
    dist = np.linalg.norm(r, axis=1)
    d = r / dist[:, None]
    R = np.hypot(x[:, 0], x[:, 1])
    rh = np.stack([x[:, 0] / R, x[:, 1] / R], 1)
    return dict(lnR=np.log(R / R0), rd=np.sum(rh * d[:, :2], 1), r0d=d @ RHAT0,
                g=np.stack([-x[:, 2] * d[:, 2], -x[:, 2] ** 2 * d[:, 2]], 1), dist=dist)


def f_rad(geo, beta, der=0):
    """Radial part of a_los [mm/s/yr] (der = 0) or its 1st / 2nd beta derivative."""
    p = np.exp((2 * beta - 1) * geo["lnR"])
    if der == 0:
        return -G0 * (p * geo["rd"] - geo["r0d"])
    return -G0 * p * geo["rd"] * (2 * geo["lnR"]) ** der


def _alpha(geo, y, w, beta):
    res = y - f_rad(geo, beta)
    G = geo["g"]
    a = np.linalg.solve(G.T @ (G * w[:, None]), G.T @ (w * res))
    return a, float(np.sum(w * (res - G @ a) ** 2))


def fit(geo, y, sig):
    """-> beta, alpha1, alpha2, sigma_beta, chi2_red, at_edge (y, sig in mm/s/yr)."""
    w = 1.0 / sig**2
    prof = np.array([_alpha(geo, y, w, b)[1] for b in BETA_GRID])
    i = int(np.argmin(prof))
    lo, hi = BETA_GRID[max(i - 1, 0)], BETA_GRID[min(i + 1, len(BETA_GRID) - 1)]
    beta = minimize_scalar(lambda b: _alpha(geo, y, w, b)[1], bounds=(lo, hi), method="bounded",
                           options=dict(xatol=1e-8)).x
    (a1, a2), chi2 = _alpha(geo, y, w, beta)
    r = y - f_rad(geo, beta) - geo["g"] @ np.array([a1, a2])
    J = np.column_stack([f_rad(geo, beta, 1), geo["g"]])          # d model / d (beta, alpha1, alpha2)
    H = J.T @ (J * w[:, None])
    H[0, 0] -= np.sum(w * r * f_rad(geo, beta, 2))                 # exact Hessian of chi^2/2 = -ln L
    cov = np.linalg.inv(H)
    return np.array([beta, a1, a2, np.sqrt(cov[0, 0]), chi2 / (len(y) - 3), float(i in (0, len(BETA_GRID) - 1))])


def fit_catalog(x, y, sig, keep=None):
    geo = geometry(x)
    m = geo["dist"] < D_CUT if keep is None else keep
    return fit({k: v[m] for k, v in geo.items()}, y[m], sig[m]), int(m.sum())


# ---------------------------------------------------------------- data
def catalogs(n):
    """All 100 catalogs of size n: x (100, n, 3) kpc, y_noisy, y_true, sigma (100, n) mm/s/yr, catalog ids."""
    xs, yn, yt, sg, ids = [], [], [], [], []
    for ch in range(0, 100, 10):
        z = np.load(SHARDS / f"n{n:04d}_c{ch:03d}-{ch + 9:03d}.npz")
        af = json.loads(str(z["config"]))["a_fac"]
        xs.append(z["x_cat"].astype(np.float64))
        yn.append(z["y_noisy"].astype(np.float64) / af * TO_MMSYR)
        yt.append(z["y_true"].astype(np.float64) / af * TO_MMSYR)
        sg.append(z["sigma_mmsyr"].astype(np.float64))
        ids.append(z["catalogs"])
    return tuple(np.concatenate(a) for a in (xs, yn, yt, sg, ids))


# ---------------------------------------------------------------- gate
def gate():
    rng = np.random.default_rng(20261014)
    theta = dict(beta=-0.08, a1=3.6e3, a2=3.2e3)          # ~ D24's Table 2 values, alphas in Gyr^-2 (kpc^-1)
    a = np.array([theta["a1"], theta["a2"]]) / 1e6 * TO_MMSYR   # Gyr^-2 -> mm/s/yr per kpc (per kpc^2)
    out = {}
    for n in (50, 2000):
        x, _, _, sg, _ = catalogs(n)
        exact, pulls = [], []
        for c in range(len(x)):
            geo = geometry(x[c])
            m = geo["dist"] < D_CUT
            g = {k: v[m] for k, v in geo.items()}
            y0 = f_rad(g, theta["beta"]) + g["g"] @ a
            exact.append(abs(fit(g, y0, sg[c][m])[0] - theta["beta"]))
            for _ in range(10):
                b = fit(g, y0 + rng.normal(0, sg[c][m]), sg[c][m])
                pulls.append((b[0] - theta["beta"]) / b[3])
        pulls = np.array(pulls)
        out[f"n{n}"] = dict(max_abs_dbeta_noisefree=float(np.max(exact)), cover68=float(np.mean(np.abs(pulls) < 1)),
                            pull_median=float(np.median(pulls)), pull_std=float(np.std(pulls)))
    ok = all(v["max_abs_dbeta_noisefree"] < 1e-6 and abs(v["cover68"] - 0.683) < 0.04 for v in out.values())
    return ok, out


# ---------------------------------------------------------------- run
def main():
    ok, g = gate()
    print("gate:", "PASS" if ok else "FAIL", json.dumps(g))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "donlon_gate.json").write_text(json.dumps(dict(pass_=ok, **g, omega=OMEGA, g0=G0, r0=R0), indent=1))
    res = {}
    for n in C.N_GRID:
        x, yn, yt, sg, ids = catalogs(n)
        assert (ids == np.arange(100)).all()
        fn, ft, kept = [], [], []
        for c in range(len(x)):
            geo = geometry(x[c])
            m = geo["dist"] < D_CUT
            fn.append(fit_catalog(x[c], yn[c], sg[c], m)[0])
            ft.append(fit_catalog(x[c], yt[c], sg[c], m)[0])
            kept.append(m.sum())
        res[f"noisy|{n}"], res[f"nonoise|{n}"], res[f"kept|{n}"] = np.array(fn), np.array(ft), np.array(kept)
        if n == 50:
            rng = np.random.default_rng(26)
            f26 = []
            for c in range(len(x)):
                j = rng.choice(n, 26, replace=False)
                f26.append(fit_catalog(x[c][j], yn[c][j], sg[c][j])[0])
            res["n26|26"] = np.array(f26)
        s = OMEGA * res[f"noisy|{n}"][:, 0]
        print(f"n={n}: slope median {np.median(s):+.2f} [{np.percentile(s, 16):+.2f}, {np.percentile(s, 84):+.2f}], "
              f"formal sigma median {OMEGA * np.median(res[f'noisy|{n}'][:, 3]):.2f}, "
              f"nonoise median {OMEGA * np.median(res[f'nonoise|{n}'][:, 0]):+.2f}, "
              f"chi2_red median {np.median(res[f'noisy|{n}'][:, 4]):.2f}, edge {int(res[f'noisy|{n}'][:, 5].sum())}, "
              f"kept {np.median(kept):.0f}/{n}", flush=True)
    s = OMEGA * res["n26|26"][:, 0]
    print(f"n=26: slope median {np.median(s):+.2f} [{np.percentile(s, 16):+.2f}, {np.percentile(s, 84):+.2f}], "
          f"formal sigma median {OMEGA * np.median(res['n26|26'][:, 3]):.2f}")
    np.savez(OUT / "donlon.npz", omega=OMEGA, cols=np.array(["beta", "alpha1", "alpha2", "sigma_beta", "chi2_red",
                                                            "at_edge"]), **{k.replace("|", "_n"): v for k, v in res.items()})


if __name__ == "__main__":
    main()

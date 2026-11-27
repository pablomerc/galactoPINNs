"""Step 3: truncation bias. Noise-free Sun-relative a_los from analytic MW potentials (gala) at the
real pulsar positions; WLS-fit linear / linear+quadratic / subset models; compare to the exact
Hessian at the Sun. Also: naive linear fit to the REAL a_los for comparison."""
import json
import warnings
import numpy as np
import gala.potential as gp
from common import (load_catalog, nhat, design_linear, design_quadratic, wls, corr, T_from_p, p_from_T,
                    FOURPIG, K, PNAMES, KMSKPC_PER_MYR)

warnings.filterwarnings("ignore")
np.set_printoptions(precision=1, suppress=True, linewidth=150)
MYR2_TO_KMSKPC2 = 1 / KMSKPC_PER_MYR ** 2           # 1/Myr^2 -> (km/s/kpc)^2
KPCMYR2_TO_MMSYR = 977.79222                        # kpc/Myr^2 -> mm/s/yr
XSUN = np.array([-8.122, 0.0, 0.0208])              # astropy Galactocentric defaults (local x -> +x_gc)


def mw_thin():
    """MW2022 with the stellar disk split into a thin (h_z=0.1 kpc, 30%) + h_z=0.3 kpc (70%) layer:
    a stress test with a gas-like thin layer."""
    P = gp.MilkyWayPotential2022()
    d = P["disk"]
    m = d.parameters["m"].value
    Q = gp.CCompositePotential()
    Q["disk"] = gp.MN3ExponentialDiskPotential(m=0.7 * m, h_R=2.6, h_z=0.3, units=P.units)
    Q["thin"] = gp.MN3ExponentialDiskPotential(m=0.3 * m, h_R=2.6, h_z=0.1, units=P.units)
    for k in ["bulge", "nucleus", "halo"]:
        Q[k] = P[k]
    return Q


MODELS = {"MW2022 (MN3 h_z=0.3)": gp.MilkyWayPotential2022(),
          "MW2015 (MN b=0.28)": gp.MilkyWayPotential(),
          "MW2022 thin-layer stress (30% h_z=0.1)": mw_thin()}


def acc(P, x):          # x (N,3) kpc -> (N,3) mm/s/yr
    return np.asarray(P.acceleration(x.T).to_value("kpc/Myr2")).T * KPCMYR2_TO_MMSYR


def hess_T(P, x0):      # tidal tensor T = -Hessian, (km/s/kpc)^2
    H = np.asarray(P.hessian(x0[:, None]).to_value("1/Myr2"))[:, :, 0]
    return -H * MYR2_TO_KMSKPC2


def fd_T(P, x0, h=1e-3):
    T = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h
        T[:, j] = (acc(P, (x0 + e)[None]) - acc(P, (x0 - e)[None]))[0] / (2 * h)
    return T / K        # mm/s/yr/kpc -> (km/s/kpc)^2


def ball_avg_T(P, x0, R, n=20000, seed=0):
    """(R^2-r^2)-weighted ball average of T == the LS linear coefficient for uniform ball sampling."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    r = R * rng.uniform(size=n) ** (1 / 3)
    x = x0 + u * r[:, None]
    H = -np.asarray(P.hessian(x.T).to_value("1/Myr2")) * MYR2_TO_KMSKPC2   # (3,3,n)
    w = R ** 2 - r ** 2
    return np.einsum("ijn,n->ij", H, w) / w.sum()


def fit_report(name, A, y, s, Ttrue, npar_T=6, Tsub=None):
    p, cov, chi2 = wls(A, y, s)
    sd = np.sqrt(np.diag(cov))
    ptrue = p_from_T(Ttrue)
    bias = p[:6] - ptrue
    gtr = np.zeros(len(p)); gtr[:3] = 1
    s_tr = float(np.sqrt(gtr @ cov @ gtr))
    tr_fit, tr_true = p[:3].sum(), ptrue[:3].sum()
    r = {"n": int(len(y)), "npar": int(len(p)),
         "fit": dict(zip(PNAMES, np.round(p[:6], 0).tolist())),
         "bias": dict(zip(PNAMES, np.round(bias, 0).tolist())),
         "sigma_forecast": dict(zip(PNAMES, np.round(sd[:6], 0).tolist())),
         "bias/sigma": dict(zip(PNAMES, np.round(bias / sd[:6], 2).tolist())),
         "rho_fit": round(-tr_fit / FOURPIG, 4), "rho_true_point": round(-tr_true / FOURPIG, 4),
         "sigma_rho": round(s_tr / FOURPIG, 4),
         "rho_bias/sigma": round(float((-tr_fit + tr_true) / FOURPIG / (s_tr / FOURPIG)), 2)}
    return r, p, cov


def main():
    catalog = load_catalog("S47")
    n = nhat(catalog["GL"].values, catalog["GB"].values)
    d = catalog["DIST"].values
    s = catalog["s"].values
    zabs = d * np.abs(n[:, 2])
    x_psr = XSUN + d[:, None] * n
    AL = design_linear(n, d)
    AQ = design_quadratic(n, d)
    AZ3 = (K * d ** 3 * n[:, 2] ** 4 / 6.0)[:, None]          # (1/6) U_zzzz z^3 projected on LOS
    subsets = {"all": np.ones(len(d), bool), "d<0.5": d < 0.5, "d<1": d < 1.0, "|z|<0.3": zabs < 0.3,
               "d<1 & |z|<0.3": (d < 1) & (zabs < 0.3), "drop B1913+16": catalog["NAME"].values != "B1913+16",
               "d<2": d < 2.0}
    print({k: int(v.sum()) for k, v in subsets.items()})

    out = {}
    for mname, P in MODELS.items():
        Tsun = hess_T(P, XSUN)
        Tfd = fd_T(P, XSUN)
        Tmid = hess_T(P, XSUN * np.array([1, 1, 0]))
        rho_sun = -np.trace(Tsun) / FOURPIG
        rho_dens = P.density(XSUN[:, None]).to_value("Msun/pc3")[0]
        print(f"\n######## {mname}")
        print("T_sun (exact hessian):", dict(zip(PNAMES, np.round(p_from_T(Tsun), 1))))
        print("  |hessian - finite diff| max:", np.abs(Tsun - Tfd).max().round(3), " T at z=0:",
              dict(zip(PNAMES, np.round(p_from_T(Tmid), 1))))
        print(f"  rho from trace {rho_sun:.4f}  vs P.density {rho_dens:.4f} Msun/pc^3")
        # dynamical Oort constants: Om^2=-Tyy, A=(Txx-Tyy)/(4 Om), B = A - Om
        Om = np.sqrt(-Tsun[1, 1]); Ao = (Tsun[0, 0] - Tsun[1, 1]) / (4 * Om); Bo = Ao - Om
        vc = np.linalg.norm(acc(P, XSUN[None])[0][:2]) * 0 + np.sqrt(-Tsun[1, 1]) * 8.122
        print(f"  dynamical Oort: Om={Om:.2f} A={Ao:.2f} B={Bo:.2f} km/s/kpc (vc=Om*R0={vc:.1f} km/s)")
        ball = {}
        for R in [0.5, 1.0, 2.0]:
            Tb = ball_avg_T(P, XSUN, R)
            ball[R] = {"T": dict(zip(PNAMES, np.round(p_from_T(Tb), 0).tolist())), "rho": round(-np.trace(Tb) / FOURPIG, 4)}
        print("  (R^2-r^2)-weighted ball averages:", json.dumps(ball))
        y = (acc(P, x_psr) - acc(P, XSUN[None])) @ np.eye(3)
        y = np.einsum("ni,ni->n", n, y)
        # linearity check per pulsar: exact vs linear prediction
        ylin = AL @ p_from_T(Tsun)
        print("  per-pulsar |exact-linear|/sigma: median %.2f, max %.2f (%s); sum chi2 %.1f" % (
            np.median(np.abs(y - ylin) / s), np.max(np.abs(y - ylin) / s),
            catalog["NAME"].values[np.argmax(np.abs(y - ylin) / s)], np.sum(((y - ylin) / s) ** 2)))
        res = {"T_sun": dict(zip(PNAMES, np.round(p_from_T(Tsun), 1).tolist())), "rho_sun": round(rho_sun, 4),
               "dyn_Oort(Om,A,B)": [round(Om, 2), round(Ao, 2), round(Bo, 2)], "ball_avg": ball,
               "linear_pred_resid_chi2": float(np.sum(((y - ylin) / s) ** 2)), "fits": {}}
        for sname, m in subsets.items():
            if m.sum() < 7:
                # fewer than 7 points: just report count and rank
                if m.sum() >= 6:
                    r, p, cov = fit_report(sname, AL[m], y[m], s[m], Tsun)
                    res["fits"][f"linear | {sname}"] = r
                continue
            r, p, cov = fit_report(sname, AL[m], y[m], s[m], Tsun)
            res["fits"][f"linear | {sname}"] = r
            if sname in ("all", "drop B1913+16"):
                AA = np.hstack([AL, AZ3])[m]
                r, p, cov = fit_report(sname, AA, y[m], s[m], Tsun)
                res["fits"][f"linear+z^3 | {sname}"] = r
                AA = np.hstack([AL, AQ])[m]
                if np.linalg.matrix_rank(AA) == AA.shape[1]:
                    r, p, cov = fit_report(sname, AA, y[m], s[m], Tsun)
                    r["cond_whitened"] = float(np.linalg.cond(AA / s[m][:, None]))
                    res["fits"][f"linear+quadratic(16) | {sname}"] = r
        for k, r in res["fits"].items():
            print(f"  [{k}] n={r['n']} rho_fit={r['rho_fit']} (true {r['rho_true_point']}, sig {r['sigma_rho']}, "
                  f"b/s {r['rho_bias/sigma']})")
            print("      fit ", r["fit"])
            print("      bias/sigma", r["bias/sigma"], " sigma", r["sigma_forecast"])
        out[mname] = res
        out[mname]["_y_model_S47"] = y.tolist()

    # ---------------- naive fits to the real data
    print("\n######## REAL DATA (S47, repo channel rule), naive linear fits")
    yreal = catalog["a"].values
    real = {}
    for sname in ["all", "drop B1913+16", "d<1", "|z|<0.3", "d<2"]:
        m = subsets[sname]
        p, cov, chi2 = wls(AL[m], yreal[m], s[m])
        sd = np.sqrt(np.diag(cov))
        gtr = np.array([1, 1, 1, 0, 0, 0.])
        tr, s_tr = p[:3].sum(), np.sqrt(gtr @ cov @ gtr)
        # same fit applied to the MW2022 noise-free model at the same positions
        ym = np.array(out["MW2022 (MN3 h_z=0.3)"]["_y_model_S47"])
        pm, _, _ = wls(AL[m], ym[m], s[m])
        real[sname] = {"n": int(m.sum()), "fit": dict(zip(PNAMES, np.round(p, 0).tolist())),
                       "sigma": dict(zip(PNAMES, np.round(sd, 0).tolist())),
                       "rho_eff": round(-tr / FOURPIG, 4), "sigma_rho": round(s_tr / FOURPIG, 4),
                       "chi2/dof": round(chi2 / (m.sum() - 6), 2),
                       "same_fit_on_MW2022": dict(zip(PNAMES, np.round(pm, 0).tolist())),
                       "rho_eff_MW2022": round(-pm[:3].sum() / FOURPIG, 4)}
        print(json.dumps({sname: real[sname]}))
    # chi2 of real data against MW2022 exact (no fit)
    ym = np.array(out["MW2022 (MN3 h_z=0.3)"]["_y_model_S47"])
    print("real vs MW2022 exact prediction: chi2 = %.1f for n=%d; vs zero-field: chi2 = %.1f" % (
        np.sum(((yreal - ym) / s) ** 2), len(s), np.sum((yreal / s) ** 2)))
    out["real_naive"] = real
    out["real_chi2_vs_MW2022_exact"] = float(np.sum(((yreal - ym) / s) ** 2))
    out["real_chi2_vs_zero"] = float(np.sum((yreal / s) ** 2))
    for k in MODELS:
        out[k].pop("_y_model_S47")
    json.dump(out, open("s2_out.json", "w"), indent=1)


if __name__ == "__main__":
    main()

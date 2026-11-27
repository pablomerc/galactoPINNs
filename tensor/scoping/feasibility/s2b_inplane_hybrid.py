"""Step 3b: (i) truncation bias of the axisymmetric 3-par fit and derived dynamical Oort A,B;
(ii) hybrid model: linear in-plane tensor + saturating vertical term n_z * [c1 tanh(z/h) + c2 z];
(iii) real data: intrinsic scatter needed for chi2/dof=1 and which pulsars drive chi2."""
import json
import warnings
import numpy as np
from scipy.optimize import brentq
from common import load_catalog, nhat, design_linear, wls, FOURPIG, K, PNAMES
from s2_truncation_bias import MODELS, acc, hess_T, XSUN

warnings.filterwarnings("ignore")
cat = load_catalog("S47")
n = nhat(cat["GL"].values, cat["GB"].values)
d, s = cat["DIST"].values, cat["s"].values
z = d * n[:, 2]
x_psr = XSUN + d[:, None] * n
AL = design_linear(n, d)
names = cat["NAME"].values


def oort(Txx, Tyy):
    Om = np.sqrt(max(-Tyy, 1e-9)); A = (Txx - Tyy) / (4 * Om)
    return Om, A, A - Om


def boot_derived(p, cov, nboot=4000, seed=1):
    rng = np.random.default_rng(seed)
    dr = rng.multivariate_normal(p[:2], cov[:2, :2], size=nboot)
    ok = dr[:, 1] < 0
    vals = np.array([oort(a, b) for a, b in dr[ok]])
    return ok.mean(), np.percentile(vals, [16, 50, 84], axis=0)


out = {}
for mname, P in MODELS.items():
    T = hess_T(P, XSUN)
    y = np.einsum("ni,ni->n", n, acc(P, x_psr) - acc(P, XSUN[None]))
    Om0, A0, B0 = oort(T[0, 0], T[1, 1])
    res = {"true(Om,A,B)": [round(Om0, 2), round(A0, 2), round(B0, 2)]}
    # (i) axisymmetric 3-par
    p, cov, _ = wls(AL[:, :3], y, s)
    sd = np.sqrt(np.diag(cov))
    res["axisym3"] = {"fit": np.round(p, 0).tolist(), "true": np.round(np.diag(T), 0).tolist(),
                      "bias/sigma": np.round((p - np.diag(T)) / sd, 2).tolist(),
                      "derived(Om,A,B)": np.round(oort(p[0], p[1]), 2).tolist()}
    # (ii) hybrid: in-plane linear (Txx,Tyy,Txy) + vertical c1 tanh(z/h) + c2 z, for several h
    res["hybrid"] = {}
    for h in [0.15, 0.3, 0.5]:
        Av = np.stack([n[:, 2] * np.tanh(z / h), n[:, 2] * z], 1)          # mm/s/yr per (c1 [mm/s/yr], c2 [mm/s/yr/kpc])
        Ah = np.hstack([AL[:, [0, 1, 3]], Av])
        ph, covh, chi2h = wls(Ah, y, s)
        sdh = np.sqrt(np.diag(covh))
        tz = (ph[3] / h + ph[4]) / K                                    # implied Tzz at z=0, (km/s/kpc)^2
        g = np.array([0, 0, 0, 1 / h / K, 1 / K])
        s_tz = float(np.sqrt(g @ covh @ g))
        rho = -(ph[0] + ph[1] + tz) / FOURPIG
        g2 = np.array([-1, -1, 0, -1 / h / K, -1 / K]) / FOURPIG
        res["hybrid"][f"h={h}"] = {
            "Txx,Tyy,Txy fit": np.round(ph[:3], 0).tolist(), "sigma": np.round(sdh[:3], 0).tolist(),
            "bias/sigma (in-plane)": np.round((ph[:3] - np.array([T[0, 0], T[1, 1], T[0, 1]])) / sdh[:3], 2).tolist(),
            "derived(Om,A,B)": np.round(oort(ph[0], ph[1]), 2).tolist(),
            "Tzz(z=0) implied": round(tz, 0), "sigma_Tzz": round(s_tz, 0), "Tzz_true": round(T[2, 2], 0),
            "rho_implied": round(rho, 3), "sigma_rho": round(float(np.sqrt(g2 @ covh @ g2)), 3),
            "rho_true": round(-np.trace(T) / FOURPIG, 3),
            "c1 (mm/s/yr) -> 2piG Sigma_eff": round(ph[3], 3), "chi2 noise-free": round(chi2h, 2)}
    # bootstrap-style derived A,B uncertainty for axisym3 at truth (forecast; uses the 3-par cov)
    frac_ok, pcts = boot_derived(np.diag(T), cov)
    res["axisym3_forecast_draws(Om,A,B) p16/50/84"] = np.round(pcts, 2).tolist()
    res["axisym3_frac_draws_Tyy<0"] = round(float(frac_ok), 3)
    out[mname] = res
    print(f"\n#### {mname}\n" + json.dumps(res, indent=1))

# (iii) real data
y = cat["a"].values
p, cov, chi2 = wls(AL, y, s)
dof = len(y) - 6
f = lambda si: np.sum((y - AL @ wls(AL, y, np.sqrt(s ** 2 + si ** 2))[0]) ** 2 / (s ** 2 + si ** 2)) - dof
sig_int = brentq(f, 0.0, 20.0)
s2 = np.sqrt(s ** 2 + sig_int ** 2)
p2, cov2, _ = wls(AL, y, s2)
r = (y - AL @ p) / s
order = np.argsort(-np.abs(r))[:6]
print("\nREAL: chi2/dof (no sig_int) = %.2f; sig_int for chi2/dof=1: %.2f mm/s/yr" % (chi2 / dof, sig_int))
print("REAL refit with sig_int:", dict(zip(PNAMES, np.round(p2, 0))), "\n  sigma:", dict(zip(PNAMES, np.round(np.sqrt(np.diag(cov2)), 0))),
      "\n  rho_eff = %.3f +- %.3f" % (-p2[:3].sum() / FOURPIG, np.sqrt(np.array([1, 1, 1, 0, 0, 0.]) @ cov2 @ np.array([1, 1, 1, 0, 0, 0.])) / FOURPIG))
print("largest |resid|/sigma (linear fit, no sig_int):", [(names[i], round(float(r[i]), 1), cat["channel"][i], round(float(d[i]), 2)) for i in order])
# also PB+PS combined values
pc, covc, chi2c = wls(AL, cat["a_comb"].values, cat["s_comb"].values)
print("REAL with PB+PS inverse-variance combo: chi2/dof %.2f; fit" % (chi2c / dof), dict(zip(PNAMES, np.round(pc, 0))))
out["real"] = {"chi2/dof": round(chi2 / dof, 2), "sig_int": round(sig_int, 2),
               "fit_with_sig_int": dict(zip(PNAMES, np.round(p2, 0).tolist())),
               "sigma_with_sig_int": dict(zip(PNAMES, np.round(np.sqrt(np.diag(cov2)), 0).tolist())),
               "rho_eff_with_sig_int": round(float(-p2[:3].sum() / FOURPIG), 3),
               "top_outliers": [(names[i], round(float(r[i]), 1)) for i in order]}
json.dump(out, open("s2b_out.json", "w"), indent=1)

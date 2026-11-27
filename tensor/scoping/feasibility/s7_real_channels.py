"""Step 6 (bonus): real-data PB-only vs all; outlier sensitivity; Fisher for PB-only."""
import numpy as np, json, warnings
warnings.filterwarnings("ignore")
from common import load_catalog, nhat, design_linear, wls, FOURPIG, PNAMES
from s2_truncation_bias import MODELS, acc, XSUN
cat = load_catalog("S47")
n = nhat(cat.GL.values, cat.GB.values); d = cat.DIST.values; s = cat.s.values; y = cat.a.values
AL = design_linear(n, d)
P = MODELS["MW2022 (MN3 h_z=0.3)"]
ym = np.einsum("ni,ni->n", n, acc(P, XSUN + d[:, None] * n) - acc(P, XSUN[None]))
out = {}
for lab, m in [("all47", np.ones(len(d), bool)), ("PB only", (cat.channel == "PB").values),
               ("PS only", (cat.channel == "PS").values),
               ("all minus 4 worst PS (J2017+0603,J0125-2327,J0645+5158,J1853+1303)",
                ~cat.NAME.isin(["J2017+0603", "J0125-2327", "J0645+5158", "J1853+1303"]).values)]:
    p, cov, chi2 = wls(AL[m], y[m], s[m]); sd = np.sqrt(np.diag(cov))
    g = np.array([1, 1, 1, 0, 0, 0.])
    chi2_mw = float(np.sum(((y[m] - ym[m]) / s[m]) ** 2))
    pm, _, _ = wls(AL[m], ym[m], s[m])
    out[lab] = {"n": int(m.sum()), "chi2/dof linear fit": round(chi2 / (m.sum() - 6), 2),
                "chi2/n vs MW2022 exact": round(chi2_mw / m.sum(), 2),
                "fit": dict(zip(PNAMES, np.round(p, 0).tolist())), "sigma": dict(zip(PNAMES, np.round(sd, 0).tolist())),
                "rho_eff": round(float(-p[:3].sum() / FOURPIG), 3), "sigma_rho": round(float(np.sqrt(g @ cov @ g) / FOURPIG), 3),
                "MW2022 same-fit": dict(zip(PNAMES, np.round(pm, 0).tolist())), "MW2022 rho_eff": round(float(-pm[:3].sum() / FOURPIG), 3)}
    print(lab, json.dumps(out[lab]))
json.dump(out, open("s7_out.json", "w"), indent=1)

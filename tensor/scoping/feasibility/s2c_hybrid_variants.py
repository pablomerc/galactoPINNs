"""Step 3c: hybrid variants for the in-plane block. Vertical: potential-consistent saturating slab
Phi_v = c1 h logcosh(z/h) + c3 x h logcosh(z/h) (+ c2 z^2/2 linear halo part); in-plane linear (Txx,Tyy,Txy)
optionally + full second-order (10 S_ijk) terms. Noise-free MW models, real S47 geometry/sigmas."""
import json, warnings
import numpy as np
from common import load_catalog, nhat, design_linear, design_quadratic, wls, FOURPIG, K
from s2_truncation_bias import MODELS, acc, hess_T, XSUN
warnings.filterwarnings("ignore")
cat = load_catalog("S47")
n = nhat(cat["GL"].values, cat["GB"].values); d, s = cat["DIST"].values, cat["s"].values
r = d[:, None] * n; x, z = r[:, 0], r[:, 2]
AL, AQ = design_linear(n, d), design_quadratic(n, d)
def oort(Txx, Tyy):
    Om = np.sqrt(max(-Tyy, 1e-9)); A = (Txx - Tyy) / (4 * Om); return Om, A, A - Om
def vert(h):
    # a = -grad Phi_v (relative to Sun; Phi_v gradient vanishes at r=0 except c2 term handled linearly)
    t, lc = np.tanh(z / h), h * np.log(np.cosh(z / h))
    col_c1 = -n[:, 2] * t                         # a_z = -c1 tanh
    col_c2 = -n[:, 2] * z                         # a_z = -c2 z
    col_c3 = -(n[:, 2] * x * t + n[:, 0] * lc)    # from c3 x h logcosh: a_z=-c3 x tanh, a_x=-c3 h logcosh
    return np.stack([col_c1, col_c2, col_c3], 1)
out = {}
for mname, P in MODELS.items():
    T = hess_T(P, XSUN)
    y = np.einsum("ni,ni->n", n, acc(P, XSUN + r) - acc(P, XSUN[None]))
    tru = np.array([T[0, 0], T[1, 1], T[0, 1]])
    res = {"true(Txx,Tyy,Txy)": np.round(tru, 0).tolist(), "true(Om,A,B)": np.round(oort(T[0, 0], T[1, 1]), 2).tolist()}
    for h in [0.3]:
        for lab, extra in [("inplane-lin + slab(c1,c2,c3)", None), ("inplane-lin + slab + 2nd-order(10)", AQ)]:
            A = np.hstack([AL[:, [0, 1, 3]], vert(h)] + ([extra] if extra is not None else []))
            p, cov, chi2 = wls(A, y, s); sd = np.sqrt(np.diag(cov))[:3]
            # dynamical Oort with propagated sigma via draws
            rng = np.random.default_rng(0); dr = rng.multivariate_normal(p[:2], cov[:2, :2], 4000)
            dr = dr[dr[:, 1] < 0]; der = np.array([oort(a, b) for a, b in dr])
            tzz = -(p[3] / h + p[4]) / K
            res[f"h={h} {lab}"] = {"fit": np.round(p[:3], 0).tolist(), "sigma": np.round(sd, 0).tolist(),
                                   "bias/sigma": np.round((p[:3] - tru) / sd, 2).tolist(),
                                   "Om,A,B": np.round(oort(p[0], p[1]), 2).tolist(),
                                   "sigma(Om,A,B) from draws": np.round(der.std(0), 2).tolist(),
                                   "Tzz(z=0) implied": round(tzz, 0), "Tzz true": round(T[2, 2], 0),
                                   "chi2_noisefree": round(chi2, 2), "npar": A.shape[1]}
    out[mname] = res
    print(f"## {mname}\n" + json.dumps(res))
json.dump(out, open("s2c_out.json", "w"), indent=1)

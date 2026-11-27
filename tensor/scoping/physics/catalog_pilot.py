"""Pilot at the REAL Donlon+2025 pulsar positions (read-only use of data/pulsars/data.csv):
(i) how big is the Taylor-truncation error d n^T T n vs exact a_los relative to the quoted sigma,
(ii) bias of a weighted least-squares linear-T fit (noise-free MWPotential2022 data),
(iii) Fisher (statistical) errors on the 6 T components and on derived rho, A, B."""
import csv, json
import numpy as np
import jax.numpy as jnp
from mwpot import acc, T_of, nhat, G, ACC_MMSYR

R0, ZSUN = 8.122, 0.0208
CSV = "/home/pablomer/orcd/pool/galactoPINNs/data/pulsars/data.csv"
rows = list(csv.reader(open(CSV)))
hdr, body = rows[0], rows[2:]
col = {h: i for i, h in enumerate(hdr)}


def fnum(r, k):
    s = r[col[k]].strip()
    return float(s) if s else np.nan


cat = []
for r in body:
    if not r or r[col["NAME"]].strip() in ("", "J0737-3039B"):
        continue
    pb, pbe, ps, pse = (fnum(r, k) for k in ("ALOS_PB", "ALOS_PB_ERR", "ALOS_PS", "ALOS_PS_ERR"))
    if np.isfinite(pb) and np.isfinite(pbe):
        y, s, src = pb, pbe, "PB"
    elif np.isfinite(ps) and np.isfinite(pse):
        y, s, src = ps, pse, "PS"
    else:
        continue
    cat.append(dict(name=r[col["NAME"]], l=fnum(r, "GL"), b=fnum(r, "GB"), d=fnum(r, "DIST"), y=y, s=s, src=src,
                    both=bool(np.isfinite(pb) and np.isfinite(ps))))
N = len(cat)
l = np.array([c["l"] for c in cat]); b = np.array([c["b"] for c in cat]); d = np.array([c["d"] for c in cat])
y = np.array([c["y"] for c in cat]); s = np.array([c["s"] for c in cat])
n = nhat(l, b); z = ZSUN + d * n[:, 2]
print(f"N = {N} pulsars ({sum(c['src']=='PB' for c in cat)} use ALOS_PB, {sum(c['src']=='PS' for c in cat)} ALOS_PS; {sum(c['both'] for c in cat)} have both)")
q = lambda v: np.percentile(v, [10, 50, 90])
print("d [kpc] 10/50/90%:", np.round(q(d), 3), " |z| [kpc]:", np.round(q(np.abs(z)), 3), " sigma [mm/s/yr]:", np.round(q(s), 3))
print(f"|z|<0.1: {np.sum(np.abs(z)<0.1)}, |z|<0.2: {np.sum(np.abs(z)<0.2)}, |z|<0.5: {np.sum(np.abs(z)<0.5)}")

x0 = np.array([-R0, 0.0, ZSUN]); a0 = np.array(acc(jnp.array(x0))); T0 = np.array(T_of(jnp.array(x0)))
exact = np.array([np.dot(n[i], np.array(acc(jnp.array(x0 + d[i] * n[i]))) - a0) for i in range(N)]) * ACC_MMSYR
lin = d * np.einsum("ni,ij,nj->n", n, T0, n) * ACC_MMSYR
pull = (lin - exact) / s
print(f"\nexact model a_los (mm/s/yr) 10/50/90%: {np.round(q(np.abs(exact)),3)} ; |lin-exact| : {np.round(q(np.abs(lin-exact)),3)}")
print(f"truncation pulls (lin-exact)/sigma: median |pull| = {np.median(np.abs(pull)):.3f}, max = {np.max(np.abs(pull)):.2f}, sum pull^2 = {np.sum(pull**2):.2f} (N={N})")
print(f"signal-to-noise: sum (exact/sigma)^2 = {np.sum((exact/s)**2):.1f};  data chi2 vs exact model = {np.sum(((y-exact)/s)**2):.1f}")

# linear model y_i = d_i n^T T n (in (km/s)^2/kpc), 6 params [xx, yy, zz, xy, xz, yz]
def design(n, d):
    return d[:, None] * np.stack([n[:, 0]**2, n[:, 1]**2, n[:, 2]**2, 2*n[:, 0]*n[:, 1], 2*n[:, 0]*n[:, 2], 2*n[:, 1]*n[:, 2]], 1)
names = ["Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"]
tvec = np.array([T0[0, 0], T0[1, 1], T0[2, 2], T0[0, 1], T0[0, 2], T0[1, 2]])
res = {}


def fit(mask, label, idx=list(range(6))):
    X = design(n[mask], d[mask])[:, idx]; w = 1 / (s[mask] / ACC_MMSYR) ** 2
    F = X.T @ (w[:, None] * X); C = np.linalg.inv(F)
    th_exact = C @ (X.T @ (w * exact[mask] / ACC_MMSYR))
    th_data = C @ (X.T @ (w * y[mask] / ACC_MMSYR))
    sig = np.sqrt(np.diag(C))
    print(f"\n[{label}] N={mask.sum()} params={[names[i] for i in idx]}  cond(F)={np.linalg.cond(F):.1e}")
    for k, i in enumerate(idx):
        print(f"  {names[i]}: truth T(0)={tvec[i]:9.1f}  fit-to-noiseless-exact={th_exact[k]:9.1f} (bias {th_exact[k]-tvec[i]:+8.1f})  sigma={sig[k]:8.1f}  fit-to-real-data={th_data[k]:9.1f}")
    out = dict(N=int(mask.sum()), params=[names[i] for i in idx], truth=tvec[idx].tolist(), fit_exact=th_exact.tolist(),
               sigma=sig.tolist(), fit_data=th_data.tolist(), condF=float(np.linalg.cond(F)))
    if set([0, 1, 2]).issubset(idx):
        # derived quantities by MC from the Fisher covariance around the noiseless fit
        rng = np.random.default_rng(0)
        S = rng.multivariate_normal(th_exact, C, 20000)
        k0, k1, k2 = idx.index(0), idx.index(1), idx.index(2)
        rho = -(S[:, k0] + S[:, k1] + S[:, k2]) / (4 * np.pi * G) / 1e9
        Om2 = -S[:, k1]; ok = Om2 > 0; Om = np.sqrt(Om2[ok])
        A = (S[ok, k0] - S[ok, k1]) / (4 * Om); B = A - Om
        Om_e = np.sqrt(-th_exact[k1]); A_e = (th_exact[k0] - th_exact[k1]) / (4 * Om_e); B_e = A_e - Om_e
        rho_e = -(th_exact[k0] + th_exact[k1] + th_exact[k2]) / (4 * np.pi * G) / 1e9
        print(f"  derived (noiseless point / MC 16-84%): rho={rho_e:.4f} [{np.percentile(rho,16):.3f},{np.percentile(rho,84):.3f}] Msun/pc3 (truth rho(z_sun)=0.1289)"
              f"; A={A_e:.2f} [{np.percentile(A,16):.1f},{np.percentile(A,84):.1f}]; B={B_e:.2f} [{np.percentile(B,16):.1f},{np.percentile(B,84):.1f}] (truth 14.73,-13.52); frac Om^2>0: {ok.mean():.3f}")
        out |= dict(rho_noiseless=rho_e, rho_16_84=[float(np.percentile(rho, 16)), float(np.percentile(rho, 84))],
                    A_noiseless=A_e, A_16_84=[float(np.percentile(A, 16)), float(np.percentile(A, 84))],
                    B_noiseless=B_e, B_16_84=[float(np.percentile(B, 16)), float(np.percentile(B, 84))])
    res[label] = out


allm = np.ones(N, bool)
fit(allm, "all, 6-param")
fit(allm, "all, diag-only (axisym+midplane-sym)", [0, 1, 2])
fit(np.abs(z) < 0.2, "|z|<0.2 kpc, diag-only", [0, 1, 2])
fit(d < 0.5, "d<0.5 kpc, diag-only", [0, 1, 2])
json.dump(dict(N=N, d_q=q(d).tolist(), absz_q=q(np.abs(z)).tolist(), sigma_q=q(s).tolist(),
               trunc_pull_median=float(np.median(np.abs(pull))), trunc_pull_max=float(np.max(np.abs(pull))),
               trunc_chi2=float(np.sum(pull ** 2)), snr2=float(np.sum((exact / s) ** 2)),
               data_chi2_vs_mw=float(np.sum(((y - exact) / s) ** 2)), fits=res),
          open("catalog_pilot_out.json", "w"), indent=1, default=float)

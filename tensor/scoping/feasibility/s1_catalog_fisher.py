"""Step 1+2: real-catalog summary and linear Fisher forecast for the 6-component tidal tensor."""
import json
import numpy as np
from common import (load_catalog, nhat, design_linear, wls, corr, fiducial_T, T_from_p, FOURPIG, K,
                    PNAMES, A_HT, B_HT, RHO_HT)

np.set_printoptions(precision=3, suppress=True, linewidth=140)
out = {}


def pct(x, q=(0, 10, 25, 50, 75, 90, 100)):
    return {f"p{qq}": round(float(np.percentile(x, qq)), 3) for qq in q}


def summarize(df, tag):
    d, l, b = df["DIST"].values, df["GL"].values, df["GB"].values
    z = d * np.abs(np.sin(np.radians(b)))
    R_inplane = d * np.cos(np.radians(b))
    lw = ((l + 180) % 360) - 180
    s = df["s"].values
    S = {
        "n": int(len(df)),
        "channels": {"PB": int((df.channel == "PB").sum()), "PS": int((df.channel == "PS").sum()),
                     "both_PB_PS": int((df.has_pb & df.has_ps).sum())},
        "d_kpc": pct(d), "abs_z_kpc": pct(z), "d_inplane_kpc": pct(R_inplane),
        "sigma_mmsyr": pct(s), "sigma_inv_mean_eff": round(float(1 / np.mean(1 / s)), 3),
        "abs_b_deg": pct(np.abs(b)),
        "frac_b_pos": round(float(np.mean(b > 0)), 3),
        "frac_absb_lt10": round(float(np.mean(np.abs(b) < 10)), 3),
        "frac_absb_gt45": round(float(np.mean(np.abs(b) > 45)), 3),
        "l_quadrants(Q1 0-90,Q2 90-180,Q3 180-270,Q4 270-360)":
            [int(np.sum((l % 360 >= q * 90) & (l % 360 < (q + 1) * 90))) for q in range(4)],
        "frac_d_lt_0.5": round(float(np.mean(d < 0.5)), 3), "frac_d_lt_1": round(float(np.mean(d < 1)), 3),
        "frac_absz_lt_0.3": round(float(np.mean(z < 0.3)), 3),
        "frac_sigma_d_over_d": pct(df["DIST_ERR"].values / d),
        "a_los_mmsyr": pct(df["a"].values),
        "median |a|/sigma": round(float(np.median(np.abs(df["a"].values) / s)), 2),
    }
    # PB vs PS consistency where both exist
    m = df.has_pb & df.has_ps
    if m.any():
        dd = (df.ALOS_PB - df.ALOS_PS) / np.sqrt(df.ALOS_PB_ERR ** 2 + df.ALOS_PS_ERR ** 2)
        S["PB_minus_PS_over_sigma(both)"] = [round(float(v), 2) for v in dd[m]]
        S["sigma_PB_vs_PS(both)"] = [(round(float(a), 3), round(float(c), 3))
                                     for a, c in zip(df.ALOS_PB_ERR[m], df.ALOS_PS_ERR[m])]
        S["sigma_comb_vs_repo(both)"] = [(round(float(a), 3), round(float(c), 3))
                                         for a, c in zip(df.s_comb[m], df.s[m])]
    out[f"catalog_{tag}"] = S
    print(f"\n=== catalog {tag} ===")
    print(json.dumps(S, indent=1))


def fisher_block(df, tag, sig_extra=0.0, sig_d=False, Tfid=None, sigcol="s", verbose=True):
    n = nhat(df["GL"].values, df["GB"].values)
    d = df["DIST"].values
    s = df[sigcol].values.copy()
    A = design_linear(n, d)
    s_tot2 = s ** 2 + sig_extra ** 2
    if sig_d:
        # distance error: a_model = K d n^T T n -> sigma = K sigma_d |n^T T n|
        q = np.einsum("ni,ij,nj->n", n, T_from_p(Tfid), n)
        s_tot2 = s_tot2 + (K * df["DIST_ERR"].values * q) ** 2
    s_tot = np.sqrt(s_tot2)
    F = A.T @ (A / s_tot2[:, None])
    cov = np.linalg.inv(F)
    sd = np.sqrt(np.diag(cov))
    gtr = np.array([1, 1, 1, 0, 0, 0.])
    s_tr = float(np.sqrt(gtr @ cov @ gtr))
    ev = np.linalg.eigvalsh(F)
    # also the whitened design condition number
    Aw = A / s_tot[:, None]
    sv = np.linalg.svd(Aw, compute_uv=False)
    w, V = np.linalg.eigh(cov)
    res = {"sigma_T_kmskpc2": dict(zip(PNAMES, [round(float(x), 1) for x in sd])),
           "sigma_trT": round(s_tr, 1), "sigma_rho_Msunpc3": round(s_tr / FOURPIG, 4),
           "cond_F": float(f"{ev.max() / ev.min():.3g}"), "cond_Aw": float(f"{sv.max() / sv.min():.3g}"),
           "worst_direction(unit vec in p-space)": dict(zip(PNAMES, [round(float(x), 2) for x in V[:, -1]])),
           "worst_direction_sigma": round(float(np.sqrt(w[-1])), 1),
           "best_direction(unit vec)": dict(zip(PNAMES, [round(float(x), 2) for x in V[:, 0]])),
           "best_direction_sigma": round(float(np.sqrt(w[0])), 1)}
    if verbose:
        print(f"\n--- Fisher 6-par [{tag}] sig_extra={sig_extra} sig_d={sig_d} ---")
        print(json.dumps(res, indent=1))
        print("corr:\n", corr(cov))
    return res, cov


def axisym_block(df, tag, Tfid, sig_extra=0.0, sig_d=False):
    n = nhat(df["GL"].values, df["GB"].values)
    d = df["DIST"].values
    A = design_linear(n, d)[:, :3]
    s2 = df["s"].values ** 2 + sig_extra ** 2
    if sig_d:
        q = np.einsum("ni,ij,nj->n", n, T_from_p(Tfid), n)
        s2 = s2 + (K * df["DIST_ERR"].values * q) ** 2
    F = A.T @ (A / s2[:, None])
    cov = np.linalg.inv(F)
    sd = np.sqrt(np.diag(cov))
    Txx, Tyy, Tzz = Tfid[:3]
    # derived: Om = sqrt(-Tyy), A = (Txx - Tyy)/(4 Om), B = A - Om
    Om = np.sqrt(-Tyy)
    J = np.zeros((3, 3))  # rows Om, A, B; cols Txx, Tyy, Tzz
    J[0] = [0, -1 / (2 * Om), 0]
    dA_dTxx = 1 / (4 * Om)
    dA_dTyy = -1 / (4 * Om) + (Txx - Tyy) / (4 * Om ** 2) * (1 / (2 * Om))
    J[1] = [dA_dTxx, dA_dTyy, 0]
    J[2] = J[1] - J[0]
    cd = J @ cov @ J.T
    gtr = np.array([1, 1, 1.])
    s_tr = float(np.sqrt(gtr @ cov @ gtr))
    res = {"sigma_Txx_Tyy_Tzz": [round(float(x), 1) for x in sd],
           "sigma_rho": round(s_tr / FOURPIG, 4),
           "corr": np.round(corr(cov), 2).tolist(),
           "derived_linear_sigma_Om_A_B_kmskpc": [round(float(x), 1) for x in np.sqrt(np.diag(cd))],
           "sigma_A_if_Omega_known(=sigma_Txx/4Om)": round(float(sd[0] / (4 * Om)), 1),
           "sigma(A^2-B^2)=sigma((Txx+Tyy)/2)": round(float(0.5 * np.sqrt(np.array([1, 1, 0]) @ cov @ np.array([1, 1, 0]))), 1),
           "sigma(2A*Om)=sigma((Txx-Tyy)/2)": round(float(0.5 * np.sqrt(np.array([1, -1, 0]) @ cov @ np.array([1, -1, 0]))), 1)}
    print(f"\n--- axisym 3-par [{tag}] sig_extra={sig_extra} sig_d={sig_d} ---")
    print(json.dumps(res, indent=1))
    return res


Tfid = fiducial_T()
print("fiducial T (A=%.1f, B=%.1f, rho=%.2f):" % (A_HT, B_HT, RHO_HT), dict(zip(PNAMES, np.round(Tfid, 1))))
print("Om=A-B=%.1f km/s/kpc; Om^2=%.0f; 4 pi G rho=%.0f (km/s/kpc)^2; K=%.5f mm/s/yr per (km/s/kpc)^2 kpc"
      % (A_HT - B_HT, (A_HT - B_HT) ** 2, FOURPIG * RHO_HT, K))
out["fiducial_T"] = dict(zip(PNAMES, [round(float(x), 1) for x in Tfid]))
# m12i-like fiducial (rho ~0.031 from density_truth_bubbles) for reference
out["fiducial_T_rho0.031"] = dict(zip(PNAMES, [round(float(x), 1) for x in fiducial_T(rho=0.031)]))

for samp in ["S47", "S52"]:
    df = load_catalog(samp)
    summarize(df, samp)
    out[f"fisher6_{samp}"] = {}
    for se in [0.0, 0.3, 1.0]:
        r, _ = fisher_block(df, samp, sig_extra=se, verbose=(se == 0.0))
        out[f"fisher6_{samp}"][f"sig_int={se}"] = r
        if se:
            print(f"[{samp}] sig_int={se}: sigma_T={r['sigma_T_kmskpc2']} sigma_rho={r['sigma_rho_Msunpc3']}")
    r, _ = fisher_block(df, samp, sig_d=True, Tfid=Tfid, verbose=False)
    out[f"fisher6_{samp}"]["with_sigma_d(fid T)"] = r
    print(f"[{samp}] +sigma_d: sigma_T={r['sigma_T_kmskpc2']} sigma_rho={r['sigma_rho_Msunpc3']}")
    if samp == "S52":
        r, _ = fisher_block(df, samp + "_combPBPS", sigcol="s_comb", verbose=False)
        out[f"fisher6_{samp}"]["inverse-variance PB+PS combo"] = r
        print(f"[{samp}] PB+PS combined sigmas: sigma_T={r['sigma_T_kmskpc2']} sigma_rho={r['sigma_rho_Msunpc3']}")
    out[f"axisym3_{samp}"] = {"sig_a": axisym_block(df, samp, Tfid),
                              "sig_a+sig_d": axisym_block(df, samp, Tfid, sig_d=True),
                              "sig_a+0.3int": axisym_block(df, samp, Tfid, sig_extra=0.3)}

# signal per pulsar under fiducial T vs sigma
df = load_catalog("S47")
n = nhat(df["GL"].values, df["GB"].values)
A = design_linear(n, df["DIST"].values)
sig = A @ Tfid
inpl = A[:, [0, 1, 3]] @ Tfid[[0, 1, 3]]
vert = A[:, 2] * Tfid[2]
print("\nS47 per-pulsar fiducial signal |a| (mm/s/yr):", pct(np.abs(sig)))
print("   in-plane part (Txx,Tyy,Txy):", pct(np.abs(inpl)), " vertical part:", pct(np.abs(vert)))
print("   total S/N of fiducial signal (sqrt sum (a/s)^2):", np.sqrt(np.sum((sig / df.s) ** 2)).round(1),
      " in-plane-only S/N:", np.sqrt(np.sum((inpl / df.s) ** 2)).round(1))
out["S47_signal"] = {"abs_total": pct(np.abs(sig)), "abs_inplane": pct(np.abs(inpl)), "abs_vertical": pct(np.abs(vert)),
                     "SN_total": float(np.sqrt(np.sum((sig / df.s) ** 2))),
                     "SN_inplane": float(np.sqrt(np.sum((inpl / df.s) ** 2)))}
json.dump(out, open("s1_out.json", "w"), indent=1, default=str)

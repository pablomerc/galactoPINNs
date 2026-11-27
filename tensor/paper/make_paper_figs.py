#!/usr/bin/env python
"""Paper figures + forecast table for the tidal-tensor section (no training; reads stage1/sweep/*.npz).

  fig 1  tidal_tensor_m12i.pdf      the m12i measurement at R = 2 kpc vs n: the six components of the top-hat
                                    sphere-averaged tensor <T>_2 and the tensor-route Oort constants (Omega, A, B),
                                    realistic noise (sigma x 1), chi-stop; same encoding as the realistic-noise figures
  fig 2  tidal_tensor_forecast.pdf  forecast for the Milky Way vs n at the catalog's per-pulsar noise (sigma x 1) and half
                                    of it (sigma x 1/2): (a) significance of the diagonal components (MW2022 values),
                                    (b) 2-sigma threshold of the off-diagonals against the FIRE 16-observer range,
                                    (c) 68% half-width of the Oort constants A, B against published values
  table  table_tidal_forecast.tex   the numbers behind fig 2 at n = 50 (today) and the n needed for detection
  numbers.json / numbers.md         every number quoted in the text

"Measurement" = the mean of the 10 networks trained on one catalog (ensemble); sigma = half-width of the central 68% of
those ensemble means over the 100 catalogs at each n. Variants: chi = aa_realistic_noise chi-stop (sigma x 1, n <= 2000),
chi1x = sigma x 1 at n = 3000 (stage 2), chi05 = sigma x 1/2 at every n (stage 2, exact paired twin), clean = noise-free.
Frame: the Sun's MW-like local frame (x to the GC, y along rotation, z = x cross y); (km/s/kpc)^2; Oort in km/s/kpc.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
TT = HERE.parent
SWEEP = TT / "stage1/sweep"
FIGS = HERE / "figs"
FIGS.mkdir(exist_ok=True)

C = 1.0 / 1.045937e-6                         # Myr^-2 -> (km/s/kpc)^2
FOURPIG = 4 * np.pi * 4.498502151469554e-12 * C * 1e9   # (km/s/kpc)^2 per Msun/pc^3
R_SUN = [0.25, 0.5, 1.0, 2.0, 4.0]
R0 = 8.1
NS = [50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]
NS3 = NS + [3000]
COMP = [("xx", 0, 0), ("yy", 1, 1), ("zz", 2, 2), ("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2)]
N_REAL, N_LIM, N_TICKS = 47, (37, 2600), (50, 100, 200, 500, 1000, 2000)

# paper style (= clean_data/common.py apply_style + palette)
PAL = ["#638ccc", "#c57c3c", "#ab62c0", "#72a555", "#ca5670"]
INK, GREY = "#1a1a1a", "#7f7f7f"
C_IND, C_ENS, C_CLEAN = PAL[0], PAL[1], PAL[3]
try:
    import scienceplots  # noqa: F401
    plt.style.use(["science", "no-latex"])
except Exception:  # noqa: BLE001
    pass
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "legend.frameon": False, "axes.grid": True,
                     "grid.color": "0.85", "grid.linewidth": 0.5})

# ---------------------------------------------------------------- inputs
t = np.load(TT / "stage1/truth/truth_tensor.npz")
F0 = t["obs_frames"][0]
loc = lambda T: np.einsum("ai,...ij,bj->...ab", F0, 0.5 * (T + np.swapaxes(T, -1, -2)), F0)  # noqa: E731
truth_T = {R: loc(t[f"T|sun|R{R:g}"]) for R in R_SUN}
a_obs_true = t["a|obs|pos"][0]
Om_c2_true = -(a_obs_true @ np.array([-1.0, 0, 0])) / R0 * C
fire_off = {R: np.abs(np.stack([t[f"Tloc|obs|R{R:g}"][:, i, j] for _, i, j in COMP[3:]], -1)) for R in (0.5, 1.0, 2.0)}

# MW2022 (gala MilkyWayPotential2022) top-hat <T>_R=2 at z_sun = 21 pc, scoping/physics/ball_average_out.json
_ba = json.load(open(TT / "scoping/physics/ball_average_out.json"))["z21_R2.0"]
_T = np.array(_ba["vol"])
MW_T2 = np.array([_T[i, j] for _, i, j in COMP])
MW_RHO2 = _ba["rho_mean"] / 1e9                                   # Msun/kpc^3 -> Msun/pc^3
# linear 6-parameter Fisher at the real 47 positions (scoping/feasibility/s1, primer/asym_data.py): sigma_T
_fs = json.load(open(TT / "primer/asym_summary.json"))["fisher_S47"]
FISHER = {xi: np.array([_fs[f"xi={xi}"][f"T{c}"] for c, _, _ in COMP]) for xi in ("0.0", "1.6")}
nfw = np.load(SWEEP / "nfw_alone.npz")
_mn = json.loads(str(nfw["meta"]))
NFW_T2 = loc(3.0 / 2.0 * nfw["sun_M"][0, 3].astype(float) / _mn["a_fac"] * C)


def oort_tensor(T):
    Om = np.sqrt(np.clip(-T[..., 1, 1], 1e-9, None))
    A = (T[..., 0, 0] - T[..., 1, 1]) / (4 * Om)
    return np.stack([Om, A, A - Om], -1)


def oort_direct_sph(T, Om_c2):
    Om = np.sqrt(Om_c2)
    A = (Om_c2 + T[..., 0, 0]) / (4 * Om)
    return np.stack([np.broadcast_to(Om, A.shape), A, A - Om], -1)


def load(var, n):
    files = sorted(SWEEP.glob(f"{var}_n{n:04d}_c*.npz"))
    if not files:
        return None
    zs = [np.load(f) for f in files]
    m = json.loads(str(zs[0]["meta"]))
    cat = lambda k: np.concatenate([z[k] for z in zs]).astype(np.float64)  # noqa: E731
    seeds = np.concatenate([z["seeds"] for z in zs])
    M = cat("sun_M")
    T = {R: loc(3.0 / R * M[:, i] / m["a_fac"] * C) for i, R in enumerate(R_SUN)}
    Om_c2 = -((cat("a_sun") / m["a_fac"]) @ np.array([-1.0, 0, 0])) / R0 * C
    cats = np.unique(seeds[:, 0])
    assert len(seeds) == 1000 and len(cats) == 100, (var, n, len(seeds))
    idx = [seeds[:, 0] == c for c in cats]
    ens = lambda x: np.stack([x[k].mean(0) for k in idx])  # noqa: E731
    out = {"n_models": len(seeds)}
    for R in R_SUN:
        Tm = T[R]
        comp = np.stack([Tm[:, i, j] for _, i, j in COMP], -1)
        Te = ens(Tm)
        out[R] = dict(comp=comp, comp_e=ens(comp), rho=-np.trace(Tm, axis1=1, axis2=2) / FOURPIG,
                      rho_e=-np.trace(Te, axis1=1, axis2=2) / FOURPIG,
                      oort=oort_tensor(Tm), oort_e=oort_tensor(Te),
                      dsph=oort_direct_sph(Tm, Om_c2), dsph_e=oort_direct_sph(Te, ens(Om_c2)))
    return out


def merged(var, n):
    """sigma x 1 lives in two runs: aa_realistic_noise (chi, n <= 2000) and stage 2 (chi1x, n = 3000)."""
    if var == "s1":
        return load("chi" if n <= 2000 else "chi1x", n)
    return load(var, n)


D = {}
for var, ns in (("s1", NS3), ("chi05", NS3), ("clean", NS)):
    for n in ns:
        d = merged(var, n)
        if d is not None:
            D[(var, n)] = d
print("loaded", sorted({k[0] for k in D}), "n per variant:", {v: sum(k[0] == v for k in D) for v in ("s1", "chi05", "clean")})

q = lambda x, p: np.percentile(x, p, axis=0)  # noqa: E731
hw68 = lambda x: 0.5 * (q(x, 84) - q(x, 16))  # noqa: E731
QS = (5, 25, 50, 75, 95)


def series(var, ns, get):
    xs, rows = [], []
    for n in ns:
        if (var, n) in D:
            xs.append(n)
            rows.append(get(D[(var, n)]))
    return np.array(xs, float), np.array(rows)


def band(ax, x, Q, color, fill=True, lw=1.4, outline=(50, 90)):
    """Q (len(x), 5) quantiles 5/25/50/75/95: shaded 50/90 (fill) or outlined (50 dotted, 90 dashed)."""
    if fill:
        ax.fill_between(x, Q[:, 0], Q[:, 4], color=color, alpha=0.15, lw=0)
        ax.fill_between(x, Q[:, 1], Q[:, 3], color=color, alpha=0.35, lw=0)
    else:
        for (lo, hi), ls, k in (((1, 3), ":", 50), ((0, 4), "--", 90)):
            if k in outline:
                ax.plot(x, Q[:, lo], color=color, lw=0.8, ls=ls)
                ax.plot(x, Q[:, hi], color=color, lw=0.8, ls=ls)
    ax.plot(x, Q[:, 2], color=color, lw=lw, zorder=5 if fill else 4,
            path_effects=[patheffects.withStroke(linewidth=lw + 1.6, foreground="white")])


def n_axis(ax, lim=N_LIM):
    ax.set_xscale("log")
    ax.set_xlim(*lim)
    ticks = N_TICKS if lim[1] < 3000 else (50, 100, 200, 500, 1000, 3000)
    ax.set_xticks([x for x in ticks if lim[0] <= x <= lim[1]])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def real_line(ax, text=False):
    ax.axvline(N_REAL, color=INK, ls=":", lw=0.8, zorder=1)
    if text:
        ax.text(N_REAL / 1.03, 0.04, "real catalog (47)", transform=ax.get_xaxis_transform(), rotation=90,
                ha="right", va="bottom", fontsize=6, color=INK)


def nfw_line(ax, nv, fmt="{:.0f}"):
    """NFW baseline alone: grey dashed line, or an edge note when off scale."""
    lo, hi = ax.get_ylim()
    if lo <= nv <= hi:
        ax.axhline(nv, color=GREY, ls="--", lw=1.0)
        ax.set_ylim(lo, hi)
    else:
        ax.annotate("NFW alone: " + fmt.format(nv), xy=(0.97, 0.03 if nv < lo else 0.97), xycoords="axes fraction",
                    ha="right", va="bottom" if nv < lo else "top", fontsize=6.5, color=GREY)


# ---------------------------------------------------------------- numbers
num = {"truth_R2": dict(zip([c for c, _, _ in COMP], np.round([truth_T[2.0][i, j] for _, i, j in COMP], 1).tolist())),
       "truth_oort_tensor_R2": np.round(oort_tensor(truth_T[2.0]), 2).tolist(),
       "truth_oort_direct_R2": np.round(oort_direct_sph(truth_T[2.0], Om_c2_true), 2).tolist(),
       "truth_rho_R2": float(-np.trace(truth_T[2.0]) / FOURPIG),
       "mw2022_R2": dict(zip([c for c, _, _ in COMP], np.round(MW_T2, 1).tolist())),
       "mw2022_oort_tensor_R2": np.round(oort_tensor(_T), 2).tolist(), "mw2022_rho_R2": MW_RHO2,
       "fire16_R2_abs_offdiag": {k: np.round(f(fire_off[2.0], 0), 1).tolist() for k, f in
                                 (("median", np.median), ("p84", lambda x, a: np.percentile(x, 84, a)), ("max", np.max))},
       "fire16_R2_pooled": {"median": float(np.median(fire_off[2.0])), "p84": float(np.percentile(fire_off[2.0], 84)),
                            "max": float(fire_off[2.0].max())},
       "fisher_S47": {k: v.tolist() for k, v in FISHER.items()}, "runs": {}}
TRUTH6 = np.array([truth_T[2.0][i, j] for _, i, j in COMP])
TO_T = oort_tensor(truth_T[2.0])
TO_D = oort_direct_sph(truth_T[2.0], Om_c2_true)
for (var, n), d in sorted(D.items()):
    e = {}
    for R in (0.5, 1.0, 2.0):
        dr = d[R]
        tr = np.array([truth_T[R][i, j] for _, i, j in COMP])
        ce = dr["comp_e"]
        sd = ce.std(0, ddof=1)
        e[f"R{R:g}"] = {
            "T_ens_median": np.round(np.median(ce, 0), 1).tolist(),
            "T_ens_bias": np.round(np.median(ce, 0) - tr, 1).tolist(),
            "T_ens_hw68": np.round(hw68(ce), 1).tolist(),
            "T_ind_hw68": np.round(hw68(dr["comp"]), 1).tolist(),
            # stage-1 metric: right sign and |ensemble| > 2 x (std of ensembles over catalogs)
            "offdiag_detect_frac": np.round(np.mean((np.sign(ce[:, 3:]) == np.sign(tr[3:])) & (np.abs(ce[:, 3:]) > 2 * sd[3:]), 0), 2).tolist(),
            "rho_ens_rel_bias": float(np.median(dr["rho_e"]) / (-np.trace(truth_T[R]) / FOURPIG) - 1),
            "rho_ens_rel_hw68": float(hw68(dr["rho_e"]) / (-np.trace(truth_T[R]) / FOURPIG)),
        }
    d2 = d[2.0]
    e["oort_tensor_ens_median"] = np.round(np.median(d2["oort_e"], 0), 2).tolist()
    e["oort_tensor_ens_bias"] = np.round(np.median(d2["oort_e"], 0) - TO_T, 2).tolist()
    e["oort_tensor_ens_hw68"] = np.round(hw68(d2["oort_e"]), 2).tolist()
    e["oort_direct_ens_median"] = np.round(np.median(d2["dsph_e"], 0), 2).tolist()
    e["oort_direct_ens_bias"] = np.round(np.median(d2["dsph_e"], 0) - TO_D, 2).tolist()
    e["oort_direct_ens_hw68"] = np.round(hw68(d2["dsph_e"]), 2).tolist()
    num["runs"][f"{var}|n={n}"] = e


def need_n(var, k, target, kind="T"):
    """smallest n at which the ensemble sigma (68% half-width) of quantity k reaches `target`; log-log interpolation on the
    grid, else a power-law extrapolation of the n >= 500 points (returned as (n, extrapolated))."""
    xs, s = series(var, NS3, lambda d: hw68(d[2.0]["comp_e"])[k] if kind == "T" else hw68(d[2.0][kind])[k])
    below = np.flatnonzero(s <= target)
    if len(below):
        i = below[0]
        if i == 0:
            return float(xs[0]), False
        f = (np.log(target) - np.log(s[i - 1])) / (np.log(s[i]) - np.log(s[i - 1]))
        return float(np.exp(np.log(xs[i - 1]) + f * (np.log(xs[i]) - np.log(xs[i - 1])))), False
    m = xs >= 500
    slope, icpt = np.polyfit(np.log(xs[m]), np.log(s[m]), 1)
    return float(np.exp((np.log(target) - icpt) / slope)), True


num["need_n"] = {}
for var in ("s1", "chi05"):
    for k, (c, _, _) in enumerate(COMP):
        sig_tgt = abs(MW_T2[k]) / 2 if k < 3 else num["fire16_R2_pooled"]["median"] / 2
        nn, ex = need_n(var, k, sig_tgt)
        num["need_n"][f"{var}|T{c}|2sigma"] = {"n": round(nn), "extrapolated": ex, "sigma_target": round(sig_tgt, 1)}
    for k, nm in ((1, "A"), (2, "B")):
        for lab, tgt in (("D24", 2.6), ("Gaia", 0.5)):
            for kind, suf in (("oort_e", ""), ("dsph_e", "direct")):
                nn, ex = need_n(var, k, tgt, kind=kind)
                num["need_n"][f"{var}|{nm}{suf}|{lab}"] = {"n": round(nn), "extrapolated": ex, "sigma_target": tgt}
    # slope of sigma(n) for the off-diagonals, n >= 500
    xs, s = series(var, NS3, lambda d: hw68(d[2.0]["comp_e"]))
    m = xs >= 500
    num[f"sigma_slope_offdiag_{var}"] = [round(float(np.polyfit(np.log(xs[m]), np.log(s[m, k]), 1)[0]), 2) for k in (3, 4, 5)]
json.dump(num, open(HERE / "numbers.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- fig 1: the m12i measurement
fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.4), sharex=True, constrained_layout=True)
LAB_T = {c: f"$\\langle T_{{{c}}}\\rangle_2$" for c, _, _ in COMP}
for j, ax in enumerate(axs[:2].flat):
    name, a, b = COMP[j]
    x, Qi = series("s1", NS, lambda d: q(d[2.0]["comp"][:, j], QS))
    band(ax, x, Qi, C_IND, fill=True)
    x, Qe = series("s1", NS, lambda d: q(d[2.0]["comp_e"][:, j], QS))
    band(ax, x, Qe, C_ENS, fill=False)
    x, Qc = series("clean", NS, lambda d: q(d[2.0]["comp"][:, j], QS))
    ax.plot(x, Qc[:, 2], color=C_CLEAN, lw=1.1, zorder=6)
    ax.axhline(truth_T[2.0][a, b], color=INK, lw=0.9, zorder=7)
    nfw_line(ax, NFW_T2[a, b])
    ax.set_ylabel(LAB_T[name] + " [km$^2$ s$^{-2}$ kpc$^{-2}$]", fontsize=7.5)
    real_line(ax)
OL = [("$\\Omega$", 0), ("$A$", 1), ("$B$", 2)]
for (nm, k), ax in zip(OL, axs[2]):
    x, Qi = series("s1", NS, lambda d: q(d[2.0]["oort"][:, k], QS))
    band(ax, x, Qi, C_IND, fill=True)
    x, Qe = series("s1", NS, lambda d: q(d[2.0]["oort_e"][:, k], QS))
    band(ax, x, Qe, C_ENS, fill=False)
    x, Qc = series("clean", NS, lambda d: q(d[2.0]["oort"][:, k], QS))
    ax.plot(x, Qc[:, 2], color=C_CLEAN, lw=1.1, zorder=6)
    ax.axhline(TO_T[k], color=INK, lw=0.9, zorder=7)
    nfw_line(ax, oort_tensor(NFW_T2)[k], fmt="{:.1f}")
    ax.set_ylabel(f"{nm} [km s$^{{-1}}$ kpc$^{{-1}}$]", fontsize=7.5)
    ax.set_xlabel("pulsars $n$")
    real_line(ax)
for ax in axs.flat:
    n_axis(ax)
    ax.tick_params(labelsize=7)
H = [Line2D([], [], color=C_IND, lw=1.4, label="Noisy, $\\chi$-stop network (median)"),
     Patch(color=C_IND, alpha=0.35, lw=0, label="50% of networks"), Patch(color=C_IND, alpha=0.15, lw=0, label="90% of networks"),
     Line2D([], [], color=C_ENS, lw=1.4, label="10-member ensemble (median)"),
     Line2D([], [], color=C_ENS, lw=0.8, ls=":", label="50% of ensembles"),
     Line2D([], [], color=C_ENS, lw=0.8, ls="--", label="90% of ensembles"),
     Line2D([], [], color=C_CLEAN, lw=1.1, label="Noise-free twin (median)"),
     Line2D([], [], color=INK, lw=0.9, label="m12i truth"), Line2D([], [], color=GREY, ls="--", lw=1.0, label="NFW alone"),
     Line2D([], [], color=INK, ls=":", lw=0.8, label="real catalog (47)")]
fig.legend(handles=H, loc="outside upper center", ncol=4, fontsize=6.5)
fig.savefig(FIGS / "tidal_tensor_m12i.pdf", bbox_inches="tight")
fig.savefig(FIGS / "tidal_tensor_m12i.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- fig 2: forecast for the Milky Way
CC3 = [PAL[2], PAL[3], PAL[4]]
LIM3 = (37, 3900)
LS = {"s1": "-", "chi05": "--"}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), constrained_layout=True)
# (a) diagonal components: significance |MW2022| / sigma
ax = axs[0]
for k in range(3):
    for var in ("s1", "chi05"):
        x, s = series(var, NS3, lambda d: hw68(d[2.0]["comp_e"])[k])
        ax.plot(x, abs(MW_T2[k]) / s, color=CC3[k], ls=LS[var], lw=1.3)
    for xi, mk in (("0.0", "o"), ("1.6", "s")):
        ax.plot(N_REAL, abs(MW_T2[k]) / FISHER[xi][k], marker=mk, ms=3.5, color=CC3[k],
                mfc=CC3[k] if xi == "0.0" else "white", lw=0, zorder=6)
for lvl in (2, 3, 5):
    ax.axhline(lvl, color=GREY, ls=":", lw=0.7)
    ax.text(LIM3[1] / 1.08, lvl, f"{lvl}$\\sigma$", fontsize=6, color=GREY, ha="right", va="bottom")
ax.set_yscale("log")
ax.set_ylim(0.7, 80)
ax.set_yticks([1, 2, 5, 10, 20, 50])
ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel("significance $|\\langle T_{ii}\\rangle_2^{\\rm MW}|\\,/\\,\\sigma$", fontsize=7.5)
ax.set_title("(a) diagonal: detection", fontsize=8)
ax.legend(handles=[Line2D([], [], color=CC3[k], lw=1.3, label=LAB_T[COMP[k][0]]) for k in range(3)], fontsize=6.5,
          loc="upper left")
# (b) off-diagonal: 2 sigma threshold vs the FIRE range
ax = axs[1]
f2 = fire_off[2.0]
ax.axhspan(np.median(f2), f2.max(), color="0.88", lw=0, zorder=0)
ax.axhline(np.median(f2), color=GREY, lw=0.8)
ax.text(LIM3[0] * 1.08, np.median(f2) * 1.05, "FIRE median", fontsize=6, color=GREY, va="bottom")
ax.text(LIM3[0] * 1.08, f2.max() * 0.95, "FIRE max (16 observers)", fontsize=6, color=GREY, va="top")
for k in range(3, 6):
    for var in ("s1", "chi05"):
        x, s = series(var, NS3, lambda d: hw68(d[2.0]["comp_e"])[k])
        ax.plot(x, 2 * s, color=CC3[k - 3], ls=LS[var], lw=1.3)
    for xi, mk in (("0.0", "o"), ("1.6", "s")):
        ax.plot(N_REAL, 2 * FISHER[xi][k], marker=mk, ms=3.5, color=CC3[k - 3], mfc=CC3[k - 3] if xi == "0.0" else "white",
                lw=0, zorder=6)
ax.set_yscale("log")
ax.set_ylim(8, 2000)
ax.set_yticks([10, 20, 50, 100, 200, 500, 1000])
ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel("$2\\sigma$ threshold [km$^2$ s$^{-2}$ kpc$^{-2}$]", fontsize=7.5)
ax.set_title("(b) off-diagonal: asymmetry", fontsize=8)
ax.legend(handles=[Line2D([], [], color=CC3[k - 3], lw=1.3, label=f"$|\\langle T_{{{COMP[k][0]}}}\\rangle_2|$") for k in range(3, 6)],
          fontsize=6.5, loc="upper right")
# (c) Oort constants: 68% half-width vs published precision
ax = axs[2]
for k, col in ((1, PAL[0]), (2, PAL[1])):
    for var in ("s1", "chi05"):
        x, s = series(var, NS3, lambda d: hw68(d[2.0]["oort_e"])[k])
        ax.plot(x, s, color=col, ls=LS[var], lw=1.3)
    x, s = series("s1", NS3, lambda d: hw68(d[2.0]["dsph_e"])[k])
    ax.plot(x, s, color=col, ls=(0, (1, 1.2)), lw=1.0)
for val, lab in ((4.7, "Bovy 2020 (dyn.)"), (2.6, "Donlon+24 ($A-B$ fixed)"), (0.5, "Gaia kinematic")):
    ax.axhline(val, color=GREY, ls="-.", lw=0.7)
    left = val < 1
    ax.text(LIM3[0] * 1.6 if left else LIM3[1] / 1.08, val * 1.04, lab, fontsize=5.8, color=GREY,
            ha="left" if left else "right", va="bottom")
ax.set_yscale("log")
ax.set_ylim(0.15, 9)
ax.set_yticks([0.2, 0.5, 1, 2, 5])
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel("$\\sigma$ [km s$^{-1}$ kpc$^{-1}$]", fontsize=7.5)
ax.set_title("(c) Oort constants", fontsize=8)
ax.legend(handles=[Line2D([], [], color=PAL[0], lw=1.3, label="$A$"), Line2D([], [], color=PAL[1], lw=1.3, label="$B$"),
                   Line2D([], [], color=INK, lw=1.0, ls=(0, (1, 1.2)), label="direct route, $\\sigma\\times1$")],
          fontsize=6, loc="upper center", ncol=3, handlelength=1.6, columnspacing=1.0)
for ax in axs:
    n_axis(ax, LIM3)
    real_line(ax)
    ax.set_xlabel("pulsars $n$")
    ax.tick_params(labelsize=7)
H = [Line2D([], [], color=INK, lw=1.3, ls="-", label="catalog noise ($\\sigma\\times1$)"),
     Line2D([], [], color=INK, lw=1.3, ls="--", label="half the noise ($\\sigma\\times\\frac{1}{2}$)"),
     Line2D([], [], color=INK, marker="o", ms=3.5, lw=0, label="linear fit at the real 47 positions"),
     Line2D([], [], color=INK, marker="s", ms=3.5, mfc="white", lw=0, label="same, with intrinsic scatter $\\xi=1.6$"),
     Line2D([], [], color=INK, ls=":", lw=0.8, label="real catalog (47)")]
fig.legend(handles=H, loc="outside upper center", ncol=5, fontsize=6.5)
fig.savefig(FIGS / "tidal_tensor_forecast.pdf", bbox_inches="tight")
fig.savefig(FIGS / "tidal_tensor_forecast.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- markdown + LaTeX table
r = num["runs"]
L = ["# Tidal tensor: paper numbers (auto-generated by make_paper_figs.py)", "",
     "Ensemble = mean of the 10 networks of one catalog; σ = 68% half-width over 100 catalogs; R = 2 kpc unless noted.", "",
     f"- m12i truth ⟨T⟩_2: {num['truth_R2']}; Oort (tensor) {num['truth_oort_tensor_R2']}, (direct) {num['truth_oort_direct_R2']}",
     f"- MW2022 ⟨T⟩_2: {num['mw2022_R2']}; Oort (tensor) {num['mw2022_oort_tensor_R2']}; ρ̄_2 = {MW_RHO2:.4f}",
     f"- FIRE 16 observers |T_off| at R = 2: {num['fire16_R2_abs_offdiag']}; pooled {num['fire16_R2_pooled']}",
     f"- Fisher S47 σ_T (ξ = 0 / 1.6): {num['fisher_S47']}",
     f"- σ(n) slope of off-diagonals, n ≥ 500: σ×1 {num['sigma_slope_offdiag_s1']}, σ×½ {num['sigma_slope_offdiag_chi05']}", "",
     "| run | n | ens bias T (xx yy zz xy xz yz) | ens σ T | ρ̄ bias / σ | Oort tensor bias | Oort tensor σ | Oort direct bias | Oort direct σ | detect R=0.5 | R=1 | R=2 |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for var in ("s1", "chi05", "clean"):
    for n in (50, 200, 500, 1000, 2000, 3000):
        e = r.get(f"{var}|n={n}")
        if not e:
            continue
        e2 = e["R2"]
        L.append(f"| {var} | {n} | {' '.join(f'{v:+.0f}' for v in e2['T_ens_bias'])} | {' '.join(f'{v:.0f}' for v in e2['T_ens_hw68'])} | "
                 f"{100 * e2['rho_ens_rel_bias']:+.1f}% / {100 * e2['rho_ens_rel_hw68']:.1f}% | "
                 f"{' '.join(f'{v:+.2f}' for v in e['oort_tensor_ens_bias'])} | {' '.join(f'{v:.2f}' for v in e['oort_tensor_ens_hw68'])} | "
                 f"{' '.join(f'{v:+.2f}' for v in e['oort_direct_ens_bias'][1:])} | {' '.join(f'{v:.2f}' for v in e['oort_direct_ens_hw68'][1:])} | "
                 + " | ".join(" / ".join(f"{v:.2f}" for v in e[f"R{R}"]["offdiag_detect_frac"]) for R in ("0.5", "1", "2")) + " |")
L += ["", "## n needed (σ reaches the target; 'extrap' = power-law beyond n = 3000)", ""]
for k, v in num["need_n"].items():
    L.append(f"- {k}: n ≈ {v['n']}{' (extrap)' if v['extrapolated'] else ''} (σ target {v['sigma_target']})")
(HERE / "numbers.md").write_text("\n".join(L) + "\n")


def fmt_n(key):
    v = num["need_n"][key]
    nn = v["n"]
    if nn <= 50:
        return "$\\le 50$"
    if nn < 1e5:
        s = f"{round(nn, -2) if nn > 1000 else round(nn, -1):,.0f}".replace(",", "{,}")
    else:
        e = int(np.floor(np.log10(nn)))
        s = f"$\\sim{nn / 10 ** e:.0f}\\times10^{{{e}}}$"
    return s + ("$^\\dagger$" if v["extrapolated"] else "")


rows = []
s1, s05 = r["s1|n=50"], r["chi05|n=50"]
m = lambda v, f="{:+.0f}": "$" + f.format(v) + "$"  # noqa: E731  (math mode: proper minus sign)
for k, (c, _, _) in enumerate(COMP):
    ref = m(MW_T2[k], "{:.0f}") if k < 3 else f"{num['fire16_R2_pooled']['median']:.0f} ({num['fire16_R2_pooled']['max']:.0f})"
    rows.append(f"$\\langle T_{{{c}}}\\rangle_2$ & {m(TRUTH6[k], '{:.0f}')} & {ref} & {m(s1['R2']['T_ens_bias'][k])} & "
                f"{s1['R2']['T_ens_hw68'][k]:.0f} & {s05['R2']['T_ens_hw68'][k]:.0f} & {FISHER['0.0'][k]:.0f} / {FISHER['1.6'][k]:.0f} & "
                f"{fmt_n(f's1|T{c}|2sigma')} & {fmt_n(f'chi05|T{c}|2sigma')} \\\\")
for route, key, suf, tru in (("tensor", "oort_tensor", "", TO_T), ("direct", "oort_direct", "direct", TO_D)):
    for k, nm in ((1, "A"), (2, "B")):
        rows.append(f"${nm}$ ({route}) & {m(tru[k], '{:.1f}')} & {m(num['mw2022_oort_tensor_R2'][k], '{:.1f}')} & "
                    f"{m(s1[key + '_ens_bias'][k], '{:+.1f}')} & {s1[key + '_ens_hw68'][k]:.1f} & {s05[key + '_ens_hw68'][k]:.1f} & "
                    f"\\nodata & {fmt_n(f's1|{nm}{suf}|Gaia')} & {fmt_n(f'chi05|{nm}{suf}|Gaia')} \\\\")
tex = r"""%% generated by galactoPINNs/tensor/paper/make_paper_figs.py -- do not edit by hand
\begin{deluxetable*}{lcccccccc}
\tablecaption{Forecast for the sphere-averaged tidal tensor and the Oort constants within $2\kpc$ of the Sun. \label{tab:tidal-forecast}}
\tablehead{
\colhead{} & \colhead{m12i} & \colhead{MW} & \multicolumn{4}{c}{$n = 50$} & \multicolumn{2}{c}{$n$ needed} \\
\cline{4-7} \cline{8-9}
\colhead{Quantity} & \colhead{truth} & \colhead{reference} & \colhead{bias ($\sigma\times1$)} & \colhead{$\sigma$ ($\sigma\times1$)} & \colhead{$\sigma$ ($\sigma\times\frac{1}{2}$)} & \colhead{Fisher, S47} & \colhead{$\sigma\times1$} & \colhead{$\sigma\times\frac{1}{2}$}
}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Tensor components in $(\mathrm{km\,s^{-1}\,kpc^{-1}})^2$, Oort constants in $\mathrm{km\,s^{-1}\,kpc^{-1}}$, in a frame with $x$ toward the Galactic center, $y$ along the rotation and $z$ toward the north pole. Bias and $\sigma$ are the median error and the half-width of the central 68\% of the 10-member ensemble means over 100 \texttt{m12i} catalogs with realistic noise ($\sigma\times1$) or with every per-pulsar uncertainty halved ($\sigma\times\frac{1}{2}$). MW reference: the \texttt{MilkyWayPotential2022} sphere average for the diagonal components and the Oort constants; for the off-diagonal components, the median (maximum) $|T_{ij}|$ over 16 Sun-like observers in \texttt{m12i}. Fisher: statistical error of a linear tidal-tensor fit to the 47 real pulsars, without / with the intrinsic scatter $\xi = 1.6\,{\rm mm\,s^{-1}\,yr^{-1}}$. Last two columns: the $n$ at which $\sigma$ falls to half the MW reference (a $2\sigma$ detection; for the off-diagonals, of the FIRE median), or, for $A$ and $B$ (both routes), to the $0.5\,\mathrm{km\,s^{-1}\,kpc^{-1}}$ precision of the kinematic Oort constants from Gaia. In the mocks the direct route takes $\Omega_c$ from the network's acceleration at the observer, which the loss ties to its true value; in the Milky Way it would come from Gaia, whose $\pm1.0\,\mathrm{km\,s^{-1}\,kpc^{-1}}$ on $\Omega_0$ adds to $B$ (not to $A$). $^\dagger$ Extrapolated beyond $n = 3000$ as a power law in $n$ fitted to $n \ge 500$.}
\end{deluxetable*}
"""
(HERE / "table_tidal_forecast.tex").write_text(tex)
print("\n".join(L))

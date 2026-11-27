#!/usr/bin/env python
"""Stage 1C: m12i calibration of sphere-averaged tidal tensors, dynamical Oort constants and asymmetry terms.

Inputs: truth/truth_tensor.npz (build_truth.py) and sweep/*.npz (model_sweep.py).
Everything is in the Sun's right-handed MW-like local frame (x toward the GC, y along rotation, z = x cross y,
i.e. host (x, -y, -z)), components in (km/s/kpc)^2, Oort constants in km/s/kpc.

Estimators (identical for truth and models):
  <T>_R          top-hat sphere average (3/R)<a (x) n>, R = 0.25, 0.5, 1, 2, 4 kpc (symmetrised)
  tensor route   Omega = sqrt(-T_yy), A = (T_xx - T_yy)/(4 Omega), B = A - Omega   (assumes axisymmetry)
  direct route   v_c(R) = sqrt(-R a_R) on the fine rings (R = 7.6..8.6, z = 0) along the Sun line (phi = 180 +- 0.5 deg),
                 in the Sun wedge (+-10 deg) and on full rings; models use the observer-referenced field
                 a - a_model(x_sun) + a_sun (full rings are gauge-free). Omega = v_c/R at 8.1, dv_c/dR from a linear fit
                 over the 11 rings; A = (Omega - v_c')/2, B = -(Omega + v_c')/2
  direct, sphere Omega_c^2 = -a_R(x_sun)/R_sun from the (anchored) absolute field, A = (Omega_c^2 + T_xx)/(4 Omega_c),
                 B = A - Omega_c: the rotation-curve route v_c' = (Omega_c^2 - T_xx)/(2 Omega_c) evaluated with the
                 sphere-averaged T_xx, i.e. scale-matched to the tensor route (the ring version above probes +-0.5 kpc)
  axisym test    -T_yy - Omega_c^2 (= Phi_phiphi / R^2 for a local, absolute a_R)
Outputs: results/summary.json, results/summary.md, figs/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES, FIGS = HERE / "results", HERE / "figs"
RES.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
C = 1.0 / 1.045937e-6                         # Myr^-2 -> (km/s/kpc)^2
KMS = 977.79222                               # kpc/Myr -> km/s ; kpc/Myr^2 -> mm/s/yr
FOURPIG = 4 * np.pi * 4.498502151469554e-12 * C * 1e9
NS = [50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]
R_SUN = [0.25, 0.5, 1.0, 2.0, 4.0]
R0 = 8.1
COMP = [("xx", 0, 0), ("yy", 1, 1), ("zz", 2, 2), ("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2)]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COL = {"chi": "#2a78d6", "end": "#eb6834", "clean": "#1baf7a", "long": "#6250d6"}
LAB = {"chi": "noisy, χ-stop", "end": "noisy, epoch 2500", "clean": "noise-free", "long": "noise-free, 10k epochs"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})

# ---------------------------------------------------------------- truth
t = np.load(HERE / "truth/truth_tensor.npz")
F0 = t["obs_frames"][0]                                            # rows = local axes in host coords
loc = lambda T: np.einsum("ai,...ij,bj->...ab", F0, 0.5 * (T + np.swapaxes(T, -1, -2)), F0)  # noqa: E731
truth_T = {R: loc(t[f"T|sun|R{R:g}"]) for R in R_SUN}
ring_R, ring_phi = t["ring_R"], t["ring_phi"]
dphi = np.abs(np.angle(np.exp(1j * (ring_phi - np.pi))))
SEL = {"full": np.ones_like(dphi, bool), "wedge": dphi < np.radians(10), "line": dphi < np.radians(0.6)}
RHAT_MEAN = {k: np.array([np.cos(ring_phi[m]).mean(), np.sin(ring_phi[m]).mean(), 0.0]) for k, m in SEL.items()}
i_R0 = int(np.argmin(np.abs(ring_R - R0)))


def oort_tensor(T):
    Om = np.sqrt(np.clip(-T[..., 1, 1], 1e-9, None))
    A = (T[..., 0, 0] - T[..., 1, 1]) / (4 * Om)
    return np.stack([Om, A, A - Om], -1)


def oort_direct_sph(T, Om_c2):
    Om = np.sqrt(Om_c2)
    A = (Om_c2 + T[..., 0, 0]) / (4 * Om)
    return np.stack([np.broadcast_to(Om, A.shape), A, A - Om], -1)


def oort_direct(aR):
    """aR (..., 11) a_R in kpc/Myr^2 on the fine rings -> (..., 3) Omega, A, B in km/s/kpc."""
    vc = np.sqrt(np.clip(-ring_R * aR, 0, None)) * KMS
    slope = np.polyfit(ring_R, np.moveaxis(vc, -1, 0).reshape(len(ring_R), -1), 1)[0].reshape(vc.shape[:-1])
    Om = vc[..., i_R0] / ring_R[i_R0]
    return np.stack([Om, 0.5 * (Om - slope), -0.5 * (Om + slope)], -1)


def ring_aR_truth(key):
    a = t[key]                                                     # (11, 360, 3)
    rh = np.stack([np.cos(ring_phi), np.sin(ring_phi)], -1)
    aR = np.sum(a[..., :2] * rh[None], -1)
    return {k: aR[:, m].mean(-1) for k, m in SEL.items()}


tr_ring = {z: ring_aR_truth(f"a|rings|z{z:g}") for z in (0.0, -0.25)}
a_obs_true = t["a|obs|pos"][0]                                     # kpc/Myr^2 (frame-corrected) at the Sun
Om_c2_true = -(a_obs_true @ np.array([-1.0, 0, 0])) / R0 * C       # -a_R / R ; R_hat at the Sun = (-1, 0, 0)
truth = {
    "T": {f"R{R:g}": np.round(truth_T[R], 1).tolist() for R in R_SUN},
    "rho_gauss": {f"R{R:g}": float(-np.trace(truth_T[R]) / FOURPIG) for R in R_SUN},
    "oort_tensor": {f"R{R:g}": np.round(oort_tensor(truth_T[R]), 2).tolist() for R in R_SUN},
    "oort_direct_z0": {k: np.round(oort_direct(v), 2).tolist() for k, v in tr_ring[0.0].items()},
    "oort_direct_z-0.25": {k: np.round(oort_direct(v), 2).tolist() for k, v in tr_ring[-0.25].items()},
    "oort_direct_sph": {f"R{R:g}": np.round(oort_direct_sph(truth_T[R], Om_c2_true), 2).tolist() for R in R_SUN},
    "axisym_test": {f"R{R:g}": float(-truth_T[R][1, 1] - Om_c2_true) for R in R_SUN},
    "Omega_c_from_a_sun": float(np.sqrt(Om_c2_true)),
}
obs_off = {R: np.stack([t[f"Tloc|obs|R{R:g}"][:, i, j] for _, i, j in COMP[3:]], -1) for R in (0.5, 1.0, 2.0)}
truth["fire_16_observers_abs_offdiag"] = {
    f"R{R:g}": dict(median=np.round(np.median(np.abs(v), 0), 1).tolist(), p84=np.round(np.percentile(np.abs(v), 84, 0), 1).tolist(),
                    max=np.round(np.abs(v).max(0), 1).tolist()) for R, v in obs_off.items()}
az = t["a|vline|pts"][:, 2]
zl = t["z_line"]


def zero_cross(z, f):
    i = np.flatnonzero(np.diff(np.sign(f)) != 0)
    return float(z[i[0]] - f[i[0]] * (z[i[0] + 1] - z[i[0]]) / (f[i[0] + 1] - f[i[0]])) if len(i) else np.nan


truth["force_midplane_z"] = zero_cross(zl, az)


# ---------------------------------------------------------------- models
def load_variant(var, n):
    files = sorted((HERE / "sweep").glob(f"{var}_n{n:04d}_c*.npz"))
    if not files:
        return None
    zs = [np.load(f) for f in files]
    m = json.loads(str(zs[0]["meta"]))
    af, xf = m["a_fac"], m["x_fac"]
    a_obs_s = np.asarray(m["a_obs"])
    cat = lambda k: np.concatenate([z[k] for z in zs]).astype(np.float64)  # noqa: E731
    seeds = np.concatenate([z["seeds"] for z in zs])
    M = cat("sun_M")                                                       # (N, 5, 3, 3)
    T = {R: loc(3.0 / R * M[:, i] / af * C) for i, R in enumerate(R_SUN)}
    Tpt = loc(-cat("H0") * xf / af * C)
    a_sun = cat("a_sun")                                                   # scaled
    ringR = cat("ringR")                                                   # (N, 2, 11, 3) scaled: full, wedge, line
    d_anchor = (a_sun - a_obs_s[None]) / af                               # model - true anchor, kpc/Myr^2
    aR = {}
    for iz, z in enumerate((0.0, -0.25)):
        for j, k in enumerate(("full", "wedge", "line")):
            aR[(z, k)] = ringR[:, iz, :, j] / af - (d_anchor @ RHAT_MEAN[k])[:, None]
    av = cat("av") / af - d_anchor[:, None, :]                             # observer-referenced a on the line
    Om_c2 = -((a_sun / af) @ np.array([-1.0, 0, 0])) / R0 * C
    return dict(T=T, Tpt=Tpt, aR=aR, av=av, Om_c2=Om_c2, seeds=seeds, n_models=len(seeds),
                e_chi=cat("e_chi") if var == "chi" else None)


def ens_mean(x, seeds):
    cats = np.unique(seeds[:, 0])
    return np.stack([x[seeds[:, 0] == c].mean(0) for c in cats])


def stat(x, tru):
    q = np.percentile(x, [16, 50, 84], axis=0)
    return dict(median=q[1], p16=q[0], p84=q[2], bias=q[1] - tru, mae=np.median(np.abs(x - tru), 0))


summary = {"truth": truth, "models": {}}
store = {}
for var in ("clean", "chi", "end", "long"):
    for n in NS:
        d = load_variant(var, n)
        if d is None:
            continue
        store[(var, n)] = d
        out = {"n_models": d["n_models"]}
        for R in R_SUN:
            T, tru = d["T"][R], truth_T[R]
            comps = np.stack([T[:, i, j] for _, i, j in COMP], -1)
            tcomp = np.array([tru[i, j] for _, i, j in COMP])
            s = stat(comps, tcomp)
            ens = ens_mean(comps, d["seeds"])
            rho = -np.trace(T, axis1=1, axis2=2) / FOURPIG
            rho_t = -np.trace(tru) / FOURPIG
            oo, oo_t = oort_tensor(T), oort_tensor(tru)
            so = stat(oo, oo_t)
            ds = stat(oort_direct_sph(T, d["Om_c2"]), oort_direct_sph(tru, Om_c2_true))
            out[f"R{R:g}"] = {
                "T_median": np.round(s["median"], 1).tolist(), "T_bias": np.round(s["bias"], 1).tolist(),
                "T_p16": np.round(s["p16"], 1).tolist(), "T_p84": np.round(s["p84"], 1).tolist(),
                "T_mae": np.round(s["mae"], 1).tolist(),
                "T_catalog_scatter": np.round(ens.std(0, ddof=1), 1).tolist(),
                "offdiag_snr": np.round(np.abs(tcomp[3:]) / ens.std(0, ddof=1)[3:], 2).tolist(),
                # honest detection metrics (include the PINN's shrinkage): per-catalog 10-member ensembles
                "offdiag_ens_median": np.round(np.median(ens[:, 3:], 0), 1).tolist(),
                "offdiag_recovered_over_scatter": np.round(np.abs(np.median(ens[:, 3:], 0)) / ens.std(0, ddof=1)[3:], 2).tolist(),
                "offdiag_detect_frac": np.round(np.mean((np.sign(ens[:, 3:]) == np.sign(tcomp[3:]))
                                                        & (np.abs(ens[:, 3:]) > 2 * ens.std(0, ddof=1)[3:]), 0), 2).tolist(),
                "rho_rel_bias": float(np.median(rho) / rho_t - 1), "rho_rel_p16_p84": np.round(
                    np.percentile(rho, [16, 84]) / rho_t - 1, 3).tolist(),
                "oort_tensor_median": np.round(so["median"], 2).tolist(), "oort_tensor_bias": np.round(so["bias"], 2).tolist(),
                "oort_tensor_p16": np.round(so["p16"], 2).tolist(), "oort_tensor_p84": np.round(so["p84"], 2).tolist(),
                "oort_direct_sph_median": np.round(ds["median"], 2).tolist(), "oort_direct_sph_bias": np.round(ds["bias"], 2).tolist(),
                "oort_direct_sph_p16": np.round(ds["p16"], 2).tolist(), "oort_direct_sph_p84": np.round(ds["p84"], 2).tolist(),
                "axisym_test_median": float(np.median(-T[:, 1, 1] - d["Om_c2"])),
                "axisym_test_p16_p84": np.round(np.percentile(-T[:, 1, 1] - d["Om_c2"], [16, 84]), 1).tolist(),
            }
        for (z, k), aRv in d["aR"].items():
            od = oort_direct(aRv)
            od_t = oort_direct(tr_ring[z][k])
            so = stat(od, od_t)
            out[f"direct_z{z:g}_{k}"] = {"median": np.round(so["median"], 2).tolist(), "bias": np.round(so["bias"], 2).tolist(),
                                         "p16": np.round(so["p16"], 2).tolist(), "p84": np.round(so["p84"], 2).tolist()}
        out["force_midplane_z_median"] = float(np.nanmedian([zero_cross(zl, a[:, 2]) for a in d["av"]]))
        tp = np.stack([d["Tpt"][:, i, j] for _, i, j in COMP], -1)
        out["T_point_median"] = np.round(np.median(tp, 0), 1).tolist()
        out["T_point_p16_p84"] = np.round(np.percentile(tp, [16, 84], 0), 1).tolist()
        summary["models"][f"{var}|n={n}"] = out
nfw = np.load(HERE / "sweep/nfw_alone.npz")
mn = json.loads(str(nfw["meta"]))
summary["nfw_alone"] = {f"R{R:g}": np.round(loc(3.0 / R * nfw["sun_M"][0, i].astype(float) / mn["a_fac"] * C), 1).tolist()
                        for i, R in enumerate(R_SUN)}
json.dump(summary, open(RES / "summary.json", "w"), indent=1, default=float)


# ---------------------------------------------------------------- figures
def band(ax, var, R, j, absval=False):
    xs, med, lo, hi = [], [], [], []
    for n in NS:
        if (var, n) not in store:
            continue
        T = store[(var, n)]["T"][R]
        _, a, b = COMP[j]
        v = np.abs(T[:, a, b]) if absval else T[:, a, b]
        q = np.percentile(v, [16, 50, 84])
        xs.append(n); lo.append(q[0]); med.append(q[1]); hi.append(q[2])
    if xs:
        ax.fill_between(xs, lo, hi, color=COL[var], alpha=0.15, lw=0)
        ax.plot(xs, med, color=COL[var], lw=1.8, label=LAB[var])


for R in (1.0, 2.0):
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex=True)
    for j, ax in enumerate(axs.flat):
        name, a, b = COMP[j]
        for var in ("chi", "end", "clean"):
            band(ax, var, R, j)
        ax.axhline(truth_T[R][a, b], color=INK, ls=(0, (4, 2)), lw=1.1, label="m12i truth")
        ax.axhline(summary["nfw_alone"][f"R{R:g}"][a][b], color=MUTED, ls=":", lw=1.1, label="NFW baseline alone")
        ax.set_xscale("log")
        ax.set_title(f"T$_{{{name}}}$", fontsize=9)
        ax.grid(color=GRID, lw=0.5)
        if j >= 3:
            ax.set_xlabel("pulsars n")
    axs[0, 0].set_ylabel("(km s$^{-1}$ kpc$^{-1}$)$^2$")
    axs[1, 0].set_ylabel("(km s$^{-1}$ kpc$^{-1}$)$^2$")
    h, l_ = axs[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Top-hat sphere-averaged tidal tensor, R = {R:g} kpc (m12i, local MW-like frame)", y=0.995,
                 fontsize=9, color=INK)
    fig.legend(h, l_, loc="upper center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGS / f"tensor_vs_n_R{R:g}.png", dpi=200)
    plt.close(fig)

# Oort constants: tensor route (R = 1, 2) and direct route (Sun line, z = 0)
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8), sharex=True)
for k, (ax, nm) in enumerate(zip(axs, ("Ω", "A", "B"))):
    for var, ls in (("chi", "-"), ("clean", "--")):
        for route, col in (("R2", "#2a78d6"), ("dsR2", "#1baf7a"), ("direct_z0_line", "#eb6834")):
            xs, med, lo, hi = [], [], [], []
            for n in NS:
                key = f"{var}|n={n}"
                if key not in summary["models"]:
                    continue
                if route.startswith("direct"):
                    e = summary["models"][key][route]
                    med.append(e["median"][k]); lo.append(e["p16"][k]); hi.append(e["p84"][k])
                elif route == "dsR2":
                    e = summary["models"][key]["R2"]
                    med.append(e["oort_direct_sph_median"][k]); lo.append(e["oort_direct_sph_p16"][k])
                    hi.append(e["oort_direct_sph_p84"][k])
                else:
                    e = summary["models"][key][route]
                    med.append(e["oort_tensor_median"][k]); lo.append(e["oort_tensor_p16"][k]); hi.append(e["oort_tensor_p84"][k])
                xs.append(n)
            if var == "chi":
                ax.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0)
            lab = {"R2": "tensor route, ⟨T⟩$_{2}$", "dsR2": "direct route, ⟨T$_{xx}$⟩$_2$ + a$_⊙$",
                   "direct_z0_line": "direct, local rings ±0.5 kpc"}[route]
            ax.plot(xs, med, color=col, lw=1.6, ls=ls, label=f"{lab}, {LAB[var]}")
    ax.axhline(truth["oort_tensor"]["R2"][k], color="#2a78d6", lw=0.8, ls=(0, (1, 1.5)))
    ax.axhline(truth["oort_direct_sph"]["R2"][k], color="#1baf7a", lw=0.8, ls=(0, (1, 1.5)))
    ax.axhline(truth["oort_direct_z0"]["line"][k], color="#eb6834", lw=0.8, ls=(0, (1, 1.5)))
    ax.set_xscale("log")
    ax.set_title(f"{nm}  [km s$^{{-1}}$ kpc$^{{-1}}$]", fontsize=9)
    ax.set_xlabel("pulsars n")
    ax.grid(color=GRID, lw=0.5)
h, l_ = axs[0].get_legend_handles_labels()
fig.legend(h, l_, loc="upper center", ncol=3, fontsize=6.3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.78))
fig.savefig(FIGS / "oort_vs_n.png", dpi=200)
plt.close(fig)

# asymmetry: |off-diagonals| vs n against the FIRE 16-observer distribution
fig, axs = plt.subplots(3, 3, figsize=(7.4, 6.4), sharex=True)
for r, R in enumerate((0.5, 1.0, 2.0)):
    for c in range(3):
        ax = axs[r, c]
        j = 3 + c
        v = np.abs(obs_off[R][:, c])
        ax.axhspan(0, np.median(v), color="#c3c2b7", alpha=0.35, lw=0, label="FIRE: median |T| over 16 observers")
        ax.axhline(v.max(), color=MUTED, lw=0.9, ls="-.", label="FIRE: max over 16 observers")
        for var in ("chi", "clean"):
            xs, sc = [], []
            for n in NS:
                key = f"{var}|n={n}"
                if key in summary["models"]:
                    xs.append(n)
                    sc.append(summary["models"][key][f"R{R:g}"]["T_catalog_scatter"][j])
            ax.plot(xs, 2 * np.array(sc), color=COL[var], lw=1.8, label=f"2σ threshold, {LAB[var]}")
            rec = [abs(summary["models"][f"{var}|n={n}"][f"R{R:g}"]["offdiag_ens_median"][c]) for n in xs]
            ax.plot(xs, rec, color=COL[var], lw=1.0, ls=(0, (2, 1.5)), label=f"recovered |median|, {LAB[var]}")
        _, a, b = COMP[j]
        ax.axhline(abs(truth_T[R][a, b]), color=INK, ls=(0, (4, 2)), lw=1.1, label="this observer (truth)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"|T$_{{{COMP[j][0]}}}$|, R = {R:g} kpc", fontsize=9)
        ax.grid(color=GRID, lw=0.5, which="both")
        if r == 2:
            ax.set_xlabel("pulsars n")
for r in range(3):
    axs[r, 0].set_ylabel("(km s$^{-1}$ kpc$^{-1}$)$^2$")
h, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l_, loc="upper center", ncol=3, fontsize=6.3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(FIGS / "asym_detectability.png", dpi=200)
plt.close(fig)

# scale dependence: T(R) truth vs model medians
fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.4), sharex=True)
for j, ax in enumerate(axs.flat):
    name, a, b = COMP[j]
    ax.plot(R_SUN, [truth_T[R][a, b] for R in R_SUN], color=INK, lw=1.6, marker="o", ms=3, label="m12i truth")
    for var, n, ls in (("clean", 2000, "-"), ("chi", 2000, "-"), ("chi", 50, "--"), ("clean", 50, "--")):
        if (var, n) in store:
            ax.plot(R_SUN, [np.median(store[(var, n)]["T"][R][:, a, b]) for R in R_SUN], color=COL[var], lw=1.4,
                    ls=ls, label=f"{LAB[var]}, n={n}")
    ax.set_xscale("log")
    ax.set_title(f"T$_{{{name}}}$", fontsize=9)
    ax.grid(color=GRID, lw=0.5)
    if j >= 3:
        ax.set_xlabel("sphere radius R [kpc]")
h, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l_, loc="upper center", ncol=5, fontsize=6.6, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(FIGS / "scale_dependence.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- markdown summary
L = ["# Stage 1 results (auto-generated by analyze.py)", "",
     "Frame: Sun's MW-like local frame (x to GC, y along rotation, z = x × y). Units (km/s/kpc)², Oort in km/s/kpc.", "",
     "## Truth (m12i)", "", "| R | Txx | Tyy | Tzz | Txy | Txz | Tyz | ρ̄ Gauss | (Ω, A, B) tensor route |", "|---|---|---|---|---|---|---|---|---|"]
for R in R_SUN:
    T = truth_T[R]
    L.append(f"| {R:g} | " + " | ".join(f"{T[i, j]:.0f}" for _, i, j in COMP)
             + f" | {truth['rho_gauss'][f'R{R:g}']:.4f} | {', '.join(f'{v:.1f}' for v in truth['oort_tensor'][f'R{R:g}'])} |")
L += ["", f"- Direct route (z = 0): Sun line {truth['oort_direct_z0']['line']}, wedge {truth['oort_direct_z0']['wedge']}, "
      f"full ring {truth['oort_direct_z0']['full']}; Ω_c from a_sun = {truth['Omega_c_from_a_sun']:.2f}",
      f"- Axisymmetry test −T_yy − Ω_c² by R: " + ", ".join(f"{k}: {v:.0f}" for k, v in truth["axisym_test"].items()),
      f"- Force midplane on the Sun's vertical line: z = {truth['force_midplane_z']:.3f} kpc",
      "- FIRE context, |Txy, Txz, Tyz| over 16 Sun-like observers: " + "; ".join(
          f"{k}: median {v['median']}, max {v['max']}" for k, v in truth["fire_16_observers_abs_offdiag"].items()), ""]
for R in (1.0, 2.0):
    L += [f"## Models, R = {R:g} kpc: median bias [scatter across catalogs] per component", "",
          "| run | n | Txx | Tyy | Tzz | Txy | Txz | Tyz | ρ̄ bias | Ω, A, B bias (tensor) | off-diag S/N |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for var in ("clean", "chi", "end"):
        for n in (50, 200, 500, 2000):
            e = summary["models"].get(f"{var}|n={n}", {}).get(f"R{R:g}")
            if not e:
                continue
            cells = [f"{b:+.0f} [{s:.0f}]" for b, s in zip(e["T_bias"], e["T_catalog_scatter"])]
            L.append(f"| {var} | {n} | " + " | ".join(cells) + f" | {100 * e['rho_rel_bias']:+.1f}% | "
                     + ", ".join(f"{v:+.2f}" for v in e["oort_tensor_bias"]) + " | "
                     + " / ".join(f"{v:.1f}" for v in e["offdiag_snr"]) + " |")
    L.append("")
L += ["## Asymmetry detection (per-catalog 10-member ensembles; fraction of catalogs with the right sign at >2σ, "
      "and |median recovered| / scatter, which includes the shrinkage). Columns Txy / Txz / Tyz", "",
      "| run | n | R=0.5 detect | R=0.5 rec/σ | R=1 detect | R=1 rec/σ | R=2 detect | R=2 rec/σ |", "|---|---|---|---|---|---|---|---|"]
for var in ("clean", "chi", "end"):
    for n in (50, 200, 500, 1000, 2000):
        e = summary["models"].get(f"{var}|n={n}")
        if e:
            cells = []
            for R in ("R0.5", "R1", "R2"):
                cells += [" / ".join(f"{v:.2f}" for v in e[R]["offdiag_detect_frac"]),
                          " / ".join(f"{v:.1f}" for v in e[R]["offdiag_recovered_over_scatter"])]
            L.append(f"| {var} | {n} | " + " | ".join(cells) + " |")
L += ["", "Truth off-diagonals (Txy / Txz / Tyz): " + "; ".join(
      f"R={R:g}: {truth_T[R][0, 1]:.0f} / {truth_T[R][0, 2]:.0f} / {truth_T[R][1, 2]:.0f}" for R in (0.5, 1.0, 2.0)), ""]
L += ["## Oort constants at R = 2 kpc: median [16-84] for both acceleration routes (truth: tensor "
      f"{truth['oort_tensor']['R2']}, direct-sphere {truth['oort_direct_sph']['R2']})", "",
      "| run | n | tensor Ω | tensor A | tensor B | direct A | direct B | −T_yy − Ω_c² |", "|---|---|---|---|---|---|---|---|"]
for var in ("clean", "chi", "end"):
    for n in (50, 200, 500, 2000):
        e = summary["models"].get(f"{var}|n={n}", {}).get("R2")
        if e:
            tt = [f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in zip(e["oort_tensor_median"], e["oort_tensor_p16"], e["oort_tensor_p84"])]
            dd = [f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in zip(e["oort_direct_sph_median"], e["oort_direct_sph_p16"], e["oort_direct_sph_p84"])][1:]
            L.append(f"| {var} | {n} | " + " | ".join(tt + dd) + f" | {e['axisym_test_median']:.0f} {e['axisym_test_p16_p84']} |")
L += ["", f"Truth −T_yy − Ω_c² at R = 2: {truth['axisym_test']['R2']:.0f} (R = 1: {truth['axisym_test']['R1']:.0f}).", ""]
L += ["## Direct route on local rings (Sun line, z = 0; v_c slope over ±0.5 kpc, so it probes sub-kpc structure; Ω is the "
      "injected anchor): median bias [16-84 values]", "", "| run | n | Ω | A | B |", "|---|---|---|---|---|"]
for var in ("clean", "chi"):
    for n in (50, 200, 500, 2000):
        e = summary["models"].get(f"{var}|n={n}", {}).get("direct_z0_line")
        if e:
            L.append(f"| {var} | {n} | " + " | ".join(f"{b:+.2f} [{lo:.1f}, {hi:.1f}]" for b, lo, hi in
                                                    zip(e["bias"], e["p16"], e["p84"])) + " |")
(RES / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

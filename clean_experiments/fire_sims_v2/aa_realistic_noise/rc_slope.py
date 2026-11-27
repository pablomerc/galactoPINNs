#!/usr/bin/env python
"""Local rotation-curve slope dv_c/dR at R0 = 8.1 kpc from the realistic-noise chi-stop models, vs the FIRE truth
and vs the pulsar measurement of Donlon+2024 (arXiv 2401.15808): dv_c/dR = -(A+B) = -2 +- 5 km/s/kpc from 26 pulsars,
with A - B fixed by V0/R0, so sigma(slope) = 2 sigma(A).

Estimators, identical for truth and models. Each has its own truth: m12i's local curve has sub-kpc structure, so the
"slope at the Sun" depends on the scale it is taken over (-9.4 km/s/kpc over +-0.5 kpc, -1.1 over the 2-kpc sphere).
  ring2, ring1  linear least-squares slope of figs/noisy_rotation_curve_sun's curve (observer-referenced Sun-wedge
                v_c, 0.5-kpc rings, +-10 deg, z = 0) over |R - R0| <= 2 kpc (8 rings, 6.5-10) or 1 kpc (4 rings, 7.5-9)
  sph2, sph1    rotation-curve route on the top-hat Sun sphere of radius 2 / 1 kpc (tensor/stage1 'direct, sphere'):
                v_c' = (Omega_c^2 - <T_xx>_R) / (2 Omega_c) = Omega_c - 2A, Omega_c^2 = -a_R(x_sun)/R0. This is
                Donlon+2024's route (A - B = Omega_c fixed, A from the pulsars)
  fine          tensor/stage1 'direct' fine rings (R = 7.6-8.6 in 0.1 kpc, Sun wedge, z = 0): +-0.5 kpc
Also (tensor route only, no ring curves exist for it): the sigma x 1/2 timing arm (tensor/stage1 'chi05', same
catalogs, n = 50-3000), and the linear 6-parameter Fisher bound at the real 47 pulsars' positions and sigmas
(tensor/primer/asym_summary.json): sigma(slope) = sigma(T_xx) / (2 Omega_c).
Donlon+2024's own method on the same noisy catalogs (donlon_fit.py -> results/rc_slope/donlon.npz; run it first):
their 3-parameter '2alpha-beta' fit, slope = beta V/R0, with their Hessian error; also at n = 26 (subsamples of the
n = 50 catalogs). Compared per catalog with the PINN 10-member ensemble of the same catalog.
Spread: individual models = 1000 per n (100 catalogs x 10 members); ensembles = the 100 per-catalog 10-member means.
Members share one noisy catalog, so the member scatter under-covers (STATUS.md); both levels' spreads are across
catalogs. The tensor numbers are recomputed from tensor/stage1/sweep with analyze.py's estimators (gated below).
Outputs: results/rc_slope/summary.{json,md}, figs/rc_slope.{pdf,png}. CPU only, ~10 s (after donlon_fit.py).
Usage (repo root): .venv/bin/python clean_experiments/fire_sims_v2/aa_realistic_noise/rc_slope.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import plots as P  # noqa: E402

TENSOR = HERE.parents[2] / "tensor" / "stage1"
OUT = C.RESULTS / "rc_slope"
R0 = P.R_SUN
NS = list(C.N_GRID)
K = 10
WINDOWS = {"ring2": 2.0, "ring1": 1.0}
SPHERES = {"sph2": 2.0, "sph1": 1.0}
LABEL = {"ring2": r"curve fit, $R_0\pm2$ kpc", "ring1": r"curve fit, $R_0\pm1$ kpc",
         "sph2": "2-kpc sphere tensor", "sph1": "1-kpc sphere tensor", "fine": r"fine rings, $R_0\pm0.5$ kpc"}
D24 = dict(value=-2.0, sigma=5.0, n=26)          # Donlon+2024 (MW): dv_c/dR = -2 +- 5 km/s/kpc, 26 pulsars
NS_HALF = NS + [3000]                            # chi05 (sigma x 1/2) sweep grid
C_HALF = C.PAPER_PALETTE[2]                      # sigma x 1/2 timing (no epoch-2500 series in this figure)
C_D24 = C.PAPER_PALETTE[4]                       # Donlon+2024's fit on the mocks (no baryon series here)
NS_D24 = [26] + NS
N_TICKS = (26, 50, 100, 200, 500, 1000, 2000)
CT = 1.0 / 1.045937e-6                           # Myr^-2 -> (km/s/kpc)^2  (= tensor/stage1/analyze.py)
KMS = 977.79222


# ---------------------------------------------------------------- estimators
def ring_slope(R, vc, h):
    """(..., R) v_c [km/s] -> linear LSQ slope [km/s/kpc] over |R - R0| <= h (NaN if any ring in it is NaN)."""
    w = np.abs(R - R0) <= h
    x = R[w] - R[w].mean()
    return (vc[..., w] - np.nanmean(vc[..., w], -1, keepdims=True)) @ x / (x @ x)


def sph_slope(Txx, Om_c2):
    return (Om_c2 - Txx) / (2 * np.sqrt(Om_c2))


def stats(x, truth):
    x = x[np.isfinite(x)]
    p5, p16, p50, p84, p95 = np.percentile(x, [5, 16, 50, 84, 95])
    e = x - truth
    return dict(N=int(len(x)), median=p50, p16=p16, p84=p84, p5=p5, p95=p95, bias=p50 - truth,
                sig68=(p84 - p16) / 2, rmse=float(np.sqrt(np.mean(e**2))),
                frac_within_5=float(np.mean(np.abs(e) < 5)), frac_within_2=float(np.mean(np.abs(e) < 2)))


# ---------------------------------------------------------------- tensor sweep (= analyze.py's load_variant subset)
TT = np.load(TENSOR / "truth" / "truth_tensor.npz")
F0 = TT["obs_frames"][0]                                        # rows = the Sun's MW-like local axes in host coords
_loc = lambda T: np.einsum("ai,...ij,bj->...ab", F0, 0.5 * (T + np.swapaxes(T, -1, -2)), F0)  # noqa: E731
_fR, _fphi = TT["ring_R"], TT["ring_phi"]
_wedge = np.abs(np.angle(np.exp(1j * (_fphi - np.pi)))) < np.radians(10)
_rhat_w = np.array([np.cos(_fphi[_wedge]).mean(), np.sin(_fphi[_wedge]).mean(), 0.0])
_i0 = int(np.argmin(np.abs(_fR - R0)))
R_SPH = (0.25, 0.5, 1.0, 2.0, 4.0)                # sun_M's sphere order (model_sweep.py)
OMC2_TRUE = -(TT["a|obs|pos"][0] @ np.array([-1.0, 0, 0])) / R0 * CT


def fine_vc(aR):
    return np.sqrt(np.clip(-_fR * aR, 0, None)) * KMS


def fine_slope(aR):
    """(..., 11) a_R [kpc/Myr^2] on the fine rings -> slope [km/s/kpc] (analyze.oort_direct's v_c')."""
    return ring_slope(_fR, fine_vc(aR), np.inf)


def fine_truth():
    a = TT["a|rings|z0"]                                        # (11, 360, 3)
    aR = np.sum(a[..., :2] * np.stack([np.cos(_fphi), np.sin(_fphi)], -1)[None], -1)
    return float(fine_slope(aR[:, _wedge].mean(-1)))


def load_sweep(var, n):
    """Per model and per 10-member ensemble: sph1, sph2, fine slopes (+ Omega_c, A at R = 2 for the gate)."""
    files = sorted((TENSOR / "sweep").glob(f"{var}_n{n:04d}_c*.npz"))
    if not files:
        return None
    zs = [np.load(f) for f in files]
    m = json.loads(str(zs[0]["meta"]))
    af = m["a_fac"]
    cat = lambda k: np.concatenate([z[k] for z in zs]).astype(np.float64)  # noqa: E731
    seeds = np.concatenate([z["seeds"] for z in zs])
    M, a_sun = cat("sun_M"), cat("a_sun")
    Txx = {R: _loc(3.0 / R * M[:, i] / af * CT)[:, 0, 0] for i, R in enumerate(R_SPH) if R in SPHERES.values()}
    Om_c2 = -((a_sun / af) @ np.array([-1.0, 0, 0])) / R0 * CT
    d_anchor = (a_sun - np.asarray(m["a_obs"])[None]) / af
    aR = cat("ringR")[:, 0, :, 1] / af - (d_anchor @ _rhat_w)[:, None]   # z = 0, Sun wedge, observer-referenced
    cats = np.unique(seeds[:, 0])
    ens = lambda x: np.stack([x[seeds[:, 0] == c].mean(0) for c in cats])  # noqa: E731
    ind = {k: sph_slope(Txx[R], Om_c2) for k, R in SPHERES.items()}
    ind["fine"] = fine_slope(aR)
    en = {k: sph_slope(ens(Txx[R]), ens(Om_c2)) for k, R in SPHERES.items()}
    en["fine"] = fine_slope(ens(aR))
    Om = np.sqrt(Om_c2)
    Om_f = fine_vc(aR)[:, _i0] / _fR[_i0]
    gate = dict(A=(Om_c2 + Txx[2.0]) / (4 * Om), A_fine=0.5 * (Om_f - ind["fine"]))
    return dict(ind=ind, ens=en, gate=gate, n_models=len(seeds))


# ---------------------------------------------------------------- assemble
def compute():
    noisy = C.load_noisy(verbose=False)
    clean = C.load_clean(verbose=False)
    t = noisy["chi"]["truth"]
    R = t["ring_R"]
    truth = {k: float(ring_slope(R, t["vc_sun"], h)) for k, h in WINDOWS.items()}
    tT = {R_: _loc(TT[f"T|sun|R{R_:g}"])[0, 0] for R_ in SPHERES.values()}
    truth.update({k: float(sph_slope(tT[R_], OMC2_TRUE)) for k, R_ in SPHERES.items()})
    truth["fine"] = fine_truth()
    nfw = {k: float(ring_slope(R, noisy["chi"]["nfw_curves"]["vc_sun"], h)) for k, h in WINDOWS.items()}

    # gate: the tensor route reproduces tensor/stage1/results/summary.json (analyze.py) exactly
    ref = json.loads((TENSOR / "results" / "summary.json").read_text())
    tr = ref["truth"]
    gate = dict(truth_sph2=abs(truth["sph2"] + sum(tr["oort_direct_sph"]["R2"][1:])),
                truth_sph1=abs(truth["sph1"] + sum(tr["oort_direct_sph"]["R1"][1:])),
                truth_fine=abs(truth["fine"] + sum(tr["oort_direct_z0"]["wedge"][1:])))

    rows, curves = {}, {}
    for src in ("noisy", "clean"):
        for n in NS:
            res = noisy["chi"] if src == "noisy" else clean
            vc = res["curves"][n]["vc_sun"]
            if src == "clean":                          # only the twins of the noisy run's catalogs
                vc = vc[P._twin_rows(clean, n, P.twin_keys(noisy).query("n == @n").catalog.to_numpy())]
            ens = res["ens_curves"][n][K]["vc_sun"]
            sw = load_sweep("chi" if src == "noisy" else "clean", n)
            for lvl, arr, sl in (("ind", vc, sw["ind"]), ("ens", ens, sw["ens"])):
                vals = {k: ring_slope(R, arr, h) for k, h in WINDOWS.items()}
                vals.update(sl)
                for k, v in vals.items():
                    rows[(src, lvl, k, n)] = stats(v, truth[k])
                    curves[(src, lvl, k, n)] = v
            if src == "noisy":
                e = ref["models"][f"chi|n={n}"]["R2"]
                g = sw["gate"]
                gate[f"n{n}_A_median"] = abs(np.median(g["A"]) - e["oort_direct_sph_median"][1])
                gate[f"n{n}_A_p16"] = abs(np.percentile(g["A"], 16) - e["oort_direct_sph_p16"][1])
                fi = ref["models"][f"chi|n={n}"]["direct_z0_wedge"]
                gate[f"n{n}_fineA_median"] = abs(np.median(g["A_fine"]) - fi["median"][1])
    for n in NS_HALF:                                   # sigma x 1/2 timing: tensor route only
        sw = load_sweep("chi05", n)
        for lvl in ("ind", "ens"):
            for k in SPHERES:
                rows[("half", lvl, k, n)] = stats(sw[lvl][k], truth[k])
    fs = json.loads((TENSOR.parent / "primer" / "asym_summary.json").read_text())["fisher_S47"]
    fisher = {xi: fs[f"xi={xi}"]["Txx"] / (2 * np.sqrt(OMC2_TRUE)) for xi in ("0.0", "1.6")}
    fisher["n_pulsars"] = fs["n_pulsars"]

    dz = np.load(OUT / "donlon.npz")                    # donlon_fit.py
    assert np.isclose(float(dz["omega"]), np.sqrt(OMC2_TRUE), rtol=1e-5)   # float32 pool a_obs
    col = {c: i for i, c in enumerate(dz["cols"])}
    paired = {}
    for n in NS_D24:
        for src, key in (("d24", f"noisy_n{n}" if n != 26 else "n26_n26"), ("d24_0", f"nonoise_n{n}")):
            if key not in dz:
                continue
            f = dz[key]
            sl, sg = float(dz["omega"]) * f[:, col["beta"]], float(dz["omega"]) * f[:, col["sigma_beta"]]
            curves[(src, "cat", "d24", n)] = sl
            for k in ("ring2", "sph2"):
                r = stats(sl, truth[k])
                r.update(sig_formal=float(np.median(sg)), cover=float(np.mean(np.abs(sl - truth[k]) < sg)),
                         chi2_red=float(np.median(f[:, col["chi2_red"]])), at_edge=int(f[:, col["at_edge"]].sum()))
                rows[(src, "cat", k, n)] = r
                if src == "d24" and n != 26:            # same catalog, PINN ensemble of the same estimator's truth
                    pe = curves[("noisy", "ens", k, n)]
                    paired[(k, n)] = float(np.mean(np.abs(sl - truth[k]) < np.abs(pe - truth[k])))
    return truth, nfw, gate, rows, curves, fisher, paired


def n_needed(rows, src, lvl, k, col, target, ns=NS):
    """Smallest n at which `col` falls below target (log-log interpolation; NaN if never in the grid)."""
    y = np.array([rows[(src, lvl, k, n)][col] for n in ns])
    below = np.flatnonzero(y <= target)
    if not len(below):
        return np.nan
    i = below[0]
    if i == 0:
        return float(ns[0])
    x0, x1, y0, y1 = np.log(ns[i - 1]), np.log(ns[i]), np.log(y[i - 1]), np.log(y[i])
    return float(np.exp(x0 + (np.log(target) - y0) * (x1 - x0) / (y1 - y0)))


# ---------------------------------------------------------------- figure
def _n_axis(ax):
    P._n_axis(ax)
    ax.set_xticks(N_TICKS), ax.set_xticklabels(map(str, N_TICKS)), ax.minorticks_off()
    ax.set_xlim(20, 3400)


def _qs(arrs):
    return {f"q{p}": [np.nanpercentile(a, p) for a in arrs] for p in C.CC.QS}


def fig_rc_slope(truth, nfw, rows, curves, fisher):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.9), constrained_layout=True)
    (a, b), (d, c) = axs
    for ax, k, tag in ((a, "ring2", "a"), (b, "sph2", "b")):
        tv = truth[k]
        ax.axhspan(tv - D24["sigma"], tv + D24["sigma"], color="0.9", lw=0, zorder=0)
        for src, lvl, color, fill in (("noisy", "ind", C.C_IND, True), ("noisy", "ens", C.C_ENS, False)):
            C.band(ax, NS, _qs([curves[(src, lvl, k, n)] for n in NS]), color, fill=fill, outline=(90,))
        ax.plot(NS, [rows[("clean", "ind", k, n)]["median"] for n in NS], color=C.C_CLEAN, lw=1.1, zorder=6)
        ax.axhline(tv, color=C.INK, lw=1.0)
        if k in nfw:
            ax.axhline(nfw[k], color=C.REF_GREY, ls="--", lw=1.0)
        ax.set_title(f"({tag}) PINN, " + LABEL[k], fontsize=8, loc="left")

    tv = truth["sph2"]                                   # Donlon's route = the sphere route's truth
    d.axhspan(tv - D24["sigma"], tv + D24["sigma"], color="0.9", lw=0, zorder=0)
    C.band(d, NS_D24, _qs([curves[("d24", "cat", "d24", n)] for n in NS_D24]), C_D24, outline=(90,))
    d.plot(NS, [rows[("d24_0", "cat", "sph2", n)]["median"] for n in NS], color=C_D24, ls="--", lw=1.0, zorder=6)
    d.axhline(truth["sph2"], color=C.INK, lw=1.0)
    d.axhline(truth["ring2"], color=C.INK, lw=0.7, ls=":")
    d.set_title(r"(c) Donlon+2024's 2$\alpha$-$\beta$ fit, same catalogs", fontsize=8, loc="left")
    for ax in (a, b, d):
        _n_axis(ax)
        P._real_catalog(ax, text=ax is a)
        ax.set_ylim(-14, 16)
        ax.axvline(D24["n"], color=C.INK, ls=(0, (1, 3)), lw=0.6, zorder=1)
    for ax in (a, d):
        ax.set_ylabel(r"$dv_c/dR$ at $R_0$ [km s$^{-1}$ kpc$^{-1}$]")
    b.tick_params(labelleft=False)

    for src, k, color, ls, mk, mfc in (("noisy", "ring2", C.C_IND, "-", "o", None),
                                       ("noisy", "sph2", C.C_IND, "--", "s", None),
                                       ("half", "sph2", C_HALF, "--", "s", "white"),
                                       ("clean", "ring2", C.C_CLEAN, "-", None, None),
                                       ("clean", "sph2", C.C_CLEAN, "--", None, None)):
        ns = NS_HALF if src == "half" else NS
        c.plot(ns, [rows[(src, "ind", k, n)]["rmse"] for n in ns], color=color, ls=ls, lw=1.0, marker=mk, ms=2.8,
               mfc=mfc or color)
    c.plot(NS_D24, [rows[("d24", "cat", "sph2", n)]["rmse"] for n in NS_D24], color=C_D24, lw=1.2, marker="D", ms=2.8)
    c.plot(NS_D24, [rows[("d24", "cat", "sph2", n)]["sig_formal"] for n in NS_D24], color=C_D24, lw=1.0, ls=":",
           marker="D", ms=2.8, mfc="white")
    c.axhline(D24["sigma"], color=C.INK, lw=0.8, ls="-.")
    c.text(0.97, D24["sigma"] * 1.05, r"Donlon+2024: $\pm5$ (26 pulsars)", transform=c.get_yaxis_transform(),
           ha="right", va="bottom", fontsize=6)
    c.plot([P.N_REAL] * 2, [fisher["0.0"], fisher["1.6"]], color=C.INK, lw=0.6, zorder=6)
    c.plot([P.N_REAL], [fisher["0.0"]], "*", ms=6, color=C.INK, zorder=7)
    c.plot([P.N_REAL], [fisher["1.6"]], "*", ms=6, mfc="white", color=C.INK, zorder=7)
    c.set_yscale("log")
    c.set_ylim(0.18, 13)
    c.set_yticks([0.2, 0.5, 1, 2, 5, 10]), c.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10"])
    c.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    c.set_ylabel(r"rms error [km s$^{-1}$ kpc$^{-1}$]")
    _n_axis(c)
    c.axvline(D24["n"], color=C.INK, ls=(0, (1, 3)), lw=0.6, zorder=1)
    c.set_title("(d) Total error (PINN: individual models)", fontsize=8, loc="left")
    hs = [Line2D([], [], color=C.C_IND, lw=1.4, label=r"PINN, noisy $\chi$-stop (median)"),
          Patch(color=C.C_IND, alpha=0.35, lw=0, label="50% of PINN models"),
          Patch(color=C.C_IND, alpha=0.15, lw=0, label="90% of PINN models"),
          Line2D([], [], color=C.C_ENS, lw=1.4, label=f"PINN {K}-member ensemble (median, 90% dashed)"),
          Line2D([], [], color=C.C_CLEAN, lw=1.1, label="PINN noise-free twin (median)"),
          Line2D([], [], color=C_D24, lw=1.4, label=r"2$\alpha$-$\beta$ fit (median; 50/90% shaded)"),
          Line2D([], [], color=C_D24, lw=1.0, ls="--", label=r"2$\alpha$-$\beta$ fit, noise-free labels"),
          Line2D([], [], color=C.INK, lw=1.0, label="FIRE truth (same estimator; (c): sphere, dotted: curve)"),
          Patch(color="0.9", lw=0, label=r"truth $\pm5$ = Donlon+2024's 1$\sigma$"),
          Line2D([], [], color=C.REF_GREY, ls="--", lw=1.0, label="NFW alone"),
          Line2D([], [], color=C.INK, ls=(0, (1, 3)), lw=0.6, label="n = 26 (Donlon+2024), 47 (real catalog)"),
          Line2D([], [], color=C.INK, marker="o", ms=2.8, lw=1.0, label="(d) PINN curve fit"),
          Line2D([], [], color=C.INK, marker="s", ms=2.8, ls="--", lw=1.0, label="(d) PINN 2-kpc sphere"),
          Line2D([], [], color=C_HALF, marker="s", mfc="white", ms=2.8, ls="--", lw=1.0,
                 label=r"(d) PINN 2-kpc sphere, $\sigma\times\frac{1}{2}$"),
          Line2D([], [], color=C_D24, marker="D", ms=2.8, lw=1.2, label=r"(d) 2$\alpha$-$\beta$ fit: rms error"),
          Line2D([], [], color=C_D24, marker="D", mfc="white", ms=2.8, ls=":", lw=1.0,
                 label=r"(d) 2$\alpha$-$\beta$ fit: quoted $\sigma$ (median)"),
          Line2D([], [], color=C.INK, marker="*", ms=6, ls="none",
                 label=r"(d) linear-fit Fisher, real 47 ($\xi = 0$; open: 1.6)")]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, fontsize=6.0, frameon=False)
    return fig


# ---------------------------------------------------------------- tables
def md_table(rows, truth, src, lvl, keys, ns=(50, 75, 100, 200, 500, 1000, 2000)):
    L = ["| n | " + " | ".join(f"{LABEL[k]} (truth {truth[k]:+.1f})" for k in keys) + " |",
         "|---|" + "---|" * len(keys)]
    for n in ns:
        cells = []
        for k in keys:
            r = rows[(src, lvl, k, n)]
            cells.append(f"{r['median']:+.1f} [{r['p16']:+.1f}, {r['p84']:+.1f}]; σ {r['sig68']:.1f}, rms {r['rmse']:.1f}")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    return L


def main():
    truth, nfw, gate, rows, curves, fisher, paired = compute()
    bad = {k: v for k, v in gate.items() if not v <= 0.01}     # summary.json rounds to 0.01
    print("gate:", "PASS" if not bad else f"FAIL {bad}", f"(max |diff| {max(gate.values()):.3g})")
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ("ring2", "ring1", "sph2", "sph1", "fine")
    need = {f"{src}|{lvl}|{k}|{col}<{tg:g}": n_needed(rows, src, lvl, k, col, tg)
            for src in ("noisy", "clean") for lvl in ("ind", "ens") for k in keys
            for col in ("sig68", "rmse") for tg in (5.0, 2.0, 1.0)}
    need.update({f"half|{lvl}|{k}|{col}<{tg:g}": n_needed(rows, "half", lvl, k, col, tg, NS_HALF)
                 for lvl in ("ind", "ens") for k in SPHERES for col in ("sig68", "rmse") for tg in (5.0, 2.0, 1.0)})
    js = dict(truth=truth, nfw_alone=nfw, donlon2024=D24, fisher_S47_slope=fisher,
              d24_closer_than_pinn_ens={f"{k}|{n}": v for (k, n), v in paired.items()}, gate={k: float(v) for k, v in gate.items()},
              gate_pass=not bad, n_needed=need,
              rows={"|".join(map(str, k)): {a: float(b) for a, b in v.items()} for k, v in rows.items()})
    (OUT / "summary.json").write_text(json.dumps(js, indent=1))

    L = ["# Rotation-curve slope at the Sun (dv_c/dR at R0 = 8.1 kpc)", "",
         "Auto-generated by `rc_slope.py`. Units km/s/kpc. Cells: median [16th, 84th]; σ = 68% half-width; "
         "rms = root-mean-square error vs the truth of the same estimator (bias + scatter).",
         f"Donlon+2024 (MW, {D24['n']} pulsars): {D24['value']:+.0f} ± {D24['sigma']:.0f}. Gate vs "
         f"tensor/stage1 (analyze.py): {'PASS' if not bad else 'FAIL'}.", "",
         f"NFW-alone curve fit: ±2 kpc {nfw['ring2']:+.1f}, ±1 kpc {nfw['ring1']:+.1f}. Linear 6-parameter Fisher "
         f"bound at the real {fisher['n_pulsars']} pulsars: σ(slope) = {fisher['0.0']:.1f} (ξ = 0) / "
         f"{fisher['1.6']:.1f} (ξ = 1.6 mm/s/yr).", ""]
    for src, lvl, title in (("noisy", "ind", "Noisy χ-stop, individual models (1000 per n)"),
                            ("noisy", "ens", f"Noisy χ-stop, {K}-member ensembles (100 per n)"),
                            ("clean", "ind", "Noise-free twins, individual models")):
        L += [f"## {title}", ""] + md_table(rows, truth, src, lvl, keys) + [""]
    for lvl, title in (("ind", "individual models"), ("ens", f"{K}-member ensembles")):
        L += [f"## σ × ½ timing (tensor route only), {title}", ""]
        L += md_table(rows, truth, "half", lvl, tuple(SPHERES), ns=(50, 75, 100, 200, 500, 1000, 2000, 3000)) + [""]
    L += ["## Donlon+2024's 2α-β fit on the same noisy catalogs (100 per n; donlon_fit.py)", "",
          f"Truths: sphere {truth['sph2']:+.1f} (Donlon's route), curve fit ±2 kpc {truth['ring2']:+.1f}. "
          "'quoted σ' = median Hessian error; 'cover' = fraction with |error| < quoted σ (68% if honest); "
          "'D24 closer' = fraction of catalogs where the fit beats the PINN 10-member ensemble of the same catalog "
          "(each vs its own truth). n = 26: random 26-pulsar subsets of the n = 50 catalogs.", "",
          "| n | slope | σ | rms (sphere / curve truth) | quoted σ | cover (sphere / curve) | χ²_red | noise-free fit | "
          "D24 closer (vs PINN sphere / curve) |", "|---|---|---|---|---|---|---|---|---|"]
    for n in NS_D24:
        r, rr = rows[("d24", "cat", "sph2", n)], rows[("d24", "cat", "ring2", n)]
        r0 = rows.get(("d24_0", "cat", "sph2", n))
        L.append(f"| {n} | {r['median']:+.1f} [{r['p16']:+.1f}, {r['p84']:+.1f}] | {r['sig68']:.1f} | "
                 f"{r['rmse']:.1f} / {rr['rmse']:.1f} | {r['sig_formal']:.2f} | {100 * r['cover']:.0f}% / "
                 f"{100 * rr['cover']:.0f}% | {r['chi2_red']:.2f} | "
                 + (f"{r0['median']:+.1f} [{r0['p16']:+.1f}, {r0['p84']:+.1f}]" if r0 else "–") + " | "
                 + (f"{100 * paired[('sph2', n)]:.0f}% / {100 * paired[('ring2', n)]:.0f}%" if ("sph2", n) in paired
                    else "–") + " |")
    L += ["", "## n needed (log-log interpolation on the grid; nan = not reached by n = 2000)", ""]
    L += [f"- {k}: " + ("nan" if not np.isfinite(v) else "≤ 50" if v == NS[0] else f"{v:.0f}") for k, v in need.items()
          if k.startswith(("noisy", "half")) and "|ind|" in k and ("<5" in k or "<2" in k or "<1" in k)]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    C.apply_style()
    print(P.save(fig_rc_slope(truth, nfw, rows, curves, fisher), "rc_slope"))


if __name__ == "__main__":
    main()

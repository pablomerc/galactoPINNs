#!/usr/bin/env python
"""clean_ab analysis: Figure-1 metrics per analytic baseline, NFW = the clean_data run.

  figs/ab_error_vs_n.{pdf,png}     gacc / rho_tot / rho_DM (2-kpc Sun sphere) vs n: PINN median +
                                   50% band per arm, baseline alone (network output 0) dotted
  figs/ab_convergence.{pdf,png}    median gacc_b2 and rho_tot(2 kpc) error vs epoch, n = 50/200/2000
  figs/ab_rotation_curve.{pdf,png} Sun-wedge and full-ring v_c error at n = 50 / 2000
  results/summary.md               tables, incl. paired twin comparisons vs NFW (same n, c, k)

Shard metrics use the vendored clean metric code (clean_common_54102513.py) unchanged, with its
caches written under clean_ab/results/_cache (never into clean_data/).
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clean_common_54102513 as CC  # noqa: E402

P = CC.PAPER_PALETTE
ARMS = [  # key, label, results dir, colour, line style, marker
    ("nfw", "NFW (current)", HERE.parent / "clean_data" / "results", P[0], "-", "o"),
    ("mw22", "MW2022 as published", HERE / "results" / "mw22", P[1], "--", "s"),
    ("mw22m12i", "MW2022 recipe fit to m12i", HERE / "results" / "mw22m12i", P[2], "-.", "^"),
    ("mw22fit", "MW2022 shape fit to the pulsars", HERE / "results" / "mw22fit", P[3], (0, (1, 1.2)), "D"),
]
PILOT = ("mw22_ownu", "MW2022 as published, own u*", HERE / "results" / "mw22_ownu")
CACHE = HERE / "results" / "_cache"
METRICS = [("gacc", r"$|\delta(\mathbf{a}-\mathbf{a}_\odot)|\,/\,|\mathbf{a}|$ [%]", "Sun-relative acceleration, 2 kpc"),
           ("rho2", r"$\langle\rho_{\rm tot}\rangle$ error [%]", "Gauss law, 2-kpc sphere"),
           ("rhodm2", r"$\langle\rho_{\rm DM}\rangle$ error [%]", "True baryons subtracted")]


def load_arm(rdir, truth):
    files = sorted(p for p in (Path(rdir) / "shards").glob("n*_c*.npz") if ".tmp" not in p.name)
    out = dict(members=[], ens=[], ab=[], hist={}, conv=None, curves={}, ab_curves={})
    for p in files:
        r = CC.process_shard(p, truth, CACHE / Path(rdir).name)
        n = r["n"]
        out["members"].append(r["members"])
        out["ens"].append(r["ensembles"][r["ensembles"].K == 10])
        out["hist"].setdefault(n, []).append(r["hist"])
        out["conv"] = r["conv"]
        for k, v in r["curves"].items():
            out["curves"].setdefault(n, {}).setdefault(k, []).append(v)
        z = np.load(p)
        if "ab_bub_a" in z.files:
            conv = json.loads(str(z["config"]))
            raw = {k: z["ab_" + k].astype(np.float64) for k in CC.RAW_KEYS if "ab_" + k in z.files}
            m, cv = CC.metrics(raw, conv, truth)
            out["ab"].append(pd.DataFrame(dict(n=n, catalog=np.asarray(z["catalogs"]), **m)))
            for k, v in cv.items():
                out["ab_curves"].setdefault(n, {}).setdefault(k, []).append(v)
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()   # noqa: E731
    out["members"], out["ens"], out["ab"] = cat(out["members"]), cat(out["ens"]), cat(out["ab"])
    out["hist"] = {n: np.concatenate(h, axis=1) for n, h in out["hist"].items()}
    for key in ("curves", "ab_curves"):
        out[key] = {n: {k: np.concatenate(v) for k, v in d.items()} for n, d in out[key].items()}
    return out


def nfw_alone(truth):
    z = np.load(HERE.parent / "clean_data" / "results" / "nfw_alone.npz")
    conv = json.loads(str(z["config"]))
    m, cv = CC.metrics({k: z[k].astype(np.float64) for k in CC.RAW_KEYS if k in z.files}, conv, truth)
    return {k: float(v[0]) for k, v in m.items()}, {k: v[0] for k, v in cv.items()}


def q(df, col, by="n"):
    return df.groupby(by)[col].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()


def fig_error_vs_n(R, nfw_ab):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    for ax, (col, ylab, title) in zip(axes, METRICS):
        for key, label, _, c, ls, mk in ARMS:
            d = R.get(key)
            if d is None or d["members"].empty:
                continue
            qq = q(d["members"], col) * 100
            x = qq.index.values
            ax.fill_between(x, qq[0.25], qq[0.75], color=c, alpha=0.18, lw=0)
            ax.plot(x, qq[0.5], color=c, ls=ls, lw=1.6, marker=mk, ms=3.5, label=label)
            if key == "nfw":
                ax.axhline(100 * nfw_ab[col], color=c, ls=":", lw=1.0)
            elif not d["ab"].empty:
                qa = d["ab"].groupby("n")[col].median() * 100
                ax.plot(qa.index.values, qa.values, color=c, ls=":", lw=1.0, marker=mk, ms=3.5,
                        mfc="white")
        ax.set_xscale("log")
        ax.set_xlabel(r"Number of pulsars $n$")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10, loc="left")
        if col == "gacc":
            ax.set_yscale("log")
            ax.set_ylim(1.5, 30)
            ax.set_yticks([2, 3, 5, 10, 20], ["2", "3", "5", "10", "20"])
            ax.minorticks_off()
        else:
            ax.axhline(0, color=CC.INK, lw=0.7)
            ax.set_ylim(*((-30, 30) if col == "rho2" else (-90, 90)))
        ax.set_xticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1000", "2000"])
    axes[0].text(0.98, 0.86, "dotted, open markers: the baseline alone\n(network output 0); NFW alone = 23%",
                 transform=axes[0].transAxes, ha="right", va="top", fontsize=7.5, color=CC.REF_GREY)
    axes[1].text(0.98, 0.03, "NFW alone: −69% (off scale)", transform=axes[1].transAxes,
                 ha="right", va="bottom", fontsize=7.5, color=CC.REF_GREY)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return CC.savefig(fig, "ab_error_vs_n")


def fig_convergence(R):
    ns = [50, 200, 2000]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for j, n in enumerate(ns):
        for key, label, _, c, ls, _mk in ARMS:
            d = R.get(key)
            if d is None or n not in d["hist"]:
                continue
            h, conv = d["hist"][n], d["conv"]
            ep = np.arange(1, h.shape[0] + 1) * 50
            cols = list(CC.HIST_COLS) if hasattr(CC, "HIST_COLS") else ["loss", "acc_b2", "gacc_b2", "flux_b2", "sun_off"]
            g = np.median(h[:, :, cols.index("gacc_b2")], 1) * 100
            rho = h[:, :, cols.index("flux_b2")] * conv["flux_to_rho_sun"][1]
            rt = R["_truth"]["rho"][2.0]["total"]
            axes[0, j].plot(ep, g, color=c, ls=ls, lw=1.4, label=label)
            axes[1, j].plot(ep, np.median(rho / rt - 1, 1) * 100, color=c, ls=ls, lw=1.4)
        axes[0, j].set_title(f"n = {n}", fontsize=10, loc="left")
        axes[0, j].set_yscale("log")
        axes[0, j].set_yticks([2, 3, 4, 5, 6, 8, 10], ["2", "3", "4", "5", "6", "8", "10"])
        axes[0, j].minorticks_off()
        axes[1, j].axhline(0, color=CC.INK, lw=0.7)
        axes[1, j].set_ylim(-40, 40)
        axes[1, j].set_xlabel("epoch")
    axes[0, 0].set_ylabel("median gacc (2 kpc) [%]")
    axes[1, 0].set_ylabel(r"median $\rho_{\rm tot}$ error [%]")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return CC.savefig(fig, "ab_convergence")


def fig_rotation(R, truth, nfw_cv):
    ns = [50, 2000]
    rr = truth["ring_R"]
    keep = rr <= 15.6                                    # PINN v_c jumps at r_s (input-feature switch)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), sharex=True)
    for j, n in enumerate(ns):
        for i, (kk, tv) in enumerate((("vc_sun", truth["vc_sun"]), ("vc", truth["vc"]))):
            ax = axes[i, j]
            for key, label, _, c, ls, _mk in ARMS:
                d = R.get(key)
                if d is None or n not in d["curves"] or kk not in d["curves"][n]:
                    continue
                with np.errstate(all="ignore"):
                    med = np.nanmedian(d["curves"][n][kk] / tv[None] - 1, 0) * 100
                ax.plot(rr[keep], med[keep], color=c, ls=ls, lw=1.4, label=label)
                ab = (nfw_cv.get(kk)[None] if key == "nfw" else
                      d["ab_curves"].get(n, {}).get(kk))
                if ab is not None:
                    with np.errstate(all="ignore"):
                        mab = np.nanmedian(ab / tv[None] - 1, 0) * 100
                    ax.plot(rr[keep], mab[keep], color=c, ls=":", lw=0.9)
            ax.axhline(0, color=CC.INK, lw=0.7)
            ax.axvspan(4.1, 12.1, color="0.9", zorder=0)
            ax.set_ylim(-30, 15)
            ax.set_title(f"n = {n}: " + ("Sun wedge (local)" if kk == "vc_sun" else "full ring"),
                         fontsize=10, loc="left")
            if i == 1:
                ax.set_xlabel("R [kpc]")
            if j == 0:
                ax.set_ylabel(r"median $v_c$ error [%]")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return CC.savefig(fig, "ab_rotation_curve")


def fmt_q(s):
    return f"{100 * s.median():+.1f} [{100 * s.quantile(0.05):+.0f}, {100 * s.quantile(0.95):+.0f}]"


def summary(R, nfw_ab):
    L = ["# clean_ab summary", "",
         "Median [5th, 95th percentile] over individual models; ens = median of the 10-member "
         "ensembles (one per catalog); AB = the baseline alone (network output 0), median over catalogs. "
         "Paired = the same (n, catalog, member) twin in the clean NFW run: median ratio "
         "gacc_arm / gacc_NFW and the fraction of twins where the arm is better.", ""]
    base = R["nfw"]["members"].set_index(["n", "catalog", "member"])
    for key, label, *_ in ARMS + [PILOT + (None, None, None)]:
        d = R.get(key)
        if d is None or d["members"].empty:
            continue
        L += [f"## {label} (`{key}`)", "",
              "| n | models | gacc | gacc ens | gacc AB | rho_tot(2) | rho_tot ens | rho_tot AB | rho_DM(2) "
              "| paired gacc ratio | better than NFW twin (gacc / abs rho) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        m = d["members"]
        for n in sorted(m.n.unique()):
            mn, en = m[m.n == n], d["ens"][d["ens"].n == n]
            if key == "nfw":
                ga, ra = 100 * nfw_ab["gacc"], 100 * nfw_ab["rho2"]
            else:
                ab = d["ab"][d["ab"].n == n]
                ga, ra = 100 * ab.gacc.median(), 100 * ab.rho2.median()
            j = mn.set_index(["n", "catalog", "member"]).join(base, rsuffix="_nfw", how="inner")
            pr = f"{(j.gacc / j.gacc_nfw).median():.3f}" if key != "nfw" else "-"
            bt = (f"{(j.gacc < j.gacc_nfw).mean():.0%} / {(j.rho2.abs() < j.rho2_nfw.abs()).mean():.0%}"
                  if key != "nfw" else "-")
            L.append(f"| {n} | {len(mn)} | {100 * mn.gacc.median():.2f}% [{100 * mn.gacc.quantile(.05):.1f}, "
                     f"{100 * mn.gacc.quantile(.95):.1f}] | {100 * en.gacc.median():.2f}% | {ga:.1f}% | "
                     f"{fmt_q(mn.rho2)}% | {100 * en.rho2.median():+.1f}% | {ra:+.1f}% | {fmt_q(mn.rhodm2)}% | "
                     f"{pr} | {bt} |")
        L.append("")
    (HERE / "results" / "summary.md").write_text("\n".join(L))
    return HERE / "results" / "summary.md"


def main():
    CC.apply_style()
    truth = CC.load_truth()
    nfw_ab, nfw_cv = nfw_alone(truth)
    R = {"_truth": truth}
    for key, label, rdir, *_ in ARMS + [PILOT]:
        if (Path(rdir) / "shards").exists():
            R[key] = load_arm(rdir, truth)
            print(f"{key:10s} {len(R[key]['members'])} models, n = {sorted(R[key]['members'].n.unique()) if len(R[key]['members']) else []}", flush=True)
    print(fig_error_vs_n(R, nfw_ab))
    print(fig_convergence(R))
    print(fig_rotation(R, truth, nfw_cv))
    print(summary(R, nfw_ab))


if __name__ == "__main__":
    main()

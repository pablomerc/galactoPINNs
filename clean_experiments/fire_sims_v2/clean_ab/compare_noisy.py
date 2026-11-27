#!/usr/bin/env python
"""clean_ab noisy half: Figure-1 metrics per analytic baseline on the realistic-noise (hetW + chi-stop)
run, NFW = aa_realistic_noise.

  figs/abn_error_vs_n.{pdf,png}   gacc / rho_tot / rho_DM (2-kpc Sun sphere) vs n for the chi-stop
                                  models (top) and the 2500-epoch 'end' models (bottom); median + 50%
                                  band per baseline, baseline alone dotted
  figs/abn_stopping.{pdf,png}     fraction of models whose chi crosses chi*, and median e_chi, vs n
  results/summary_noisy.md        tables incl. paired twin comparisons vs the noisy NFW run

Metrics come from the vendored aa_realistic_noise/common.py (noisy_common_f076083d.py) unchanged;
caches go to clean_ab/results/_cache/ (never into aa_realistic_noise/).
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
import noisy_common_f076083d as NC  # noqa: E402
from compare import ARMS, METRICS, fmt_q, nfw_alone  # noqa: E402

V2 = HERE.parent
DIRS = {"nfw": V2 / "aa_realistic_noise" / "results", "mw22": HERE / "results" / "noisy_mw22",
        "mw22m12i": HERE / "results" / "noisy_mw22m12i", "mw22fit": HERE / "results" / "noisy_mw22fit"}
CACHE = HERE / "results" / "_cache"


def ab_alone(rdir, truth):
    rows = []
    for p in sorted((Path(rdir) / "shards").glob("n*_c*.npz")):
        if ".tmp" in p.name:
            continue
        z = np.load(p)
        if "ab_bub_a" not in z.files:
            continue
        conv = json.loads(str(z["config"]))
        raw = {k: z["ab_" + k].astype(np.float64) for k in CC.RAW_KEYS if "ab_" + k in z.files}
        m, _ = CC.metrics(raw, conv, truth)
        rows.append(pd.DataFrame(dict(n=int(z["n"]), catalog=np.asarray(z["catalogs"]), **m)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    CC.apply_style()
    truth = NC.load_truth()
    nfw_ab, _ = nfw_alone(truth)
    R = {}
    for key, rdir in DIRS.items():
        if (rdir / "shards").exists() and any((rdir / "shards").glob("n*_c*.npz")):
            R[key] = NC.load_noisy(results=rdir, cache_dir=CACHE / f"noisy_{key}", verbose=False)
            R[key]["ab"] = ab_alone(rdir, truth) if key != "nfw" else pd.DataFrame()
            m = R[key]["members"]
            print(f"{key:9s} {len(m[m.variant == 'chi'])} models, n = {sorted(m.n.unique())}", flush=True)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), sharex=True)
    for row, variant in enumerate(("chi", "end")):
        for ax, (col, ylab, title) in zip(axes[row], METRICS):
            for key, label, _, c, ls, mk in ARMS:
                if key not in R:
                    continue
                m = R[key]["members"]
                qq = m[m.variant == variant].groupby("n")[col].quantile([0.25, 0.5, 0.75]).unstack() * 100
                x = qq.index.values
                ax.fill_between(x, qq[0.25], qq[0.75], color=c, alpha=0.18, lw=0)
                ax.plot(x, qq[0.5], color=c, ls=ls, lw=1.6, marker=mk, ms=3.5, label=label)
                if key == "nfw":
                    ax.axhline(100 * nfw_ab[col], color=c, ls=":", lw=1.0)
                elif not R[key]["ab"].empty:
                    qa = R[key]["ab"].groupby("n")[col].median() * 100
                    ax.plot(qa.index.values, qa.values, color=c, ls=":", lw=1.0, marker=mk, ms=3.5, mfc="white")
            ax.set_xscale("log")
            ax.set_title(f"{title} ({'chi-stop' if variant == 'chi' else '2500 epochs'})", fontsize=9.5, loc="left")
            if row == 1:
                ax.set_xlabel(r"Number of pulsars $n$")
                ax.set_xticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1000", "2000"])
            ax.set_ylabel(ylab)
            if col == "gacc":
                ax.set_yscale("log")
                ax.set_ylim(1.5, 30)
                ax.set_yticks([2, 3, 5, 10, 20], ["2", "3", "5", "10", "20"])
                ax.minorticks_off()
            else:
                ax.axhline(0, color=CC.INK, lw=0.7)
                ax.set_ylim(*((-40, 60) if col == "rho2" else (-120, 180)))
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    print(NC.savefig(fig, "abn_error_vs_n", figs=HERE / "figs"))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for key, label, _, c, ls, mk in ARMS:
        if key not in R or R[key]["stop"].empty:
            continue
        st = R[key]["stop"]
        g = st.groupby("n")
        axes[0].plot(g.crossed.mean().index, 100 * g.crossed.mean().values, color=c, ls=ls, marker=mk, ms=3.5, label=label)
        axes[1].plot(g.e_chi.median().index, g.e_chi.median().values, color=c, ls=ls, marker=mk, ms=3.5)
    for ax, yl in zip(axes, (r"models crossing $\chi^\ast$ [%]", r"median $e_\chi$ (epoch)")):
        ax.set_xscale("log")
        ax.set_xlabel(r"Number of pulsars $n$")
        ax.set_ylabel(yl)
        ax.set_xticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1000", "2000"])
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    print(NC.savefig(fig, "abn_stopping", figs=HERE / "figs"))

    L = ["# clean_ab noisy half: summary", "",
         "hetW + chi-stop (aa_realistic_noise). Median [5th, 95th] over individual models; 'chi' = the "
         "chi-stop model, 'end' = 2500 epochs. AB = baseline alone (median over catalogs). Paired = the "
         "same (n, catalog, member) twin in the noisy NFW run.", ""]
    if "nfw" in R:
        base = R["nfw"]["members"].set_index(["variant", "n", "catalog", "member"])
    for key, label, *_ in ARMS:
        if key not in R:
            continue
        m, st = R[key]["members"], R[key]["stop"]
        L += [f"## {label} (`{key}`)", "",
              "| n | gacc chi | gacc end | gacc AB | rho_tot(2) chi | rho_tot AB | rho_DM(2) chi | crossed | "
              "median e_chi | paired gacc ratio chi | better than NFW twin (chi: gacc / abs rho) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in sorted(m.n.unique()):
            mc, me = m[(m.n == n) & (m.variant == "chi")], m[(m.n == n) & (m.variant == "end")]
            if key == "nfw":
                ga, ra = 100 * nfw_ab["gacc"], 100 * nfw_ab["rho2"]
                pr = bt = "-"
            else:
                ab = R[key]["ab"]
                ab = ab[ab.n == n]
                ga, ra = 100 * ab.gacc.median(), 100 * ab.rho2.median()
                j = mc.set_index(["variant", "n", "catalog", "member"]).join(base, rsuffix="_nfw", how="inner")
                pr = f"{(j.gacc / j.gacc_nfw).median():.3f}"
                bt = f"{(j.gacc < j.gacc_nfw).mean():.0%} / {(j.rho2.abs() < j.rho2_nfw.abs()).mean():.0%}"
            s = st[st.n == n]
            L.append(f"| {n} | {100 * mc.gacc.median():.2f}% | {100 * me.gacc.median():.2f}% | {ga:.1f}% | "
                     f"{fmt_q(mc.rho2)}% | {ra:+.1f}% | {fmt_q(mc.rhodm2)}% | {s.crossed.mean():.0%} | "
                     f"{s.e_chi.median():.0f} | {pr} | {bt} |")
        L.append("")
    (HERE / "results" / "summary_noisy.md").write_text("\n".join(L))
    print(HERE / "results" / "summary_noisy.md")


if __name__ == "__main__":
    main()

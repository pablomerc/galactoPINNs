#!/usr/bin/env python
"""10,000-epoch convergence diagnostic of the realistic-noise run: the noisy twin of clean_data's
results_long/ figure (clean_data/plots.py::fig_long_convergence), at n = 50, 200, 1000.

Inputs: results_long/shards/ from slurm/long.sbatch (chunk 0 = 10 catalogs x 10 members per n,
trained to 10,000 epochs) and the clean twins in clean_data/results_long/ (same catalogs and seeds;
processed into results_long/cache_clean/, never into clean_data/).

  1. gate: epochs 1-2500 of results_long must reproduce the production shards in results/shards/
     (same seeds, deterministic ops, same GPU type): hist, per-epoch chi, e_chi of the crossers.
  2. figs/noisy_long_convergence (+ _logx: log epoch axis): median Sun-relative acceleration error (2-kpc ball) and median
     rho_tot error (Gauss-law mean density in the 2-kpc sphere vs the true total) vs epoch; noisy
     solid, clean twin dashed, open marker = median chi-stop epoch under the production rule
     (first crossing within the 2500-epoch budget, else epoch 2500).
  3. results_long/stopping_table.md: errors at 2500 / 10000 / best epoch / chi-stop, per n.

Run from anywhere: .venv/bin/python clean_experiments/fire_sims_v2/aa_realistic_noise/long_convergence.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import plots as P  # noqa: E402

LONG = C.HERE / "results_long"
CLEAN_LONG = C.CLEAN / "results_long"
N_SHOW = (50, 200, 1000)
CAP = 2500                          # production epoch budget = the chi-stop rule's cap
GATE_REL_TOL = 1e-5


def shard(results, n):
    return Path(results) / "shards" / f"n{n:04d}_c000-009.npz"


# ---------------------------------------------------------------------------
# 1. reproduction gate
# ---------------------------------------------------------------------------

def gate_one(long_path, prod_path, noisy=True):
    """Epochs 1-2500 of a 10k shard vs its production shard: max |diff| and max relative diff of
    every hist column on the shared rows; for noisy shards also the per-epoch chi and e_chi."""
    zl, zp = np.load(long_path), np.load(prod_path)
    out = dict(seeds_equal=bool(np.array_equal(zl["seeds"], zp["seeds"])))
    el, ep = zl["hist_epochs"], zp["hist_epochs"]
    shared = np.intersect1d(el, ep)
    hl, hp = zl["hist"][np.searchsorted(el, shared)], zp["hist"][np.searchsorted(ep, shared)]
    d = np.abs(hl.astype(np.float64) - hp)
    rel = d / np.maximum(np.abs(hp), 1e-30)
    out["rows"] = len(shared)
    for j, c in enumerate(zp["hist_cols"]):
        out[f"{c} max_abs"] = float(d[..., j].max())
        out[f"{c} max_rel"] = float(rel[..., j].max())
    if noisy:
        E = zp["chi"].shape[0]
        out["chi max_abs"] = float(np.abs(zl["chi"][:E].astype(np.float64) - zp["chi"]).max())
        m = zp["crossed"].astype(bool)
        out["crossers"] = int(m.sum())
        out["e_chi crossers equal"] = bool(np.array_equal(zl["e_chi"][m], zp["e_chi"][m])
                                           and zl["crossed"][m].all())
    keys = [k for k in out if k.endswith("max_rel")]
    worst = max(out[k] for k in keys)
    ok = out["seeds_equal"] and out.get("e_chi crossers equal", True)
    out["verdict"] = ("EXACT" if ok and all(out[k.replace("rel", "abs")] == 0 for k in keys)
                      and out.get("chi max_abs", 0.0) == 0 else
                      "OK (tiny drift)" if ok and worst < GATE_REL_TOL else "FLAG")
    return out


def gate():
    rows = []
    for n in N_SHOW:
        for run, long_dir, prod_dir, noisy in (("noisy", LONG, C.RESULTS, True),
                                               ("clean", CLEAN_LONG, C.CLEAN_RESULTS, False)):
            if shard(long_dir, n).exists() and shard(prod_dir, n).exists():
                rows.append(dict(run=run, n=n, **gate_one(shard(long_dir, n), shard(prod_dir, n), noisy)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. curves, figure
# ---------------------------------------------------------------------------

def curves(res, n):
    """Epoch (1-based), per-model gacc and rho_tot error (fractions), (rows, models)."""
    cols = list(res["hist_cols"])
    h = res["hist"][n]
    rt = res["truth"]["rho"][2.0]["total"]
    rho = h[:, :, cols.index("flux_b2")] * res["conv"]["flux_to_rho_sun"][1]
    return res["hist_ep"][n] + 1, h[:, :, cols.index("gacc_b2")], (rho - rt) / rt


def chi_stop(noisy, n):
    """Per-model stop row under the production rule (row e = state after e+1 updates): the first
    crossing if it happens within CAP epochs, else the end of the budget. Plus the crossed masks."""
    s = noisy["stop"][noisy["stop"].n == n]
    by_cap = s.crossed.to_numpy() & (s.e_chi.to_numpy() < CAP)
    return np.where(by_cap, s.e_chi.to_numpy(), CAP - 1), by_cap, s.crossed.to_numpy()


def fig_long_convergence(noisy, clean, logx=False):
    cmap = plt.get_cmap("Blues")
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.6), constrained_layout=True)
    handles = []
    for i, n in enumerate(N_SHOW):
        if n not in noisy["hist"]:
            continue
        color = cmap(0.45 + 0.55 * i / (len(N_SHOW) - 1))
        ep, g, r = curves(noisy, n)
        med = (100 * np.median(g, axis=1), 100 * np.median(r, axis=1))
        if n in clean.get("hist", {}):
            epc, gc, rc = curves(clean, n)
            for ax, y in zip(axs, (gc, rc)):
                ax.plot(epc, 100 * np.median(y, axis=1), color=color, lw=1.0, ls="--")
        for ax, y in zip(axs, med):
            ax.plot(ep, y, color=color, lw=1.2)
        e, by_cap, _ = chi_stop(noisy, n)
        x = np.median(e) + 1
        for ax, y in zip(axs, med):
            ax.plot([x], [np.interp(x, ep, y)], ls="none", marker="o", ms=5, mfc="white", mec=color,
                    mew=1.2, zorder=5)
        handles.append(Line2D([], [], color=color, lw=1.4, label=f"{n} ({100 * by_cap.mean():.0f}% crossed)"))
    handles += [Line2D([], [], color=C.INK, lw=1.2, label="realistic noise"),
                Line2D([], [], color=C.INK, lw=1.0, ls="--", label="clean twin"),
                Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=C.INK, mew=1.2,
                       label=r"$\chi$-stop epoch (median)")]
    for ax in axs:
        ax.set_xlabel("Epoch")
        if logx:
            ax.set_xscale("log")
    axs[0].set_ylabel("Median " + P.LAB_GACC)
    axs[1].set_ylabel(r"Median $\langle\rho_{\rm tot}\rangle$ error [%]")
    axs[1].axhline(0, color=C.INK, lw=0.6)
    P._log_percent_axis(axs[0], ticks=(1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 70, 100))
    fig.legend(handles=handles, title="$n$ (100 models)", loc="outside right center", fontsize=6.3,
               title_fontsize=6.5, frameon=False)
    return fig


# ---------------------------------------------------------------------------
# 3. table
# ---------------------------------------------------------------------------

def stopping_table(noisy, clean):
    """Median errors [%] per (run, n) at epoch 2500, epoch 10000 and the best epoch (smallest median
    acceleration error: uses the truth, so a bound, not a usable rule); noisy also at the chi-stop epoch: on the median curve ('curve') and as the median of the
    chi-stop models' own errors ('models': the chi snapshot for crossers within the budget, the
    epoch-2500 hist row for the rest)."""
    rows = []
    for run, res in (("noisy", noisy), ("clean", clean)):
        for n in N_SHOW:
            if n not in res.get("hist", {}):
                continue
            ep, g, r = curves(res, n)
            row = dict(run=run, n=n, models=g.shape[1])
            i25 = int(np.argmin(abs(ep - CAP)))
            ib = int(np.argmin(np.median(g, axis=1)))
            row["best_ep"] = int(ep[ib])
            for k, y in (("gacc", 100 * g), ("rho_tot", 100 * r)):
                med = np.median(y, axis=1)
                row.update({f"{k}@2500": med[i25], f"{k}@10000": med[-1], f"{k}@best": med[ib]})
            if run == "noisy":
                e, by_cap, crossed = chi_stop(noisy, n)
                x = np.median(e) + 1
                mem = noisy["chi"]["members"]
                mem = mem[mem.n == n].set_index(["catalog", "member"])
                s = noisy["stop"][noisy["stop"].n == n]
                key = list(zip(s.catalog, s.member))
                assert g.shape[1] == len(s), "hist models != stop rows"
                for k, y, col in (("gacc", g, "gacc"), ("rho_tot", r, "rho2")):
                    snap = mem.loc[key, col].to_numpy()
                    per = np.where(by_cap, snap, y[i25])
                    row.update({f"{k} chi curve": np.interp(x, ep, 100 * np.median(y, axis=1)),
                                f"{k} chi models": 100 * np.median(per)})
                row.update({"chi_ep median": int(x), "crossed@2500": by_cap.mean(),
                            "crossed@10000": crossed.mean()})
            rows.append(row)
    return pd.DataFrame(rows).set_index(["run", "n"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--figs", type=Path, default=P.FIGS)
    args = ap.parse_args()
    C.apply_style()

    g = gate()
    print(g.T.to_string())
    flagged = g[g.verdict == "FLAG"]
    if len(flagged):
        print(f"[gate] FLAG: {list(zip(flagged.run, flagged.n))} -- epochs 1-2500 do not reproduce production")

    noisy = C.load_noisy(results=LONG, verbose=False)
    if not len(noisy["stop"]):
        raise SystemExit(f"no shards in {LONG / 'shards'} yet")
    clean = C.load_clean(results=CLEAN_LONG, cache_dir=LONG / "cache_clean", verbose=False)

    for name, logx in (("noisy_long_convergence", False), ("noisy_long_convergence_logx", True)):
        fig = fig_long_convergence(noisy, clean, logx=logx)
        print("wrote", P.save(fig, name, figs=args.figs))
        plt.close(fig)

    tab = stopping_table(noisy, clean)
    print(tab.round(2).T.to_string())
    out = LONG / "stopping_table.md"
    out.write_text("# 10k-epoch convergence (chunk 0, 100 models per n): median errors [%]\n\n"
                   "Generated by long_convergence.py. rho_tot = Gauss-law mean density in the 2-kpc Sun sphere "
                   "vs the true total; 'best' = epoch of the smallest median acceleration error (oracle); chi-stop = production rule "
                   f"(first crossing within {CAP} epochs, else epoch {CAP}).\n\n"
                   "## Errors\n\n```\n" + tab.round(2).T.to_string() + "\n```\n\n"
                   "## Gate: epochs 1-2500 vs the production shards\n\n```\n" + g.T.to_string() + "\n```\n")
    print("wrote", out)


if __name__ == "__main__":
    main()

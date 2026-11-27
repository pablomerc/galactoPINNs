#!/usr/bin/env python
"""Figures of the realistic-noise recovery run (PLAN.md section 5). The notebooks call these
functions; `python plots.py` renders all of them from whatever shards exist (figs/*.pdf, *.png).
`--results DIR --figs DIR` (or env RN_RESULTS / RN_FIGS) point it elsewhere, e.g. the fake
shards of the smoke test: plots.py --results smoke/fake --figs smoke/fake_figs.

Encoding everywhere (colours fixed in common.py):
  noisy chi-stop individual models   C_IND: median line, shaded 50% (25-75) and 90% (5-95)
  noisy 10-member ensembles          C_ENS: median, outlined 50% (dotted) and 90% (dashed)
  noisy epoch-2500 models            C_END
  clean twin (noise-free run)        C_CLEAN: median + 50% outline (dotted); only the
                                     (n, catalog) that have a noisy twin on disk
  NFW alone                          grey dashed (or an edge note when off scale)
  real catalog (n = 47)              ink dotted vertical line
The baryon figures (03) colour by run (noisy C_IND, clean C_CLEAN) and mark the level by
symbol (individual: filled circle, solid; K = 10: open square, dotted); C_BARYON = the 10%
baryon term. Errors are fractions in common.py and percent here. clean_data/plots.py is never
imported (its `import common` would resolve to this directory's common.py): the axis helpers
_offscale_note, _log_percent_axis, _n_axis and _pulsar_span below are copies of it.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RESULTS = Path(os.environ.get("RN_RESULTS", C.RESULTS))
FIGS = Path(os.environ.get("RN_FIGS", C.FIGS))
N_TICKS = (50, 100, 200, 500, 1000, 2000)
N_LIM = (37, 2600)                  # fixed n range (room for the real catalog's label) so partial runs line up
N_REAL = 47                         # pulsars in the real Donlon+2025 catalog
SHOW_N = (50, 200, 2000)
R_LIST = (0.5, 2.0, 4.0)
R_SUN = 8.1
R_S = 15.62                         # kpc: r0 of the 5-D spherical input features (interior/exterior switch)
LOO_REF = C.LOO_SHARDS / "n0050_t00.npz"   # the paper's chi-stop figure (loo_vs_chi, trial 0, n = 50)
C_STOP = C.PAPER_PALETTE[4]         # Delta_stop in the cost-of-noise figure
C_CHI, C_ERR = C.PAPER_PALETTE[0], C.PAPER_PALETTE[1]   # = paper_figures/chi_stop_overfit.py
LAB_GACC = r"$|\delta(\mathbf{a}-\mathbf{a}_\odot)|\,/\,|\mathbf{a}|$ [%]"
PANELS = (("gacc", LAB_GACC), ("rho2", r"$\langle\rho_{\rm tot}\rangle$ error [%]"),
          ("rhodm2", r"$\langle\rho_{\rm DM}\rangle$ error [%]"))


def save(fig, name, figs=None):
    """figs/{name}.pdf and .png (FIGS unless given)."""
    return C.savefig(fig, name, figs=Path(figs) if figs is not None else FIGS)


# ---------------------------------------------------------------------------
# helpers (the first four copied from clean_data/plots.py)
# ---------------------------------------------------------------------------

def _offscale_note(ax, value, label, color=C.REF_GREY):
    """Draw a reference line if it fits the axis, else an edge note with the value."""
    lo, hi = ax.get_ylim()
    if lo <= value <= hi:
        ax.axhline(value, color=color, ls="--", lw=1.0, label=label)
    else:
        y, va, arrow = (lo, "bottom", "↓") if value < lo else (hi, "top", "↑")
        ax.annotate(f"{arrow} {label}: {value:+.0f}%", xy=(0.03, y), xycoords=("axes fraction", "data"),
                    va=va, ha="left", fontsize=7, color=C.INK)


def _log_percent_axis(ax, ticks=(1, 2, 3, 5, 10, 20, 30, 50)):
    """Log y with plain-number labels on the ticks inside the data range."""
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ax.set_yticks([v for v in ticks if lo <= v <= hi])
    ax.set_yticklabels([f"{v:g}" for v in ticks if lo <= v <= hi])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _n_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(N_TICKS)
    ax.set_xticklabels([str(t) for t in N_TICKS])
    ax.minorticks_off()
    ax.set_xlabel("Number of pulsars $n$")
    ax.set_xlim(*N_LIM)


def _pulsar_span(ax, res, n, coord="R_gal", q=(5, 95)):
    lo, hi = np.percentile(res[coord][n], q)
    ax.axvspan(lo, hi, color="0.92", lw=0, zorder=0)


def _real_catalog(ax, text=True):
    """The real catalog's size (n = 47): ink dotted vertical line (+ its label)."""
    ax.axvline(N_REAL, color=C.INK, ls=":", lw=0.8, zorder=1)
    if text:
        ax.text(N_REAL / 1.03, 0.04, "real catalog (47)", transform=ax.get_xaxis_transform(), rotation=90,
                ha="right", va="bottom", fontsize=6, color=C.INK)


def _qband(ax, df, col, color, label=None, fill=True, outline=(50, 90), scale=100, by="n", lw=1.4):
    """C.band of df[col] grouped by n (nothing for an empty frame / all-NaN column); a lone n gets
    a marker with its 50% bar, so a partial run stays visible. Returns the quantile frame."""
    if not len(df) or col not in df or not df[col].notna().any():
        return None
    q = C.quantiles(df.dropna(subset=[col]), col, by=by)
    x = q.index.to_numpy(float)
    C.band(ax, x, q, color, label=label, scale=scale, fill=fill, outline=outline, lw=lw)
    if len(x) == 1:
        ax.errorbar(x, scale * q.q50, yerr=[scale * (q.q50 - q.q25), scale * (q.q75 - q.q50)], color=color,
                    marker="o", ms=3, lw=0, elinewidth=1.0, mfc=color if fill else "white", zorder=6)
    return q


def _band50(ax, df, col, color, label=None, fill=True, scale=100, lw=1.4):
    """Median + 50% band only: shaded, or outlined (dotted) for a series drawn over a shaded one."""
    if not len(df) or not df[col].notna().any():
        return
    if not fill:
        _qband(ax, df, col, color, label=label, fill=False, outline=(50,), scale=scale, lw=lw)
        return
    q = C.quantiles(df.dropna(subset=[col]), col)
    x = q.index.to_numpy(float)
    ax.fill_between(x, scale * q.q25, scale * q.q75, color=color, alpha=0.3, lw=0)
    from matplotlib import patheffects
    ax.plot(x, scale * q.q50, color=color, lw=lw, label=label, zorder=5, marker="o" if len(x) == 1 else None,
            ms=3, path_effects=[patheffects.withStroke(linewidth=lw + 1.6, foreground="white")])


def _dodge(i, k, step=0.05):
    """Multiplicative x offset of series i of k on a log axis (so error bars do not overlap)."""
    return 1 + step * (i - (k - 1) / 2)


def _show(available, want=SHOW_N):
    """The wanted n's that exist, else (a partial run) up to three of the available ones."""
    got = [n for n in want if n in set(available)]
    if got:
        return got
    av = sorted(available)
    return av if len(av) <= 3 else [av[0], av[len(av) // 2], av[-1]]


def _ncolors(ns):
    """Sequential colours per n (light = small n), as clean's convergence figure."""
    cmap = plt.get_cmap("Blues")
    return {n: cmap(0.35 + 0.65 * i / max(1, len(ns) - 1)) for i, n in enumerate(sorted(ns))}


def _ns(noisy):
    return sorted(noisy["stop"].n.unique()) if len(noisy["stop"]) else []


def _no_data(ax, text="no data yet"):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=8, color=C.REF_GREY)


def twin_keys(noisy) -> pd.DataFrame:
    """(n, catalog) of the noisy catalogs whose shard has a clean twin."""
    c = noisy["cat"]
    return c.loc[c.has_twin, ["n", "catalog"]] if len(c) else pd.DataFrame(columns=["n", "catalog"])


def twin_clean(noisy, clean, level="ind") -> pd.DataFrame:
    """Clean member ('ind') or K-ensemble rows of exactly the noisy run's twin catalogs."""
    k, df = twin_keys(noisy), C.level_df(clean, level)
    return df.merge(k, on=["n", "catalog"]) if len(k) and len(df) else df.iloc[:0]


def _twin_rows(clean, n, cats):
    """Mask over clean['curves'][n] rows (= clean members of that n, same order) in catalogs cats."""
    m = clean["members"]
    return np.isin(m.catalog[m.n == n].to_numpy(), np.asarray(cats))


def _legend_handles(K=10, extra=()):
    """Proxy handles of the band encoding (shaded = noisy chi-stop, outlined = ensembles; K=None: no ensembles)."""
    h = [Line2D([], [], color=C.C_IND, lw=1.4, label=r"Noisy, $\chi$-stop model (median)"),
         Patch(color=C.C_IND, alpha=0.35, lw=0, label="50% of models"),
         Patch(color=C.C_IND, alpha=0.15, lw=0, label="90% of models")]
    if K is not None:
        h += [Line2D([], [], color=C.C_ENS, lw=1.4, label=f"{K}-member ensemble (median)"),
              Line2D([], [], color=C.C_ENS, lw=0.8, ls=":", label="50% of ensembles"),
              Line2D([], [], color=C.C_ENS, lw=0.8, ls="--", label="90% of ensembles")]
    return h + list(extra)


H_CLEAN = (Line2D([], [], color=C.C_CLEAN, lw=1.2, label="Noise-free twin (median)"),
           Line2D([], [], color=C.C_CLEAN, lw=0.8, ls=":", label="Noise-free twin, 50%"))
H_NFW = Line2D([], [], color=C.REF_GREY, ls="--", lw=1.0, label="NFW alone")
H_REAL = Line2D([], [], color=C.INK, ls=":", lw=0.8, label="real catalog (47)")


# ---------------------------------------------------------------------------
# 01: errors vs n, cost of noise
# ---------------------------------------------------------------------------

def fig_noisy_error_vs_n(noisy, clean, K=10, logy_acc=True, n_panels=3, ylims=None, crossed=True):
    """Headline: 2-kpc acceleration, rho_tot and rho_DM errors vs n for the chi-stop models and
    their K-member ensembles (K=None: none), against the clean twins; top of the left panel
    (crossed=True): % of models whose chi crossed chi* (the rest are the epoch-2500 model).
    n_panels=2 drops rho_DM; ylims = {col: (lo, hi)} in % fixes a linear panel's range (data
    outside it are clipped)."""
    mem = noisy["chi"]["members"]
    ens = C.level_df(noisy["chi"], f"ens{K}") if K is not None else mem.iloc[:0]
    cl = twin_clean(noisy, clean)
    ylims = ylims or {}
    fig, axs = plt.subplots(1, n_panels, figsize=(2.4 * n_panels, 2.9), constrained_layout=True)
    for ax, (col, ylab) in zip(axs, PANELS):
        _qband(ax, cl, col, C.C_CLEAN, fill=False, outline=(50,), lw=1.2)
        _qband(ax, mem, col, C.C_IND, fill=True)
        _qband(ax, ens, col, C.C_ENS, fill=False)
        if col != "gacc":
            ax.axhline(0, color=C.INK, lw=0.6)
        if col in ylims:
            ax.set_ylim(*ylims[col])
        _n_axis(ax)
        ax.set_ylabel(ylab)
        _real_catalog(ax, text=col == "gacc")
        if not len(mem):
            _no_data(ax)
    nfw = noisy.get("nfw", {})
    ax = axs[0]
    if "gacc" in nfw:                  # on the log axis the baseline is drawn (the limits include it)
        ax.axhline(100 * nfw["gacc"], color=C.REF_GREY, ls="--", lw=1.0)
        ax.text(0.97, 100 * nfw["gacc"] * 0.97, "NFW alone", transform=ax.get_yaxis_transform(),
                ha="right", va="top", fontsize=7, color=C.INK)
    if len(mem) and logy_acc:
        ax.set_yscale("log")
        if crossed:
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi * 1.6)  # headroom for the crossed-% row
        _log_percent_axis(ax)
    for ax, (col, _) in zip(axs[1:], PANELS[1:]):
        if col in nfw:
            _offscale_note(ax, 100 * nfw[col], "NFW alone")
    if crossed and len(noisy["stop"]):
        cr = noisy["stop"].groupby("n").crossed.mean()
        tr = axs[0].get_xaxis_transform()
        for n, f in cr.items():
            axs[0].text(n, 0.975, f"{100 * f:.0f}", transform=tr, ha="center", va="top", fontsize=5.5,
                        color=C.C_IND)
        axs[0].text(0.98, 0.9, r"% of models crossing $\chi^*$", transform=axs[0].transAxes, ha="right",
                    va="top", fontsize=5.5, color=C.C_IND)
    for ax, title in zip(axs, ("Sun-relative acceleration, 2 kpc", "Gauss law, 2 kpc sphere",
                               "True baryons subtracted")):
        ax.set_title(title, fontsize=9, loc="left")
    fig.legend(handles=_legend_handles(K, extra=(*H_CLEAN, H_NFW, H_REAL)), loc="outside lower center",
               ncol=5 if K is not None else 4, fontsize=6.3, frameon=False)
    return fig


def fig_noisy_cost_of_noise(noisy, clean, col="gacc"):
    """Top: chi-stop vs epoch-2500 vs clean-twin medians with 50% bands. Bottom: the twin-paired
    differences per model, median (open circle), 50% (thick) and 90% (thin) bars:
      Delta_noise = noisy@2500 - clean (cost of realistic noise, with sigma-weighting)
      Delta_stop  = noisy@chi - noisy@2500 (diamonds: crossed models only; 0 for the others)
      Delta_total = noisy@chi - clean (end to end: the paper's number)."""
    pr = C.paired(noisy, clean, cols=[col], level="ind")
    fig, (top, bot) = plt.subplots(2, 1, figsize=(3.6, 4.8), sharex=True, constrained_layout=True,
                                   gridspec_kw=dict(height_ratios=(1.15, 1)))
    if len(pr):
        src = {v: pr.rename(columns={f"{col}_{v}": col}) for v in ("chi", "end", "clean")}
    else:                              # no clean twin on disk: the noisy models alone
        src = dict(chi=noisy["chi"]["members"], end=noisy["end"]["members"], clean=pd.DataFrame())
    for v, color, lab, fill in (("clean", C.C_CLEAN, "Noise-free twin", False),
                                ("end", C.C_END, "Noisy, epoch 2500", False),
                                ("chi", C.C_IND, r"Noisy, $\chi$-stop", True)):
        _band50(top, src[v], col, color, label=lab, fill=fill)
    lab = dict(PANELS)[col] if col in dict(PANELS) else f"{col} [%]"
    top.set_ylabel(lab)
    if col == "gacc" and len(src["chi"]):
        _log_percent_axis(top)
    elif col != "gacc":
        top.axhline(0, color=C.INK, lw=0.6)
    top.legend(fontsize=6.5, loc="upper right")
    top.set_title(r"Shaded / dotted: 50% of models", fontsize=8, loc="left")
    deltas = (("d_noise", r"$\Delta_{\rm noise}$ = noisy@2500 $-$ clean", C.C_END),
              ("d_stop", r"$\Delta_{\rm stop}$ = noisy@$\chi$ $-$ noisy@2500", C_STOP),
              ("d_total", r"$\Delta_{\rm total}$ = noisy@$\chi$ $-$ clean", C.C_IND))
    if len(pr):
        for i, (key, lab, color) in enumerate(deltas):
            q = C.quantiles(pr, f"{key}_{col}")
            x = q.index.to_numpy(float) * _dodge(i, 3, 0.07)
            bot.vlines(x, 100 * q.q5, 100 * q.q95, color=color, lw=0.8)        # 90%
            bot.vlines(x, 100 * q.q25, 100 * q.q75, color=color, lw=3.0)       # 50%
            bot.plot(x, 100 * q.q50, color=color, lw=1.0, marker="o", ms=3.5, mfc="white", label=lab)
            if key == "d_stop" and pr.crossed.any():
                qc = C.quantiles(pr[pr.crossed], f"{key}_{col}")
                bot.plot(qc.index.to_numpy(float) * _dodge(i, 3, 0.07), 100 * qc.q50, ls="none", marker="D",
                         ms=3.2, color=color, mfc=color, label=r"$\Delta_{\rm stop}$, crossed models (median)")
    else:
        _no_data(bot, "no clean twins on disk")
    bot.axhline(0, color=C.INK, lw=0.6)
    bot.set_ylabel(f"Paired difference [pp]\n({col})")
    for ax in (top, bot):
        _n_axis(ax)
        _real_catalog(ax, text=ax is bot)
    top.set_xlabel("")
    fig.legend(*bot.get_legend_handles_labels(), loc="outside lower center", ncol=1, fontsize=6.3,
               frameon=False, title="median, 50% and 90% of the twin pairs", title_fontsize=6.3)
    return fig


# ---------------------------------------------------------------------------
# 02: chi-stop
# ---------------------------------------------------------------------------

def fig_chi_stop_stats(noisy):
    """(a) fraction of models / catalogs (all, any, no member) / ensembles whose chi crossed chi* by the cap;
    (b) chi-stop epoch (crossers); (c) chi at the cap and min chi vs chi*, with the noise level
    chi_noise = mean|eps| (a perfect model's chi) and the clean twin scored on the noisy labels;
    (d) chi of the 10-member mean prediction vs the mean member chi (Jensen: below the diagonal);
    (e) noise-absorption slope beta (0: ignores the noise, 1: reproduces it);
    (f) per catalog: median chi-stop epoch vs chi_noise (Spearman rho per n)."""
    st, s, c = C.stop_stats(noisy), noisy["stop"], noisy["cat"]
    cs = noisy["chi_star"]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9), constrained_layout=True)
    (a, b, cc), (d, e, f) = axs
    if not len(s):
        for ax in axs.ravel():
            _no_data(ax)
        return fig
    x = st.index.to_numpy(float)
    a.plot(x, 100 * st.crossed, color=C.C_IND, marker="o", ms=3.5, lw=1.2, label="models")
    a.plot(x, 100 * st.cat_all, color=C.C_IND, ls="--", marker="s", ms=3, mfc="white", lw=0.9,
           label="catalogs: all members")
    a.plot(x, 100 * st.cat_any, color=C.C_IND, ls=":", marker="^", ms=3, mfc="white", lw=0.9,
           label="catalogs: any member")
    a.plot(x, 100 * st.cat_none, color=C.REF_GREY, ls="-.", marker="v", ms=3, mfc="white", lw=0.9,
           label="catalogs: no member")
    a.plot(x, 100 * st.crossed_ens, color=C.C_ENS, marker="o", ms=3, lw=1.0,
           label=r"10-member mean (own $\chi$)")
    a.set_ylim(-4, 104)
    a.set_ylabel(r"Crossed $\chi^*$ by the cap [%]")
    a.legend(fontsize=6, loc="center left", bbox_to_anchor=(0.08, 0.45))

    epochs = max(len(v) for v in noisy["chi_traj"].values())
    _qband(b, s[s.crossed].assign(epoch=lambda t: t.e_chi + 1), "epoch", C.C_IND, scale=1,
           label=r"$\chi$-stop epoch (crossers)")
    if c.crossed_ens.any():
        qe = C.quantiles(c[c.crossed_ens].assign(epoch=lambda t: t.e_chi_ens + 1), "epoch")
        b.plot(qe.index, qe.q50, color=C.C_ENS, lw=1.0, marker="o" if len(qe) == 1 else None, ms=3, zorder=6,
               label="10-member mean (median)")
    b.axhline(epochs, color=C.INK, ls=":", lw=0.8)
    b.text(0.03, epochs, f" cap ({epochs})", transform=b.get_yaxis_transform(), va="bottom", fontsize=6,
           color=C.INK)
    b.set_yscale("log")
    lo, hi = b.get_ylim()
    b.set_ylim(lo, max(hi, epochs * 1.6))
    _log_percent_axis(b, ticks=(1, 3, 10, 30, 100, 300, 1000, 2500))
    b.set_ylabel(r"$\chi$-stop epoch")
    b.legend(fontsize=6, loc="lower right")

    _qband(cc, s, "chi_end", C.C_END, scale=1, label=r"$\chi$ at the cap")
    _qband(cc, s, "chi_min", C.C_IND, scale=1, fill=False, outline=(50,), lw=1.1, label=r"min $\chi$")
    _qband(cc, c, "chi_noise", C.REF_GREY, scale=1, fill=False, outline=(50,), lw=1.1,
           label=r"$\chi_{\rm noise}$ = mean$|\epsilon|$")
    _qband(cc, s, "chi_twin", C.C_CLEAN, scale=1, fill=False, outline=(50,), lw=1.1,
           label="noise-free twin on noisy labels")
    cc.axhline(cs, color=C.INK, ls="--", lw=0.8)
    cc.annotate(r"$\chi^*$", xy=(1.01, cs), xycoords=("axes fraction", "data"), ha="left", va="center",
                fontsize=7, color=C.INK, annotation_clip=False)
    cc.set_ylabel(r"$\chi = \langle |r_i| / \sigma_i \rangle$")
    cc.legend(fontsize=5.8, loc="lower right")

    ns = _ns(noisy)
    show, col = _show(ns), _ncolors(_show(ns))
    mm = s.groupby(["n", "catalog"]).chi_post_chi.mean().rename("mem_chi")
    cj = c.set_index(["n", "catalog"]).join(mm)
    for n in show:
        t = cj.loc[n]
        d.scatter(t.mem_chi, t.ens_chi_post_chi, s=7, color=col[n], lw=0, label=f"$n = {n}$")
    lims = np.array([np.nanmin(cj[["mem_chi", "ens_chi_post_chi"]].to_numpy()),
                     np.nanmax(cj[["mem_chi", "ens_chi_post_chi"]].to_numpy())])
    lims = lims + np.array([-0.02, 0.02])
    d.plot(lims, lims, color=C.INK, lw=0.6)
    d.axhline(cs, color=C.INK, ls="--", lw=0.6), d.axvline(cs, color=C.INK, ls="--", lw=0.6)
    d.set_xlabel(r"Mean member $\chi$ ($\chi$-stop models)")
    d.set_ylabel(r"$\chi$ of the 10-member mean")
    d.legend(fontsize=6, loc="upper left")

    _qband(e, s, "beta_chi", C.C_IND, scale=1, label=r"$\chi$-stop model")
    _qband(e, s, "beta_end", C.C_END, scale=1, fill=False, label="epoch-2500 model")
    _qband(e, s, "beta_twin", C.C_CLEAN, scale=1, fill=False, outline=(50,), lw=1.1, label="noise-free twin")
    e.axhline(0, color=C.INK, lw=0.6)
    e.set_ylabel(r"Noise absorption $\beta$")
    e.legend(fontsize=6, loc="upper right")

    for n in show:
        t = c[c.n == n]
        r = st.loc[n, "rho_echi_noise_cat"] if n in st.index else np.nan
        f.scatter(t.chi_noise, t.e_chi_med + 1, s=7, color=col[n], lw=0,
                  label=rf"$n = {n}$, $\rho_s$ = {r:+.2f}" if np.isfinite(r) else f"$n = {n}$")
    f.axvline(cs, color=C.INK, ls="--", lw=0.6)
    f.set_yscale("log")
    _log_percent_axis(f, ticks=(1, 3, 10, 30, 100, 300, 1000, 2500))
    f.set_xlabel(r"$\chi_{\rm noise}$ = mean$|\epsilon|$ of the catalog")
    f.set_ylabel(r"Median member $\chi$-stop epoch")
    f.legend(fontsize=6, loc="lower right")
    for ax in (a, b, cc, e):
        _n_axis(ax)
        _real_catalog(ax, text=ax is a)
    for ax, tag in zip(axs.ravel(), "abcdef"):
        ax.set_title(f"({tag})", fontsize=8, loc="left")
    return fig


def _smooth(y, k=25):
    return np.convolve(y, np.ones(k) / k, mode="valid")


def _overfit_loo(ax, path=LOO_REF):
    """paper_figures/chi_stop_overfit.py's figure from the loo_vs_chi shard (trained on all n points,
    'full' columns chi_fit = training chi and rec4 = 4-kpc validation error), drawn identically:
    25-epoch running means at x = epoch + 1, the chi-stop line at the first raw chi <= chi*."""
    z = np.load(path)
    full, fc = z["full"], list(z["full_cols"])
    h = full[:, [fc.index("chi_fit"), fc.index("rec4")]]
    ep = np.arange(1, h.shape[0] + 1)
    below = np.flatnonzero(h[:, 0] <= C.CHI_STAR)
    e_chi = int(below[0]) + 1 if below.size else None
    for j, color, lab in ((0, C_CHI, "Training loss"), (1, C_ERR, "Validation loss")):
        ys = _smooth(h[:, j])
        ax.plot(ep[12:12 + len(ys)], ys, color=color, ls="-", lw=1.5, label=lab)
    if e_chi is not None:
        ax.axvline(e_chi, color=C.INK, ls="-", lw=0.7)
        ax.text(e_chi + 25, 1.0, rf"$\chi$-stop (epoch {e_chi})", fontsize=7, color=C.INK, va="center")
    ax.set_xlim(0, h.shape[0])
    ax.set_ylim(0, 1.1)
    ax.grid(True, color="0.85", lw=0.5, zorder=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(rf"NFW baseline, $n = {len(z['sigma_mmsyr'])}$", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.16, 0.5))
    return e_chi


def fig_chi_stop_overfit_paper(path=LOO_REF):
    """The paper figure alone (4.4 x 3.2 in), regenerated from the LOO shard."""
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    _overfit_loo(ax, path)
    return fig


def fig_chi_stop_overfit(noisy, path=LOO_REF, n_show=SHOW_N):
    """(a) the paper figure (one catalog, LOO run); (b) the population version from this run:
    median training chi(e) over all models (top) and median 2-kpc acceleration error at the history
    epochs (bottom; the models train on to the cap), for n = 50 / 200 / 2000 (line style). Markers:
    the median chi-stop epoch, and the chi-stop models' median error placed there."""
    fig = plt.figure(figsize=(8.8, 3.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    a = fig.add_subplot(gs[:, 0])
    top, bot = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    _overfit_loo(a, path)
    a.set_title("(a) " + a.get_title(loc="left") + ", one catalog (LOO run)", fontsize=9, loc="left")
    ns = _ns(noisy)
    if not ns:
        _no_data(top), _no_data(bot)
        return fig
    gi = list(noisy["hist_cols"]).index("gacc_b2")
    mem, s = noisy["chi"]["members"], noisy["stop"]
    handles, epochs = [], 1
    for n, ls in zip(_show(ns, n_show), ("-", "--", ":")):
        chi = noisy["chi_traj"][n]
        epochs = max(epochs, len(chi))
        top.plot(np.arange(1, len(chi) + 1), np.median(chi, axis=1), color=C_CHI, ls=ls, lw=1.3)
        h, hep = noisy["hist"][n], noisy["hist_ep"][n] + 1
        bot.plot(hep, 100 * np.median(h[:, :, gi], axis=1), color=C_ERR, ls=ls, lw=1.3)
        e_med = float(np.median(s.e_chi[s.n == n])) + 1
        top.plot(e_med, noisy["chi_star"], marker="v", ms=5, color=C.INK, ls="none", zorder=6)
        bot.plot(e_med, 100 * mem.gacc[mem.n == n].median(), marker="o", ms=4, color=C.C_IND, mec="white",
                 ls="none", zorder=6)
        handles.append(Line2D([], [], color=C.INK, ls=ls, lw=1.2, label=f"$n = {n}$"))
    top.axhline(noisy["chi_star"], color=C.INK, lw=0.6)
    top.text(1.3, noisy["chi_star"], r"$\chi^*$", va="bottom", fontsize=7, color=C.INK)
    top.set_ylabel(r"Median training $\chi$", color=C_CHI)
    bot.set_ylabel(r"Median $|\delta(\mathbf{a}-\mathbf{a}_\odot)|/|\mathbf{a}|$ [%]", color=C_ERR, fontsize=8)
    _log_percent_axis(bot, ticks=(2, 3, 4, 5, 7, 10, 15, 20, 30))
    for ax in (top, bot):
        ax.set_xscale("log")
        ax.set_xlim(1, epochs)
    top.tick_params(labelbottom=False)
    bot.set_xlabel("Epoch")
    top.set_title(r"(b) This run, all models: median $\chi$(epoch) and 2-kpc error", fontsize=9, loc="left")
    handles += [Line2D([], [], color=C.INK, marker="v", ls="none", ms=5, label=r"median $\chi$-stop epoch"),
                Line2D([], [], color=C.C_IND, marker="o", mec="white", ls="none", ms=4,
                       label=r"$\chi$-stop models (median)")]
    bot.legend(handles=handles, fontsize=6, loc="lower left", ncol=2)
    return fig


# ---------------------------------------------------------------------------
# 03: baryons
# ---------------------------------------------------------------------------

BUDGET_STYLE = {("noisy_chi", "ind"): (C.C_IND, "o", "-", None, r"Noisy $\chi$-stop, individual"),
                ("noisy_chi", "ens10"): (C.C_IND, "s", ":", "white", r"Noisy $\chi$-stop, 10-member ens."),
                ("clean", "ind"): (C.C_CLEAN, "o", "-", None, "Noise-free, individual"),
                ("clean", "ens10"): (C.C_CLEAN, "s", ":", "white", "Noise-free, 10-member ens.")}


def _budget(noisy, clean, budget=None):
    if budget is not None:
        return budget
    return C.budget_table(noisy, clean) if len(noisy["stop"]) or len(clean["members"]) else pd.DataFrame()


def fig_baryon_budget(noisy, clean, budget=None):
    """rho_DM error budget per Sun sphere (columns R = 0.5 / 2 / 4 kpc). Top: sigma_PINN = (q84 -
    q16)/2 across catalogs (68% catalog-bootstrap CI bars), the 10% baryon term sigma_b (shared,
    never / sqrt(K)), the quadrature totals (dashed) and the crossover sigma_PINN = sigma_b
    (triangles, 68% CI as a bar under the sigma_b line). Bottom: bias = median error with its CI,
    over the FIRE truth's total shot noise (a shared bias floor, +-1 sigma)."""
    budget = _budget(noisy, clean, budget)
    xo = C.crossover(budget) if len(budget) else pd.DataFrame()
    shot = C.shot_sun(clean["truth"])
    sb = C.sb_sun(clean["truth"])
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True, constrained_layout=True,
                            gridspec_kw=dict(height_ratios=(1.35, 1)))
    k = len(BUDGET_STYLE)
    for j, R in enumerate(R_LIST):
        top, bot = axs[0, j], axs[1, j]
        for i, ((run, level), (color, mk, ls, mfc, _)) in enumerate(BUDGET_STYLE.items()):
            d = (budget[(budget.run == run) & (budget.level == level) & (budget.R == R)].sort_values("n")
                 if len(budget) else budget)
            if not len(d):
                continue
            x = d.n.to_numpy(float) * _dodge(i, k, 0.04)
            kw = dict(color=color, marker=mk, ms=3.2, mfc=mfc or color, ls=ls, lw=1.0, elinewidth=0.7, capsize=0)
            top.errorbar(x, 100 * d.sigma_pinn, yerr=[100 * (d.sigma_pinn - d.sigma_lo),
                                                       100 * (d.sigma_hi - d.sigma_pinn)], **kw)
            top.plot(d.n, 100 * d.total, color=color, ls="--", lw=0.9 if level == "ind" else 0.6,
                     alpha=1.0 if level == "ind" else 0.6)
            bot.errorbar(x, 100 * d.bias, yerr=[100 * (d.bias - d.bias_lo), 100 * (d.bias_hi - d.bias)], **kw)
        top.axhline(100 * sb[R], color=C.C_BARYON, lw=1.3, zorder=2)
        notes = []
        for i, ((run, level), (color, *_)) in enumerate(BUDGET_STYLE.items()):
            r = xo[(xo.run == run) & (xo.level == level) & (xo.R == R)] if len(xo) else xo
            if not len(r):
                continue
            r = r.iloc[0]
            if r.status == "none":
                notes.append((color, level, "none in range"))
                continue
            top.plot(r.n_cross, 100 * sb[R], marker="v", ms=6, color=color, mec="white", mew=0.6, ls="none",
                     zorder=7)
            lo, hi = r.get("n_cross_lo", np.nan), r.get("n_cross_hi", np.nan)
            if np.isfinite(lo) and np.isfinite(hi):
                top.plot([lo, hi], [100 * sb[R] * (0.9 - 0.05 * i)] * 2, color=color, lw=2.0, alpha=0.6,
                         solid_capstyle="butt")
            notes.append((color, level, f"$n_\\times$ = {r.n_cross:.0f}" + (" (non-mono.)" if r.nonmonotonic
                                                                            else "")))
        for i, (color, level, txt) in enumerate([nt for nt in notes if nt[1] == "ind"]):
            top.text(0.04, 0.03 + 0.075 * i, f"individual: {txt}", transform=top.transAxes, fontsize=5.5,
                     color=color, va="bottom")
        bot.axhspan(-100 * shot[R], 100 * shot[R], color=C.INK, alpha=0.12, lw=0, zorder=0)
        bot.axhline(0, color=C.INK, lw=0.6)
        top.set_yscale("log")
        lo, hi = top.get_ylim()
        top.set_ylim(min(lo, 100 * sb[R] * 0.6), hi)
        _log_percent_axis(top, ticks=(1, 2, 3, 5, 10, 20, 30, 50, 100, 200))
        top.set_title(rf"$R = {R:g}$ kpc Sun sphere ($\sigma_b$ = {100 * sb[R]:.1f}%)", fontsize=8.5,
                      loc="left")
        for ax in (top, bot):
            _n_axis(ax)
            _real_catalog(ax, text=ax is bot and j == 0)
        top.set_xlabel("")
    axs[0, 0].set_ylabel(r"$\rho_{\rm DM}$ scatter $\sigma_{\rm PINN}$ [%]")
    axs[1, 0].set_ylabel(r"$\rho_{\rm DM}$ bias (median) [%]")
    hs = [Line2D([], [], color=c, marker=mk, ms=3.2, mfc=mfc or c, ls=ls, lw=1.0, label=lab)
          for c, mk, ls, mfc, lab in BUDGET_STYLE.values()]
    hs += [Line2D([], [], color=C.C_BARYON, lw=1.3, label=r"$\sigma_b$: 10% of $\rho_b$ (shared)"),
           Line2D([], [], color=C.INK, ls="--", lw=0.9, label=r"total $\sqrt{\sigma_{\rm PINN}^2+\sigma_b^2}$"),
           Line2D([], [], color=C.INK, marker="v", ls="none", ms=5, label=r"crossover $\sigma_{\rm PINN}=\sigma_b$"),
           Patch(color=C.INK, alpha=0.12, lw=0, label="truth shot noise (total, $\\pm1\\sigma$)"), H_REAL]
    fig.legend(handles=hs, loc="outside lower center", ncol=5, fontsize=6.2, frameon=False,
               title="bars: 68% catalog-bootstrap CI", title_fontsize=6.2)
    return fig


def fig_rhodm_vs_n_baryon(noisy, clean, budget=None):
    """rho_DM error vs n per Sun sphere, rows noisy chi-stop / clean (individual models). Shaded:
    true baryons subtracted (oracle), 50% / 90%; light dashed: the 90% interval after convolving
    with the 10% baryon term N(0, sigma_b) (exact mixture quantiles), thin solid: its median."""
    budget = _budget(noisy, clean, budget)
    sb = C.sb_sun(clean["truth"])
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey="col", constrained_layout=True)
    rows = (("noisy_chi", noisy["chi"]["members"], C.C_IND, r"Noisy, $\chi$-stop"),
            ("clean", clean["members"], C.C_CLEAN, "Noise-free (clean run)"))
    for i, (run, mem, color, lab) in enumerate(rows):
        for j, R in enumerate(R_LIST):
            ax, col = axs[i, j], f"rhodm{R:g}"
            _qband(ax, mem, col, color, fill=True)
            d = (budget[(budget.run == run) & (budget.level == "ind") & (budget.R == R)].sort_values("n")
                 if len(budget) else budget)
            if len(d):
                for qc in ("cq5", "cq95"):
                    ax.plot(d.n, 100 * d[qc], color=C.C_BARYON, ls="--", lw=0.8, alpha=0.8)
                ax.plot(d.n, 100 * d.cq50, color=C.C_BARYON, lw=0.9)
            ax.axhline(0, color=C.INK, lw=0.6)
            _real_catalog(ax, text=(i, j) == (1, 0))
            _n_axis(ax)
            if i == 0:
                ax.set_xlabel("")
                ax.set_title(rf"$R = {R:g}$ kpc ($\sigma_b$ = {100 * sb[R]:.1f}%)", fontsize=8.5, loc="left")
            if not len(mem):
                _no_data(ax)
        axs[i, 0].set_ylabel(f"{lab}\n" + r"$\langle\rho_{\rm DM}\rangle$ error [%]")
    hs = [Line2D([], [], color=C.C_IND, lw=1.4, label=r"Noisy $\chi$-stop (median, true baryons)"),
          Line2D([], [], color=C.C_CLEAN, lw=1.4, label="Noise-free (median, true baryons)"),
          Patch(color=C.INK, alpha=0.35, lw=0, label="50% of models"),
          Patch(color=C.INK, alpha=0.15, lw=0, label="90% of models"),
          Line2D([], [], color=C.C_BARYON, lw=0.9, label=r"with 10% baryon error: median"),
          Line2D([], [], color=C.C_BARYON, lw=0.8, ls="--", label="with 10% baryon error: 90%"), H_REAL]
    fig.legend(handles=hs, loc="outside lower center", ncol=4, fontsize=6.3, frameon=False)
    return fig


SIG_LEVELS = (2, 3, 5)                # detection levels marked on the baryon-uncertainty panel


def _budget_rows(budget, run="noisy_chi", R=2.0, level="ind"):
    return budget[(budget.run == run) & (budget.level == level) & (budget.R == R)].set_index("n").sort_index()


def _amp(clean, R):
    """rho_b / rho_DM in the R kpc Sun sphere: sigma_b = f * amp for a fractional baryon error f."""
    t = clean["truth"]["rho"][float(R)]
    return t["baryons"] / t["dark"]


def _baryon_unc_panel(ax, d, amp, ns, f_max=0.30, f_ref=0.10, sig_axis=False, ci=False):
    """Total rho_DM uncertainty sqrt(sigma_PINN(n)^2 + (amp f)^2) vs f, one line per n (ci: band of
    sigma_PINN's 68% bootstrap CI), the baryon term alone (red dashed), the knee sigma_b =
    sigma_PINN (triangles), f_ref (dotted). sig_axis: k-sigma levels y = 100/k (grey dotted) and a
    right axis in detection significance 1 / sigma_tot."""
    f = np.linspace(0, f_max, 121)
    cols = _ncolors(ns)
    for n in ns:
        if n not in d.index:
            continue
        r = d.loc[n]
        lab = f"$n = {n}$" + (" (real: 47)" if n == 50 else "")
        if ci:
            ax.fill_between(100 * f, 100 * np.hypot(r.sigma_lo, amp * f), 100 * np.hypot(r.sigma_hi, amp * f),
                            color=cols[n], alpha=0.25, lw=0)
        ax.plot(100 * f, 100 * np.hypot(r.sigma_pinn, amp * f), color=cols[n], lw=1.4, label=lab)
        fx = r.sigma_pinn / amp
        if fx <= f_max:
            ax.plot(100 * fx, 100 * np.sqrt(2) * r.sigma_pinn, marker="v", ms=5, color=cols[n], mec="white",
                    mew=0.6, ls="none", zorder=6)
    ax.plot(100 * f, 100 * amp * f, color=C.C_BARYON, ls="--", lw=1.0,
            label=rf"baryons alone ($\sigma_b = {amp:.3f}\,f$)")
    ax.axvline(100 * f_ref, color=C.INK, ls=":", lw=0.8)
    ax.set_xlim(0, 100 * f_max)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"baryon density uncertainty $f = \sigma_{\rho_b}/\rho_b$ [%]")
    if sig_axis:
        for k in SIG_LEVELS:
            ax.axhline(100 / k, color=C.REF_GREY, ls=":", lw=0.7, zorder=0)
        ax2 = ax.twinx()
        ax2.set_ylim(ax.get_ylim())
        ks = [k for k in (1, *SIG_LEVELS) if 100 / k <= ax.get_ylim()[1]]
        ax2.set_yticks([100 / k for k in ks])
        ax2.set_yticklabels([rf"${k}\sigma$" for k in ks])
        ax2.minorticks_off()
        ax2.grid(False)
        ax2.set_ylabel(r"significance of $\rho_{\rm DM} > 0$ (bias removed)")
        return ax2


def fig_rhodm_vs_baryon_unc(noisy, clean, budget=None, R=2.0, ns=(50, 200, 1000, 2000), run="noisy_chi",
                            f_max=0.30):
    """Total rho_DM uncertainty in the R kpc Sun sphere vs the fractional baryon uncertainty f, one
    line per n: sqrt(sigma_PINN(n)^2 + (f rho_b / rho_DM)^2) for the individual models of `run`.
    Band: sigma_PINN's 68% catalog-bootstrap CI (budget_table) carried through the quadrature sum.
    Red dashed: the baryon term alone. Triangles: f where sigma_b = sigma_PINN (the curve's knee,
    total = sqrt(2) sigma_PINN), drawn when f <= f_max. Dotted: the 10% used in the other figures."""
    budget = _budget(noisy, clean, budget)
    fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
    _baryon_unc_panel(ax, _budget_rows(budget, run, R), _amp(clean, R), ns, f_max, ci=True)
    ax.set_ylabel(r"$\langle\rho_{\rm DM}\rangle$ uncertainty, $\sqrt{\sigma_{\rm PINN}^2+\sigma_b^2}$ [%]")
    ax.set_title(rf"$\rho_{{\rm DM}}$ within {R:g} kpc, noisy $\chi$-stop", fontsize=8.5, loc="left")
    ax.legend(fontsize=6.5, loc="upper left")
    return fig


def fig_rhodm_detection(noisy, clean, budget=None, R=2.0, ns=(50, 200, 1000, 2000), run="noisy_chi",
                        f_ref=0.10, f_max=0.30):
    """Paper figure, rho_DM in the R kpc Sun sphere for the individual models of `run`.
    (a) signed error vs n: median (= bias), central 68% with true baryons subtracted (shaded) and
        after a fractional baryon error f_ref (q16 / q84 of the convolved distribution, dashed); the
        line -100% is rho_DM_hat = 0 (no dark matter).
    (b) the 68% half-width (sigma_PINN, with f added in quadrature) vs f, one line per n, with the
        detection significance 1 / sigma_tot on the right axis (bias assumed known and removed)."""
    budget = _budget(noisy, clean, budget)
    d, amp, col = _budget_rows(budget, run, R), _amp(clean, R), f"rhodm{R:g}"
    mem = C.level_df(C._run_res(run, noisy, clean), "ind")
    q = mem.groupby("n")[col].quantile([0.16, 0.50, 0.84]).unstack()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    x = q.index.to_numpy(float)
    a.fill_between(x, 100 * q[0.16], 100 * q[0.84], color=C.C_IND, alpha=0.3, lw=0,
                   label="68% of models, true baryons")
    from matplotlib import patheffects
    a.plot(x, 100 * q[0.50], color=C.C_IND, lw=1.4, marker="o", ms=2.8, label="median (bias)", zorder=5,
           path_effects=[patheffects.withStroke(linewidth=3.0, foreground="white")])   # markers: the n grid
    for k, qc in enumerate(("cq16", "cq84")):
        a.plot(d.index, 100 * d[qc], color=C.C_BARYON, ls="--", lw=0.9,
               label=f"68% with a {100 * f_ref:.0f}% baryon error" if k == 0 else None)
    a.axhline(0, color=C.INK, lw=0.6)
    a.axhline(-100, color=C.INK, ls="-.", lw=0.8)
    a.text(0.97, -100, r"no dark matter, $\hat\rho_{\rm DM} = 0$", transform=a.get_yaxis_transform(),
           ha="right", va="bottom", fontsize=6.5, color=C.INK)
    _n_axis(a)
    _real_catalog(a)
    a.set_ylim(-115, None)
    a.set_ylabel(r"$\langle\rho_{\rm DM}\rangle$ error [%]")
    a.set_title(rf"(a) Error of $\langle\rho_{{\rm DM}}\rangle$ within {R:g} kpc", fontsize=8.5, loc="left")
    a.legend(fontsize=6.3, loc="upper right")
    _baryon_unc_panel(b, d, amp, ns, f_max, f_ref, sig_axis=True)
    b.set_ylabel(r"$\langle\rho_{\rm DM}\rangle$ uncertainty, $\sqrt{\sigma_{\rm PINN}^2+\sigma_b^2}$ [%]")
    b.set_title("(b) Uncertainty vs baryon uncertainty", fontsize=8.5, loc="left")
    b.legend(fontsize=6.3, loc="upper left")
    return fig


def _f_for_sigma(sp, amp, k):
    """Largest baryon fraction f with sqrt(sp^2 + (amp f)^2) <= 1/k (None: unreachable)."""
    t = 1.0 / k
    return np.sqrt(t * t - sp * sp) / amp if sp < t else None


def table_rhodm_detection(noisy, clean, budget=None, R=2.0, ns=(50, 100, 200, 500, 1000, 2000), run="noisy_chi",
                          f_ref=0.10) -> str:
    """AASTeX deluxetable of the rho_DM detection budget in the R kpc Sun sphere (individual models
    of `run`): bias and sigma_PINN with 68% catalog-bootstrap CIs, sigma_tot at f_ref, the detection
    significance 1 / sigma_tot at f_ref and at f = 0, and the largest f giving 3 and 5 sigma."""
    budget = _budget(noisy, clean, budget)
    d, amp = _budget_rows(budget, run, R), _amp(clean, R)
    pm = lambda v, lo, hi: rf"${100 * v:+.0f}^{{+{100 * (hi - v):.0f}}}_{{-{100 * (v - lo):.0f}}}$"   # noqa: E731
    sg = lambda v, lo, hi: rf"${100 * v:.0f}^{{+{100 * (hi - v):.0f}}}_{{-{100 * (v - lo):.0f}}}$"   # noqa: E731
    rows = []
    for n in ns:
        r = d.loc[n]
        tot = np.hypot(r.sigma_pinn, amp * f_ref)
        fk = [_f_for_sigma(r.sigma_pinn, amp, k) for k in (3, 5)]
        rows.append(" & ".join([f"{n}", pm(r.bias, r.bias_lo, r.bias_hi), sg(r.sigma_pinn, r.sigma_lo, r.sigma_hi),
                                f"{100 * tot:.0f}", f"{1 / tot:.1f}", f"{1 / r.sigma_pinn:.1f}",
                                *("\\nodata" if v is None else f"{100 * v:.0f}" for v in fk)]) + r" \\")
    fr = f"{100 * f_ref:.0f}"
    return "\n".join([
        "%% Generated by galactoPINNs/clean_experiments/fire_sims_v2/aa_realistic_noise/plots.py",
        "%% (table_rhodm_detection). Re-generating overwrites hand edits.",
        r"\begin{deluxetable}{cccccccc}",
        r"\tablecaption{Recovery of the mean dark matter density within " f"{R:g}" r"\kpc{} of the observer from mock "
        r"catalogs with realistic noise (Figure~\ref{fig:rhodm-detection}). For each $n$: 100 catalogs, 10 networks each. "
        r"Bias: median signed error of $\langle\rhodm\rangle$ with the true baryons subtracted. $\sigma_{\rm PINN}$: "
        r"half-width of the central 68\% of the 1000 networks. Uncertainties on both are 68\% intervals from resampling "
        r"catalogs. $\sigma_{\rm tot}$: $\sigma_{\rm PINN}$ and a " + fr + r"\% error on the baryon density added in "
        r"quadrature. $S$: significance of $\rhodm > 0$, $1/\sigma_{\rm tot}$, assuming the bias is known and removed; "
        r"for a perfect baryon model ($f = 0$) and for $f = " + fr + r"\%$. $f_{3\sigma}$, $f_{5\sigma}$: largest "
        r"fractional baryon uncertainty that still gives a $3\sigma$ or $5\sigma$ detection (\nodata: not reached for "
        r"any $f$). All quantities in \% except $S$ (in units of $\sigma$).\label{tab:rhodm-detection}}",
        r"\tablehead{\colhead{$n$} & \colhead{Bias} & \colhead{$\sigma_{\rm PINN}$} & "
        r"\colhead{$\sigma_{\rm tot}$} & \colhead{$S$} & \colhead{$S$} & \colhead{$f_{3\sigma}$} & "
        r"\colhead{$f_{5\sigma}$} \\ \colhead{} & \colhead{(\%)} & \colhead{(\%)} & "
        r"\colhead{($f = " + fr + r"\%$)} & \colhead{($f = " + fr + r"\%$)} & \colhead{($f = 0$)} & "
        r"\colhead{(\%)} & \colhead{(\%)}}",
        r"\startdata",
        *rows,
        r"\enddata",
        r"\end{deluxetable}", ""])


def fig_density_vs_R(res, n_show=SHOW_N, K=10, color=C.C_IND, label=r"$\chi$-stop model"):
    """<rho_tot> and <rho_DM> = <rho_tot>_pred - <rho_b>_true in 0.5-kpc spheres on the Sun-GC line
    (midplane, y = 0) for one run (res = noisy['chi'] or the clean dict). Truth band: the TOTAL
    shot noise (with true baryons subtracted, the particle realization's floor). rho_DM row: the
    90% interval after convolving the individual models with the 10% baryon term (absolute S_j =
    0.1 rho_b,j, dashed) and the coherent truth -/+ S_j (one shared factor for all spheres)."""
    t = res["truth"]
    R, lr = t["line_R"], t["line_rho"]
    S, shot = C.sb_line_abs(t), lr["total"][:, 1]
    n_show = [n for n in _show(list(res["curves"]), n_show) if "line_rho" in res["curves"][n]]
    fig, axs = plt.subplots(2, max(1, len(n_show)), figsize=(2.4 * max(1, len(n_show)) + 0.2, 4.4), sharex=True,
                            sharey="row", constrained_layout=True, squeeze=False)
    rows = (("total", lambda rho: rho), ("dark", lambda rho: rho - lr["baryons"][None, :, 0]))
    for j, n in enumerate(n_show):
        for i, (comp, f) in enumerate(rows):
            ax = axs[i, j]
            _pulsar_span(ax, res, n, coord="R_gal")
            ens = res["ens_curves"][n].get(K, {}).get("line_rho")
            for arr, c, fill in ((res["curves"][n]["line_rho"], color, True), (ens, C.C_ENS, False)):
                if arr is not None and len(arr):
                    C.band(ax, R, C.curve_quantiles(f(arr)), c, fill=fill, outline=(90,))
            m = lr[comp][:, 0]
            ax.fill_between(R, m - shot, m + shot, color=C.INK, alpha=0.15, lw=0)
            ax.plot(R, m, color=C.INK, lw=1.2)
            if "nfw_curves" in res:    # top: NFW alone as the total mass; bottom: the halo's own density
                ax.plot(R, res["nfw_curves"]["line_rho"], color=C.REF_GREY, ls="--", lw=1.0)
            ax.axvline(R_SUN, color=C.INK, ls=":", lw=0.6)
            if i == 0:
                ax.set_yscale("log")
                neg = np.mean(res["curves"][n]["line_rho"] <= 0)   # not drawable on a log axis
                ax.set_title(f"$n = {n}$" + (f"  ({100 * neg:.1f}% of values < 0)" if neg > 0 else ""),
                             fontsize=9, loc="left")
            else:
                cq = C.conv_quantiles_cols(f(res["curves"][n]["line_rho"]), S, (0.05, 0.95))
                for v in cq:
                    ax.plot(R, v, color=C.C_BARYON, ls=":", lw=1.0)
                for sgn in (-1, 1):
                    ax.plot(R, m + sgn * S, color=C.INK, ls="-.", lw=0.6)
                ax.axhline(0, color=C.INK, lw=0.6)
                ax.set_xlabel("Galactocentric $R$ [kpc]")
    if not n_show:
        _no_data(axs[0, 0]), _no_data(axs[1, 0])
    axs[0, 0].set_ylabel(r"$\langle\rho_{\rm tot}\rangle_{0.5\,{\rm kpc}}$ [M$_\odot$ pc$^{-3}$]")
    axs[1, 0].set_ylabel(r"$\langle\rho_{\rm DM}\rangle_{0.5\,{\rm kpc}}$ [M$_\odot$ pc$^{-3}$]")
    hs = [Line2D([], [], color=color, lw=1.4, label=f"{label} (median)"),
          Patch(color=color, alpha=0.35, lw=0, label="50% of models"),
          Patch(color=color, alpha=0.15, lw=0, label="90% of models"),
          Line2D([], [], color=C.C_ENS, lw=1.4, label=f"{K}-member ensemble (median)"),
          Line2D([], [], color=C.C_ENS, lw=0.8, ls="--", label="90% of ensembles"),
          Line2D([], [], color=C.INK, lw=1.2, label=r"FIRE truth ($\pm1\sigma$ total shot noise)"),
          Line2D([], [], color=C.REF_GREY, ls="--", lw=1.0, label="NFW alone (top) / NFW halo density (bottom)"),
          Line2D([], [], color=C.C_BARYON, ls=":", lw=1.0, label="90% with the 10% baryon error"),
          Line2D([], [], color=C.INK, ls="-.", lw=0.6, label=r"truth $\mp 0.1\,\rho_b(R)$ (coherent)")]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, fontsize=6.3, frameon=False, title_fontsize=6.5,
               title="Note: 10% baryon error optimistic inside the solar circle; "
                     r"shot noise > baryon term at $R \geq 10$ kpc")
    return fig


# ---------------------------------------------------------------------------
# 04: rotation curve, diagnostics
# ---------------------------------------------------------------------------

def fig_noisy_rotation_curve_sun(noisy, clean, n_show=SHOW_N, K=10, r_max=R_S):
    """Local rotation curve: the 20-degree wedge centred on the Sun's azimuth, observer-referenced
    (a - a_pred(x_sun) + a_sun,true, as clean), for the chi-stop models, their K-member ensembles
    and the clean twins' median. Only R < r_s = 15.62 kpc (the input-feature switch; STATUS.md)."""
    res, kind = noisy["chi"], "vc_sun"
    t = res["truth"]
    ok = t["ring_R"] < r_max
    R, vt = t["ring_R"][ok], t[kind][ok]
    n_show = [n for n in _show(list(res["curves"]), n_show) if kind in res["curves"][n]]
    fig, axs = plt.subplots(2, max(1, len(n_show)), figsize=(2.4 * max(1, len(n_show)), 3.9), sharex=True,
                            sharey="row", constrained_layout=True, squeeze=False,
                            gridspec_kw=dict(height_ratios=(2, 1)))
    tk = twin_keys(noisy)
    for j, n in enumerate(n_show):
        top, bot = axs[0, j], axs[1, j]
        for ax in (top, bot):          # the span marks data coverage only along the Sun's azimuth
            _pulsar_span(ax, res, n)
        ens = res["ens_curves"][n].get(K, {}).get(kind)
        for arr, color, fill in ((res["curves"][n][kind][:, ok], C.C_IND, True),
                                 (ens[:, ok] if ens is not None else None, C.C_ENS, False)):
            if arr is None or not len(arr):
                continue
            C.band(top, R, C.curve_quantiles(arr), color, fill=fill, outline=(90,))
            C.band(bot, R, C.curve_quantiles(arr / vt[None] - 1.0), color, scale=100, fill=fill, outline=(90,))
        cats = tk.catalog[tk.n == n].to_numpy() if len(tk) else []
        if len(cats) and n in clean["curves"] and kind in clean["curves"][n]:
            arr = clean["curves"][n][kind][_twin_rows(clean, n, cats)][:, ok]
            with np.errstate(all="ignore"):
                top.plot(R, np.nanmedian(arr, 0), color=C.C_CLEAN, lw=1.1, zorder=6)
                bot.plot(R, 100 * np.nanmedian(arr / vt[None] - 1, 0), color=C.C_CLEAN, lw=1.1, zorder=6)
        top.plot(R, vt, color=C.INK, lw=1.2)
        bot.axhline(0, color=C.INK, lw=0.6)
        if kind in res.get("nfw_curves", {}):
            top.plot(R, res["nfw_curves"][kind][ok], color=C.REF_GREY, ls="--", lw=1.0)
            bot.plot(R, 100 * (res["nfw_curves"][kind][ok] / vt - 1), color=C.REF_GREY, ls="--", lw=1.0)
        for ax in (top, bot):
            ax.axvline(R_SUN, color=C.INK, ls=":", lw=0.6)
            ax.set_xlim(R[0] - 0.5, r_max)
        top.set_title(f"$n = {n}$" + r", Sun's azimuth $\pm10^\circ$", fontsize=9, loc="left")
        bot.set_xlabel("Galactocentric $R$ [kpc]")
    if not n_show:
        _no_data(axs[0, 0])
    axs[0, 0].set_ylabel(r"$v_c$ [km s$^{-1}$]")
    axs[1, 0].set_ylabel(r"$\Delta v_c / v_c$ [%]")
    hs = _legend_handles(K)            # curve figures outline only the ensembles' 90% range
    extra = [Line2D([], [], color=C.C_CLEAN, lw=1.1, label="Noise-free twin (median)"),
             Line2D([], [], color=C.INK, lw=1.2, label="FIRE truth"), H_NFW]
    fig.legend(handles=hs[:4] + [hs[5]] + extra, loc="outside lower center", ncol=4, fontsize=6.3, frameon=False)
    return fig


def fig_noisy_diagnostics(noisy, clean, n_show=SHOW_N):
    """(a) error vs the catalog's information sum 1/sigma^2 (per catalog: median chi-stop member;
    filled = holds >= 1 pulsar at the smallest real sigma, J1713+0747's 0.118 mm/s/yr; rho_s =
    Spearman); (b) the same error vs the catalog's realized noise level chi_noise = mean|eps|
    (lucky noise -> late stop, unlucky -> fits noise; PLAN.md section 3.3); (c) ensemble coverage:
    fraction of catalogs whose K = 10 ensemble error is within the member spread (all members see
    one noisy catalog, so this under-covers; clean dashed; rho2 is not drawn: with true baryons its
    coverage equals rhodm2's); (d) median chi(epoch) per n; (e) median error vs ensemble size K,
    chi-stop vs epoch 2500; (f) pulls by sigma decile of the 47 real pulsars: median over models of
    mean |pred - y_noisy| / sigma (a model that ignores the noise sits at E|eps| = sqrt(2/pi); below
    it at small sigma = fitting the precise pulsars' noise)."""
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9), constrained_layout=True)
    (a, b, c), (d, e, f) = axs
    ns = _ns(noisy)
    if not ns:
        for ax in axs.ravel():
            _no_data(ax)
        return fig
    show = _show(ns, n_show)
    col = _ncolors(ns)
    mem = noisy["chi"]["members"]
    per = mem.groupby(["n", "catalog"]).agg(gacc=("gacc", "median"), s2=("sum_inv_sig2", "first"),
                                            nmin=("n_sigmin", "first"),
                                            chi_noise=("chi_noise", "first")).reset_index()
    for n in show:
        t = per[per.n == n]
        r = C._spearman(t.s2, t.gacc)[0]
        has = t.nmin > 0
        a.scatter(t.s2[has], 100 * t.gacc[has], s=9, color=col[n], lw=0.6,
                  label=f"$n = {n}$" + (rf", $\rho_s$ = {r:+.2f}" if np.isfinite(r) else ""))
        a.scatter(t.s2[~has], 100 * t.gacc[~has], s=9, facecolor="white", edgecolor=col[n], lw=0.6)
        r = C._spearman(t.chi_noise, t.gacc)[0]
        b.scatter(t.chi_noise, 100 * t.gacc, s=9, color=col[n], lw=0,
                  label=f"$n = {n}$" + (rf", $\rho_s$ = {r:+.2f}" if np.isfinite(r) else ""))
    a.set_xscale("log")
    for ax in (a, b):
        ax.set_yscale("log")
        _log_percent_axis(ax, ticks=(2, 3, 4, 5, 7, 10, 15, 20, 30, 50))
    a.set_xlabel(r"$\sum 1/\sigma_i^2$ of the catalog [(mm s$^{-1}$ yr$^{-1}$)$^{-2}$]")
    a.set_ylabel(r"Median member " + LAB_GACC)
    hs, ls_ = a.get_legend_handles_labels()
    hs += [Line2D([], [], color=C.INK, marker="o", ls="none", ms=3.5, label=r"holds $\sigma_{\min}$ (J1713-like)"),
           Line2D([], [], color=C.INK, marker="o", mfc="white", ls="none", ms=3.5, label=r"no $\sigma_{\min}$ copy")]
    a.legend(handles=hs, fontsize=5.5, loc="upper right")
    b.axvline(noisy["chi_star"], color=C.INK, ls="--", lw=0.6)
    b.set_xlabel(r"$\chi_{\rm noise}$ = mean$|\epsilon|$ of the catalog")
    b.set_ylabel(r"Median member " + LAB_GACC)
    b.legend(fontsize=5.5, loc="upper right")

    for res, ls, tag in ((noisy["chi"], "-", r"noisy $\chi$-stop"), (clean, "--", "noise-free")):
        cov = C.coverage_check(res)
        if tag == "noise-free" and len(cov):
            cov = cov.loc[cov.index.isin(ns)] if len(ns) else cov
        if not len(cov):
            continue
        for cc_, mk, color in (("cover_gacc", "o", C.C_IND), ("cover_rhodm2", "^", C.C_END)):
            if cov[cc_].notna().any():
                c.plot(cov.index, 100 * cov[cc_], color=color, ls=ls, marker=mk, ms=3, lw=1.0,
                       mfc="white" if ls == "--" else color,
                       label=f"{cc_.removeprefix('cover_')}, {tag}")
    c.axhline(68.3, color=C.INK, ls=":", lw=0.8)
    c.text(0.97, 68.3, "68%", transform=c.get_yaxis_transform(), ha="right", va="bottom", fontsize=6)
    c.set_ylim(-4, 104)
    c.set_ylabel("Ensemble error within\nmember spread [%]")
    c.legend(fontsize=5.5, loc="best")
    _n_axis(c)
    _real_catalog(c)

    epochs = 1
    for n in ns:
        chi = noisy["chi_traj"][n]
        epochs = max(epochs, len(chi))
        d.plot(np.arange(1, len(chi) + 1), np.median(chi, axis=1), color=col[n], lw=1.0, label=f"{n}")
    d.axhline(noisy["chi_star"], color=C.INK, ls="--", lw=0.8)
    d.set_xscale("log")
    d.set_xlim(1, epochs)
    d.set_xlabel("Epoch")
    d.set_ylabel(r"Median member $\chi$")
    d.legend(title="$n$", fontsize=5.5, title_fontsize=6, ncol=2, loc="upper right")

    for n in show:
        for res, ls, mfc in ((noisy["chi"], "-", None), (noisy["end"], "--", "white")):
            q = C.quantiles(res["ensembles"][res["ensembles"].n == n], "gacc", by="K")
            e.plot(q.index, 100 * q.q50, color=col[n], ls=ls, marker="o", ms=3.5, mfc=mfc or col[n], lw=1.0)
        if n in set(clean["members"].n):
            ce = twin_clean(noisy, clean, level="ind")
            ce = clean["ensembles"].merge(ce[["n", "catalog"]].drop_duplicates(), on=["n", "catalog"])
            q = C.quantiles(ce[ce.n == n], "gacc", by="K")
            if len(q):
                e.plot(q.index, 100 * q.q50, color=col[n], ls=":", lw=1.0)
    e.set_xscale("log"), e.set_xticks(C.ENS_K), e.set_xticklabels(map(str, C.ENS_K)), e.minorticks_off()
    e.set_yscale("log")
    _log_percent_axis(e, ticks=(2, 3, 4, 5, 7, 10, 15, 20, 30, 50))
    e.set_xlabel("Ensemble size $K$")
    e.set_ylabel("Median " + LAB_GACC)
    hs = [Line2D([], [], color=col[n], lw=1.0, label=f"$n = {n}$") for n in show]
    hs += [Line2D([], [], color=C.INK, marker="o", ms=3.5, lw=1.0, label=r"$\chi$-stop"),
           Line2D([], [], color=C.INK, marker="o", mfc="white", ms=3.5, ls="--", lw=1.0, label="epoch 2500"),
           Line2D([], [], color=C.INK, ls=":", lw=1.0, label="noise-free twin")]
    e.legend(handles=hs, fontsize=5.5, ncol=2, loc="upper right")

    pl = noisy["pulls"]
    pn = [show[0], show[-1]] if len(show) > 1 else show[:1]
    for n, ls in zip(pn, ("-", "--")):
        q = pl[pl.n == n].groupby(["variant", "decile"]).pull_mabs.median()
        for v, color in (("chi", C.C_IND), ("end", C.C_END), ("twin", C.C_CLEAN)):
            if v in q.index.get_level_values(0):
                y = q.loc[v]
                f.plot(y.index.to_numpy() + 1, y.to_numpy(), color=color, ls=ls, marker="o", ms=2.5, lw=1.0)
    f.axhline(C.CHI_STAR, color=C.INK, ls=":", lw=0.8)
    f.set_xticks(range(1, 11))
    f.set_xlabel(r"$\sigma$ decile (1 = most precise)")
    f.set_ylabel(r"Median of mean $|{\rm pred} - y_{\rm noisy}|/\sigma$")
    hs = [Line2D([], [], color=C.C_IND, lw=1.0, label=r"$\chi$-stop"),
          Line2D([], [], color=C.C_END, lw=1.0, label="epoch 2500"),
          Line2D([], [], color=C.C_CLEAN, lw=1.0, label="noise-free twin"),
          Line2D([], [], color=C.INK, ls=":", lw=0.8, label=r"$E|\epsilon| = \sqrt{2/\pi}$")]
    hs += [Line2D([], [], color=C.INK, ls=ls, lw=1.0, label=f"$n = {n}$") for n, ls in zip(pn, ("-", "--"))]
    f.legend(handles=hs, fontsize=5.5, ncol=2, loc="lower right")
    for ax, tag in zip(axs.ravel(), "abcdef"):
        ax.set_title(f"({tag})", fontsize=8, loc="left")
    return fig


# ---------------------------------------------------------------------------

def figures(noisy, clean, budget=None, loo=LOO_REF):
    """(name, thunk) for every figure; the budget table is computed once for the baryon figures."""
    state = {}

    def bud():
        if "b" not in state:
            state["b"] = _budget(noisy, clean, budget)
        return state["b"]

    return [("noisy_error_vs_n", lambda: fig_noisy_error_vs_n(noisy, clean)),
            ("noisy_error_vs_n_paper", lambda: fig_noisy_error_vs_n(noisy, clean, K=None, n_panels=2,
                                                                     ylims={"rho2": (-15, 25)}, crossed=False)),
            ("noisy_cost_of_noise", lambda: fig_noisy_cost_of_noise(noisy, clean)),
            ("chi_stop_stats", lambda: fig_chi_stop_stats(noisy)),
            ("chi_stop_overfit", lambda: fig_chi_stop_overfit(noisy, loo)),
            ("chi_stop_overfit_paper", lambda: fig_chi_stop_overfit_paper(loo)),
            ("baryon_budget", lambda: fig_baryon_budget(noisy, clean, bud())),
            ("rhodm_vs_n_baryon", lambda: fig_rhodm_vs_n_baryon(noisy, clean, bud())),
            ("rhodm_vs_baryon_unc", lambda: fig_rhodm_vs_baryon_unc(noisy, clean, bud())),
            ("rhodm_detection", lambda: fig_rhodm_detection(noisy, clean, bud())),
            ("density_vs_R_noisy", lambda: fig_density_vs_R(noisy["chi"])),
            ("density_vs_R_clean", lambda: fig_density_vs_R(clean, color=C.C_CLEAN, label="Noise-free model")),
            ("noisy_rotation_curve_sun", lambda: fig_noisy_rotation_curve_sun(noisy, clean)),
            ("noisy_diagnostics", lambda: fig_noisy_diagnostics(noisy, clean))]


def main():
    global FIGS
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=RESULTS, help="noisy results dir (shards/, cache/)")
    ap.add_argument("--figs", type=Path, default=FIGS, help="output dir for *.pdf / *.png")
    ap.add_argument("--cache", type=Path, default=None, help="noisy cache dir (default <results>/cache)")
    ap.add_argument("--only", nargs="*", default=None, help="figure names to render (default: all)")
    args = ap.parse_args()
    FIGS = args.figs
    C.apply_style()
    noisy = C.load_noisy(results=args.results, cache_dir=args.cache)
    if not len(noisy["stop"]):
        raise SystemExit(f"no noisy shards in {args.results / 'shards'} yet")
    clean = C.load_clean(verbose=False)
    failed = []
    for name, fn in figures(noisy, clean):
        if args.only and name not in args.only:
            continue
        try:
            fig = fn()
        except Exception:                                                    # noqa: BLE001
            traceback.print_exc()
            failed.append(name)
            continue
        print("wrote", save(fig, name))
        plt.close(fig)
    if not args.only or "rhodm_detection_table" in args.only:
        out = FIGS / "rhodm_detection_table.tex"
        out.write_text(table_rhodm_detection(noisy, clean))
        print("wrote", out)
    if failed:
        raise SystemExit(f"figures FAILED: {failed}")


if __name__ == "__main__":
    main()

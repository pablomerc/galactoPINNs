#!/usr/bin/env python
"""Figures of the clean-data recovery run. The notebooks call these functions;
`python plots.py` renders all of them from whatever shards exist (figs/*.pdf, *.png).

Bands everywhere: median line, 50% (25-75th percentile) and 90% (5-95th) shaded.
Individual models = all members of every catalog on disk; ensembles = per-catalog
means of the first K members' raw predictions (common.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

N_TICKS = (50, 100, 200, 500, 1000, 2000)
R_SUN = 8.1
R_S = 15.62     # kpc: r0 of the 5-D spherical input features (interior/exterior switch)
ZOOM_N = (1000, 2000)
# error_vs_n insets over ZOOM_N, y range [%]; rho_DM limits = 3.11 x rho_tot (same visual scale)
ZOOM = dict(rho2=(-3, 7), rhodm2=(-9, 22))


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


def _legend_handles(K, extra=()):
    """Proxy handles that spell out the band encoding (shaded = individual, outlined = ensemble)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color=C.C_IND, lw=1.4, label="Individual model (median)"),
         Patch(color=C.C_IND, alpha=0.35, lw=0, label="50% of models"),
         Patch(color=C.C_IND, alpha=0.15, lw=0, label="90% of models"),
         Line2D([], [], color=C.C_ENS, lw=1.4, label=f"{K}-member ensemble (median)"),
         Line2D([], [], color=C.C_ENS, lw=0.8, ls=":", label="50% of ensembles"),
         Line2D([], [], color=C.C_ENS, lw=0.8, ls="--", label="90% of ensembles")]
    return h + list(extra)


def _n_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(N_TICKS)
    ax.set_xticklabels([str(t) for t in N_TICKS])
    ax.minorticks_off()
    ax.set_xlabel("Number of pulsars $n$")


def _zoom_inset(ax, series, col, ylim, n_range=ZOOM_N, ref=None):
    """Upper-right inset: the same bands over n_range on their own y range, boxed on the parent."""
    from matplotlib.patches import ConnectionPatch
    ins = ax.inset_axes((0.57, 0.44, 0.4, 0.42))   # top below the panel-3 note
    for df, color, _, fill in series:
        q = C.quantiles(df[df.n.between(*n_range)], col)
        C.band(ins, q.index.to_numpy(), q, color, scale=100, fill=fill)
    ins.axhline(0, color=C.INK, lw=0.6)
    if ref is not None:
        ins.axhline(ref, color=C.REF_GREY, ls="--", lw=1.0)
    ins.set_xscale("log")
    ins.set_xlim(n_range[0] / 1.05, n_range[1] * 1.05)
    ins.set_xticks(q.index.tolist())
    ins.set_xticklabels([str(n) for n in q.index])
    ins.minorticks_off()
    ins.set_ylim(*ylim)
    ins.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ins.tick_params(labelsize=6, pad=1.5)
    (x0, x1), (y0, y1) = ins.get_xlim(), ins.get_ylim()
    ax.indicate_inset((x0, y0, x1 - x0, y1 - y0), edgecolor=C.INK, alpha=0.5, lw=0.6)
    for xa, xb in ((0, x0), (1, x1)):  # inset's bottom corners -> box's top corners (never crosses the box)
        ax.add_artist(ConnectionPatch((xa, 0), (xb, y1), "axes fraction", "data", axesA=ins, axesB=ax,
                                      color=C.INK, alpha=0.5, lw=0.6))
    return ins


def fig_error_vs_n(res, K=10, logy_acc=True, zoom=None):
    """Headline: 2-kpc acceleration, rho_tot and rho_DM errors vs n.
    zoom = {col: (ymin, ymax)} (e.g. ZOOM) adds an inset over n in ZOOM_N to the rho2 / rhodm2 panels."""
    mem, ens = res["members"], res["ensembles"]
    ens = ens[ens.K == K]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    panels = (("gacc", r"$|\delta(\mathbf{a}-\mathbf{a}_\odot)|\,/\,|\mathbf{a}|$ [%]", False),
              ("rho2", r"$\langle\rho_{\rm tot}\rangle$ error [%]", True),
              ("rhodm2", r"$\langle\rho_{\rm DM}\rangle$ error [%]", True))
    series = ((mem, C.C_IND, "Individual model", True), (ens, C.C_ENS, f"{K}-member ensemble", False))
    for ax, (col, ylab, signed) in zip(axs, panels):
        for df, color, lab, fill in series:
            q = C.quantiles(df, col)
            C.band(ax, q.index.to_numpy(), q, color, label=lab, scale=100, fill=fill)
        if signed:
            ax.axhline(0, color=C.INK, lw=0.6)
        _n_axis(ax)
        ax.set_ylabel(ylab)
        if "nfw" in res:
            if col == "gacc":          # on the log axis the baseline always fits: draw it
                ax.axhline(100 * res["nfw"][col], color=C.REF_GREY, ls="--", lw=1.0)
                ax.text(0.97, 100 * res["nfw"][col] * 0.97, "NFW alone", transform=ax.get_yaxis_transform(),
                        ha="right", va="top", fontsize=7, color=C.INK)
            elif col == "rho2":        # NFW potential alone taken as the total mass: far off scale
                ax.text(0.97, 0.03, f"NFW alone: \u2212{abs(100 * res['nfw'][col]):.0f}% (off scale)",
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=C.INK)
            else:                      # DM: the halo's own density vs the FIRE DM (not NFW minus baryons)
                ax.axhline(100 * res["nfw"]["rhohalo2"], color=C.REF_GREY, ls="--", lw=1.0)
                x, tr = ((ZOOM_N[0] / 1.2, ax.transData) if zoom and col in zoom   # end left of the zoom box
                         else (0.97, ax.get_yaxis_transform()))
                ax.text(x, 100 * res["nfw"]["rhohalo2"], "NFW halo density", ha="right", va="top",
                        transform=tr, fontsize=7, color=C.INK)
        if zoom and col in zoom:
            ref = 100 * res["nfw"]["rhohalo2"] if col == "rhodm2" and "nfw" in res else None
            _zoom_inset(ax, series, col, zoom[col], ref=ref)
        if col == "gacc" and logy_acc:
            _log_percent_axis(ax)
    axs[0].set_title(r"Sun-relative acceleration, $|\mathbf{x}-\mathbf{x}_\odot| < 2$ kpc", fontsize=9, loc="left")
    axs[1].set_title("Gauss law, 2 kpc sphere", fontsize=9, loc="left")
    axs[2].set_title("True baryons subtracted", fontsize=9, loc="left")
    t = res["truth"]["rho"][2.0]
    axs[2].text(0.03, 0.97, f"= {t['total'] / t['dark']:.2f} × middle panel", transform=axs[2].transAxes,
                ha="left", va="top", fontsize=7, color=C.INK)
    fig.legend(handles=_legend_handles(K), loc="outside lower center", ncol=6, fontsize=6.5, frameon=False)
    return fig


def _pulsar_span(ax, res, n, coord="R_gal", q=(5, 95)):
    lo, hi = np.percentile(res[coord][n], q)
    ax.axvspan(lo, hi, color="0.92", lw=0, zorder=0)


def fig_rotation_curve(res, n_show=(50, 200, 2000), K=10, kind="vc", r_max=R_S):
    """kind='vc': azimuthal mean over the full ring (the rotation curve; mostly far from the
    pulsars). kind='vc_sun': the 20-degree wedge centred on the Sun's azimuth (local).
    Only R < r_max (default r_s = 15.62 kpc): the network's spherical input features switch from
    interior to exterior form at r_s, and v_c is discontinuous there (STATUS.md, report)."""
    t = res["truth"]
    ok = t["ring_R"] < r_max
    R, vt = t["ring_R"][ok], t[kind][ok]
    n_show = [n for n in n_show if n in res["curves"] and kind in res["curves"][n]]
    fig, axs = plt.subplots(2, len(n_show), figsize=(2.4 * len(n_show), 3.8), sharex=True,
                            sharey="row", constrained_layout=True, squeeze=False,
                            gridspec_kw=dict(height_ratios=(2, 1)))
    for j, n in enumerate(n_show):
        top, bot = axs[0, j], axs[1, j]
        if kind == "vc_sun":       # the span marks data coverage only along the Sun's azimuth
            for ax in (top, bot):
                _pulsar_span(ax, res, n)
        for arr, color, lab, fill in ((res["curves"][n][kind][:, ok], C.C_IND, "Individual model", True),
                                      (res["ens_curves"][n][K][kind][:, ok], C.C_ENS,
                                       f"{K}-member ensemble", False)):
            C.band(top, R, C.curve_quantiles(arr), color, label=lab, fill=fill, outline=(90,))
            C.band(bot, R, C.curve_quantiles(arr / vt[None] - 1.0), color, scale=100, fill=fill,
                   outline=(90,))
        top.plot(R, vt, color=C.INK, lw=1.2, label="FIRE truth")
        bot.axhline(0, color=C.INK, lw=0.6)
        if kind in res.get("nfw_curves", {}):
            top.plot(R, res["nfw_curves"][kind][ok], color=C.REF_GREY, ls="--", lw=1.0, label="NFW alone")
            bot.plot(R, 100 * (res["nfw_curves"][kind][ok] / vt - 1), color=C.REF_GREY, ls="--", lw=1.0)
        for ax in (top, bot):
            ax.axvline(R_SUN, color=C.INK, ls=":", lw=0.6)
            ax.set_xlim(R[0] - 0.5, r_max)
        top.set_title(f"$n = {n}$" + ("" if kind == "vc" else r", Sun's azimuth $\pm10^\circ$"),
                      fontsize=9, loc="left")
        bot.set_xlabel("Galactocentric $R$ [kpc]")
    axs[0, 0].set_ylabel(r"$v_c$ [km s$^{-1}$]")
    axs[1, 0].set_ylabel(r"$\Delta v_c / v_c$ [%]")
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], color=C.INK, lw=1.2, label="FIRE truth"),
             Line2D([], [], color=C.REF_GREY, ls="--", lw=1.0, label="NFW alone")]
    hs = _legend_handles(K)                  # curve figures outline only the ensembles' 90% range
    fig.legend(handles=hs[:4] + [hs[5]] + extra, loc="outside lower center", ncol=7, fontsize=6.3, frameon=False)
    return fig


def _density_line(res, n, K, los):
    """(R, truth {comp: (S, 3)}, individual (M, S), ensembles (E, S), NFW alone (S,) or None) for the
    Sun-GC line of the training-time eval (los=None) or eval_lines.py's line at `los` deg (res['lines'])."""
    if los is None:
        t = res["truth"]
        return (t["line_R"], t["line_rho"], res["curves"][n]["line_rho"], res["ens_curves"][n][K]["line_rho"],
                res.get("nfw_curves", {}).get("line_rho"))
    L = res["lines"]
    i = int(np.flatnonzero(np.isclose(L["los_deg"], los))[0])
    return (L["R"], {c: v[i] for c, v in L["truth"].items()}, L["curves"][n][:, i],
            L["ens_curves"][n][K][:, i], L["nfw"][i])


def _capsule(p0, p1, r, n=24):
    """Outline of the union of radius-r discs centred on the segment p0-p1."""
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    v = np.array([-u[1], u[0]])
    t = np.linspace(-np.pi / 2, np.pi / 2, n)[:, None]
    return np.vstack([p1 + r * (np.cos(t) * u + np.sin(t) * v), p0 - r * (np.cos(t) * u + np.sin(t) * v)])


def _los_schematic(ax, lines, active):
    """To-scale midplane sketch of the lines of sight: GC, Sun, the 2-kpc bubble and each line's
    0.5-kpc spheres (their union, 4.1-12.1 kpc). Rotated by 180 deg so that R grows to the right as
    in the panels (a rotation, so +angle is still counter-clockwise seen from +z). Line `active` in ink."""
    from matplotlib.patches import Circle, Polygon
    rad = 0.5
    for d, cen in zip(lines["los_deg"], lines["centres"]):
        on = bool(np.isclose(d, active))
        xy = -cen[:, :2]
        u = xy[-1] / np.linalg.norm(xy[-1])
        ax.plot([0, xy[0, 0]], [0, xy[0, 1]], color=C.INK if on else "0.6", lw=0.6, ls=":", zorder=1)
        ax.add_patch(Polygon(_capsule(xy[0], xy[-1], rad), closed=True, lw=0.6 if on else 0.4,
                             fc=C.INK if on else "0.88", ec=C.INK if on else "0.6", alpha=0.85 if on else 1.0,
                             zorder=3 if on else 2))
        ax.text(*(xy[-1] + 1.0 * u), deg_label(d), fontsize=6,
                ha="left", va="center", color=C.INK if on else "0.45",
                fontweight="bold" if on else "normal")
    ax.add_patch(Circle((R_SUN, 0.0), 2.0, fill=False, ec=C.C_ENS, lw=0.8, ls="--", zorder=4))
    ax.text(R_SUN, -2.15, "2 kpc", fontsize=5.5, ha="center", va="top", color=C.C_ENS)
    ax.plot(R_SUN, 0.0, marker=r"$\odot$", ms=7, color=C.C_ENS, mew=0.4, zorder=5, ls="none")
    ax.plot(0.0, 0.0, marker="+", ms=5, color=C.INK, mew=0.8, ls="none", zorder=5)
    ax.text(0.0, -0.6, "GC", fontsize=6, ha="center", va="top", color=C.INK)
    ax.set_xlim(-1.0, 14.6)
    ax.set_ylim(-4.0, 4.0)
    ax.set_aspect("equal")
    ax.axis("off")


def deg_label(d):
    return "0°" if d == 0 else f"{d:+.0f}°".replace("-", "−")


def los_tag(d):
    """File-name tag of a line of sight: los0, losp14, losm14."""
    return "los0" if d == 0 else f"los{'p' if d > 0 else 'm'}{abs(d):.0f}"


DENSITY_ZOOM = dict(total=(0.0, 0.15), dark=(-0.05, 0.05))     # Msun/pc^3, linear; clips the inner spheres


def fig_density_vs_R(res, n_show=(50, 200, 2000), K=10, los=None, zoom=None, title=None):
    """<rho_tot> and <rho_DM> = <rho_tot>_pred - <rho_b>_true in 0.5-kpc spheres against particle
    truth with its shot noise. los=None: the Sun-GC line (midplane, y = 0) of the training-time eval;
    los = angle [deg]: eval_lines.py's line through the GC rotated by that angle from the Sun-GC line
    (C.load_lines(res) first), with a to-scale schematic of all the lines. zoom = {'total': ylim,
    'dark': ylim} [Msun/pc^3] puts both rows on linear axes clipped to those ranges (e.g. DENSITY_ZOOM);
    default: log rho_tot, autoscaled rho_DM. title: prefix of the line figures' heading (e.g. which run;
    res may be C.load_lines_noisy's dict)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    have = res["curves"] if los is None else res["lines"]["curves"]
    n_show = [n for n in n_show if n in have]
    if los is None:
        fig = plt.figure(figsize=(2.4 * len(n_show), 4.0), layout="constrained")
        top = fig
    else:
        fig = plt.figure(figsize=(2.4 * len(n_show), 5.0), layout="constrained")
        top, bot = fig.subfigures(2, 1, height_ratios=(4.0, 1.0))
    axs = top.subplots(2, len(n_show), sharex=True, sharey="row", squeeze=False)
    for j, n in enumerate(n_show):
        R, lr, ind, ens, nfw = _density_line(res, n, K, los)
        rows = (("total", lambda rho: rho), ("dark", lambda rho: rho - lr["baryons"][None, :, 0]))
        for i, (comp, f) in enumerate(rows):
            ax = axs[i, j]
            _pulsar_span(ax, res, n, coord="R_gal")
            for arr, color, lab, fill in ((ind, C.C_IND, "Individual model", True),
                                          (ens, C.C_ENS, f"{K}-member ensemble", False)):
                C.band(ax, R, C.curve_quantiles(f(arr)), color, label=lab, fill=fill, outline=(90,))
            m, s = lr[comp][:, 0], lr[comp][:, 1]
            ax.fill_between(R, m - s, m + s, color=C.INK, alpha=0.15, lw=0)
            ax.plot(R, m, color=C.INK, lw=1.2, label=r"FIRE truth ($\pm1\sigma$ shot)",
                    zorder=6 if los is not None else None)     # line figures: truth above the medians' halos
            if nfw is not None:        # top: NFW alone as the total mass; bottom: the halo's own density
                ax.plot(R, nfw, color=C.REF_GREY, ls="--", lw=1.0,
                        label="NFW alone" if i == 0 else "NFW halo density")
            ax.axvline(R_SUN, color=C.INK, ls=":", lw=0.6)
            if zoom is not None:
                ax.set_ylim(*zoom[comp])
            if i == 0:
                neg = np.mean(ind <= 0)
                if zoom is None:
                    ax.set_yscale("log")                           # negative values are not drawable
                ax.set_title(f"$n = {n}$" + (f"  ({100 * neg:.1f}% of values < 0)" if neg > 0 and zoom is None
                                             else ""), fontsize=9, loc="left")
            else:
                ax.axhline(0, color=C.INK, lw=0.6)
                ax.set_xlabel("Galactocentric $R$ [kpc]")
    axs[0, 0].set_ylabel(r"$\langle\rho_{\rm tot}\rangle_{0.5\,{\rm kpc}}$ [M$_\odot$ pc$^{-3}$]")
    axs[1, 0].set_ylabel(r"$\langle\rho_{\rm DM}\rangle_{0.5\,{\rm kpc}}$ [M$_\odot$ pc$^{-3}$]")
    extra = [Line2D([], [], color=C.INK, lw=1.2, label=r"FIRE truth ($\pm1\sigma$ shot noise)"),
             Line2D([], [], color=C.REF_GREY, ls="--", lw=1.0, label="NFW alone (top) / NFW halo density (bottom)")]
    hs = _legend_handles(K)
    handles = hs[:3] + [hs[3], hs[5]] + extra
    if los is None:
        fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=6.3, frameon=False)
        return fig
    handles.append(Patch(color="0.92", lw=0, label=r"Pulsars' $R$ (5–95th percentile)"))
    gap = R_SUN * np.sin(np.deg2rad(abs(los)))
    where = ("the Sun–GC line" if los == 0 else
             f"the GC line at {deg_label(los)} from the Sun–GC line (closest approach to the Sun {gap:.2f} kpc)")
    top.suptitle((f"{title}\n" if title else "") + f"0.5-kpc spheres along {where}", x=0.01, ha="left",
                 fontsize=9 if len(n_show) > 2 else 8)
    for ax in axs.flat:
        ax.set_xticks(np.arange(4, 12.1, 2.0))
    ax_s, ax_l = bot.subplots(1, 2, width_ratios=(1.0, 2.6))
    _los_schematic(ax_s, res["lines"], los)
    ax_l.axis("off")
    ax_l.legend(handles=handles, loc="center", ncol=2, fontsize=6.3, frameon=False)
    return fig


# same side of the Sun-GC line = same colour; 7 deg dashed, 14 deg solid
LOS_STYLE = {0.0: (C.INK, "-"), 7.0: (C.PAPER_PALETTE[2], "--"), -7.0: (C.PAPER_PALETTE[3], "--"),
             14.0: (C.PAPER_PALETTE[2], "-"), -14.0: (C.PAPER_PALETTE[3], "-")}


def los_style(d):
    """(colour, linestyle) of the line at d deg."""
    return LOS_STYLE.get(float(d), (C.REF_GREY, "-"))


def pulsar_xyz(res, n):
    """(catalogs, n, 3) pulsar positions [kpc] at n, from the shards' x_cat."""
    return np.concatenate([np.load(p)["x_cat"] for p in res["files"] if p.stem.startswith(f"n{n:04d}_")])


def los_support(res, n=2000, r=1.0):
    """(L, S): mean number of a catalog's pulsars within r kpc (3-D) of each line sphere's centre."""
    xc = pulsar_xyz(res, n)
    return np.stack([np.mean(np.sum(np.linalg.norm(xc[:, :, None] - c[None, None], axis=-1) < r, axis=1), axis=0)
                     for c in res["lines"]["centres"]])


def _los_map(fig, ax, res, n=2000, catalog=0):
    """True midplane rho_tot (loo_inputs/midplane_rho_xy.npz, Sun +-6 kpc) with every line's 0.5-kpc spheres
    to scale, the 2-kpc evaluation bubble, catalog `catalog`'s n pulsars (projected on the midplane) and the
    solar circle. Rotated by 180 deg as the density figures' inset (R grows to the right, axes -x and -y;
    +angle is still counter-clockwise seen from +z)."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle
    L = res["lines"]
    xc = pulsar_xyz(res, n)
    zg = np.load(C.INPUTS / "midplane_rho_xy.npz")
    g1 = np.linspace(-C.LIM, C.LIM, C.NG)
    GA, GB = np.meshgrid(g1, g1, indexing="xy")              # offsets from the Sun (x, y)
    rho = zg["rho2d|gas|xy"] + zg["rho2d|star|xy"] + zg["rho2d|dark|xy"]
    pc = ax.pcolormesh(-(GA + C.OBSERVER[0]), -GB, np.where(rho > 0, rho, np.nan), cmap="Greys",
                       norm=LogNorm(3e-3, 0.3), shading="nearest", rasterized=True, zorder=0)
    fig.colorbar(pc, ax=ax, shrink=0.75, pad=0.01, label=r"true midplane $\rho_{\rm tot}$ [M$_\odot$ pc$^{-3}$]")
    ax.scatter(-xc[catalog, :, 0], -xc[catalog, :, 1], s=0.4, color=C.C_IND, alpha=0.7, lw=0, zorder=2,
               rasterized=True)
    t = np.linspace(-0.62, 0.62, 100)
    ax.plot(R_SUN * np.cos(t), R_SUN * np.sin(t), color=C.INK, lw=0.5, ls=":", zorder=1)
    for d, cen in zip(L["los_deg"], L["centres"]):
        (col, ls), xy = los_style(d), -cen[:, :2]
        ax.plot([0, xy[0, 0]], [0, xy[0, 1]], color=col, lw=0.6, ls=":", zorder=3)
        for x, y in xy:
            ax.add_patch(Circle((x, y), 0.5, fill=False, ec=col, lw=0.5, ls=ls, zorder=3))
        u = xy[-1] / np.linalg.norm(xy[-1])
        ax.text(*(xy[-1] + 0.8 * u), deg_label(d), fontsize=7, color=col, ha="left", va="center")
    ax.add_patch(Circle((R_SUN, 0.0), 2.0, fill=False, ec=C.C_ENS, lw=1.0, ls="--", zorder=4))
    ax.plot(R_SUN, 0.0, marker=r"$\odot$", ms=8, color=C.C_ENS, ls="none", zorder=5)
    ax.plot(0.0, 0.0, marker="+", ms=6, color=C.INK, mew=1.0, ls="none", zorder=5)
    ax.text(0.0, -0.5, "GC", fontsize=7, ha="center", va="top")
    ax.set_xlim(-0.7, 14.3)
    ax.set_ylim(-5.0, 5.0)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel(r"$-x$ [kpc]  (GC $\rightarrow$ Sun)")
    ax.set_ylabel(r"$-y$ [kpc]")


def fig_los_map(res, n=2000, catalog=0):
    """fig_los_geometry's panel (a) on its own (_los_map)."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2), layout="constrained")
    _los_map(fig, ax, res, n, catalog)
    ax.set_title(f"0.5-kpc spheres on the lines of sight; pulsars of catalog {catalog} ($n = {n}$)",
                 fontsize=8, loc="left")
    return fig


def fig_los_geometry(res, n=2000, catalog=0, r_support=1.0):
    """Where the lines of sight are. (a) _los_map: true midplane density, the lines' 0.5-kpc spheres to
    scale, the 2-kpc bubble, one catalog's pulsars. (b) The pulsars' galactocentric R over all catalogs at
    n; the grey span (5-95th percentile) is the shaded band of the density figures. (c) Data support per
    sphere: mean number of a catalog's pulsars within r_support kpc (3-D) of the sphere's centre."""
    L = res["lines"]
    fig = plt.figure(figsize=(7.2, 2.9), layout="constrained")
    ax, axh, axc = fig.subplots(1, 3, width_ratios=(2.0, 1.0, 1.0))
    _los_map(fig, ax, res, n, catalog)
    ax.set_title(f"(a) 0.5-kpc spheres; pulsars of catalog {catalog} ($n = {n}$)", fontsize=8, loc="left")
    R = L["R"]
    for a in (axh, axc):
        _pulsar_span(a, res, n)
        a.axvline(R_SUN, color=C.INK, ls=":", lw=0.6)
        a.set_xlabel("Galactocentric $R$ [kpc]")
        a.set_xlim(R[0] - 1.0, R[-1] + 0.5)
    axh.hist(res["R_gal"][n], bins=np.arange(2.0, 13.01, 0.25), density=True, color=C.C_IND, alpha=0.7, lw=0)
    axh.plot(R, np.zeros_like(R), "|", color=C.INK, ms=6, mew=0.8, clip_on=False, zorder=5)
    axh.set_ylabel("pulsar density (all catalogs)")
    axh.set_title(f"(b) pulsars' $R$; grey: 5–95%", fontsize=8, loc="left")
    sup = los_support(res, n, r_support)
    for i, d in enumerate(L["los_deg"]):
        col, ls = los_style(d)
        axc.plot(R, np.maximum(sup[i], 0.05), color=col, ls=ls, marker="o", ms=2.5, lw=1.0, label=deg_label(d))
    axc.set_yscale("log")
    axc.set_ylim(0.05, None)
    axc.set_ylabel(f"pulsars within {r_support:g} kpc of the sphere")
    axc.set_title(f"(c) data support (per catalog, $n = {n}$)", fontsize=8, loc="left")
    axc.legend(fontsize=7, title="line", title_fontsize=7, loc="upper right")
    return fig


def fig_los_compare(res, n_show=(50, 200, 2000), ylim=DENSITY_ZOOM["dark"]):
    """Model minus truth <rho> in the 0.5-kpc spheres [Msun/pc^3] along every line, individual
    models' median and 50% band. One panel serves rho_tot and rho_DM: their errors are identical,
    because the true baryons are subtracted from both."""
    L = res["lines"]
    n_show = [n for n in n_show if n in L["curves"]]
    fig, axs = plt.subplots(1, len(n_show), figsize=(2.4 * len(n_show), 2.4), sharey=True,
                            layout="constrained", squeeze=False)
    for j, n in enumerate(n_show):
        ax = axs[0, j]
        _pulsar_span(ax, res, n)
        for i, d in enumerate(L["los_deg"]):
            col, ls = los_style(d)
            q = C.curve_quantiles(L["curves"][n][:, i] - L["truth"]["total"][i, :, 0][None])
            ax.fill_between(L["R"], q["q25"], q["q75"], color=col, alpha=0.12, lw=0)
            ax.plot(L["R"], q["q50"], color=col, ls=ls, lw=1.3, label=deg_label(d))
        ax.axhline(0, color=C.INK, lw=0.6)
        ax.axvline(R_SUN, color=C.INK, ls=":", lw=0.6)
        ax.set_ylim(*ylim)
        ax.set_title(f"$n = {n}$", fontsize=9, loc="left")
        ax.set_xlabel("Galactocentric $R$ [kpc]")
    axs[0, 0].set_ylabel(r"model $-$ truth $\langle\rho\rangle_{0.5\,{\rm kpc}}$ [M$_\odot$ pc$^{-3}$]")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside right center", fontsize=7, frameon=False,
               title="line\n(median,\n50% band)", title_fontsize=7)
    return fig


_SLOPE_ROWS = (("total", r"\rho_{\rm tot}"), ("dark", r"\rho_{\rm DM}"))
_SLOPE_UNIT = r"[M$_\odot$ pc$^{-3}$ kpc$^{-1}$]"


def fig_los_slope_fits(res, n=2000, window=C.SLOPE_WINDOW, K=10, title=None):
    """What the slope is: per line (columns) and density (rows), the truth in the window's spheres with its
    least-squares line (C.line_fit), and the individual models' curves (median, 50% and 90% bands) with the
    line of their median slope and median value at R = 8.1. title: heading prefix (e.g. which run; res may
    be C.load_lines_noisy's dict)."""
    L = res["lines"]
    sl = C.los_slopes(res, window, K)
    R = L["R"]
    m = (R >= window[0] - 1e-6) & (R <= window[1] + 1e-6)
    xs = np.array([R[m][0] - 0.25, R[m][-1] + 0.25])
    fig, axs = plt.subplots(2, len(L["los_deg"]), figsize=(max(7.2, 2.1 * len(L["los_deg"])), 4.2), sharex=True,
                            layout="constrained", squeeze=False)
    for j, d in enumerate(L["los_deg"]):
        i = j
        for r, (comp, sym) in enumerate(_SLOPE_ROWS):
            ax, s = axs[r, j], sl[(float(d), comp)]
            sub = 0.0 if comp == "total" else L["truth"]["baryons"][i, :, 0]
            C.band(ax, R[m], C.curve_quantiles((L["curves"][n][:, i] - sub)[:, m]), C.C_IND, outline=(90,))
            b_ind = s["ind"][n]
            a_ind = C.line_fit(R, L["curves"][n][:, i] - sub, window)[1]
            bm, am = np.median(b_ind), np.median(a_ind)
            ax.plot(xs, am + bm * (xs - R_SUN), color=C.C_IND, ls="--", lw=1.1, zorder=6)
            t = L["truth"][comp][i]
            ax.errorbar(R[m], t[m, 0], yerr=t[m, 1], color=C.INK, marker="o", ms=3, lw=1.0, capsize=0, zorder=7)
            bt, at, se, _ = s["truth"]
            ax.plot(xs, at + bt * (xs - R_SUN), color=C.INK, ls="--", lw=1.1, zorder=7)
            q5, q95 = np.percentile(b_ind, (5, 95))
            ax.text(0.97, 0.97, f"truth {1e3 * bt:+.1f} ± {1e3 * se:.1f}\nmodels {1e3 * bm:+.1f} "
                    f"[{1e3 * q5:+.1f}, {1e3 * q95:+.1f}]", transform=ax.transAxes, ha="right", va="top",
                    fontsize=6, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5), zorder=8)
            ax.axvline(R_SUN, color=C.INK, ls=":", lw=0.6)
            if r == 0:
                ax.set_title(f"line {deg_label(d)}, $n = {n}$", fontsize=9, loc="left")
            else:
                ax.set_xlabel("Galactocentric $R$ [kpc]")
            if j == 0:
                ax.set_ylabel(rf"$\langle{sym}\rangle_{{0.5\,{{\rm kpc}}}}$ [M$_\odot$ pc$^{{-3}}$]")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Line2D([], [], color=C.INK, marker="o", ms=3, lw=1.0, label=r"FIRE truth ($\pm1\sigma$ shot noise)"),
          Line2D([], [], color=C.INK, ls="--", lw=1.1, label="its straight-line fit"),
          Line2D([], [], color=C.C_IND, lw=1.4, label="Individual models (median)"),
          Patch(color=C.C_IND, alpha=0.35, lw=0, label="50% / 90% of models"),
          Line2D([], [], color=C.C_IND, ls="--", lw=1.1, label="models' median fitted line")]
    fig.legend(handles=hs, loc="outside lower center", ncol=5, fontsize=6.3, frameon=False)
    fig.suptitle((f"{title}: " if title else "") + f"straight-line fits over R = {window[0]:g}–{window[1]:g} kpc; "
                 r"slopes in $10^{-3}$ M$_\odot$ pc$^{-3}$ kpc$^{-1}$ (models: median [5th, 95th percentile])",
                 fontsize=8, x=0.01, ha="left")
    return fig


def fig_los_slopes(res, window=C.SLOPE_WINDOW, K=10, title=None, ref=None, ref_label="clean twin (median)"):
    """Fitted slope d<rho>/dR over `window` vs n, per line (columns), for rho_tot and rho_DM (rows):
    individual models (median, 50/90% shaded), K-member ensembles (median, 90% outlined), the truth's slope
    (black, grey band = +-1 standard error of its fit, i.e. how far the truth is from a straight line) and
    NFW alone (dashed). The model-minus-truth offset is identical in the two rows (C.los_slopes).
    title: heading prefix. ref: another res-like dict (e.g. the clean run when res is C.load_lines_noisy's)
    whose individual models' median slope is drawn as a dotted line."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    L = res["lines"]
    sl = C.los_slopes(res, window, K)
    sl_ref = C.los_slopes(ref, window, K) if ref is not None else None
    ns = np.array(sorted(L["curves"]))
    fig, axs = plt.subplots(2, len(L["los_deg"]), figsize=(max(7.2, 2.1 * len(L["los_deg"])), 4.3), sharex=True,
                            sharey="row", layout="constrained", squeeze=False)
    for j, d in enumerate(L["los_deg"]):
        for r, (comp, sym) in enumerate(_SLOPE_ROWS):
            ax, s = axs[r, j], sl[(float(d), comp)]
            bt, _, se, _ = s["truth"]
            ax.axhspan(1e3 * (bt - se), 1e3 * (bt + se), color=C.INK, alpha=0.12, lw=0)
            ax.axhline(1e3 * bt, color=C.INK, lw=1.2)
            ax.axhline(1e3 * s["nfw"], color=C.REF_GREY, ls="--", lw=1.0)
            for key, color, fill in (("ind", C.C_IND, True), ("ens", C.C_ENS, False)):
                q = {f"q{p}": np.array([np.percentile(s[key][n], p) for n in ns]) for p in C.QS}
                C.band(ax, ns, q, color, scale=1e3, fill=fill, outline=(90,))
            if sl_ref is not None:
                ax.plot(ns, [1e3 * np.median(sl_ref[(float(d), comp)]["ind"][n]) for n in ns], color=C.C_IND,
                        ls=":", lw=1.3, zorder=6)
            ax.axhline(0, color=C.INK, lw=0.4, ls=":")
            _n_axis(ax)
            if r == 0:
                ax.set_title(f"line {deg_label(d)}", fontsize=9, loc="left")
                ax.set_xlabel("")
            if j == 0:
                ax.set_ylabel(rf"$d\langle{sym}\rangle/dR$" + "\n" + r"[$10^{-3}$ M$_\odot$ pc$^{-3}$ kpc$^{-1}$]")
    hs = _legend_handles(K)
    extra = [Line2D([], [], color=C.INK, lw=1.2, label="FIRE truth slope"),
             Patch(color=C.INK, alpha=0.12, lw=0, label="±1 SE of the truth's fit"),
             Line2D([], [], color=C.REF_GREY, ls="--", lw=1.0, label="NFW alone / halo")]
    if ref is not None:
        extra.append(Line2D([], [], color=C.C_IND, ls=":", lw=1.3, label=ref_label))
    fig.legend(handles=hs[:3] + [hs[3], hs[5]] + extra, loc="outside lower center", ncol=4, fontsize=6.3,
               frameon=False)
    fig.suptitle((f"{title}: s" if title else "S") + f"lope of a straight-line fit over R = {window[0]:g}–"
                 f"{window[1]:g} kpc (the pulsars' R range)", fontsize=8, x=0.01, ha="left")
    return fig


def fig_los_mean_slope(runs, window=C.SLOPE_WINDOW, los=None):
    """Slope of the line-averaged profile (C.los_mean_slopes; = the mean of the per-line slopes) vs n, rho_tot
    and rho_DM side by side. runs: [(label, res-like dict, colour, filled)]: filled = median + shaded 50/90%,
    otherwise median + outlined 50% (dotted) / 90% (dashed). Truth: black, grey band = +-1 SE of its fit."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    ms = [(lab, C.los_mean_slopes(r, window, los=los), col, fill) for lab, r, col, fill in runs]
    handles = []
    for ax, (comp, sym) in zip(axs, _SLOPE_ROWS):
        bt, _, se = ms[0][1][comp]["truth"]
        ax.axhspan(1e3 * (bt - se), 1e3 * (bt + se), color=C.INK, alpha=0.12, lw=0)
        ax.axhline(1e3 * bt, color=C.INK, lw=1.2)
        ax.axhline(1e3 * ms[0][1][comp]["nfw"], color=C.REF_GREY, ls="--", lw=1.0)
        ax.axhline(0, color=C.INK, lw=0.4, ls=":")
        for lab, m, col, fill in ms:
            ns = np.array(sorted(m[comp]["ind"]))
            q = {f"q{p}": np.array([np.percentile(m[comp]["ind"][n], p) for n in ns]) for p in C.QS}
            C.band(ax, ns, q, col, scale=1e3, fill=fill)
        _n_axis(ax)
        ax.set_ylabel(rf"$d\langle{sym}\rangle/dR$" + "\n" + r"[$10^{-3}$ M$_\odot$ pc$^{-3}$ kpc$^{-1}$]")
    for lab, _, col, fill in ms:
        handles.append(Line2D([], [], color=col, lw=1.4, label=f"{lab} (median)"))
        handles.append(Patch(color=col, alpha=0.25, lw=0, label="50% / 90% of models") if fill else
                       Line2D([], [], color=col, lw=0.8, ls="--", label="90% of models (dashed), 50% (dotted)"))
    handles += [Line2D([], [], color=C.INK, lw=1.2, label="FIRE truth slope"),
                Patch(color=C.INK, alpha=0.12, lw=0, label="±1 SE of the truth's fit"),
                Line2D([], [], color=C.REF_GREY, ls="--", lw=1.0, label="NFW alone / halo")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=6.3, frameon=False)
    which = "all lines" if los is None else ", ".join(deg_label(d) for d in los)
    fig.suptitle(f"Slope of the density profile averaged over {which} (= mean of the per-line slopes), "
                 f"R = {window[0]:g}–{window[1]:g} kpc", fontsize=8, x=0.01, ha="left")
    return fig


def fig_convergence(res):
    """Median metric vs epoch per n (sequential: light = small n, dark = large n)."""
    cols = res["hist_cols"]
    conv = res["conv"]
    rho_t = res["truth"]["rho"][2.0]
    ns = sorted(res["hist"])
    cmap = plt.get_cmap("Blues")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
    for i, n in enumerate(ns):
        h, ep = res["hist"][n], res["hist_ep"][n]                   # (n_seg, models, cols)
        color = cmap(0.35 + 0.65 * i / max(1, len(ns) - 1))
        g = 100 * np.median(h[:, :, cols.index("gacc_b2")], axis=1)
        rho = h[:, :, cols.index("flux_b2")] * conv["flux_to_rho_sun"][1]
        dm = 100 * np.median((rho - rho_t["baryons"] - rho_t["dark"]) / rho_t["dark"], axis=1)
        axs[0].plot(ep + 1, g, color=color, lw=1.0, label=f"{n}")
        axs[1].plot(ep + 1, dm, color=color, lw=1.0)
        axs[2].plot(ep + 1, np.median(h[:, :, cols.index("loss")], axis=1), color=color, lw=1.0)
    axs[0].set_ylabel(r"Median $|\delta(\mathbf{a}-\mathbf{a}_\odot)|\,/\,|\mathbf{a}|$ [%]")
    axs[1].set_ylabel(r"Median $\rho_{\rm DM}$ error [%]")
    axs[1].axhline(0, color=C.INK, lw=0.6)
    axs[2].set_ylabel("Median training loss")
    _log_percent_axis(axs[0], ticks=(2, 3, 4, 5, 6, 8, 10, 15, 20))
    axs[2].set_yscale("log")
    axs[2].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axs[2].yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    for ax in axs:
        ax.set_xlabel("Epoch")
    fig.legend(*axs[0].get_legend_handles_labels(), title="$n$", loc="outside right center", fontsize=6.3,
               title_fontsize=7, frameon=False)
    return fig


def fig_ensemble_size(res, n_show=(50, 200, 2000)):
    """Median (open marker), 50% (thick bar) and 90% (thin bar) vs ensemble size K, over all disjoint
    K-subsets of each catalog's 10 members (K = 1 = every individual model, K = 10 = one per catalog);
    the n series are offset slightly in K so they do not overlap."""
    ens = res["ensembles"]
    ns = [n for n in n_show if n in set(ens.n)]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
    for i, n in enumerate(ns):
        color = C.PAPER_PALETTE[i]
        d = ens[ens.n == n]
        for ax, col in zip(axs, ("gacc", "rho2", "rhodm2")):
            q = C.quantiles(d, col, by="K")
            x = q.index.to_numpy() * (1 + 0.07 * (i - (len(ns) - 1) / 2))      # dodge the n series
            ax.vlines(x, 100 * q["q5"], 100 * q["q95"], color=color, lw=0.8)    # 90%
            ax.vlines(x, 100 * q["q25"], 100 * q["q75"], color=color, lw=3.0)   # 50%
            ax.plot(x, 100 * q["q50"], color=color, lw=1.0, marker="o", ms=3.5, mfc="white",
                    label=f"$n = {n}$")
    axs[1].axhline(0, color=C.INK, lw=0.6), axs[2].axhline(0, color=C.INK, lw=0.6)
    for ax, lab in zip(axs, (r"$|\delta(\mathbf{a}-\mathbf{a}_\odot)|\,/\,|\mathbf{a}|$ [%]",
                             r"$\langle\rho_{\rm tot}\rangle$ error [%]",
                             r"$\langle\rho_{\rm DM}\rangle$ error [%]")):
        ax.set_xscale("log"), ax.set_xticks(C.ENS_K), ax.set_xticklabels(map(str, C.ENS_K))
        ax.minorticks_off(), ax.set_xlabel("Ensemble size $K$"), ax.set_ylabel(lab)
    axs[0].legend(fontsize=7)
    return fig


def variance_table(res):
    """Per n, std (percentage points) of each metric between catalogs and within a catalog.
    within:  sigma_W = rms over catalogs of the std of its members (inits + collocation points).
    between: sigma_B = sqrt(var(catalog means) - sigma_W^2 / members), the catalog-to-catalog part
             (the variance of a 10-member mean still contains sigma_W^2/10 of init noise)."""
    import pandas as pd
    rows = []
    for n, d in res["members"].groupby("n"):
        r = dict(n=n)
        for col in ("gacc", "rho2", "rhodm2"):
            g = d.groupby("catalog")[col]
            w2 = g.var().mean()
            r[f"{col} between-catalog"] = 100 * np.sqrt(max(g.mean().var() - w2 / C.MEMBERS, 0.0))
            r[f"{col} within-catalog"] = 100 * np.sqrt(w2)
        rows.append(r)
    return pd.DataFrame(rows).set_index("n").round(2)


def fig_long_convergence(res_long, res=None):
    """Convergence diagnostic (results_long/): median acceleration and rho_DM error vs epoch for the
    chunk-0 models trained to 10,000 epochs; dotted line = the production budget (2500)."""
    cols, conv = res_long["hist_cols"], res_long["conv"]
    rt = res_long["truth"]["rho"][2.0]
    ns = sorted(res_long["hist"])
    cmap = plt.get_cmap("Blues")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
    for i, n in enumerate(ns):
        h, ep = res_long["hist"][n], res_long["hist_ep"][n] + 1
        color = cmap(0.35 + 0.65 * i / max(1, len(ns) - 1))
        g = 100 * np.median(h[:, :, cols.index("gacc_b2")], axis=1)
        rho = h[:, :, cols.index("flux_b2")] * conv["flux_to_rho_sun"][1]
        dm = 100 * np.median((rho - rt["baryons"] - rt["dark"]) / rt["dark"], axis=1)
        so = np.median(h[:, :, cols.index("sun_off")], axis=1) / conv["a_fac"] * C.KPCMYR2_TO_MMSYR
        axs[0].plot(ep, g, color=color, lw=1.0, label=f"{n}")
        axs[1].plot(ep, dm, color=color, lw=1.0)
        axs[2].plot(ep, so, color=color, lw=1.0)
    for ax in axs:
        ax.axvline(2500, color=C.INK, ls=":", lw=0.8)
        ax.set_xlabel("Epoch")
    axs[0].set_ylabel(r"Median $|\delta(\mathbf{a}-\mathbf{a}_\odot)|\,/\,|\mathbf{a}|$ [%]")
    axs[1].set_ylabel(r"Median $\rho_{\rm DM}$ error [%]")
    axs[1].axhline(0, color=C.INK, lw=0.6)
    axs[2].set_ylabel(r"Median Sun offset [mm s$^{-1}$ yr$^{-1}$]")
    _log_percent_axis(axs[0], ticks=(1.5, 2, 3, 4, 5, 6, 8, 10))
    fig.legend(*axs[0].get_legend_handles_labels(), title="$n$\n(100 models)", loc="outside right center",
               fontsize=6.3, title_fontsize=6.5, frameon=False)
    return fig


def stopping_table(res_long, res=None):
    """Per n (chunk-0 diagnostic): median acceleration error and median rho_DM error under three
    stopping protocols -- fixed 2500 epochs (production), fixed 10000, and the epoch where the median
    acceleration error is lowest ('oracle': uses the truth, so a bound, not a usable rule)."""
    import pandas as pd
    cols, conv = res_long["hist_cols"], res_long["conv"]
    rt = res_long["truth"]["rho"][2.0]
    rows = []
    for n in sorted(res_long["hist"]):
        h, ep = res_long["hist"][n], res_long["hist_ep"][n] + 1
        g = 100 * np.median(h[:, :, cols.index("gacc_b2")], axis=1)
        rho = h[:, :, cols.index("flux_b2")] * conv["flux_to_rho_sun"][1]
        dm = 100 * np.median((rho - rt["baryons"] - rt["dark"]) / rt["dark"], axis=1)
        i25, ibest = int(np.argmin(abs(ep - 2500))), int(np.argmin(g))
        rows.append(dict(n=n, gacc_2500=g[i25], gacc_10000=g[-1], gacc_best=g[ibest], best_epoch=int(ep[ibest]),
                         rhodm_2500=dm[i25], rhodm_10000=dm[-1], rhodm_best=dm[ibest]))
    return pd.DataFrame(rows).set_index("n")


def slope(ns, vals):
    """b in err ~ n^-b, least squares in log-log."""
    return -np.polyfit(np.log(np.asarray(ns, float)), np.log(np.asarray(vals, float)), 1)[0]


def fig_stopping(res_long):
    """Error vs n (chunk-0 diagnostic, 100 models per n) under the three stopping protocols."""
    tab = stopping_table(res_long)
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 3.0), constrained_layout=True)
    styles = (("2500", "Fixed 2500 epochs (production)", C.PAPER_PALETTE[0], "o"),
              ("10000", "Fixed 10000 epochs", C.PAPER_PALETTE[1], "s"),
              ("best", "Best epoch per $n$ for the acceleration error (oracle)", C.PAPER_PALETTE[2], "^"))
    for key, lab, color, mk in styles:
        axs[0].plot(tab.index, tab[f"gacc_{key}"], color=color, marker=mk, ms=4, lw=1.2,
                    label=f"{lab}, $b$ = {slope(tab.index[tab.index >= 200], tab[f'gacc_{key}'][tab.index >= 200]):.2f}")
        axs[1].plot(tab.index, tab[f"rhodm_{key}"], color=color, marker=mk, ms=4, lw=1.2)
    for ax in axs:
        _n_axis(ax)
    _log_percent_axis(axs[0], ticks=(1.5, 2, 3, 4, 5, 6, 8, 10))
    axs[0].set_ylabel("Median acceleration error [%]")
    axs[1].set_ylabel(r"Median $\langle\rho_{\rm DM}\rangle$ error [%]")
    axs[1].axhline(0, color=C.INK, lw=0.6)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=1, fontsize=6.5,
               frameon=False, title=r"error $\propto n^{-b}$ fitted over $n \geq 200$", title_fontsize=6.5)
    return fig


ALL = dict(error_vs_n=fig_error_vs_n, error_vs_n_zoom=lambda res, **kw: fig_error_vs_n(res, zoom=ZOOM, **kw),
           rotation_curve=fig_rotation_curve,
           rotation_curve_sun=lambda res, **kw: fig_rotation_curve(res, kind="vc_sun", **kw),
           density_vs_R=fig_density_vs_R, convergence=fig_convergence,
           ensemble_size=fig_ensemble_size)


if __name__ == "__main__":
    C.apply_style()
    res = C.load_results()
    if not len(res["members"]):
        raise SystemExit("no shards yet")
    for name, fn in ALL.items():
        if name.startswith(("rotation_curve", "density_vs_R")) and "vc" not in res["truth"]:
            continue
        if name == "rotation_curve_sun" and not any("vc_sun" in c for c in res["curves"].values()):
            continue
        fig = fn(res)
        print("wrote", C.savefig(fig, f"clean_{name}"))
        plt.close(fig)
    if C.load_lines(res) is not None:           # eval_lines.py: Sun-GC line and the +-14 deg lines, zoomed
        for d in res["lines"]["los_deg"]:
            fig = fig_density_vs_R(res, los=d, zoom=DENSITY_ZOOM)
            print("wrote", C.savefig(fig, f"clean_density_vs_R_{los_tag(d)}"))
            plt.close(fig)
        for name, fn in (("clean_los_geometry", fig_los_geometry), ("clean_los_map", fig_los_map),
                         ("clean_los_compare", fig_los_compare),
                         ("clean_los_slope_fits", fig_los_slope_fits), ("clean_los_slopes", fig_los_slopes)):
            fig = fn(res)
            print("wrote", C.savefig(fig, name))
            plt.close(fig)
    print(variance_table(res).to_string())
    long_dir = C.HERE / "results_long"          # convergence diagnostic (slurm/long.sbatch), if run
    if (long_dir / "shards").exists() and any((long_dir / "shards").glob("n*_c*.npz")):
        res_long = C.load_results(results=long_dir, verbose=False)
        for name, fn in (("clean_long_convergence", fig_long_convergence), ("clean_stopping", fig_stopping)):
            fig = fn(res_long)
            print("wrote", C.savefig(fig, name))
            plt.close(fig)
        print(stopping_table(res_long).round(2).to_string())

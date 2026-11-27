#!/usr/bin/env python
"""Map of the on-sky selection function S(delta) of selection.py in Galactic (l, b).

S depends on declination only (piecewise constant over the six telescope bands), so on the
(l, b) plane it is a set of curved strips around the celestial poles: the NCP sits at
(l, b) = (122.9, +27.1) and the SCP at (-57.1, -27.1).  One panel per weighting (rate:
w_k = N_k / Omega_k, the paper's choice; count: w_k = N_k / N_tot), same colour scale, the
value of S written inside each band, the telescope limits drawn as delta = const curves, and
the 52 catalog pulsars as dots.

    python selection_map.py                        # -> figs/selection_map_lb.{pdf,png}
    python selection_map.py --weights rate         # one panel only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

try:
    import scienceplots  # noqa: F401
    plt.style.use(["science", "no-latex"])
except Exception:  # noqa: BLE001
    pass
plt.rcParams["figure.dpi"] = 150

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from selection import BAND_EDGES, REFS_CSV, SkySelection, declination, load_pulsars  # noqa: E402

CELL = 0.5                                                   # deg
L = np.arange(-180 + CELL / 2, 180, CELL)
B = np.arange(-90 + CELL / 2, 90, CELL)
LGRID, BGRID = np.meshgrid(L, B)
DEC = declination(LGRID, BGRID)                              # (b, l) grid of J2000 declination
NCP, SCP = (122.93192, 27.12825), (122.93192 - 180.0, -27.12825)
WEIGHT_TITLE = {"rate": r"rate weights, $w_k = N_k/\Omega_k$ (paper)",
                "count": r"count weights, $w_k = N_k/N_{\rm tot}$"}
# single-hue sequential ramp; the top is cut so labels and lines stay legible on the S = 1 band
CMAP = LinearSegmentedColormap.from_list("blues_trunc", plt.get_cmap("Blues")(np.linspace(0.04, 0.80, 256)))
HALO = [pe.Stroke(linewidth=1.8, foreground="w"), pe.Normal()]


def wrap180(l):
    return (np.asarray(l, float) + 180.0) % 360.0 - 180.0


def band_label_positions(dec):
    """One (l, b) per declination band: the grid cell deepest inside the band (Euclidean
    distance transform of the band mask, padded so the map border also counts as an edge)."""
    pos = []
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        m = np.pad((dec >= lo) & (dec < hi), 1)
        d = distance_transform_edt(m)[1:-1, 1:-1]
        j, i = np.unravel_index(np.argmax(d), d.shape)
        pos.append((L[i], B[j]))
    return pos


def draw_panel(ax, sel, kind, cat_lb=None):
    S = sel.S(DEC, kind)
    im = ax.imshow(S, origin="lower", extent=(-180, 180, -90, 90), aspect="auto",
                   vmin=0, vmax=1, cmap=CMAP, interpolation="nearest")
    ax.axhline(0, color="0.4", lw=0.5, ls=":")
    cs = ax.contour(LGRID, BGRID, DEC, levels=list(BAND_EDGES[1:-1]), colors="0.15", linewidths=0.7,
                    linestyles="solid")
    cs.set_path_effects(HALO)
    for t in ax.clabel(cs, fmt=lambda v: rf"$\delta={v:+.0f}^\circ$", fontsize=5.5, inline=False):
        if abs(t.get_position()[0]) > 170:                    # the wrapped sliver at l = +-180: drop it
            t.remove(); continue
        t.set_rotation(0)
        t.set_bbox(dict(facecolor="w", edgecolor="none", alpha=0.85, pad=0.6))
    for (lo, hi), (lp, bp) in zip(zip(BAND_EDGES[:-1], BAND_EDGES[1:]), band_label_positions(DEC)):
        s = float(sel.S(0.5 * (lo + hi), kind))
        polar = lo == BAND_EDGES[0] or hi == BAND_EDGES[-1]   # the two caps hold the pole markers
        ax.annotate(f"{s:.2f}", (lp, bp), xytext=(0, -9 if polar else 0), textcoords="offset points",
                    ha="center", va="center", fontsize=7.5, fontweight="bold", color="w" if s > 0.6 else "k")
    for (lp, bp), name in ((NCP, "NCP"), (SCP, "SCP")):
        ax.plot(lp, bp, "+", color="0.15", ms=6, mew=0.9, path_effects=HALO)
        ax.annotate(name, (lp, bp), xytext=(4, 3), textcoords="offset points", fontsize=6, color="0.15",
                    path_effects=[pe.withStroke(linewidth=1.5, foreground="w")])
    if cat_lb is not None:
        ax.plot(cat_lb[0], cat_lb[1], "o", color="k", ms=2.6, mec="w", mew=0.4, zorder=5)
    ax.set_title(WEIGHT_TITLE[kind], fontsize=8, pad=3)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-90, -45, 0, 45, 90])
    ax.set_ylabel(r"Galactic latitude $b$ [deg]")
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", type=Path, default=REFS_CSV, help="../sky_coverage/donlon52_refs.csv")
    ap.add_argument("--weights", nargs="+", default=["rate", "count"], choices=SkySelection.WEIGHTS)
    ap.add_argument("--no-catalog", action="store_true", help="omit the catalog pulsars")
    ap.add_argument("--out", type=Path, default=HERE / "figs" / "selection_map_lb", help="output stem")
    a = ap.parse_args()

    df = load_pulsars(a.refs)
    sel = SkySelection(df["region"].value_counts().to_dict())
    cat_lb = None if a.no_catalog else (wrap180(df["GL"].to_numpy(float)), df["GB"].to_numpy(float))

    n = len(a.weights)
    fig, axes = plt.subplots(n, 1, figsize=(6.0, 0.4 + 2.9 * n), sharex=True, squeeze=False,
                             constrained_layout=True)
    axes = axes[:, 0]
    for ax, kind in zip(axes, a.weights):
        im = draw_panel(ax, sel, kind, cat_lb)
        print(f"{kind:6s} S per band:", "  ".join(f"[{lo:+.0f},{hi:+.0f}) {sel.S(0.5*(lo+hi), kind):.2f}"
                                                for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:])))
    axes[-1].set_xlabel(r"Galactic longitude $\ell$ [deg]  (0 = Galactic centre)")
    handles = [Line2D([], [], color="0.15", lw=0.7),
               Line2D([], [], marker="+", color="0.15", ls="", ms=6, mew=0.9)]
    labels = ["telescope declination limits", "celestial poles"]
    if cat_lb is not None:
        handles.append(Line2D([], [], marker="o", color="k", ls="", ms=2.6, mec="w", mew=0.4))
        labels.append(f"Donlon+2025 pulsars ({len(df)})")
    axes[0].legend(handles, labels, loc="lower left", fontsize=6, frameon=True, framealpha=0.9)
    cb = fig.colorbar(im, ax=list(axes), shrink=0.92, pad=0.02, aspect=30)
    cb.set_label(r"$S(\delta)$  (max = 1)")

    a.out.parent.mkdir(exist_ok=True)
    fig.savefig(a.out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(a.out.with_suffix(".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {a.out.with_suffix('.pdf').relative_to(HERE)} and .png")


if __name__ == "__main__":
    main()

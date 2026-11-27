"""Figures + equation images for the tidal-tensor primer (tidal_tensor_primer.pdf).

fig_sky.png   : sky patterns n^T T n (per kpc of distance) - axisymmetric MW-like tensor and its pieces (top),
                the three asymmetry (off-diagonal) basis patterns (bottom); real S47 pulsars overlaid.
fig_asym.png  : off-diagonal recovery vs n from the existing m12i shards (asym_data.py output).
eq_*.png      : mathtext renderings of the key equations.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figs"
FIG.mkdir(exist_ok=True)
K = 1.02271e-3                     # (km/s/kpc)^2 * kpc -> mm/s/yr
FOURPIG = 54046.6                  # (km/s/kpc)^2 per Msun/pc^3

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DIV = LinearSegmentedColormap.from_list("bluered", ["#104281", "#3987e5", "#9ec5f4", "#f0efec",
                                                    "#f4a9a8", "#e34948", "#9c2423"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 9, "axes.titlecolor": INK, "figure.dpi": 200,
                     "mathtext.fontset": "dejavusans"})

D = np.load(HERE / "asym_data.npz")
S = json.load(open(HERE / "asym_summary.json"))

# ------------------------------------------------------------------ Figure 1: sky patterns
A, B, RHO = 15.3, -11.9, 0.1                      # Gaia-like Oort constants, local density
Om = A - B
Txx, Tyy = Om * (3 * A + B), -Om ** 2
Tzz = -FOURPIG * RHO - (Txx + Tyy)
lg = np.radians(np.linspace(-180, 180, 361))
bg = np.radians(np.linspace(-90, 90, 181))
L, Bb = np.meshgrid(lg, bg)
cb2, sb2 = np.cos(Bb) ** 2, np.sin(Bb) ** 2
pat = {
    "full": K * (cb2 * (Txx * np.cos(L) ** 2 + Tyy * np.sin(L) ** 2) + Tzz * sb2),
    "inplane": K * cb2 * (Txx * np.cos(L) ** 2 + Tyy * np.sin(L) ** 2),
    "vert": K * Tzz * sb2,
    "xy": K * 100 * cb2 * np.sin(2 * L),
    "xz": K * 100 * np.sin(2 * Bb) * np.cos(L),
    "yz": K * 100 * np.sin(2 * Bb) * np.sin(L),
}
titles = {
    "full": "(a) axisymmetric MW-like T, all terms",
    "inplane": "(b) in-plane 'Oort' part:  T$_{xx}$, T$_{yy}$",
    "vert": "(c) vertical part:  T$_{zz}$ sin$^2$b",
    "xy": "(d) T$_{xy}$ = 100: in-plane asymmetry",
    "xz": "(e) T$_{xz}$ = 100: R–z tilt",
    "yz": "(f) T$_{yz}$ = 100: φ–z twist / warp",
}
pl = np.radians(((D["sky_l"] + 180) % 360) - 180)
pb = np.radians(D["sky_b"])
fig = plt.figure(figsize=(7.4, 3.75))
axes = [fig.add_subplot(2, 3, i + 1, projection="mollweide") for i in range(6)]
lims = {"full": 5.8, "inplane": 1.0, "vert": 5.8, "xy": 0.105, "xz": 0.105, "yz": 0.105}
ims = {}
for ax, k in zip(axes, pat):
    v = lims[k]
    ims[k] = ax.pcolormesh(-L, Bb, pat[k], cmap=DIV, vmin=-v, vmax=v, shading="auto", rasterized=True)
    ax.scatter(-pl, pb, s=5, c=INK, lw=0.4, edgecolors="#fcfcfb", zorder=3)
    ax.set_title(titles[k], fontsize=7.6, pad=4)
    ax.set_xticks(np.radians([-120, -60, 0, 60, 120]))
    ax.set_xticklabels(["120°", "60°", "0°", "300°", "240°"], fontsize=6.5, color=INK2)
    for tl in ax.get_xticklabels():
        tl.set_path_effects([pe.withStroke(linewidth=1.6, foreground="#fcfcfb")])
    ax.set_yticks(np.radians([-60, -30, 0, 30, 60]))
    ax.set_yticklabels(["", "", "", "", ""])
    ax.grid(color="#c3c2b7", lw=0.3)
fig.subplots_adjust(left=0.02, right=0.855, top=0.94, bottom=0.02, wspace=0.08, hspace=0.12)
cax1 = fig.add_axes([0.872, 0.55, 0.012, 0.36])
c1 = fig.colorbar(ims["full"], cax=cax1)
c1.set_label("a$_{los}$/d  [mm s$^{-1}$ yr$^{-1}$ kpc$^{-1}$]\n(a), (c); panel (b) uses ±1.0", fontsize=6.3)
c1.ax.tick_params(labelsize=6)
cax2 = fig.add_axes([0.872, 0.07, 0.012, 0.36])
c2 = fig.colorbar(ims["xy"], cax=cax2)
c2.set_label("a$_{los}$/d  [mm s$^{-1}$ yr$^{-1}$ kpc$^{-1}$]\nper 100 (km/s/kpc)$^2$", fontsize=6.3)
c2.ax.tick_params(labelsize=6)
fig.savefig(FIG / "fig_sky.png", dpi=220)
plt.close(fig)

# ------------------------------------------------------------------ Figure 2: asymmetry recovery vs n
ns = D["ns"]
tru = D["truth_R2"]
fisher = S["fisher_S47"]
comp = [(3, "T$_{xy}$", "Txy"), (4, "T$_{xz}$", "Txz"), (5, "T$_{yz}$", "Tyz")]
series = [("noisy__bub_a_chi__R2", "PINN, realistic noise (χ-stop)", BLUE),
          ("noisy__taylor", "linear Taylor fit, same noisy catalogs", ORANGE),
          ("clean__bub_a__R2", "PINN, noise-free catalogs", AQUA)]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True)
for ax, (j, lab, key) in zip(axs, comp):
    ax.axhline(0, color="#c3c2b7", lw=0.8, zorder=0)
    for name, label, col in series:
        X = D[name]
        X = X.reshape(len(ns), -1, 6) if X.ndim == 4 else X
        q02, q16, q50, q84, q98 = np.percentile(X[..., j], [2.275, 16, 50, 84, 97.725], axis=1)
        ax.fill_between(ns, q16, q84, color=col, alpha=0.16, lw=0)
        ax.plot(ns, q50, color=col, lw=1.8, label=label)
        for qq in (q02, q98):                               # 2-sigma-equivalent range (2.3-97.7%)
            ax.plot(ns, qq, color=col, lw=1.0, ls=(0, (1, 1.6)))
    ax.axhline(tru[j], color=INK, ls=(0, (4, 2)), lw=1.1, label="m12i truth (2-kpc bubble)")
    if j == 3:                                              # legend keys for the band styles
        ax.fill_between([], [], [], color="#898781", alpha=0.25, lw=0, label="shaded: 16–84% (±1σ)")
        ax.plot([], [], color="#898781", lw=1.0, ls=(0, (1, 1.6)), label="dotted: 2.3–97.7% (±2σ)")
    s = fisher["xi=0.0"][key]                    # real 47-pulsar catalog, linear-fit Fisher 1-sigma (meas. sigma only)
    ax.errorbar([42], [0], yerr=[[s], [s]], fmt="o", ms=3.2, color=INK2, lw=1.0, capsize=2.2, mfc="#fcfcfb",
                zorder=4)
    ax.text(0.04, 0.96, f"real 47-pulsar catalog: ±{s:.0f} (1σ)", transform=ax.transAxes, va="top", ha="left",
            fontsize=6.2, color=INK2, path_effects=[pe.withStroke(linewidth=2.2, foreground="#fcfcfb")], zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(36, 2400)
    ax.set_ylim(-150, 150)
    ax.set_title(lab, fontsize=9)
    ax.set_xlabel("pulsars n")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
axs[0].set_ylabel("component  [(km s$^{-1}$ kpc$^{-1}$)$^2$]")
h, l_ = axs[0].get_legend_handles_labels()
fig.legend(h, l_, loc="upper center", ncol=3, fontsize=6.4, frameon=False, bbox_to_anchor=(0.5, 1.0),
           handlelength=2.2, columnspacing=1.2)
fig.subplots_adjust(left=0.09, right=0.985, top=0.75, bottom=0.17, wspace=0.08)
fig.savefig(FIG / "fig_asym.png", dpi=220)
plt.close(fig)

# ------------------------------------------------------------------ equations (mathtext)
EQ = {
    "eq_def": r"$T_{ij}\equiv\left.\frac{\partial a_i}{\partial x_j}\right|_\odot=-\left.\frac{\partial^2\Phi}"
              r"{\partial x_i\,\partial x_j}\right|_\odot ,\qquad \mathbf{a}(\mathbf{x}_\odot+\mathbf{r})-"
              r"\mathbf{a}(\mathbf{x}_\odot)\simeq \mathbf{T}\,\mathbf{r}$",
    "eq_los": r"$a_{\rm los}\equiv\hat{\mathbf{n}}\cdot[\mathbf{a}(\mathbf{x}_\odot+d\,\hat{\mathbf{n}})-"
              r"\mathbf{a}(\mathbf{x}_\odot)]\simeq d\;\hat{\mathbf{n}}^{\sf T}\mathbf{T}\,\hat{\mathbf{n}}"
              r"\;+\;\mathcal{O}(d^{2})$",
    "eq_sky": r"$\hat{\mathbf{n}}^{\sf T}\mathbf{T}\hat{\mathbf{n}}=\cos^2\!b\,(T_{xx}\cos^2\!l+T_{yy}\sin^2\!l"
              r"+T_{xy}\sin 2l)+T_{zz}\sin^2\!b+\sin 2b\,(T_{xz}\cos l+T_{yz}\sin l)$",
    "eq_trace": r"$\mathrm{tr}\,\mathbf{T}=-4\pi G\rho_\odot,\qquad \langle\mathbf{T}\rangle_R\equiv\frac{3}{R}"
                r"\langle\mathbf{a}\otimes\hat{\mathbf{n}}\rangle_{|\mathbf{r}|=R}=-\frac{4\pi G}{3}\,"
                r"\bar\rho_R\,\mathbf{I}+\sum_{|\mathbf{s}|>R}\frac{G m\,(3\hat{\mathbf{s}}\hat{\mathbf{s}}^{\sf T}"
                r"-\mathbf{I})}{s^{3}}$",
    "eq_ht": r"$\mathbf{T}=\mathrm{diag}\left[(A-B)(3A+B),\;-(A-B)^2,\;-4\pi G\rho-2(A^2-B^2)\right]$",
    "eq_inv": r"$\Omega=\sqrt{-T_{yy}},\quad A=\frac{T_{xx}-T_{yy}}{4\,\Omega},\quad B=A-\Omega,\qquad"
              r"\left.\frac{a_{\rm los}}{d}\right|_{b=0}=(A^2-B^2)+2A\Omega\cos 2l+T_{xy}\sin 2l$",
    "eq_asym": r"$T_{xy}=\frac{\Phi_{R\phi}}{R}-\frac{\Phi_{\phi}}{R^2},\qquad T_{xz}=\Phi_{Rz},\qquad"
               r"T_{yz}=-\frac{\Phi_{\phi z}}{R},\qquad -T_{yy}-\Omega_c^2=\frac{\Phi_{\phi\phi}}{R^2}$",
}
for name, tex in EQ.items():
    f = plt.figure(figsize=(0.01, 0.01))
    f.text(0, 0, tex, fontsize=11.5, color=INK)
    f.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=False,
              facecolor="white")
    plt.close(f)
print("figures written to", FIG)

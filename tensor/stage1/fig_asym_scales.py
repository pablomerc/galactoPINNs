"""Asymmetry recovery vs n at two sphere scales (top-hat <T>_R, R = 0.5 and 2 kpc), realistic-noise chi-stop PINNs only.
Style of primer Fig. 2. Reads truth/truth_tensor.npz and sweep/chi_*.npz; writes figs/asym_vs_n_R0.5_R2.png.
Local MW-like frame (x to GC, y along rotation, z = x cross y), (km/s/kpc)^2."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
C = 1.0 / 1.045937e-6
NS = [50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]
R_SUN = [0.25, 0.5, 1.0, 2.0, 4.0]
INK, INK2, GRID, BLUE = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": INK2, "xtick.color": "#898781", "ytick.color": "#898781"})
t = np.load(HERE / "truth/truth_tensor.npz")
F0 = t["obs_frames"][0]
loc = lambda T: np.einsum("ai,...ij,bj->...ab", F0, 0.5 * (T + np.swapaxes(T, -1, -2)), F0)  # noqa: E731
OFF = [(0, 1, "T$_{xy}$"), (0, 2, "T$_{xz}$"), (1, 2, "T$_{yz}$")]
fire = {R: np.abs(np.stack([t[f"Tloc|obs|R{R:g}"][:, i, j] for i, j, _ in OFF], -1)) for R in (0.5, 2.0)}

fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.9), sharex=True)
for r, (R, lim) in enumerate(((0.5, 450), (2.0, 150))):
    tru = loc(t[f"T|sun|R{R:g}"])
    iR = R_SUN.index(R)
    med, lo, hi = [], [], []
    for n in NS:
        zs = [np.load(f) for f in sorted((HERE / "sweep").glob(f"chi_n{n:04d}_c*.npz"))]
        af = json.loads(str(zs[0]["meta"]))["a_fac"]
        M = np.concatenate([z["sun_M"][:, iR] for z in zs]).astype(np.float64)
        T = loc(3.0 / R * M / af * C)
        v = np.stack([T[:, i, j] for i, j, _ in OFF], -1)
        q = np.percentile(v, [16, 50, 84], axis=0)
        lo.append(q[0]); med.append(q[1]); hi.append(q[2])
    lo, med, hi = map(np.array, (lo, med, hi))
    for c, (i, j, lab) in enumerate(OFF):
        ax = axs[r, c]
        f = np.median(fire[R][:, c])
        ax.axhspan(-f, f, color="#c3c2b7", alpha=0.35, lw=0, label="FIRE: ±median |T| over 16 Sun-like observers")
        ax.axhline(0, color="#c3c2b7", lw=0.8)
        ax.fill_between(NS, lo[:, c], hi[:, c], color=BLUE, alpha=0.16, lw=0)
        ax.plot(NS, med[:, c], color=BLUE, lw=1.8, label="PINN, realistic noise (χ-stop): median, 16–84%")
        ax.axhline(tru[i, j], color=INK, ls=(0, (4, 2)), lw=1.1, label="m12i truth at the Sun")
        ax.set_xscale("log")
        ax.set_xlim(45, 2300)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"{lab},  R = {R:g} kpc", fontsize=9)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        if r == 1:
            ax.set_xlabel("pulsars n")
    axs[r, 0].set_ylabel("(km s$^{-1}$ kpc$^{-1}$)$^2$")
h, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l_, loc="upper center", ncol=3, fontsize=6.6, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(HERE / "figs/asym_vs_n_R0.5_R2.png", dpi=220)
print("wrote figs/asym_vs_n_R0.5_R2.png")

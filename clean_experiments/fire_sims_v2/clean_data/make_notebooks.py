#!/usr/bin/env python
"""Writes the clean-data notebooks (thin wrappers around common.py / plots.py).
Re-run to regenerate them (all, or only the ones named as arguments); outputs are not stored. Kernel: galactopinns."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SETUP = """\
%matplotlib inline
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))      # clean_data/
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import common as C, plots as P
C.apply_style()
res = C.load_results()                   # whatever shards exist now; prints the coverage"""

INTRO = """\
**Clean-data recovery vs n** (PLAN.md). FIRE m12i, noise-free mock catalogs (`s0`), PINN IV on
the fixed MW NFW, LOS+Sun+rho, Sun-relative loss, 2500 epochs (last kept). Per n: 100 catalogs
x 10 members (init + collocation seeds). *Individual* = every member; *ensemble* = per-catalog
mean of K members' raw predictions (exactly the ensemble-mean potential's metrics), over all disjoint
K-subsets of the 10 members (K = 10: one ensemble per catalog, used in the headline).
Individual models: median line with shaded 50% and 90% bands (blue). Ensembles (orange): median with
the 50% (thin solid) and 90% (dashed) band edges as outlines; curve figures show the 90% edges only.
Works on partial results: the coverage table says what is on disk."""

NOTEBOOKS = {
    "01_error_vs_n.ipynb": [
        ("md", "# 01: 2-kpc errors vs n (paper figure)\n\n" + INTRO),
        ("code", SETUP),
        ("code", "fig = P.fig_error_vs_n(res, K=10)\nprint(C.savefig(fig, 'clean_error_vs_n'))"),
        ("code", "# paper version: insets over n = 1000-2000 (P.ZOOM_N) on the rho panels, y ranges in P.ZOOM\n"
                 "fig = P.fig_error_vs_n(res, K=10, zoom=P.ZOOM)\nprint(C.savefig(fig, 'clean_error_vs_n_zoom'))"),
        ("md", "Median [5th, 95th percentile], in %: `gacc` = Sun-relative acceleration error in "
               "the 2-kpc bubble; `rho2`, `rhodm2` = signed errors of the Gauss-law "
               "<rho_tot> and of <rho_DM> = <rho_tot> - <rho_b>_true in the 2-kpc Sun sphere."),
        ("code", "C.summary_table(res, K=10)"),
        ("code", "nfw = pd.Series(res.get('nfw', {}))   # NFW alone\n"
                 "frac = [k for k in nfw.index if k.startswith(('acc', 'gacc', 'rho')) and not k.startswith('rhohat')]\n"
                 "print('fractional errors [%]:'); print(nfw[frac].mul(100).round(1).to_string())\n"
                 "print('rhohat [Msun/pc^3]:', nfw.filter(like='rhohat').round(5).to_dict())\n"
                 "print('sun_off [mm/s/yr]:', round(nfw['sun_off'], 3), '| dex:', round(nfw['dex'], 3))"),
        ("md", "Same metrics in the 0.5- and 4-kpc Sun spheres (median over individual models / ensembles):"),
        ("code", "cols = ['rho0.5', 'rhodm0.5', 'rho2', 'rhodm2', 'rho4', 'rhodm4']\n"
                 "ind = res['members'].groupby('n')[cols].median().mul(100).round(1)\n"
                 "ens = res['ensembles'].query('K == 10').groupby('n')[cols].median().mul(100).round(1)\n"
                 "pd.concat({'individual': ind, 'ensemble K=10': ens}, axis=1)"),
    ],
    "02_rotation_curve.ipynb": [
        ("md", "# 02: Rotation curve\n\nv_c(R) = sqrt(R <-a_R>_phi) on midplane rings R = 2-20 kpc "
               "(360 azimuths), against tree-code truth at the same points (`inputs/truth_extra.npz`). "
               "Grey span: 5-95% of the pulsars' galactocentric R at that n. Most of every ring is "
               "far from the pulsars, so this mostly tests extrapolation.\n\n" + INTRO),
        ("code", SETUP),
        ("code", "fig = P.fig_rotation_curve(res, n_show=(50, 200, 2000), K=10)\n"
                 "print(C.savefig(fig, 'clean_rotation_curve'))"),
        ("md", "The same, but only the 20-degree wedge centred on the Sun's azimuth (phi = 170-190 deg): "
               "the part of each ring closest to the pulsars, i.e. the local rotation curve the data "
               "actually constrain. (Shards written before the sector output was added are skipped.)"),
        ("code", "fig = P.fig_rotation_curve(res, n_show=(50, 200, 2000), K=10, kind='vc_sun')\n"
                 "print(C.savefig(fig, 'clean_rotation_curve_sun'))"),
        ("md", "Median |Delta v_c / v_c| [%] averaged over radial ranges:"),
        ("code", "R, vt = res['truth']['ring_R'], res['truth']['vc']\n"
                 "rows = []\n"
                 "for n in sorted(res['curves']):\n"
                 "    for tag, arr in (('ind', res['curves'][n]['vc']), ('ens10', res['ens_curves'][n][10]['vc'])):\n"
                 "        e = np.abs(arr / vt - 1) * 100     # NaN where v_c^2 < 0 (only beyond r_s in practice)\n"
                 "        rows.append(dict(n=n, kind=tag, **{f'{a}-{b} kpc': np.nanmedian(np.nanmean(e[:, (R >= a) & (R <= b)], 1))\n"
                 "                                         for a, b in ((6, 10), (4, 12), (2, 15.5))}))\n"
                 "pd.DataFrame(rows).pivot(index='n', columns='kind').round(2)"),
    ],
    "03_density_vs_R.ipynb": [
        ("md", "# 03: Density in 0.5-kpc spheres along the Sun-GC line\n\n"
               "Spheres centred in the midplane at y = 0, R = 4.1-12.1 kpc (8.1 = the Sun). "
               "Model <rho_tot> by Gauss's law (1024 points per sphere); "
               "<rho_DM> = <rho_tot>_pred - <rho_b>_true (perfect knowledge of the mean baryon density "
               "in each sphere). Truth: particle masses, thin dark band = compound-Poisson shot noise "
               "(~150 DM particles per sphere near the Sun). Wide light-grey band: the pulsars' galactocentric "
               "R, 5th-95th percentile over all catalogs at that n (radial data coverage).\n\n"
               "**Lines at +-14 deg from the Sun-GC line, zoomed axes and the geometry: notebook "
               "`05_lines_of_sight.ipynb`.**\n\n" + INTRO),
        ("code", SETUP),
        ("code", "fig = P.fig_density_vs_R(res, n_show=(50, 200, 2000), K=10)\n"
                 "print(C.savefig(fig, 'clean_density_vs_R'))"),
        ("md", "Median signed fractional error [%] per sphere (individual models), rows = n:"),
        ("code", "t = res['truth']; lr = t['line_rho']\n"
                 "def table(kind):\n"
                 "    out = {}\n"
                 "    for n in sorted(res['curves']):\n"
                 "        a = res['curves'][n]['line_rho'] if kind == 'ind' else res['ens_curves'][n][10]['line_rho']\n"
                 "        dm = (a - lr['baryons'][None, :, 0] - lr['dark'][None, :, 0]) / lr['dark'][None, :, 0]\n"
                 "        out[n] = np.median(dm, 0) * 100\n"
                 "    return pd.DataFrame(out, index=[f'R={r:.1f}' for r in t['line_R']]).T.round(0)\n"
                 "table('ind')"),
        ("code", "table('ens')   # 10-member ensembles"),
    ],
    "04_diagnostics.ipynb": [
        ("md", "# 04: Diagnostics\n\nConvergence vs epoch (is the last epoch a fair choice on "
               "clean data?), ensemble size, catalog vs init variance, absolute vs Sun-relative "
               "acceleration error, timings.\n\n" + INTRO),
        ("code", SETUP),
        ("code", "fig = P.fig_convergence(res)\nprint(C.savefig(fig, 'clean_convergence'))"),
        ("code", "fig = P.fig_ensemble_size(res, n_show=(50, 200, 2000))\n"
                 "print(C.savefig(fig, 'clean_ensemble_size'))"),
        ("md", "Std of each metric (percentage points) within a catalog (sigma_W: inits/collocation) and between "
               "catalogs (sigma_B = sqrt(var(catalog means) - sigma_W^2/10), i.e. with the leftover init noise of a "
               "10-member mean removed):"),
        ("code", "P.variance_table(res)"),
        ("md", "Absolute vs Sun-relative acceleration error and the Sun offset (medians):"),
        ("code", "res['members'].groupby('n')[['acc', 'gacc', 'sun_off', 'dex', 'negfrac']].median().round(4)"),
        ("code", "pd.Series(res['seconds']).div(3600).round(2).rename('GPU-hours (train+eval)')"),
        ("code", "C.missing_shards()[:20]"),
        ("md", "**Convergence diagnostic** (`slurm/long.sbatch`): catalog chunk 0 retrained to 10,000 epochs at "
               "n = 50, 200, 500, 1000, 2000, same seeds (the first 2500 epochs reproduce the production run). "
               "Results in `results_long/`; skipped if absent."),
        ("code", "long_dir = C.HERE / 'results_long'\n"
                 "if (long_dir / 'shards').exists():\n"
                 "    res_long = C.load_results(results=long_dir, verbose=False)\n"
                 "    fig = P.fig_long_convergence(res_long)\n"
                 "    print(C.savefig(fig, 'clean_long_convergence'))"),
    ],
    "05_lines_of_sight.ipynb": [
        ("md", "# 05: Density along lines of sight from the GC\n\n"
               "Notebook 03 measures <rho> in 0.5-kpc spheres along the Sun-GC line, which runs through the "
               "middle of the data. Here the same spheres (centres at R = 4.1-12.1 kpc, step 0.5, midplane) "
               "also sit on the lines through the GC rotated by **+-7 deg** (closest approach to the Sun "
               "8.1 sin 7 = 0.99 kpc) and **+-14 deg** (8.1 sin 14 = 1.96 kpc: they skim the 2-kpc evaluation "
               "bubble). This asks: how fast does the recovered density degrade away from where the pulsars "
               "are, and is the Sun-GC result special to that direction?\n\n"
               "**How it was computed** (no retraining): `eval_lines.py` (job script `slurm/lines.sbatch`) "
               "re-evaluated every saved model (11,000, all n) on the new spheres, Gauss's law with 1024 points "
               "per sphere as in training, and summed the FIRE particles in each sphere for the truth. The "
               "0-deg line was recomputed too and gated against the training-time numbers (models and truth). "
               "Outputs: `inputs/truth_lines.npz`, `results/lines/`; loaded by `C.load_lines(res)`.\n\n"
               "**Reading the density figures:** blue = individual models (median, 50% and 90% bands); orange "
               "= 10-member ensembles (median, dashed 90% edges); black = FIRE truth (thin dark band: shot "
               "noise); dashed grey = NFW alone (top) / the NFW halo's own density (bottom). Wide light-grey "
               "band = the pulsars' galactocentric R, 5th-95th percentile (radial data coverage); dotted "
               "vertical line = R = 8.1 kpc. Axes are linear and **zoomed** (rho_tot 0-0.15, rho_DM "
               "+-0.05 Msun/pc^3, `P.DENSITY_ZOOM`), so the inner spheres saturate on purpose. Line colours "
               "elsewhere: same side of the Sun-GC line = same colour, 7 deg dashed, 14 deg solid.\n\n"
               "**Caveats.** (1) rho_DM = model rho_tot - true baryons, so its absolute error is *identical* "
               "to rho_tot's; the two rows differ only by the baryon offset. (2) Near the GC neighbouring lines' "
               "spheres overlap (the +-7 deg spheres are 0.5 kpc from the 0-deg ones at R = 4.1, 1.0 kpc at "
               "R = 8.1), so the lines are not independent there. (3) The off-axis lines are not data-free: the "
               "pulsars reach 2.7 kpc from the Sun (95th percentile) and +-1.1 kpc in z; they just have fewer "
               "pulsars nearby (panel c below). (4) The sharp truth spikes at R ~ 5-7 kpc are gas (arms or "
               "rings); stars and DM are smooth.\n\n" + INTRO),
        ("code", SETUP + "\nL = C.load_lines(res)                    # eval_lines.py outputs -> res['lines']"),
        ("md", "## Geometry\n\n"
               "(a) Every line's 0.5-kpc spheres to scale on the true midplane density, with the 2-kpc "
               "bubble (dashed), the solar circle (dotted) and one catalog's pulsars (blue dots, projected). "
               "The frame is rotated by 180 deg so R grows to the right as in the density figures; a rotation "
               "keeps the handedness, so positive angles are counter-clockwise seen from +z. (b) Where the "
               "pulsars are in R; the grey span is the shaded band of the density figures, ticks = sphere "
               "centres. (c) Data support: mean number of a catalog's pulsars within 1 kpc of each sphere."),
        ("code", "fig = P.fig_los_geometry(res, n=2000, catalog=0)\n"
                 "print(C.savefig(fig, 'clean_los_geometry'))"),
        ("code", "fig = P.fig_los_map(res, n=2000, catalog=0)      # panel (a) on its own\n"
                 "print(C.savefig(fig, 'clean_los_map'))"),
        ("code", "pd.concat({n: pd.DataFrame(P.los_support(res, n), index=[P.deg_label(d) for d in L['los_deg']],\n"
                 "                            columns=[f'{r:.1f}' for r in L['R']]).round(1)\n"
                 "           for n in (50, 2000)}, names=['n', 'line'])   # pulsars within 1 kpc of each sphere"),
        ("md", "## Density along each line (zoomed)"),
        ("code", "for d in L['los_deg']:\n"
                 "    fig = P.fig_density_vs_R(res, n_show=(50, 200, 2000), K=10, los=d, zoom=P.DENSITY_ZOOM)\n"
                 "    print(C.savefig(fig, f'clean_density_vs_R_{P.los_tag(d)}'))\n"
                 "    plt.show()"),
        ("md", "## All lines side by side\n\n"
               "Model minus truth <rho> per sphere (individual models: median and 50% band). One panel "
               "serves rho_tot and rho_DM, since their absolute errors are identical."),
        ("code", "fig = P.fig_los_compare(res, n_show=(50, 200, 2000))\n"
                 "print(C.savefig(fig, 'clean_los_compare'))"),
        ("md", "## Radial slope over the pulsars' range: truth vs models\n\n"
               "A straight line rho(R) = a + b (R - 8.1) is fitted by least squares to the 7 spheres at "
               "R = 6.1-9.1 kpc (inside the grey band at every n; `C.SLOPE_WINDOW`), with the **same estimator** "
               "applied to the black truth line, to every individual model, every 10-member ensemble and NFW "
               "alone (`C.line_fit`, `C.los_slopes`). The truth's uncertainty is the standard error of its fit, "
               "i.e. how far the truth is from a straight line (the gas spikes); its shot-noise-only SE is "
               "~0.3-0.5e-3 (column `truth_se_shot`). Slopes in 1e-3 Msun pc^-3 kpc^-1, negative = density "
               "falling outward. Because the fit is linear and the same true baryons are subtracted from model "
               "and truth, the model-minus-truth slope is identical for rho_tot and rho_DM; but the true "
               "rho_DM slope is ~8x shallower, so the same error matters much more for rho_DM.\n\n"
               "First what the fit is (n = 2000), then the slopes vs n:"),
        ("code", "fig = P.fig_los_slope_fits(res, n=2000)\n"
                 "print(C.savefig(fig, 'clean_los_slope_fits'))"),
        ("code", "fig = P.fig_los_slopes(res)\n"
                 "print(C.savefig(fig, 'clean_los_slopes'))"),
        ("code", "st = C.slope_table(C.los_slopes(res))\n"
                 "cols = ['truth', 'truth_se', 'truth_se_shot', 'model_median', 'model_q5', 'model_q95', 'ens_median']\n"
                 "st[cols] *= 1e3                                    # 1e-3 Msun pc^-3 kpc^-1\n"
                 "st['line'] = st['line'].map(P.deg_label)\n"
                 "st[st.n.isin([50, 200, 2000])].set_index(['rho', 'line', 'n']).round(2)"),
        ("md", "Same fit over the full line (R = 4.1-12.1 kpc), median model slope vs truth:"),
        ("code", "sf = C.slope_table(C.los_slopes(res, window=(4.1, 12.1)))\n"
                 "sf['line'] = sf['line'].map(P.deg_label)\n"
                 "sf[sf.n.isin([50, 200, 2000])].pivot_table(index=['rho', 'n'], columns='line',\n"
                 "                                            values=['truth', 'model_median']).mul(1e3).round(2)"),
        ("md", "Median signed fractional rho_DM error [%] per sphere, rows = n, one table per line:"),
        ("code", "def table(kind='ind', los=0.0):\n"
                 "    i = int(np.flatnonzero(np.isclose(L['los_deg'], los))[0])\n"
                 "    tb, td = L['truth']['baryons'][i, :, 0], L['truth']['dark'][i, :, 0]\n"
                 "    out = {}\n"
                 "    for n in sorted(L['curves']):\n"
                 "        a = (L['curves'][n] if kind == 'ind' else L['ens_curves'][n][10])[:, i]\n"
                 "        out[n] = np.median((a - tb - td) / td, 0) * 100\n"
                 "    return pd.DataFrame(out, index=[f'R={r:.1f}' for r in L['R']]).T.round(0)\n"
                 "for d in L['los_deg']:\n"
                 "    print(f'line {P.deg_label(d)}, individual models'); display(table('ind', d))"),
        ("code", "for d in L['los_deg']:\n"
                 "    print(f'line {P.deg_label(d)}, 10-member ensembles'); display(table('ens', d))"),
        ("md", "## Realistic noise (`aa_realistic_noise`), same lines\n\n"
               "The noisy run's models (hetW labels, chi-stop rule) evaluated on the same spheres by "
               "`aa_realistic_noise/eval_lines_noisy.py` (gated against that run's shards). Each noisy model "
               "is the exact twin of a clean one (same positions, init and collocation; only labels and "
               "weights differ), so truth, geometry and the grey band are the clean run's. "
               "`variant='chi'`: the chi-stop snapshot (the paper rule); `'end'`: the same model at epoch 2500. "
               "Orange = 10-member ensembles, which here share one noisy catalog (they only average out "
               "initialization noise). Figures go to `aa_realistic_noise/figs/`."),
        ("code", "NR = {v: C.load_lines_noisy(res, v) for v in ('chi', 'end')}\n"
                 "def save_noisy(fig, name):\n"
                 "    for ext in ('pdf', 'png'):\n"
                 "        fig.savefig(C.NOISY / 'figs' / f'{name}.{ext}', bbox_inches='tight', dpi=200)\n"
                 "    print(C.NOISY / 'figs' / f'{name}.pdf')\n"
                 "for v, lab in (('chi', 'χ-stop models'), ('end', 'models at epoch 2500')):\n"
                 "    fig = P.fig_density_vs_R(NR[v], n_show=(50, 2000), los=-7.0, zoom=P.DENSITY_ZOOM,\n"
                 "                             title=f'Realistic noise, {lab}')\n"
                 "    save_noisy(fig, f'noisy_density_vs_R_losm7' + ('' if v == 'chi' else '_end'))\n"
                 "    plt.show()"),
        ("md", "### Radial slopes with realistic noise\n\n"
               "The same straight-line fit over R = 6.1-9.1 kpc as above, on the noisy models: slope vs n per "
               "line, with the clean twins' median slope as a dotted reference, then what the fit is at "
               "n = 50 and 2000 (chi-stop models)."),
        ("code", "for v, lab in (('chi', 'Realistic noise, χ-stop'), ('end', 'Realistic noise, epoch 2500')):\n"
                 "    fig = P.fig_los_slopes(NR[v], title=lab, ref=res)\n"
                 "    save_noisy(fig, 'noisy_los_slopes' + ('' if v == 'chi' else '_end'))\n"
                 "    plt.show()"),
        ("code", "for n in (50, 2000):\n"
                 "    fig = P.fig_los_slope_fits(NR['chi'], n=n, title='Realistic noise, χ-stop')\n"
                 "    save_noisy(fig, f'noisy_los_slope_fits_n{n}')\n"
                 "    plt.show()"),
        ("code", "def slope_tab(r):\n"
                 "    t = C.slope_table(C.los_slopes(r))\n"
                 "    cols = ['truth', 'truth_se', 'model_median', 'model_q5', 'model_q95', 'ens_median']\n"
                 "    t[cols] *= 1e3\n"
                 "    t['line'] = t['line'].map(P.deg_label)\n"
                 "    return t[t.n.isin([50, 200, 2000])].set_index(['rho', 'line', 'n'])[cols + ['err_pct', 'within_1se']]\n"
                 "pd.concat({'clean': slope_tab(res), 'noisy χ-stop': slope_tab(NR['chi']),\n"
                 "           'noisy end': slope_tab(NR['end'])}, axis=1).round(2)"),

        ("md", "### Slope averaged over the five lines\n\n"
               "Per model: average its five profiles, then fit (`C.los_mean_slopes`). The fit is linear, so this "
               "equals the mean of its five per-line slopes; for the truth too. It is the slope of the "
               "wedge-averaged (-14...+14 deg) profile, which smooths the gas features any single line crosses. "
               "Table in 1e-3 Msun pc^-3 kpc^-1; `right_sign` = fraction of models with the truth's sign."),
        ("code", "runs = {'clean': res, 'noisy χ-stop': NR['chi'], 'noisy end': NR['end']}\n"
                 "fig = P.fig_los_mean_slope([('clean', res, C.C_IND, True),\n"
                 "                            ('noisy χ-stop', NR['chi'], C.PAPER_PALETTE[2], False)])\n"
                 "print(C.savefig(fig, 'clean_vs_noisy_los_mean_slope'))\n"
                 "save_noisy(fig, 'noisy_los_mean_slope')\n"
                 "plt.show()\n"
                 "C.mean_slope_table(runs, ns=(50, 100, 200, 500, 1000, 2000))"),
    ],
}


def cell(kind, src):
    lines = [s + "\n" for s in src.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": lines}


for name in sys.argv[1:] or NOTEBOOKS:     # e.g. `python make_notebooks.py 03_density_vs_R.ipynb`
    cells = NOTEBOOKS[name]
    nb = {"cells": [cell(k, s) for k, s in cells],
          "metadata": {"kernelspec": {"display_name": "galactopinns", "language": "python",
                                      "name": "galactopinns"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (HERE / name).write_text(json.dumps(nb, indent=1))
    print("wrote", HERE / name)

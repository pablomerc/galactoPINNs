#!/usr/bin/env python
"""Writes the four realistic-noise notebooks (thin wrappers around common.py / plots.py).
Re-run to regenerate them; outputs are not stored. Kernel: galactopinns. The notebooks read
P.RESULTS and save to P.FIGS (env RN_RESULTS / RN_FIGS, default results/ and figs/)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

SETUP = """\
%matplotlib inline
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))      # aa_realistic_noise/
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import common as C, plots as P
C.apply_style()
noisy = C.load_noisy(results=P.RESULTS)  # whatever noisy shards exist now; prints the coverage
clean = C.load_clean(verbose=False)      # the noise-free twins (clean_data shards, cached in cache_clean/)"""

INTRO = """\
**Realistic-noise recovery vs n** (PLAN.md). FIRE m12i, PINN IV on the fixed MW NFW, the clean
run's grid (11 n x 100 catalogs x 10 members, same positions / init / collocation seeds) with
realistic pulsar noise: `het` (each mock pulsar's sigma resampled from the 47 real ones,
Gaussian eps along the LOS), sigma-weighted Sun-relative LOS loss, and the paper's chi-stop
(first epoch with chi = <|r|/sigma> <= sqrt(2/pi) after an update, cap 2500; models that never
cross keep the epoch-2500 model). Every member also trains on to 2500 (`noisy['end']`), and every
model has a noise-free twin in clean_data (`clean`), so the cost of noise and the effect of
chi-stop are paired differences. All members of a catalog share its noise draw: the ensembles
average init noise, not data noise. A 10% baryon error (one shared factor) is added to rho_DM by
convolution, never divided by sqrt(K).
Colours: chi-stop individuals blue (shaded 50/90%), 10-member ensembles orange (outlined),
epoch-2500 purple, clean twins green, NFW alone grey dashed, real catalog (n = 47) dotted.
Works on partial results: the coverage table says what is on disk."""

NOTEBOOKS = {
    "01_error_vs_n.ipynb": [
        ("md", "# 01: 2-kpc errors vs n, cost of noise\n\n" + INTRO),
        ("code", SETUP),
        ("code", "fig = P.fig_noisy_error_vs_n(noisy, clean, K=10)\nprint(P.save(fig, 'noisy_error_vs_n'))"),
        ("md", "Median [5th, 95th percentile], in %: `gacc` = Sun-relative acceleration error in the 2-kpc "
               "bubble; `rho2`, `rhodm2` = signed errors of the Gauss-law <rho_tot> and of <rho_DM> = "
               "<rho_tot> - <rho_b>_true in the 2-kpc Sun sphere. Chi-stop models (the paper's number):"),
        ("code", "C.summary_table(noisy['chi'], K=10)"),
        ("code", "C.summary_table(noisy['end'], K=10)   # the epoch-2500 models"),
        ("code", "C.summary_table(clean, K=10)          # the clean run (= clean_data/results/summary.md)"),
        ("md", "Cost of noise: chi-stop vs epoch 2500 vs the clean twins, and the twin-paired differences "
               "Delta_noise = @2500 - clean, Delta_stop = chi - @2500 (0 for models that never crossed), "
               "Delta_total = chi - clean."),
        ("code", "fig = P.fig_noisy_cost_of_noise(noisy, clean, col='gacc')\nprint(P.save(fig, 'noisy_cost_of_noise'))"),
        ("code", "pr = C.paired(noisy, clean, cols=['gacc', 'rhodm2'], level='ind')\n"
                 "cols = [f'd_{k}_gacc' for k in ('noise', 'stop', 'total')] + [f'dabs_{k}_rhodm2' for k in ('noise', 'stop', 'total')]\n"
                 "pr.groupby('n')[cols].median().mul(100).round(2) if len(pr) else pr   # medians [pp]"),
        ("md", "n_equiv: the clean n whose median gacc equals the noisy chi-stop median:"),
        ("code", "pd.concat({lv: C.n_equiv(noisy, clean, col='gacc', level=lv) for lv in ('ind', 'ens10')}, axis=1)"),
        ("md", "Same metrics in the 0.5- and 4-kpc Sun spheres (median over chi-stop models / ensembles):"),
        ("code", "cols = ['rho0.5', 'rhodm0.5', 'rho2', 'rhodm2', 'rho4', 'rhodm4']\n"
                 "ind = noisy['chi']['members'].groupby('n')[cols].median().mul(100).round(1)\n"
                 "ens = noisy['chi']['ensembles'].query('K == 10').groupby('n')[cols].median().mul(100).round(1)\n"
                 "pd.concat({'individual': ind, 'ensemble K=10': ens}, axis=1)"),
    ],
    "02_chi_stop.ipynb": [
        ("md", "# 02: chi-stop\n\nCrossed fractions, chi-stop epochs, chi at the cap vs chi* = sqrt(2/pi), the "
               "noise level chi_noise = mean|eps| (a perfect model's chi), the clean twin scored on the noisy "
               "labels (chi_twin: if even the noise-free fit stays above chi*, the large-n plateau is FIRE "
               "texture, not noise), ensemble chi (Jensen), and the noise-absorption slope beta.\n\n" + INTRO),
        ("code", SETUP),
        ("code", "fig = P.fig_chi_stop_stats(noisy)\nprint(P.save(fig, 'chi_stop_stats'))"),
        ("code", "st = C.stop_stats(noisy)\n"
                 "st[['models', 'crossed', 'cat_all', 'cat_any', 'cat_none', 'e_chi_q50', 'chi_end_q50', 'chi_min_q50',\n"
                 "    'noncross_above_noise', 'chi_twin_q50', 'twin_below', 'beta_chi_q50', 'beta_end_q50',\n"
                 "    'crossed_ens', 'rho_echi_noise_cat', 'p_echi_noise_cat']].round(3)"),
        ("md", "Invariants (all 0 for paper use): latch, never-crossed chi-keys == end-keys, Jensen, post-hoc chi:"),
        ("code", "C.invariants(noisy)"),
        ("md", "The paper's chi-stop figure, regenerated from the LOO shard `n0050_t00` (training chi and the "
               "4-kpc validation error, 25-epoch running means), next to the population version from this run:"),
        ("code", "fig = P.fig_chi_stop_overfit(noisy)\nprint(P.save(fig, 'chi_stop_overfit'))\n"
                 "fig = P.fig_chi_stop_overfit_paper()\nprint(P.save(fig, 'chi_stop_overfit_paper'))"),
        ("md", "LOO reproduction: the LOO chi-stop model of catalogs 0-9 (same noisy data, other seeds) should "
               "fall inside the 10-member min-max for ~33 of 40 (n, catalog):"),
        ("code", "lr = C.loo_reproduction(noisy)\nprint(lr.attrs)\nlr"),
        ("md", "Pulls (pred - y_noisy)/sigma by sigma decile of the 47 real pulsars (median over models of the "
               "mean |pull|; 'truth' = y_true, i.e. |eps|):"),
        ("code", "pl = noisy['pulls']\n"
                 "pl.groupby(['n', 'variant', 'decile']).pull_mabs.median().unstack('decile').round(2) if len(pl) else pl"),
    ],
    "03_baryons_density.ipynb": [
        ("md", "# 03: rho_DM with the 10% baryon error, density vs R\n\n"
               "s_b = 0.1 rho_b / rho_DM per sphere (18.8% / 21.1% / 14.1% at R = 0.5 / 2 / 4 kpc), one fully "
               "correlated factor: the model-error distribution is convolved with N(0, s_b) (exact mixture "
               "quantiles) and never divided by sqrt(K). Budget per n: bias = median (68% catalog-bootstrap CI), "
               "sigma_PINN = (q84 - q16)/2 across catalogs, total = sqrt(sigma_PINN^2 + sigma_b^2), and the "
               "crossover n where sigma_PINN = sigma_b. The density truth's TOTAL shot noise is a shared bias "
               "floor.\n\n" + INTRO),
        ("code", SETUP),
        ("code", "budget = C.budget_table(noisy, clean)          # ~10 s (1000 bootstrap draws)\n"
                 "fig = P.fig_baryon_budget(noisy, clean, budget)\nprint(P.save(fig, 'baryon_budget'))"),
        ("code", "C.crossover(budget)"),
        ("code", "cols = ['bias', 'bias_lo', 'bias_hi', 'sigma_pinn', 'sigma_lo', 'sigma_hi', 'sigma_b', 'total', 'cq5', 'cq95']\n"
                 "b = budget[budget.n.isin([50, 100, 200, 500, 1000, 2000])]\n"
                 "b.attrs = {}                                   # the bootstrap draws (arrays) there break pandas joins\n"
                 "b = b.set_index(['R', 'n', 'run', 'level'])\n"
                 "b[cols].mul(100).round(1).join(b[['models', 'crossed']]).sort_index()"),
        ("code", "fig = P.fig_rhodm_vs_n_baryon(noisy, clean, budget)\nprint(P.save(fig, 'rhodm_vs_n_baryon'))"),
        ("md", "0.5-kpc spheres on the Sun-GC line (midplane, y = 0), noisy chi-stop and clean:"),
        ("code", "fig = P.fig_density_vs_R(noisy['chi'])\nprint(P.save(fig, 'density_vs_R_noisy'))"),
        ("code", "fig = P.fig_density_vs_R(clean, color=C.C_CLEAN, label='Noise-free model')\n"
                 "print(P.save(fig, 'density_vs_R_clean'))"),
        ("md", "Baryon term vs the truth's total shot noise per line sphere (fractions of rho_DM):"),
        ("code", "t = clean['truth']\n"
                 "pd.DataFrame(dict(s_b=C.sb_line(t), shot_total=C.shot_line(t)), index=[f'R={r:.1f}' for r in t['line_R']]).T.round(3)"),
    ],
    "04_diagnostics.ipynb": [
        ("md", "# 04: Diagnostics\n\nLocal rotation curve, error vs the catalog's information sum 1/sigma^2 "
               "(one pulsar, J1713+0747, carries half of it in the real catalog), ensemble coverage, chi "
               "convergence, ensemble size, timings.\n\n" + INTRO),
        ("code", SETUP),
        ("code", "fig = P.fig_noisy_rotation_curve_sun(noisy, clean, n_show=(50, 200, 2000), K=10)\n"
                 "print(P.save(fig, 'noisy_rotation_curve_sun'))"),
        ("code", "fig = P.fig_noisy_diagnostics(noisy, clean)\nprint(P.save(fig, 'noisy_diagnostics'))"),
        ("md", "Fraction of catalogs whose 10-member ensemble error is within the member spread:"),
        ("code", "C.coverage_check(noisy['chi'])"),
        ("md", "Absolute vs Sun-relative acceleration error, Sun offset (medians, chi-stop models):"),
        ("code", "noisy['chi']['members'].groupby('n')[['acc', 'gacc', 'sun_off', 'dex', 'negfrac']].median().round(4)"),
        ("md", "Twin pairing per shard (seeds, catalogs, positions, pool rows equal to the clean shard):"),
        ("code", "C.pairing_check(P.RESULTS)"),
        ("code", "pd.Series(noisy['seconds']).div(3600).round(2).rename('GPU-hours (train+eval)')"),
        ("code", "C.missing_shards(P.RESULTS)[:20]"),
    ],
}


def cell(kind, src):
    lines = [s + "\n" for s in src.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": lines}


for name, cells in NOTEBOOKS.items():
    nb = {"cells": [cell(k, s) for k, s in cells],
          "metadata": {"kernelspec": {"display_name": "galactopinns", "language": "python",
                                      "name": "galactopinns"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (HERE / name).write_text(json.dumps(nb, indent=1))
    print("wrote", HERE / name)

# Realistic-noise recovery vs n: STATUS

Updated 2026-10-20. Plan: `PLAN.md` (approved). Launcher: `run_all.sh`. Numbers: `results/summary.md`.
Figures: `figs/*.pdf|png`. Notebooks: `01_error_vs_n` … `04_diagnostics`.

## STATUS
- **2026-10-20: 10k-epoch convergence figure for the noisy data. Done.**
  - **Figures:**
    - `figs/noisy_long_convergence.{pdf,png}`: linear epoch axis, like the clean figure.
    - `figs/noisy_long_convergence_logx.{pdf,png}`: log epoch axis. Easier to read, because the χ-stop epochs at
      n = 50 and 200 are 32 and 199.
  - **Panels:**
    - left: median Sun-relative acceleration error in the 2-kpc ball;
    - right: median ⟨ρ_tot⟩ error (Gauss's law, 2-kpc sphere, vs the true total).
  - **What is plotted:** n = 50 / 200 / 1000, 100 models each (chunk 0).
    - Noisy runs are solid lines, the clean twins dashed (same catalogs and seeds, from `clean_data/results_long/`).
    - Open circle = median χ-stop epoch under the production rule.
  - **Gate:** epochs 1–2500 reproduce the production shards bit for bit: hist, per-epoch χ and e_chi, for noisy and
    clean.
  - **Run:** `slurm/long.sbatch` → `results_long/shards/`. Params are in group storage, `params_long/`.
  - **Code:** `long_convergence.py` makes the figures, the table and the gate. Numbers are in
    `results_long/stopping_table.md`.
  - **Training past χ-stop over-fits badly.** Median acceleration error:

    | n | χ-stop | best epoch (oracle) | epoch 2500 | epoch 10,000 |
    |---|---|---|---|---|
    | 50 | 10.7% | 10.3% @ 40 | 25% | 67% |
    | 200 | 6.7% | 6.3% @ 130 | 13% | 72% |
    | 1000 | 5.7% | 4.6% @ 400 | 6.0% | 43% |

    - Clean twins at epoch 10,000: 7.9% / 5.2% / 2.5%.
    - **χ-stop is within 0.4 points of the oracle best epoch at n = 50 and 200.** At n = 1000 it stops late
      (median epoch 2391 vs best 400): 1.2 points lost.
    - By 10k epochs every n = 1000 model has crossed χ*. By epoch 2500, only 53% had.
  - **ρ_tot at 10k:** +128% at n = 50, +17% at n = 200, −0.2% at n = 1000. At n = 1000 the median bias stays small even
    though the acceleration error is 43%.
- **2026-10-16, brainstorm only (nothing run except a 5-s numpy estimate): can Gaia / density weights recover the
  line-of-sight spikes in `figs/noisy_los_slope_fits_n50.pdf`?**
  - **The spikes are gas.** On the 0° line at R = 7.1 kpc, gas is 0.053 against about 0.02 either side. Stars and DM fall
    smoothly. A Gaia stellar-density map cannot reproduce them.
  - **At n = 50 the pulsars cannot see them.** For a known point-mass template of the excess gas, the Sun-relative LOS Δχ²
    at the mock pulsars, using the het σ's, is:
    - 0° R = 7.1 (1.75e7 Msun, 1 kpc from the Sun): 0.4 / 2.8 / 15 / 33 at n = 50 / 200 / 1000 / 2000;
    - −14° and +14° spikes (2.1–2.6 kpc away): ≤ 2 even at n = 2000.
  - **Loss weights (1/density, Gaia) redistribute information but add none.** The ρ_DM curves already subtract the *true*
    baryons. The dips come from subtracting spiky baryons from a smooth ρ_tot.
  - **Clean n = 2000 also misses the 0° spike** (`clean_data/figs/clean_density_vs_R_los0`). At large n the limit is the
    method (2500-epoch cap, spectral bias), not the data.
  - **Options for Pablo:**
    - (a) A baryon-map baseline: Φ_NFW + Φ_(stars + gas map, with realistic map errors). The NN then learns only the smooth DM.
    - (b) Report ρ_DM at the PINN's resolution: post hoc, no retraining.
    - (c) A gas-map amplitude fit: the pulsars "weigh" the arm at n ≳ 1000.
    - (d) Re-evaluate the lines on the 10k-epoch n = 2000 clean models: does longer training resolve the 0° spike?
  - **Follow-up: is a Gaia star map alone enough? No, not for the spikes and dips.**
    - Small-scale structure along the lines, rms(ρ − ρ smoothed by a Gaussian of σ = 0.5 / 1 kpc), in 1e-3 M☉/pc³ over
      R = 6.1–9.1 kpc:
      - gas 6–11 / 9–15;
      - stars 1–2 / 3–4.
    - Gas is about 45% of the baryon density averaged over the spheres.
    - The gas can also come from Gaia, through 3D dust maps (Gaia + 2MASS extinction → dust → gas). These place gas by
      distance. HI/CO surveys place it by kinematic distance, which fails toward l ≈ 0°/180°, i.e. along the 0° line.
    - **Proposed test, oracle first.** Retrain with the baseline = NFW + Φ(m12i stars), and separately NFW + Φ(m12i stars + gas),
      both from the true particles. Degrade the maps to realistic errors only if the oracle arms help.
- **2026-10-14, rotation-curve slope at the Sun, PINN vs Donlon's own method on the same mocks (add-on; nothing in
  this run was changed).** Question: can the PINN beat Donlon+2024's dv_c/dR = −2 ± 5 km/s/kpc (26 pulsars)?
  - **Answer: not at today's n.** On the same noisy catalogs, Donlon's 3-parameter fit is tighter than the PINN at
    n ≈ 50 (rms 4.8 vs 6.6). It is closer to the truth in 68–74% of catalogs. **But its quoted error is too small:**
    only 42% of catalogs lie within ±1 quoted σ (68% if honest), and only 9–17% at n = 2000.
  - **Scripts.** `donlon_fit.py` runs Donlon's fit on every mock catalog (CPU, ~4 min; injection-recovery gate PASS).
    `rc_slope.py` measures the PINN slopes and makes the comparison (CPU, 5 s; tensor route gated vs
    `tensor/stage1/results/summary.json`, PASS).
    - Outputs: `results/rc_slope/summary.{md,json}`, `donlon.npz`, `donlon_gate.json`; figure `figs/rc_slope.pdf`.
  - **Donlon's method, as implemented** (arXiv 2401.15808, the "2α−β" model of their Table 2):
    - Φ = V²/(2β)(R/R₀)^2β + α₁z²/2 + α₂z³/3, so slope = βV/R₀. Fit to [a(x) − a(x☉)]·d̂ with χ² maximum likelihood
      (no intrinsic scatter), pulsars within 3 kpc, error from the Hessian.
    - V and R₀ are fixed to the mock's true anchor, the same anchor the PINNs get.
  - **Numbers** (median [16, 84] over 100 catalogs; truth −1.1 for the 2-kpc sphere, −0.7 for the ± 2 kpc curve fit):

    | n | Donlon fit | its quoted σ | within ±1 quoted σ | Donlon rms | PINN rms (sphere / curve) |
    |---|---|---|---|---|---|
    | 26 | +0.1 [−5.6, +6.1] | 3.8 | 45% | 7.1 | – |
    | 50 | +0.5 [−3.2, +4.1] | 2.4 | 42% | 4.8 | 6.6 / 6.7 |
    | 200 | −0.5 [−2.0, +1.6] | 0.9 | 34% | 2.2 | 2.6 / 2.8 |
    | 2000 | −0.1 [−1.0, +0.8] | 0.25 | 9% | 1.3 | 1.1 / 1.0 |

  - **Why Donlon's error under-covers: model misfit.** The 3-parameter potential cannot follow FIRE's real field.
    - With noise-free labels the fit still scatters by about ±3 at n = 50 and ±0.9 at n = 2000. That scatter depends
      on which pulsars are drawn.
    - The reduced χ² is 1.1–1.5 even though the mock noise is exactly Gaussian.
    - At n = 26 the mocks quote 3.8 but scatter 5.8 (rms 7.1). If m12i is typical, Donlon's real ±5 is probably
      1.5–2× too small. That is one simulation, one observer, and Gaussian noise only; the real data's reduced χ² of
      2.2 would make it worse.
  - **Why the PINN loses at small n: the NFW prior.** The fixed NFW baseline has slope +12. At n = 50 the models
    χ-stop before leaving it: the earliest-stopping quarter sit at +8.6.
    - 10-member ensembles don't help: the member scatter within a catalog is 0.9, against 6.6 in total.
    - The PINN catches up at n ≈ 500 and wins narrowly at n ≥ 1000 (61–63% of catalogs, sphere route).
  - **Other facts from the PINN side.**
    - **Truth depends on scale:** −0.7 (± 2 kpc), −3.2 (± 1 kpc), −8.3 (± 0.5 kpc, a sub-kpc dip), −1.1 (2-kpc
      sphere). The networks give about the same slope at every window: they measure the ~2-kpc slope and never recover
      the dip.
    - **σ × ½ timing** (tensor sweep `chi05`): PINN rms 4.4 at n = 50.
    - **Information limit for the real 47:** the linear 6-parameter Fisher bound is 4.0 (Gaussian) to 8.4 (ξ = 1.6).
    - **Caveat:** the mocks use the exact Sun anchor; for the MW add δΩ₀ (~0.3–1), which matters only at n ≳ 1000.
  - **Possible next step (needs GPU retraining; your call):** a flatter-sloped baseline than the NFW (e.g. MW2022 or
    a flat-curve baseline) should remove the small-n pull. This is untested.
- **2026-10-14, lines of sight (another session's add-on; nothing in this run was changed):** these models on
  clean_data's 0°/±7°/±14° density lines, via `eval_lines_noisy.py` (job 25860166). Outputs are in
  `results/lines/`; gated ≤ 3.4e-6 M☉/pc³ vs the shards.
  - Figures: `figs/noisy_density_vs_R_losm7.pdf` (χ-stop) and `_end.pdf` (epoch 2500), n = 50 and 2000.
  - Details and numbers: `clean_data/STATUS.md` (lines-of-sight section) and `clean_data/05_lines_of_sight.ipynb`.
- **Done.** 110/110 shards: 11 n (50–2000) × 100 catalogs × 10 members = 11,000 noisy models. Each model's χ-stop snapshot
  and its epoch-2500 model are both stored. GPU time 3.8 h on L40S (array 25292688; finish 25292689).
- **Verified.**
  - `verify.py` (`results/verify.json`): PASS on all 11,000 models.
    - Every shard has identical provenance: one trainer sha, the pinned inputs, the vendored clean code, L40S.
    - Every model has an exact clean twin (seeds, positions and pool rows bit-identical).
    - The latch is consistent: post-hoc χ matches ≤ 2e-6 and resolves the crossing epoch every time.
    - `chi_ens` matches ≤ 1.3e-6; Jensen holds; every array is finite.
  - Three independent fact-checkers (own numpy code, not `common.py`) recomputed the headline tables from the raw shards: all
    match.
- **Headline** (2-kpc Sun sphere; median [5th, 95th] over 1,000 individual models):

  | n | gacc χ-stop | gacc @2500 | gacc clean twin | ρ_DM χ-stop (true baryons) | crossed |
  |---|---|---|---|---|---|
  | 50 | 11.2% [7.9, 18.9] | 22.3% | 5.7% | +44% [−144, +215] | 100% |
  | 200 | 7.4% [5.7, 11.4] | 12.5% | 3.7% | +26% [−41, +106] | 99% |
  | 1000 | 5.6% [4.4, 7.1] | 6.1% | 2.9% | +15% [−21, +52] | 65% |
  | 2000 | 4.9% [4.0, 6.1] | 5.0% | 2.7% | +14% [−13, +37] | 39% |

  - **χ-stop is essential at small n.** Paired against the same models at epoch 2500, it removes 10.8 pp of gacc at n = 50 and
    4.6 pp at n = 200. The noise-absorption slope β falls from 0.44 (@2500) to 0.14 (χ-stop) at n = 50.
  - **What noise costs, end to end** (noisy χ-stop − clean twin, gacc): +5.2 pp at n = 50, +2.2 pp at n = 2000. Noisy n = 2000 is
    as good as clean n ≈ 80.
  - **At large n, χ-stop ≈ a fixed 2500-epoch budget.** Only 39% of models cross at n = 2000. Even the noise-free twin scored on
    the noisy labels stays above χ* for 97% of models (χ_twin ≈ 0.83), so the plateau is FIRE texture / under-training, not noise.
  - **ρ_DM is biased high at every n:** +14% [13, 16] at n = 2000 (clean +5%). The baryon term doesn't change the median.
- **10% baryon uncertainty** (one shared factor; σ_b = 21% of ρ_DM at 2 kpc):
  - **At today's n ≈ 47 it hardly matters.** σ_PINN ≈ 98%, so the total is 100.5%.
  - The network scatter falls below σ_b at **n ≈ 940** (individuals; 68% CI 890–1050) or **≈ 840** (10-member ensembles). In the
    noise-free run that happens at n ≈ 99.
  - So realistic recovery is network-limited today and baryon-limited at n ≳ 10³.
  - Table: `summary.md` § "rho_DM error budget". Figures: `baryon_budget`, `rhodm_vs_n_baryon`, `density_vs_R_*`.
- **Ensembles barely help.** All 10 members share one noisy catalog, so averaging removes only initialization noise. Ensemble
  coverage is 17–32% for the signed ρ errors. The honest error bar is the across-catalog scatter (σ_PINN), which is what the
  budget uses.

## BLOCKERS / NECESSARY ACTIONS
- **2026-10-14: push `accelerations-paper` commit acaae47** (on top of 359be85; not pushed). It adds the § Field maps
  paragraph and `figures/field_density_n2000.pdf` (fig:field-density; a copy of `figs/field_density_slices_zoom4.pdf`).
  - Only that hunk and the PDF are committed. The working tree still has the tidal-tensor session's uncommitted
    edits (`\input{sections/tidal_tensor}`, references.bib, information_audit.tex), so use
    `git pull --rebase --autostash` before the push.
  - Source: `field_maps.py` (jobs 25856387 for n = 2000, 25864076 for n = 50). Gates passed: the truth xy plane
    matches `midplane_rho_xy.npz` exactly, and the rebuilt models match their shards to ≤ 1.3e-7.
  - Model shown: the χ-stop network with the **median** 2-kpc ρ among the 1,000 at that n. For n = 2000 that is
    n2000_c050-059 #92 (+4.6% on the sphere mean). For n = 50 it is n0050_c080-089 #47 (+14%, stopped at epoch 375).
  - n = 2000: median pixel error 0.15 dex (xy) and 0.18 dex (xz) inside 2 kpc. **ρ̂ < 0 beyond about 3 kpc** (21% of
    the ±4-kpc xz map, in all 10 members): tracers sit within 2.3 kpc (90%), and only about 7 of the 512 ρ ≥ 0
    collocation points (0.5–25 kpc GC shell) land in the window.
  - n = 50 (`figs/*_n0050.pdf`, not in the paper): a smooth gradient with no disk; 0.28 dex (xy) and 0.18 dex (xz).
- None for the run.
- **2026-10-14: push `accelerations-paper` commit 359be85** (rebased on Overleaf f86861d; just `git push`; 359be85 drops the CI bands in (b), marks the n grid in (a)): restores
  §Dark matter density with `figures/rhodm_detection.pdf` (fig:rhodm-detection: (a) rho_DM error vs n with bias,
  68% bands, 10%-baryon band, no-DM line; (b) uncertainty vs baryon uncertainty f with significance axis) and
  `sections/table_rhodm_detection.tex` (tab:rhodm-detection, generated by plots.py). Section text still TODO.
- 2026-10-14: realistic-noise figure is in the paper (pushed, 0a8ac04): `noisy_error_vs_n_paper.pdf` at the repo root,
  §Realistic noise, no crossed-% row. Caption still "Enter Caption" / label fig:placeholder.
- **Your call: which other figures go into the paper.** Candidates:
  - **new 2026-10-14:** `rhodm_vs_baryon_unc` (§Dark matter density): total ρ_DM uncertainty at 2 kpc vs baryon
    uncertainty f = 0–30%, one line per n (50/200/1000/2000), noisy χ-stop; walkthrough in
    `05_rhodm_vs_baryon_uncertainty.ipynb`. Scatter only (bias not included: +43% → +14%);
  - ~~`noisy_error_vs_n`~~ (done, 2-panel version above);
  - `noisy_cost_of_noise`;
  - `chi_stop_overfit_paper` (exact regeneration of the existing paper figure from the LOO shard);
  - `baryon_budget` / `rhodm_vs_n_baryon` (§Dark matter density).

## OTHER ACTION ITEMS (when you have time)
- **Paper text:**
  - The 10% baryon uncertainty needs a citation (`methods.tex:287` is commented out with `\todo{cite}`). For a 2-kpc sphere it is
    effectively the uncertainty on the baryon surface density.
  - `methods.tex:297` still says "six trials / IQR". This run reports median [5, 95] over 1,000 models, and the budget uses 16–84.
  - `results.tex` "noise-weighting effects" can't be measured without a plain-weights arm (not run, per your decision). A small arm
    (n = 50 / 200 / 2000 × 20 catalogs) is ~15 min of GPU if wanted.
- **The 0.5- and 4-kpc spheres are much less reliable than 2 kpc.**
  - R = 0.5: the clean bias is +95% at n ≤ 200, and the truth itself has ±9.5% total shot noise.
  - R = 4: the noisy bias is +115% at n = 50.
  - Headline R = 2.
- **The 2500 cap stays (your call).** The clean 10k test suggests the large-n models are under-trained; that applies here too.
- **Trainer hardening, only relevant for a rerun.** These were found by review and verified; none affects these shards (all are
  checked offline by `verify.py`):
  - SystemExit when a clean twin is missing;
  - a non-finite guard;
  - code-sha provenance in the gate JSONs and on resume;
  - the gate (d) time check;
  - a near-tie helper;
  - LOO reference pins.
  - Not applied, so `train_noisy.py` stays byte-identical to the code (sha `f5e5a4fc`) that produced the shards.

## Decisions made (for review)
- The clean code is vendored (`train_clean_645d0c99.py`, `clean_common_54102513.py`), not imported live. On the GPU the eval
  identity against the clean shards is exactly 0.
- The GPU gate was submitted by hand (`logs/gate_early.sbatch`, same sequence as `slurm/gate.sbatch`) while `run_all.sh` was being
  written. It passed: data identity bit-exact, eval identity 0, LOO replay 9/9 early e_chi exact, vmapped vs single.
- The training array was launched before the trainer review finished, because the smoke and GPU gates had already passed every
  check. The review then confirmed no defect affecting training.
- Crossed fractions at n ≥ 500 (91 / 65 / 39%) are higher than the old 6-trial runs suggested (2/6, 1/6). With 100 catalogs this is
  the better estimate.

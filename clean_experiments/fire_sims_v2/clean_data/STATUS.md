# Clean-data recovery vs n: STATUS

Updated 2026-10-14 (Figure 1 zoom version); run itself finished 2026-10-07.
- Full write-up with every figure explained: **`report/clean_data_report.pdf`** (also sent to Discord).
- Plan: `PLAN.md`. Launcher: `run_all.sh`. Numbers: `results/summary.md`.

## Q&A 2026-10-14: should the observer move to a more Sun-like spot? (Lina's paper list)
**Answer: no, keep (−8.1, 0, 0).** Scripts, Ananke files and outputs are in `observer_probe/`. CPU only.
- **Radius.** Folsom+2025 (PRL 135, 211004) makes a simulated Sun MW-equivalent by finding the radius R_M
  that encloses M_LSR = v_LSR²R⊙/G = 1.09e11 M☉, then rescaling the galaxy so that R_M becomes R⊙.
  - For m12i, R_M = **8.45 kpc** with their MW values (238 km/s, 8.3 kpc), and 7.4–7.9 kpc with
    Eilers+19 or GRAVITY-like values. 8.1 kpc sits inside that spread.
  - m12i's v_c(8.1) = 241 km/s and √(GM(<8.1)/8.1) = 237 km/s, both MW-like. TNG50 needed the rescaling
    because its disks are too extended; m12i does not.
- **Azimuth.** Our observer is 1.7 kpc (~12°) from Ananke's standard viewpoint **m12i-lsr2** (R = 8.2,
  z = 0), which is also the viewpoint of Ananke's 1/100 m12i test survey.
  - Caution: Ananke's axis matrix has det = −1 (a mirror of our frame). Convert through box coordinates.
  - Ring v_c at 8 kpc varies from 226 to 258 km/s with azimuth. Our spot gives 239, the ring median.
- **What m12i doesn't match:** the local density. m12i's disk is thicker and dynamically hotter (Ananke §II.3
  calls it M31-like), and MW2022 is ~2.3× denser in the 0.5-kpc Sun sphere. Moving the observer won't fix
  that cleanly, so the paper should state it as a caveat.
- **Optional robustness for referees:** repeat a reduced grid at Ananke's other two azimuths (lsr0 and lsr1).
- **Ananke Gaia mocks:** not needed now. We use accelerations, not stellar kinematics, and the surveys hold
  about 3×10⁹ stars per viewpoint. The useful parts (LSR positions and velocities) are already in
  `observer_probe/`.

## 2026-10-14: density along five lines of sight (0°, ±7°, ±14°), zoomed, plus radial slopes
**Notebook `05_lines_of_sight.ipynb`** (executed, outputs stored) has the geometry, the standalone map, one
zoomed density figure per line, a side-by-side comparison, the slope fits and per-sphere tables.
- **Your question: the wide light-grey band** in `clean_density_vs_R.pdf` is the pulsars' galactocentric R,
  5th–95th percentile over all catalogs at that n (≈6.1–9.2 kpc), i.e. the radial data coverage. The thin
  dark band hugging the black line is the truth's ±1σ shot noise.
- **Lines:** spheres at R = 4.1–12.1 kpc on the GC lines rotated ±7° (closest approach to the Sun 0.99 kpc)
  and ±14° (1.96 kpc, skimming the 2-kpc bubble). Positive angles are counter-clockwise seen from +z.
- **How it was computed:** `eval_lines.py` / `slurm/lines.sbatch` (job 25845160, ~3 GPU-min after ~10 min of
  cold-start imports). No retraining: all 11,000 saved models were re-evaluated and the particles summed.
  - Gates: the 0° truth and the 0° model fluxes reproduce the stored ones exactly; NFW alone also matches.
- **Figures** (`figs/`):
  - `clean_density_vs_R_{los0,losp7,losm7,losp14,losm14}.pdf`. Axes are linear and zoomed: ρ_tot 0–0.15 and
    ρ_DM ±0.05 (`P.DENSITY_ZOOM`). The inner spheres saturate on purpose.
  - `clean_los_map.pdf` (map panel alone), `clean_los_geometry.pdf`, `clean_los_compare.pdf`.
  - `clean_los_slope_fits.pdf`, `clean_los_slopes.pdf`.
  - `clean_density_vs_R.pdf` (report Figure 4) is unchanged.
- **Density along the lines:**
  - At n = 2000 the off-axis lines are fit about as well as the Sun–GC line, despite ~10× fewer pulsars
    near the ±14° spheres.
  - The sharp truth spikes (R ≈ 5–7 kpc) are **gas** arms or rings; stars and DM are smooth.
  - The smooth model misses them. Since ρ_DM = model ρ_tot − *true* baryons, each missed spike becomes a
    ρ_DM dip.
- **Radial slopes (your follow-up):** a straight line is fitted over R = 6.1–9.1 kpc (the grey band). The same
  estimator is applied to the truth, every model and every ensemble (`C.line_fit`, `C.los_slopes`). Values
  below are in 1e-3 M☉ pc⁻³ kpc⁻¹ at n = 2000, models as median [5th, 95th percentile]:

  | line | ρ_tot truth ± fit SE | ρ_tot models | ρ_DM truth | ρ_DM models |
  |---|---|---|---|---|
  | 0° | −17.0 ± 6.1 | −9.8 [−14.9, −6.0] | −2.2 | **+5.0** [0.0, +8.9] |
  | +7° | −3.4 ± 3.9 | −10.0 [−13.4, −6.2] | −2.5 | −9.1 [−12.5, −5.3] |
  | −7° | −16.7 ± 4.2 | −19.0 [−22.9, −15.5] | −2.5 | −4.7 [−8.6, −1.2] |
  | +14° | −21.1 ± 4.6 | −20.9 [−25.5, −16.5] | −3.0 | −2.9 [−7.4, +1.5] |
  | −14° | −29.1 ± 6.0 | −20.8 [−24.5, −17.7] | −3.5 | **+4.8** [+1.1, +7.9] |

  - **ρ_tot slope:** consistent with the truth within about 1–1.7 of the truth's own fit SE on every line.
    The truth slope swings from −3 to −29 between lines because gas features steepen or flatten it; the
    smooth model's slopes vary much less (−10 to −21).
  - **ρ_DM slope: not recovered.** The slope error is identical to ρ_tot's (≈ ±7), but the true DM gradient
    is only −2 to −3.5. So the sign is wrong on 0° and −14°, and the magnitude is right only on +14°. Even
    the n = 2000 model spread (±4) exceeds the DM gradient itself.
  - Decision for you: whether this goes in the paper as a stated limit ("local DM gradient not constrained at
    these n"). It is driven by unmodelled gas structure, so a smoother-baryon test would isolate it.
- **Realistic noise on the same lines (2026-10-14):** `aa_realistic_noise/eval_lines_noisy.py` (job 25860166,
  pg_mki_aryeh H200) evaluated both stored noisy models (χ-stop and epoch 2500) for all 11,000 members.
  - Gate: the 0° line matches the noisy shards to ≤ 3.4e-6 M☉/pc³ (H200 vs the L40S they trained on).
  - Figures: `aa_realistic_noise/figs/noisy_density_vs_R_losm7{,_end}.pdf` (n = 50 and 2000); notebook 05's
    last section.
  - On −7°, χ-stop is about as good as clean at n = 50, and better outside the data (R > 9.5 kpc) because it
    stops while still smooth. At n = 2000 it is ~35% worse than clean, with a 2.5× wider slope spread.
  - Epoch-2500 noisy models at n = 50 are 3× worse: they overfit the noise.
  - **Radial slopes with noise** (all 5 lines; `aa_realistic_noise/figs/noisy_los_slopes{,_end}.pdf`,
    `noisy_los_slope_fits_n{50,2000}.pdf`; rendered by `slurm/notebook05.sbatch` on pg_mki_aryeh CPU).
    - The χ-stop median slopes track the clean twins' (dotted line in the figure) on every line.
    - The spread is much wider: at n = 2000 the ρ_DM 5–95% range is about ±10–20e-3 vs about ±4e-3 clean.
    - The ρ_DM slope is still not recovered: wrong sign on 0° and −14° (median +3.2 and +7.1 vs truth −2.2
      and −3.5), and every line's spread includes both signs.
- **Slope averaged over the 5 lines** (`C.los_mean_slopes`; = the slope of the wedge-averaged profile;
  `figs/clean_vs_noisy_los_mean_slope.pdf`). Units 1e-3 M☉ pc⁻³ kpc⁻¹; truth ρ_tot −17.5 ± 3.8, ρ_DM −2.72.

  | n | clean ρ_tot | clean ρ_DM (right sign) | noisy χ-stop ρ_tot | noisy χ-stop ρ_DM (right sign) |
  |---|---|---|---|---|
  | 50 | −12.1 [−22.7, −2.8] | +2.7 [−8.0, +12.0] (32%) | −14.0 [−23.4, −4.3] | +0.7 [−8.7, +10.4] (42%) |
  | 200 | −13.6 [−19.4, −8.4] | +1.1 [−4.7, +6.3] (38%) | −12.9 [−20.5, −2.1] | +1.8 [−5.7, +12.6] (37%) |
  | 2000 | −16.1 [−18.4, −14.2] | −1.4 [−3.7, +0.5] (88%) | −15.4 [−23.9, −10.1] | −0.7 [−9.2, +4.6] (58%) |

  - Averaging over lines cancels much of the gas-structure error. The clean ρ_tot slope converges to the
    truth (within 0.4 of its SE at n = 2000).
  - The clean ρ_DM slope gets the right sign at n = 2000 (88% of models) but only half the size.
  - With noise, the averaged ρ_DM gradient is still unconstrained at n = 2000 (58% right sign).

## Q&A 2026-10-14: iterate AB ↔ NN? MW2022 as the baseline?
CPU probe, no training: `ab_probe/` (scripts + logs). Each row is the baseline alone, with the NN output
set to 0, scored on the same m12i metrics as Fig. 1. The probe reproduces NFW-alone 23.09% / −69.5% exactly.

| Baseline alone (NN = 0) | gacc, 2 kpc | ρ_tot, 2-kpc sphere | v_c error at R = 4 / 8 / 12 kpc |
|---|---|---|---|
| Current NFW (5.4e11, 15.62) | 23.1% | −69% | −55 / −39 / −31% |
| MW2022 as published | 9.2% | −5.5% | −17 / −5 / −5% |
| MW2022 × 1.086 (mass set by \|a_⊙\|) | 9.5% | +2.6% | −14 / −1 / −1% |
| MW2022 form refit to m12i's true rotation curve, h_R = 2.6 | 13.1% | −54% | ≤1% |
| Same, h_R free | 10.8% | +7.8% | ≤1% |
| NFW fit to the pulsars (step 1), n = 200 | 11.0% | −8% | −1 / +20 / +26% |
| MW2022 form fit to the pulsars, n = 50 | 7.8% | −16% | −5 / −1 / −6% |
| MW2022 form fit to the pulsars, n = 2000 | 7.0% | +7% | −4 / −1 / −1% |
| *(PINN IV, Fig. 1, n = 50 / 2000)* | *5.7 / 2.7%* | *+12 / +1.6%* | |

- **Iterating (refit the AB to data − NN, repeat) should give ~nothing beyond step 1.**
  - After step 2 the NN already fits the data. So data − NN ≈ the old AB at the pulsars, and the refit returns the same parameters.
  - The loop is block-coordinate descent on PINN V's joint loss. The AB/NN split isn't identifiable, and the metrics only see the sum.
  - Existing evidence: `noisy_data_arch` PINN V (trainable m, r_s) = PINN IV within noise. The NN absorbs the residual, and m only moved 5.4 → 5.9e11.
- **Step 1 with NFW is a bad trade.** The NFW contorts itself to mimic the disk (r_s → 6 kpc). Local gacc drops 23 → 11%, but v_c goes +20–30% wrong beyond the Sun and |a_⊙| goes ~50% off.
- **The current NFW is already MW2022's halo** (5.54e11, 15.63). MW2022 just adds the disk, bulge and nucleus, and alone it is far better (9% / −5.5%).
- **But MW2022's 2-kpc density match is a coincidence.**
  - Its disk is thin (h_z = 0.3) and m12i's is thick. ρ in the 0.5-kpc Sun sphere: MW2022 0.071 vs truth 0.031 (2.3×).
  - With one mass factor from a_⊙ (already in the loss), it gets +2.6% at 2 kpc with zero pulsars.
  - So with MW2022 as the AB, the small-n density panel would mostly show the prior.
- **"Scaling MW2022 to m12i" via the rotation curve is ill-posed** (disk–halo degeneracy). Both refits match the rotation curve to <1%.
  - With h_R fixed, the fitted disk mass hits the lower bound and ρ comes out −54%.
  - With h_R free, h_R runs to 6 kpc and ρ comes out +8%.
- **Recommendation:**
  - Fit the MW2022 functional form to each catalog's own pulsars once. It uses no truth and no outside info, and takes seconds on CPU.
  - Freeze it and run PINN IV on top. No iteration.
  - Run it as an AB ablation (answers `methods.tex:66`): NFW / MW2022 published / MW2022-form fit to the pulsars, plus a deliberately mis-scaled MW2022 to show the results converge with n.
  - Expected to help most at small n (better prior) and at large n through faster convergence, since the NN has 3× less to learn. Not measured yet.
  - Pilot: n ∈ {50, 200, 2000} × 100 models ≈ 0.1 GPU-h per arm.
  - Caveats: the fitted parameters run to their bounds (h_z → 2 kpc), so this is a local surrogate, not physical disk inference. The trainer shares one static AB across the vmapped batch, so a per-catalog AB needs a modest code change.

## STATUS
- **2026-10-14: paper version of Figure 1.** `figs/clean_error_vs_n_zoom.pdf` = Figure 1 plus insets over
  n = 1000–2000 on the ρ_tot (−3…7%) and ρ_DM (−9…22%) panels (`fig_error_vs_n(res, zoom=P.ZOOM)`,
  notebook 01 cell 3; `python plots.py` renders it too). The original `clean_error_vs_n.pdf` is unchanged.
  Copied to `accelerations-paper/figures/` and placed in `sections/results.tex` (Clean-data recovery,
  `fig:clean-error-vs-n`, caption drafted). Not committed or pushed to Overleaf yet (needs Pablo's Overleaf token).
- **Done.** 110/110 shards: 11 n (50–2000) × 100 noise-free catalogs × 10 members = 11,000 models.
  Training took 3.4 GPU-hours on L40S.
- **Headline** (2-kpc Sun sphere; median [5th, 95th percentile] over individual models; 10-member
  ensembles in brackets after):

  | n | acceleration error | ρ_tot error | ρ_DM error (true baryons) |
  |---|---|---|---|
  | 50 | 5.72% [4.5, 8.8] (ens 5.44) | +11.8% [−7, +39] | +37% [−23, +120] |
  | 200 | 3.68% [3.3, 4.4] (ens 3.45) | +4.7% [−2, +11] | +15% [−6, +35] |
  | 2000 | 2.67% [2.3, 3.1] (ens 2.32) | +1.6% [−1.8, +5.2] | +4.9% [−5.6, +16] |

  - NFW alone: 23.1% / −69% / −216%. The NFW halo's *own* density is −5.2% off the FIRE DM.
  - The ρ_DM error is exactly 3.105 × the ρ_tot error: with the true baryons subtracted it is a
    rescaling, not an independent result.
  - Densities are biased high at every n.
  - Ensembles shrink the spread at large n (where initialization noise dominates) but not the bias,
    and barely help at small n (where catalog-to-catalog noise dominates).
- **Rotation curve:**
  - Sun-wedge (local, observer-referenced): within the pulsars' radial range the median is within a
    few % of the truth at every n.
  - Full ring (`methods.tex` definition): extrapolation-dominated, biased low inside the solar circle
    (n = 2000: −20% at 4 kpc, −10% at 8 kpc).
  - Both curves are shown only up to r_s = 15.6 kpc.
- **Independent audit: done.** Five auditor lenses plus skeptics; every number was reproduced. All
  confirmed issues are fixed; see the end of the report.
- **10,000-epoch convergence test: done** (`results_long/`, chunk 0, n = 50/200/500/1000/2000).
- **Final fact-check of the report: done.** 3 checkers plus skeptics; 25 wording/layout corrections applied, 2 flags refuted. The PDF has been sent to Discord.

## BLOCKERS / NECESSARY ACTIONS
1. **Decide the stopping rule for clean data. This changes the paper figure.** The fixed 2500-epoch
   budget is near-optimal at n ≤ 200 and far too short at large n.
   - n = 2000: 2.65% at 2500 epochs vs 1.87% at the best epoch (≈8000).
   - n = 2000 ρ_DM bias: +4.9% → +0.7% with 10k epochs.
   - At 10k epochs n = 50 over-trains (5.4% → 7.9%).
   - Fitted slope b (error ∝ n^−b, n ≥ 200): 0.14 at 2500 epochs, 0.42 at 10k, 0.27 at the best
     epoch per n.
   
   Options:
   - (a) keep 2500 epochs and call Figure 1 fixed-budget;
   - (b) a per-n stopping rule that uses no truth, i.e. held-out pulsars / LOO (the `loo_vs_chi.py`
     machinery exists);
   - (c) an LR schedule plus a longer budget.

   Re-running the grid costs ~3.4 GPU-h per 2500 epochs.
2. **Analytic-baseline swap: done, clean + realistic noise (2026-10-14).** See `../clean_ab/STATUS.md` → BOTTOM LINE.
   - Published MW2022 mostly hurts (thin disk wrong for m12i).
   - The MW2022 shape fit to the pulsars helps in two regimes: clean n ≥ 300 (−13–24% gacc at n ≥ 500, and a far better extrapolated v_c) and noisy n ≤ 150 (−3–16%).
   - It loses slightly in the other two, because the fixed 2500 epochs and χ-stop both stop it badly. Decide together with decision 1.
3. **Copying figures into `accelerations-paper/figures/`: not done.** It waits for your go and for
   decision 1. The style already matches the paper.

## OTHER ACTION ITEMS (when you have time)
- **The rotation curve breaks at R = r_s = 15.62 kpc.** The 5-D input features switch form there, and
  v_c jumps 230 → 138 km/s at n = 2000. Beyond r_s, ring-mean a_R even points outward for ~50% of the
  n = 50 models. The figures stop at r_s. Consider an r0 ablation if the outer curve matters.
- **The Sun anchor is a soft L1 term** (weight 3/(n+3)). At n = 2000 the Sun offset drifts to
  0.32 mm/s/yr by 2500 epochs and 1.5 mm/s/yr by 10k. Gauge-free metrics are unaffected; absolute
  fields are not. Scale λ_anchor with n, or impose the anchor exactly, if absolute fields matter.
- **The acceleration error is normalized by |a|.** That's the published convention. |a − a_⊙| is only
  ~0.29 |a| in the bubble, so relative to the Sun-relative signal the errors are ~3.5× larger. The
  figures now state the normalization.

## Decisions made (for review)
- **Ensembles:** the headline uses one 10-member ensemble per catalog. The ensemble-size figure uses
  all disjoint K-subsets. An earlier version used the first K members, so K = 1 meant member 0 only.
- **Sun-wedge v_c** uses the observer-referenced field â − â(x_⊙) + a_⊙, as the acceleration error
  does. Otherwise the soft anchor's drift leaks in: −1.9% at 8 kpc for n = 2000.
- **v_c² < 0** is marked undefined (NaN), never silently clipped to 0.
- **Seeds** are paired across n. Positions are `draw_trial(pool, c, n, "s0")`, not nested across n.
- **Per-model results are not bit-reproducible across hardware or batching.** The late-training
  sensitivity documented in `AGENT_loo_vs_chi.md` applies. Distributions over 1,000 models are
  unaffected.
- **Truth file:** `loo_inputs/truth_old1gyr.npz`, the trainer's. The group-storage copy differs only
  at 1e-13.
- **Gate history:** the first n = 50 GPU gate tripped on `sun_off@99`, a cancellation-amplified check.
  The underlying â(x_⊙) agreed to 3e-6. The check was renormalized, and the rerun passes.

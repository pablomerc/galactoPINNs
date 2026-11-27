# clean_ab (NFW → MW2022 analytic baselines, clean + realistic noise): STATUS

Updated 2026-10-14 21:45 EDT. Design: `PLAN.md`. Jobs: `logs/jobs.txt`.

## BOTTOM LINE (2026-10-14 21:45, both halves done)
**Answer to "does swapping the NFW for MW2022 improve Fig. 1?" It depends on the noise and n, and published MW2022 mostly hurts.**

Median gacc (2-kpc Sun sphere); in brackets, the paired ratio vs the exact NFW twin (same n, catalog, member):

| n | clean NFW | clean mw22m12i | clean mw22fit | noisy χ-stop NFW | noisy mw22m12i | noisy mw22fit |
|---|---|---|---|---|---|---|
| 50 | 5.72% | 6.00% (1.02) | 6.04% (1.03) | 11.20% | **7.74% (0.77)** | **9.04% (0.84)** |
| 200 | 3.68% | 3.70% (1.01) | 3.75% (1.02) | 7.36% | 7.07% (0.97) | 7.33% (1.00) |
| 500 | 3.14% | **2.60% (0.83)** | **2.68% (0.87)** | 6.05% | 6.04% (1.00) | 6.21% (1.02) |
| 2000 | 2.67% | **2.02% (0.76)** | **2.12% (0.80)** | 4.85% | 5.07% (1.03) | 5.10% (1.04) |

Published MW2022 (`mw22`): clean 7.38% → 2.29% (ratio 1.26 → 0.87); noisy 10.63% → 5.55% (ratio 0.99 → 1.25 → 1.13). It is worse than NFW at every noisy n > 50.

- **Clean** (fixed 2500 epochs):
  - Better at n ≥ 300: 6–9% lower gacc at n = 300 and 13–24% at n ≥ 500. Slope b ≈ 0.25 vs 0.14; ρ_tot bias +1.6% → +0.6%.
  - The full-ring rotation curve goes from −20% at 4 kpc to ±3% (mw22fit, pulsar data only).
  - At n ≤ 200 it ties or loses only because 2500 epochs over-trains the better baselines. At their best epochs (oracle) they tie or beat NFW: 4.62–4.73% vs 4.87% at n = 50; 3.79–3.88% vs 3.87% at n = 100.
- **Noisy** (χ-stop):
  - Better at n ≤ 150: 5–23% lower gacc for m12i, 3–16% for fit. The NFW density bias also shrinks: +14% → +5% (m12i) or −3% (fit) at n = 50, and the pulsar fit narrows the spread.
  - At small n, χ-stop fires after ~10 epochs, so the result is the baseline itself. The PINN on top is slightly *worse* than the baseline alone: 7.7 vs 7.0% and 9.0 vs 8.5% at n = 50. A 6-parameter MW2022-shape fit to 50 noisy pulsars (8.5%) beats the NFW PINN (11.2%).
  - Tie or up to 4% worse at n ≥ 500: with a better baseline, χ reaches χ* sooner (90–93% of models cross at n = 2000, e_χ ≈ 1700), while NFW mostly never crosses (39%) and trains to 2500, which is better at large n.
- **Why published MW2022 hurts:** its thin disk (h_z = 0.3 kpc; 2.3× m12i's density in the 0.5-kpc sphere) is confidently wrong for m12i. The NN removes that sharp vertical residual slowly (`figs/ab_convergence`). Its good 2-kpc density alone is a coincidence.
- **Recommendation:** if the baseline changes, use the MW2022 *shape* fit to the pulsars (`mw22fit`): no outside information. It is a clear gain in 2 regimes (clean n ≥ 300, noisy n ≤ 150) and a small loss in the other 2 (clean n ≤ 200: up to 8%; noisy n ≥ 500: up to 4%). It needs a stopping rule that isn't fooled by a good start; both the clean fixed budget and noisy χ* cost it. That ties into blocker 1 in `../clean_data/STATUS.md`. Not using published MW2022 for m12i is the clearest conclusion.
- Files: `results/summary.md`, `results/summary_noisy.md`, `figs/ab_error_vs_n`, `figs/abn_error_vs_n`, `figs/ab_convergence`, `figs/abn_stopping`, `figs/ab_rotation_curve`.

## STATUS
- **CLEAN HALF DONE (20:42): 3 baselines × 11,000 models**, plus the u* pilot. Outputs: `results/summary.md`, `figs/ab_error_vs_n`, `figs/ab_convergence`, `figs/ab_rotation_curve`.
  - **Median gacc at the 2-kpc Sun sphere** (paired ratio vs the NFW twin in brackets):

    | n | NFW | mw22 | mw22m12i | mw22fit |
    |---|---|---|---|---|
    | 50 | 5.72% | 7.38% (1.26) | 6.00% (1.02) | 6.04% (1.03) |
    | 100 | 4.30% | 5.35% (1.23) | 4.80% (1.09) | 4.78% (1.08) |
    | 200 | 3.68% | 4.13% (1.12) | 3.70% (1.01) | 3.75% (1.02) |
    | 300 | 3.39% | 3.49% (1.03) | 3.11% (0.91) | 3.20% (0.94) |
    | 500 | 3.14% | 2.92% (0.94) | 2.60% (0.83) | 2.68% (0.87) |
    | 2000 | 2.67% | 2.29% (0.87) | **2.02% (0.76)** | 2.12% (0.80) |

  - **Slope** (err ∝ n^−b, n ≥ 200): NFW b = 0.14; MW baselines b ≈ 0.25–0.26.
  - **ρ_tot (2 kpc) median bias:** n = 2000 +1.6% (NFW) → +0.6% (all MW); n = 50 +11.8% → +8.6–9.1%. The spread is similar.
  - **The small-n deficit is the fixed 2500 epochs, not the baseline** (except published MW2022). Per-model best epoch (oracle diagnostic) at n = 50: NFW 4.87%, mw22m12i **4.62%**, mw22fit 4.73%, mw22 6.47%; at n = 200: 3.42 / **3.30** / 3.37 / 3.80%.
    - The thick-disk baselines peak earlier (epoch ≈ 750–850 at n = 50) and over-train more by 2500.
    - Published MW2022 is worse even at its best epoch: its thin disk (h_z = 0.3 kpc) is wrong for m12i and slow to undo (spectral bias).
  - **Rotation curve, full ring (extrapolation), n = 2000:** NFW is −20% at 4 kpc and −10% at 8 kpc.
    - mw22fit is within ±3% over 4–15 kpc using pulsar data only (its baseline alone is already within a few %).
    - mw22 is −10% at 4 kpc and about 0 beyond 8 kpc.
    - mw22m12i also looks good, but that is circular: its baseline was fit to the true rotation curve.
  - **Take-away for Fig. 1:**
    - A disk-bearing baseline fit to the pulsars (mw22fit) uses no outside information. It lowers the large-n error by 20%, cuts the density bias by 60%, and fixes the extrapolated rotation curve.
    - It ties or loses slightly at n ≤ 200 with the fixed budget. A stopping rule (blocker 1 in `../clean_data/STATUS.md`) would recover the small-n end.
- **Interim (19:00): clean `mw22` complete** (11,000 models; `results/summary.md`, `figs/ab_error_vs_n`, `figs/ab_convergence`).
  - **gacc:** worse than NFW for n ≤ 300, better for n ≥ 500.
    - n = 50: 7.38% vs 5.72% (paired twin ratio 1.26; better in 12% of twins).
    - n = 300: ratio 1.03.
    - n = 2000: 2.29% vs 2.67% (ratio 0.87; better in 88% of twins).
  - **ρ_tot (2 kpc):** median bias smaller at every n (+9.1% vs +11.8% at n = 50; +0.6% vs +1.6% at n = 2000); |error| smaller in 51–73% of twins.
  - **Convergence (`figs/ab_convergence`) says why:**
    - With MW2022, n = 50 starts at ≈ 9% (the baseline alone) and plateaus at ≈ 7.3%. NFW starts at 23% and is at 5.6% within 100 epochs.
    - The network has to undo MW2022's sharp, wrong thin disk (h_z = 0.3 kpc, while m12i's is thick). That residual is high-frequency in z and slow to learn (spectral bias). NFW's residual (a smooth missing disk) is learned fast.
    - The thick-disk baselines (`mw22m12i`, `mw22fit`; chunk 0 so far) reach ≈ 5.1% at n = 50 around epochs 500–1500, below NFW, then over-train to ≈ 5.7% by epoch 2500.
    - So a good baseline helps at small n only with an earlier stop. **The shape of the residual matters more than its size.**
- **18:10: everything is training.**
  - Clean array 25860353 on the 4 premium L40S.
  - Noisy array 25860354 on 4 preemptable L40S. All 7 noisy gate shards passed.
  - Estimated finish: about 22:00.
  - Noisy gate (chunk 0) median χ-stop epoch at n = 50: NFW 31, mw22 28, mw22m12i 4, **mw22fit 0**. With a baseline fit to the noisy pulsars, χ is already ≤ χ* before the network learns anything, so χ-stop returns essentially the parametric fit (gacc ≈ 9% alone). That is methods.tex:237's point.
  - At n = 2000 all baselines cross χ* for 92–95% of models, at e_χ ≈ 1600–1700.
- **17:40: node3006's GPU is broken** (`cuInit CUDA_ERROR_UNKNOWN`).
  - JAX silently fell back to CPU there: clean task 2 (`mw22`, n = 1000) ran 57 min on CPU without writing a shard. I cancelled it.
  - All pending work was resubmitted with `JAX_PLATFORMS=cuda` (a broken GPU now fails the task instead) and node3006 excluded:
    - clean tasks 2 and 7–32 → **25860353** (4 GPUs);
    - noisy array → **25860354** (preemptable, waits on the noisy gate).
  - Tasks 5 and 6 of 25851154 keep running. Every other log shows an L40S backend.
- **u\* pilot: done** (chunk 0; median gacc at the last epoch, with the best epoch in brackets):

  | n | NFW | mw22, shared u* | mw22, own u* (0.0057) |
  |---|---|---|---|
  | 50 | 5.36% | 6.53% (6.15%) | 7.36% (5.62%) |
  | 200 | 3.65% | 4.31% (3.80%) | 4.43% (3.75%) |
  | 2000 | 2.65% | 2.29% (2.23%) | 2.10% (2.01%) |

  - ρ_tot at n = 50: +16.9% (NFW), +7.2% (mw22 shared), −2.6% (mw22 own).
  - The own u* helps at large n and for the density, but over-trains harder at small n.
  - Even at its best epoch, published MW2022 doesn't beat NFW's final model at n ≤ 200, which points to a worse prior rather than just over-training.
- **Scheduling (17:08):**
  - The clean array 25851154 is throttled to 3 GPUs, so it shares the premium 4-GPU cap with another session's `rn_lines` job.
  - The noisy array moved to `mit_preemptable` (L40S, requeue on preemption; finished shards are skipped on restart) as **25856752**. It waits on the noisy gate.
- **Noisy half added (16:36, Pablo asked for both):**
  - CPU fits of `mw22fit` to the noisy labels: job 25853653, **done**. The baseline alone gives gacc 8.5% at n = 50 → 7.0% at n = 2000.
  - Then the GPU gate 25853654. The NFW control reproduces the noisy shard **exactly** (hist, χ, χ_ens, e_χ, crossed all identical; 17:20).
  - Then the array (3 baselines × 5 n-groups).
  - Same design as the clean half, on `aa_realistic_noise`'s hetW + χ-stop trainer (vendored, sha-pinned). See PLAN.md.
- **Clean half, gate 25851153:**
  - NFW reproduces the archived clean shard **bit for bit** (rel 0 through epoch 2499).
  - The vmapped path equals the clean trainer to ≤1e-6 over 2 Adam steps.
  - `mw22` and `mw22m12i` pass at n = 2000 and n = 50.
  - Early chunk-0 numbers (median gacc / ρ_tot error):

    | Arm | n = 2000 | n = 50 |
    |---|---|---|
    | NFW (n = 50 chunk 0) | — | 5.36% / +16.9% |
    | mw22 | 2.29% / +0.6% | 6.53% / +7.2% |
    | mw22m12i | 2.01% / +0.8% | 5.75% / +10.2% |

  - So at small n the density improves but the acceleration gets slightly worse, which hints that the fixed 2500 epochs over-fit with a better baseline. Not conclusive yet.
  - **Paired vs the exact NFW twin (chunk 0, 100 models per arm; `results/summary.md`):**

    | Arm | n = 2000 gacc ratio | better than twin | n = 50 gacc ratio | better than twin |
    |---|---|---|---|---|
    | mw22 | 0.88 | 92% | **1.23** | 20% |
    | mw22m12i | 0.78 | 99% | 1.03 | 40% |
    | mw22fit | 0.81 | 98% | 1.02 | 43% |

    - |ρ_tot error| is better than the twin in 59–77% of models.
    - A plausible reading: a better baseline helps at large n (under-converged at 2500 epochs). At small n it doesn't help the acceleration, and MW2022 as published hurts, perhaps because its thin disk is confidently wrong for m12i and 50 pulsars can't undo it. To confirm on the full grid.
  - **Clean array 25851154 and pilot 25851155: released 16:42.**
- **Clean half: running (second attempt).** Resubmitted 16:15:
  - GPU gate 25851153;
  - then train array 25851154: 3 arms × 11 n, each 1,000 models, ≤4 L40S at a time;
  - plus the u* pilot 25851155. Both wait on the gate passing.
- **The first gate (25845724) failed, as designed: nothing trained.**
  - The vmapped per-model-baseline trainer, run with the NFW, matched a directly built model exactly and reproduced NFW-alone to 6e-7.
  - But its training history differed from the archived clean shard by up to 6% (worst of 100 models) already at epoch 49.
  - Cause: vmapping the baseline state changes the compiled program, and float32 rounding gets amplified, because Adam's first steps act like sign-SGD on near-zero gradients.
  - **Fix:**
    - The fixed-baseline arms (`mw22`, `mw22m12i`, and the `nfw` gate) now run the clean trainer's own functions with only φ_AB swapped. That is the identical program, so the NFW gate should match bit for bit.
    - Only `mw22fit` (a different baseline per catalog) uses the vmapped path. Its gate checks it against the clean trainer over the first 2 Adam steps.
- **Arms:**
  - `mw22`: MW2022 as published.
  - `mw22m12i`: the MW2022 recipe applied to m12i (rotation curve plus local K_z). It is the analog of how MW2022 was built for the MW.
  - `mw22fit`: the MW2022 shape fit to each catalog's own pulsars.
  - Pilot `mw22_ownu`: MW2022 with its own u*.
- **Baseline-only fits: done** (CPU, `fit_ab.py`, logs in `logs/fit_*.log`). Each baseline alone, vs NFW alone (23.1% / −69%):
  - `mw22`: 9.1% gacc, −5.6% ρ_tot;
  - `mw22m12i`: 7.0%, −2.3%;
  - `mw22fit`: ~7.0–7.5%, with ρ_tot −11% (n=50) → +11% (n=2000).
- CPU smoke of the per-model-AB trainer passed: the stacked-AB model equals the direct model exactly, and the baseline-alone numbers match the float64 fits to 1e-6.

## BLOCKERS / NECESSARY ACTIONS
- **Decide whether to adopt `mw22fit` as the analytic baseline for Fig. 1.** It is coupled to the stopping-rule decision (blocker 1 in `../clean_data/STATUS.md`). Both runs are done; see BOTTOM LINE.

## OTHER ACTION ITEMS (when you have time)
- **The `mw22m12i` arm is the honest real-data analog.** It is idealized: truth-precision rotation curve and K_z, no measurement errors.
  - Because it knows the local vertical force, its 2-kpc density is largely prior information (−2.3% before any pulsar).
  - The same holds on real data, because MW2022's vertical structure comes from the Gaia phase spiral. Worth a sentence in the paper.
- **MW2022 as published fits m12i's 2-kpc density by coincidence.** Its 0.5-kpc density is 2.3× m12i's, because MW2022's disk is thin and m12i's is thick.

## Decisions made (for review)
- **u\* fixed at the clean run's value (NFW) in the main arms**, so that only φ_AB differs. The recipe u* would be 11× smaller for MW2022; that is tested in the pilot.
- **`mw22m12i`:** halo r_s fixed at 15.626 kpc, because the rotation curve to 20 kpc can't bound it. Vertical constraint: smoothed-truth a_z of the 159 sun4 val points within 1 kpc (cylindrical) of the Sun, in 6 |z| bins to 1.2 kpc, with equal total weight to the rotation curve.
- **`mw22fit` gets its own fit at each n**, from the same n pulsars the PINN trains on.

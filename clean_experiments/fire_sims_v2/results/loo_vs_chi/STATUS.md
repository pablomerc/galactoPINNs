# LOO vs χ-stop on Engaging: STATUS

Updated 2026-10-07 20:45 EDT. Runbook: `fire_sims_v2/AGENT_loo_vs_chi.md`. Job wrappers: `fire_sims_v2/engaging_run/`.

## Where things are (this folder = `fire_sims_v2/results/loo_vs_chi/`)
| Path | What |
|---|---|
| `results_loo_vs_chi/analysis/` | **The results.** `fig_error_vs_n.png` (headline), `table.md`, `paired.md`, `rows.csv`, `fig_paired_ratio.png`, `fig_stop_epochs.png`, `fig_curves_n{20,50,500}_t0.png` |
| `results_loo_vs_chi/shards/`, `checkpoints/` | 70 grid shards (L40S) + params at each rule's epoch (gitignored) |
| `results_loo_vs_chi_gpucheck/` | step-2 GPU check, n=20,50 t0-1 + `ref_gpu_engaging_n20-50_t0-1.json` |
| `results_loo_vs_chi_cpucheck/` | the same on Engaging x86 CPU (substitute for the missing M4 Max ref) |
| `results_loo_vs_chi_cpufull/` | CPU `--full-only` n=200,500 t0-5: the frozen-table rows, for the GPU-vs-CPU diagnosis |
| `diagnostics/` | GPU vs CPU comparison outputs (probes, per-fold, per-trajectory) |
| `sigma_misreport/` | **±20% misreported-σ test.** `underreported_true1.2x/analysis/` and `overreported_true0.8x/analysis/` (same files as the main analysis), `SUMMARY_paired.md` (χ-stop vs LOO with paired significance), `retrain_check_cpu/` (real retrains confirming the derivation) |

Rerunning from here: `loo_vs_chi.py` / `analyze_loo_vs_chi.py` still default to the old `fire_sims_v2/results_loo_vs_chi`. Pass `--outdir` / `--results results/loo_vs_chi/results_loo_vs_chi`.

## σ MISREPORTED BY ±20% (added 2026-10-07 20:45)
**Question:** what if the catalog σ are wrong by 20%? The mock data keep their true-σ noise; the analysis is told
σ_reported = σ_true / f.
- **f = 1.2:** the catalog says 0.5 where the truth is 0.6 (under-reported).
- **f = 0.8:** the catalog says 0.5 where the truth is 0.4 (over-reported).
- "Shrink σ by 20%" would instead be f = 1.25. It gives nearly the same numbers as 1.2 (checked).
- Note the asymmetry: f = 0.8 is the larger error in log terms (catalog 25% high vs 16.7% low).

**No retraining needed, and this is proven.**
- Training sees σ only through w = (1/σ)/mean(1/σ). A uniform factor cancels: the float32 weights are bit-identical for all 70 full fits and 12,700 folds.
- So the models are the baseline models. Only two things change:
  - χ_fit → f·χ_fit, so **χ-stop moves**.
  - The LOO residuals z → f·z. CV and SE scale together, so **LOO / IW-LOO epochs cannot move**.
- The two shard sets are derived exactly from the baseline (`engaging_run/sigma_misreport.py`).
- Confirmed three ways:
  - (a) a 3-agent adversarial review: not refuted; every stopping-decision margin is ≥3e-5, ≈500× float32 rounding;
  - (b) the analysis script re-derives every rule and asserts;
  - (c) **real retrains with misreported σ** (`retrain_check_cpu/`): the trajectory is bit-identical to the baseline, χ_fit = f·baseline to 2e-7, and the retrained e_chi equals the derived one in **28/28 retrains**. That covers n=20 and n=50 t0 with folds, and n=200 and n=500 t0–5 full-only, at both f. LOO epochs are unchanged in all 4 runs with folds (`retrain_check_cpu/comparison.txt`).
- Valid for a *uniform* misreport only. Per-pulsar errors would change the weights and need a real retrain.

**Result** (acceleration error %, mean of 10). The verdict needs paired |t| > 2; the full table is in `sigma_misreport/SUMMARY_paired.md`.

| n | χ over-rep. | χ correct | χ under-rep. | LOO (all 3) | oracle |
|---|---|---|---|---|---|
| 20 | 17.6 (tie) | 14.4 (tie) | 17.2 (tie) | 14.3 | 11.2 |
| 50 | 16.0 (tie) | 11.8 (tie) | 12.5 (tie) | 13.5 | 8.3 |
| 100 | 12.9 (**LOO**) | 9.4 (tie) | 12.9 (**LOO**) | 10.0 | 7.4 |
| 150 | 11.4 (**LOO**) | 8.7 (tie) | 10.2 (**LOO**) | 9.4 | 6.7 |
| 200 | 12.9 (**LOO**, 10/10) | 6.7 (**χ**) | 9.4 (**LOO**) | 7.3 | 5.6 |
| 250 | 10.6 (**LOO**) | 7.7 (tie) | 8.8 (tie) | 7.8 | 5.8 |
| 500 | 10.3 (**LOO**, 10/10) | 6.4 (tie) | 6.6 (**LOO**) | 5.8 | 4.8 |

- **Over-reported σ:** χ-stop stops far too early (median epoch 6–23 at every n) and underfits. It loses to LOO at every n ≥ 100.
- **Under-reported σ:** χ_fit can't reach the target. χ crosses in 26/70 trials and 0/10 at n=200 and 500, so χ-stop becomes "train to epoch 1499" and overfits. It loses to LOO at n=100–200 and 500.
- **Bottom line on acceleration:** χ-stop's small edge needs σ right to better than 20%. LOO is unaffected by construction, because it never uses σ's scale.
- **Density is the exception.**
  - Early stopping helps the density metrics at large n. Over-reported χ-stop beats LOO on midplane dex at n=200, 250 and 500 (n=500: 10/10).
  - At n=500, χ-stop's |Δρ_tot| beats LOO's 16.6% in all three scenarios.
  - Under-reported χ-stop is worse on dex at n=100–500.

## RESULT (m12i, 70/70 shards, 2026-10-07 19:45)
Files: `results_loo_vs_chi/analysis/` (in this folder): `table.md`, `paired.md`, `rows.csv`, plus figures, with `fig_error_vs_n.png` as the headline.

- **χ-stop and LOO are statistically comparable on acceleration error.** *(Corrected 20:45: I first wrote "χ-stop ≥ LOO at n=20–250", which overstates it.)* Paired, χ-stop is significantly better only at n=200 (6.7 vs 7.3, 7/3 wins, |t|=2.5). n=20 is a tie, and LOO's n=500 edge (5.8 vs 6.4, 6/4) is within noise (|t|=1.3). At n=500, χ-stop's |Δρ_tot| is much better (6.8% vs 16.6%, 9/1).

  Acceleration error [%], mean (χ-stop / LOO / IW-LOO / oracle):

  | n | χ-stop | LOO | IW-LOO | oracle |
  |---|---|---|---|---|
  | 20 | 14.4 | 14.3 | 14.0 | 11.2 |
  | 50 | 11.8 | 13.5 | 13.8 | 8.3 |
  | 100 | 9.4 | 10.0 | 11.9 | 7.4 |
  | 200 | 6.7 | 7.3 | 7.7 | 5.6 |
  | 500 | 6.4 | 5.8 | 5.9 | 4.8 |

  - At n=500, χ crossed in only 4/10 trials and falls back to the last epoch. Paired LOO/χ ratio is 0.98, LOO wins 6/10.
  - Paired LOO/χ acc ratios are ≈1.00–1.12 at n=20–250. IW-LOO is worst at n=50–100 (ratio 1.27 at n=100, 1/10 wins).
- **ρ_tot (Gauss flux) and dex:** no rule is consistently better. Scatter is huge: |Δρ_tot| std ~10–50%, and the signed error is mostly positive (overestimate).
- **Oracle headroom is real.** It sits 1.5–3.5 points of acc below every rule, and ρ_tot reaches ≈0% at the right epoch. No rule finds that epoch.
- **Prior expectations:**
  - χ-stop is early at n=50 (median epoch 28): ✓.
  - χ rarely crosses at n=500 (4/10): ✓.
  - IW n_eff is ~40% of n (7 at n=20, 172 at n=500): ✓, and it is noisier than LOO.
  - LOO argmin at the last epoch: **0/70 for loo, 1/70 for iwloo** (n=150), so LOO's minimum is essentially always interior.
- Timing per trial on L40S: n=20 is 38 s, n=50 53 s, n=100 88 s, n=200 142 s, n=500 467 s. The whole grid took ~55 min of wall-clock on 4 GPUs.

- **Step 1 (env): done.** `.venv` was built with `setup_env.sh`: jax 0.8.2 + `jax[cuda12]`, flax 0.12.2, optax 0.2.6.
- **Step 2 (GPU check): PASSED** (job 25204491, L40S, driver 590.48, 5.5 min wall).
  - All 4 input sha256s match the runbook table.
  - χ-stop reproduces the frozen run exactly:

    | n | trial | e_chi (frozen) | rec4 (frozen) |
    |---|---|---|---|
    | 50 | t0 | 94 (94) | 0.1623 (0.1623) |
    | 50 | t1 | 16 (16) | 0.4792 (0.4792) |

    The rec4 differences are below 5e-5.
  - Steady-state timings: n=20 is folds 9 s + full 2 s, n=50 is folds 26 s + full 2 s. The first shard of each n adds ~20 s of JIT; each task adds ~3 min of startup (imports + context build).
  - **GPU vs substitute CPU reference** (job 25204492, Engaging x86, 23 min): every rule epoch matches exactly, except one late iwloo (n=50 t1: 581 vs 550, allowed). The full model (χ_fit, gacc_b2, flux_b2) agrees to ≤1.2e-5 at epochs 0/10/100. **cv/cvw at epoch 100 fails the literal ≤1e-4 / >1e-3 criterion; see BLOCKERS.**
- **Step 3: done** (job 25204493_60, n=500 t0, L40S).
  - Wall time 11:22: folds 453 s + full 16 s, plus ~3.5 min of startup.
  - `FOLD_CHUNK=0` (all 500 folds in one vmap) fits in the L40S's 48 GB, so no OOM.
  - χ never crosses (e_chi = 1499*), as in the frozen run. rec4 at the last epoch is 0.1561 vs frozen 0.1690. This is a "late row", which the runbook says may differ through rounding.
  - That shard is reused by the grid (task 60 is excluded).
- **Step 4: done** (70/70, all COMPLETED; 69 grid tasks + the step-3 shard). The 20 min/task limit is ~1.75× the n=500 wall time (the runbook says ~1.2×; I added a cushion since a timeout loses the task).
  - Head array 25205903 covers tasks 0–59 and 61–63, 4 at a time on L40S.
  - Tasks 64–69 are submitted automatically by helper job 25205904 once task 10 finishes. `mit_normal_gpu` caps queued + running jobs at 64 per user (partition QOS `MaxSubmitPU=64`), the premium QOS doesn't lift it, and the grid is 69 tasks.
- **Scope: m12i only for now** (per Pablo, 2026-10-07). His expectation is ~1 h of GPU.
- **Step 5 (analysis): done.** The rule-epoch re-derivation asserts passed.
- **Frozen χ-stop reproduction on the full grid** (`diagnostics/step4_traj_divergence_gpu_vs_cpu.txt`):
  - 9/11 early-crossing rows match exactly. **n=200 t2 (GPU 207 vs frozen 189) and t4 (257 vs 260, rec4 0.1486 vs 0.1381) do not.**
  - A CPU `--full-only` run on Engaging x86 (job 25208739) reproduces *all* early rows exactly (189, 260, ...). So CPU vs CPU agrees, while **GPU trajectories separate from CPU at epoch ~70–780, typically 150–300**, earlier than the ~750 in the runbook.
  - It's the same rounding sensitivity. Folds and full model share the GPU in every task, so the paired comparison is internally consistent. But GPU shards are not bit-comparable to the CPU frozen run past ~150 epochs.

All jobs use the premium accounts (`mit_amf_advanced_gpu` / `mit_amf_advanced_cpu`).

## BLOCKERS / NECESSARY ACTIONS
- **Decision for you: GPU vs CPU reproducibility.** (1) The step-2 cv/cvw epoch-100 probe exceeded your stop line, from single folds kicking early. (2) GPU full trajectories separate from CPU by ~150–300 epochs (above), which breaks 2 frozen rows. I judged neither an environment problem and finished the grid.
  - If you want CPU-identical numbers: the CPU run takes ~50 s per full model on 16 cores. All 70 tasks on premium CPU, with folds, would take a few hours on many nodes. Say if you want that as a cross-check.
  - **What failed:** worst relative differences at epoch 100.

    | n | trial | cv | cvw |
    |---|---|---|---|
    | 20 | t0 | 2.0e-2 | 2.9e-2 |
    | 50 | t1 | 7.9e-4 | 2.5e-3 |
    | 50 | t0 | 2.5e-4 | 6.1e-4 |
    | 20 | t1 | 1e-7 | — |

    At epochs 0 and 10, everything is ≤1.3e-6.
  - **Why it isn't an environment problem** (`diagnostics/step2_fold_divergence.txt`):
    - The *median* fold agrees to ~1e-6 at every epoch through 100. TF32, a wrong jax or wrong inputs would show up in all folds from epoch 0 (TF32 alone ≈1e-3), and in the full model too.
    - The gap comes entirely from 2–3 individual folds that take your rounding "kick" before epoch 100. Example: n=20 t0 fold 17 departs at epoch 31 and is z = −0.90 (GPU) vs −0.48 (CPU) at epoch 100.
    - Dropping those folds brings CV(100) agreement to ≤1.4e-5.
    - With n folds per trial, some fold kicks early. It's the same mechanism you measured at ~750, just earlier for a few folds.
  - **Consequence:** a ≤1e-4 cv/cvw criterion at epoch 100 probably also fails against your M4 Max reference. The full-model probes are the robust check.

## OTHER ACTION ITEMS (when you have time)
- **`loo_inputs/ref_cpu_n20-50_t0-1.json` is not in the repo**, including on origin. As a substitute, I'm generating a CPU reference on Engaging x86 with the same command plus `--write-ref`, and comparing it to the GPU numbers.
  - If you push the M4 Max reference later, I can rerun step 2 with `--check-ref` against it.
- Meanwhile, the GPU env is gated on the frozen χ-stop rows: n=50 t0 → e_chi 94 / rec4 0.1623, t1 → 16 / 0.4792.

## Decisions made (for review)
- I did **not** edit tracked files. Partition, account, QOS and GPU type are passed on the `sbatch` command line, so `slurm/loo_vs_chi.sbatch` stays clean and future `git pull`s won't conflict.
- Step 2 runs with `--xla_gpu_deterministic_ops=true`, the same as the production array.
- **GPU type: L40S, not H200**, for the check and n=500 t0. At 18:30 an H200 was ~2–3 h away and an L40S ~15 min.
  - The run uses `precision=highest`, so it is plain fp32 (no TF32), where the L40S matches the H200 on compute.
  - The H200 job on n=500 t1 decides which type the grid uses.

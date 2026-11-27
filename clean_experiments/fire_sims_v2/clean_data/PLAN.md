# Clean-data recovery vs n: plan for review

Target: the figure(s) for §Results "Clean-data recovery" (`accelerations-paper/sections/results.tex`),
code + outputs in `galactoPINNs/clean_experiments/fire_sims_v2/clean_data/`.
Status: approved 2026-10-07; running — see STATUS.md.

---

## 1. Context: what exists and what's missing

- **The model you asked for already exists**, as the `nfw_d_rel` arm (`val_split_check.py --baseline nfw --mode LOS+Sun+rho`, re-implemented in `loo_vs_chi.py`):
  - PINN IV: depth-6 × width-128 GELU MLP on 5-D spherical inputs, NFW scaling (r_s = 15.62 kpc).
  - Analytic baseline: the fixed MW-tuned NFW (m = 5.4e11 M☉, r_s = 15.62 kpc).
  - Loss: Sun-relative LOS L1 + exact Sun-acceleration anchor (λ=1) + ρ≥0 hinge on 512 collocation
  points (λ=1). Full-batch Adam, lr 1e-3, `matmul_precision=highest`.
- **But every existing run of it is noisy.** All of them use hetW catalog noise, χ-stop and 6 trials
(`results_nfw_LOSSunrho{,_large}`). There is no clean (noise-free) run and no ensemble run.
- **The noise-free data path already exists.** `mock_catalog/draw.py: draw_trial(pool, t, n, "s0")`
gives σ = 0, so the labels are the exact particle-truth Sun-relative LOS accelerations (FIRE's
small-scale texture included, no measurement noise).
- **Only 10 independent catalog pools exist** (`loo_inputs/pool_count_t10.npz`, ~3,100–3,200 stars
each, so n = 2000 fits). For 100 we need one CPU job: `build_pool.py --n-trials 100`.
  - Trial t depends only on seed t, so trials 0–9 come out identical.
  - About 82k stars need new tree-code labels, ≈10–30 min on a CPU node.
- **The metric code already exists** in `loo_vs_chi.py` (`eval_geometry`, the metric block of
`make_full_fn`):
  - 2-kpc bubble: Sun-relative acceleration error `gacc_b2` on 2048 uniform-in-volume truth points.
  - Gauss-flux ⟨ρ⟩ through the 2-kpc sphere (2048 Fibonacci points).
  - Particle truth in `loo_inputs/density_truth_bubbles.json`: ρ_tot 0.03102, ρ_b 0.02103,
  ρ_DM 0.00999 M☉/pc³.
- **No truth exists yet for the two new metrics** (rotation curve; 0.5-kpc spheres vs R). Both are
cheap to compute from `particles.npz` (147M particles in group storage, laid out by component:
gas | dark | dark2 | star) in the same CPU job.
- **Reference numbers** (noisy hetW + χ-stop, NFW, median of 6 trials) to sanity-check against:

  | n                  | g-acc R=2 | ρ_tot err | ρ_DM err |
  | ------------------ | --------- | --------- | -------- |
  | 50                 | 10.4%     | +11%      | +33%     |
  | 2000               | 4.5%      | +3%       | +10%     |
  | NFW alone (NN = 0) | 23.1%     | −69%      | −216%    |

  Clean data should come in at or below the noisy rows.
- **Earlier clean-data runs** (`fire_sims/02, 04` notebooks: PINN III without a baseline, absolute LOS,
uniform pool, 3 trials) are a second cross-check:
  - sun4 acceleration error 7.8% (n=50) → 4.4% (n=1000);
  - ρ_DM at R=2: −20±11% (n=50) → +7±5% (n=500).
- **"Ensembles" in this repo so far only meant vmapped batches of independent trials, reported as
per-member statistics.** No code averages fields across members. The ensemble-mean field is new
(and simple: see §2).

---



## 2. Experimental design

**n grid (11 values, log-spaced):** 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000.

**Realizations: 100 catalogs × 10 members per n = 1,000 models per n, 11,000 in total.**

- **Catalog c** (c = 0…99): the c-th independent rejection-sampled pool, with n positions drawn from it
(`draw_trial`, family `s0`).
- **Member k** (k = 0…9) of catalog c: same data, different network init and different collocation
points.
  - Seeds: init `nnx.Rngs(10000 + 10c + k)`, collocation `PRNGKey(20000 + 10c + k)`.
  - Seeds are decoupled from the catalog index, so catalog and init variance can be separated.
  - The same (c, k) seeds are reused at every n, so curves across n are paired: at fixed (c, k), only
  the data change.
- **Individual-model curves:** the distribution over all 1,000 members. Members are exchangeable, so
this is the marginal over catalog and init, and 1,000 samples give smooth 5/95% tails.
  - Alternative: use member 0 only, i.e. exactly "100 models".
- **Ensemble curves:** for each catalog, average its 10 members. That gives 100 ensembles per n.
  - This is a deep ensemble: same catalog, different random inits. That's the standard answer to
  "10 models on the same catalog, then average".
  - I don't recommend bagging (bootstrap resamples of the catalog). At n=50 each resample drops ~37%
  of the pulsars.
  - Averaging is done on the potential. Every metric here is linear in φ (a = −∇φ, the Gauss flux,
  ⟨a_R⟩ over a ring), so the ensemble's a, flux and v_c² are exactly the member means. Each member's
  raw predictions are stored, and the ensemble metrics are computed afterwards.
- **Free extras from the same runs:**
  - error vs ensemble size K = 1, 2, 5, 10;
  - between-catalog vs within-catalog (init) variance.

**Training protocol (clean data):**

- Uniform weights (`arm="plain"`). χ-stop doesn't apply at σ = 0.
- Fixed budget of 2500 epochs for every n, keeping the last epoch. This matches what `methods.tex`
already says for noise-free catalogs ("maximum budget of 2500 epochs … last one for the noise-free
mock catalogs").
- Scalar metrics are recorded every 50 epochs, so a notebook can show convergence and whether
FIRE's texture causes late overfitting.

**Caveat:** the 100 pools are independent draws from a finite particle set. Any two pools share
about 12% of their stars (the nearby p≈1 stars), so catalogs are not perfectly independent. This is
inherent to one snapshot and worth one sentence in the paper.

---



## 3. Metrics (all against FIRE particle truth, none used in training)


| #   | Metric                                    | Definition                                                                                                                                                                                       | Truth source                                                  |
| --- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------- |
| 1   | **Acceleration error, 2-kpc bubble**      | mean over 2048 uniform-in-volume points of |(â−â_⊙) − (a−a_⊙)| / |a| (Sun-relative = what the data constrain; `gacc_b2`). Also store the absolute version `acc_b2`.                              | `bubbles_r2.npz`                                              |
| 2   | **ρ_tot error, 2-kpc sphere**             | Gauss flux, ⟨ρ⟩ = −3⟨â·n̂⟩/(4πG R), 2048 Fibonacci points; signed fractional error                                                                                                               | json: 0.03102                                                 |
| 3   | **ρ_DM error, 2-kpc sphere**              | (ρ̂_tot − ρ_b,true − ρ_DM,true)/ρ_DM,true, i.e. perfect knowledge of the mean baryon density in the sphere                                                                                       | json: ρ_b 0.02103, ρ_DM 0.00999                               |
| 4   | **Rotation curve** (new)                  | midplane rings R = 2–20 kpc (Δ 0.5), 360 azimuths, v̂_c² = R⟨−â_R⟩_φ (as in methods.tex); fractional error vs R                                                                                  | new: tree accelerations at the same ring points               |
| 5   | **ρ, ρ_DM in 0.5-kpc spheres vs R** (new) | 17 spheres in the midplane on the Sun–GC line, centred at R = 4.1, 4.6, …, 12.1 kpc (Δ 0.5, so the grid includes the Sun at 8.1); Gauss flux with 1024 points each; ρ_DM = ρ̂ − ρ_b,true(sphere) | new: particle mass by component in each sphere (+ shot noise) |


- For metric 5 at R ≈ 8, a 0.5-kpc sphere has only ~150 DM particles, so the truth itself has ~8%
shot noise. It's plotted as a band on the truth curve.
- Every metric is also computed once for **NFW alone** (network output = 0) and drawn as a reference
line.
- Metrics 2–5 are gauge-free: a constant acceleration offset integrates to zero over a sphere and
over a full ring. Metric 1 and the Sun-wedge rotation curve (added during the run) use the
observer-referenced field â − â(x_⊙) + a_⊙ instead.
- **Added after approval:** the Sun-wedge rotation curve, and a 10,000-epoch convergence test
(`results_long/`). Both are motivated in STATUS.md and the report.

---



## 4. Figures (notebooks in `clean_data/`, each works on partial results)

1. `01_error_vs_n.ipynb`**, the headline:** 3 panels vs n (log x):
  - acceleration error (%);
  - ρ_tot signed error (%);
  - ρ_DM signed error (%).
   Each panel has a median line, 50% and 90% bands, individual models (one colour) and ensembles
   (another), and the NFW-alone dashed line.
2. `02_rotation_curve.ipynb`**:**
  - top: v_c(R), truth vs median + bands for n ∈ {50, 200, 2000}, individual and ensemble, plus NFW
   alone;
  - bottom: Δv_c/v_c;
  - shaded: the radial range the pulsars cover.
3. `03_density_vs_R.ipynb`**:** ρ_tot(R) and ρ_DM(R) in 0.5-kpc spheres, R = 4–12 kpc, truth (with shot
  band) vs median + bands for a few n; the Sun's R is marked.
4. `04_diagnostics.ipynb`**:**
  - convergence vs epoch;
  - ensemble size K;
  - catalog vs init variance;
  - absolute vs Sun-relative acceleration error;
  - a progress table (which (n, chunk) shards exist).

Every notebook starts from one loader, `common.load_results()`, which globs whatever shards are on disk
and reports coverage, e.g. "n=500: 600/1000 members". So you can run the notebooks while training is
still going. Figures go to `clean_data/figs/*.pdf`. Copying them into `accelerations-paper/figures/`
is a separate step, done on your go.

**Style:** the paper's existing convention, from `paper_figures/chi_stop_overfit.py`:

- `scienceplots` `["science","no-latex"]`;
- `PAPER_PALETTE` (#638ccc, #c57c3c, …), grey #7f7f7f for references;
- frameless legends.

The bands follow `noisy_data_arch/plots.py` (`fill_between` on a log x-axis), extended to 50% and 90%.

---



## 5. Code layout: all new, in `clean_data/`, no edits to existing files


| File                   | What it does                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Reuses                                                                                                                                                                                                                                                                                                                  |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run_all.sh`           | **The one launcher.** Submits (1) the CPU truth/pool job → (2) the GPU training array (afterok) → (3) a notify job (afterany). Re-running it resubmits only the missing shards.                                                                                                                                                                                                                                                                                        | `engaging_run/notify.sh` (Discord)                                                                                                                                                                                                                                                                                      |
| `build_inputs.py`      | CPU job: (a) `mock_catalog/build_pool.py --n-trials 100 --out clean_data/inputs/pool_count_t100.npz`, then asserts trials 0–9 match `pool_count_t10.npz`; (b) rotation-curve truth: pytreegrav accelerations on the rings, using exactly `build_pool`'s truth recipe (same θ, spline softening, a → a − a_frame from the truth meta) and its 256-point re-sum gate; (c) 0.5-kpc sphere masses by component (KD-tree; particles.npz order is gas | dark | dark2 | star) | `build_pool.py`, `fire_truth.tree_fields`, `particles.npz`                                                                                                                                                                                                                                                              |
| `train_clean.py`       | GPU trainer: `--n N --catalogs c0-c1 --members 10`. Builds a batch of B = (#catalogs × 10) models and trains them in one `vmap` inside `lax.scan`, with per-model data (x, n̂, a) of shape (B, n, 3), per-model init and per-model collocation points. Writes one shard per (n, chunk) atomically (tmp + rename); skips shards that already exist.                                                                                                                     | loss = `loo_vs_chi.make_full_fn`'s `loss_fn` (verbatim, w = 1); `run_noise_vmap.make_ensemble_fns`/`stack_states` vmap pattern; `run_arch_bfe_vmap.{arch_cfg_bfe, build_contexts_bfe, make_model_bfe}`; `datasets.sample_colloc_scaled`; `loo_vs_chi.eval_geometry/fibonacci_sphere`; `galactoPINNs.train.los_residual` |
| `common.py`            | `load_results()`: shards → tidy table (per member + per ensemble), all metric/truth conversions in one place                                                                                                                                                                                                                                                                                                                                                           | `analyze_loo_vs_chi.load_shard` conventions                                                                                                                                                                                                                                                                             |
| `PLAN.md`, `STATUS.md` | this plan; a one-page STATUS / BLOCKERS / ACTION ITEMS                                                                                                                                                                                                                                                                                                                                                                                                                 | —                                                                                                                                                                                                                                                                                                                       |


**Each shard** `results/shards/n{n:04d}_c{c0:03d}-{c1:03d}.npz` holds:

- the scalar trajectories every 50 epochs (loss, gacc_b2, acc_b2, flux_b2, sun_off);
- final-epoch raw predictions per member:
  - bubble accelerations (2048×3, float32);
  - a(x_⊙);
  - the 2-kpc flux;
  - 17 sphere fluxes;
  - ring ⟨a_R⟩ (37 radii);
  - the raw midplane Laplacian on 1240 pixels (raw, not dex, so ensembles can be averaged before the
  log);
- seeds and the config JSON.

That's about 25 KB per model, ~300 MB in total. Final params (~340 KB per model, ~4 GB in total) go to
group storage, `/orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_data/params/`, because the pool
quota is at 87%. With them, field maps can be added later without retraining.

---



## 6. Compute plan and time estimate

- **GPU:** `mit_normal_gpu` with the premium `mit_amf_advanced_gpu` account/QOS (priority 800, up to
4 GPUs, 2-day limit). H200 or L40S: the L40S has more non-tensor fp32 throughput, though less
memory. Each shard records its GPU type. Job array over (n, chunk of 20 catalogs × 10 members = 200
models), 11 × 5 = 55 tasks, `%4`.
  - Same env and flags as the LOO runs: `.venv/bin/python`, `jax_default_matmul_precision=highest`,
  `--xla_gpu_deterministic_ops=true`.
- **Cost estimate:**
  - FLOPs: per model step, ~2.5 GFLOP (n=50) to ~5.5 GFLOP (n=2000), dominated by the 512-point
  Laplacian and, at large n, the data term. Total ≈ 11,000 models × 2500 epochs ≈ 90 PFLOP.
  - Speed: the M4-Max CPU baseline is ~0.3 TFLOP/s effective (40 s per model per 1500 epochs).
  vmapped fp32 on an H200 should be 20–50× that.
  - **≈ 3–10 GPU-hours of training → ~1–3 h of wall-clock on 4 GPUs.**
  - Plus the CPU input job (~0.5–1 h) and a calibration/gate job (~20 min).
  - **Realistically, figures within ~half a day of your go**, most of it dev and gates rather than
  training. The calibration job (step 3 below) replaces this estimate with a measured one before the
  full array is submitted.
- **Memory:** about 60 MB per model at n=2000, so ~200 models per vmap fits an H200 (141 GB) with
room to spare. The chunk size is set from the calibration job.
- **Conflict:** the LOO-vs-χ experiment uses the same premium account, and the 4-GPU cap is per user.
Its full grid isn't submitted yet. If both run at once they share the 4 GPUs. Overflow option:
`mit_preemptable`, which is safe because shards are resumable.

---



## 7. Execution steps (after you approve)

1. Write `clean_data/` code + `PLAN.md` + `STATUS.md`. Ping Discord at each submission and when each
  finishes.
2. **CPU job:** `build_inputs.py`.
  - Gates: trials 0–9 must be bit-identical to `pool_count_t10.npz`; build_pool's 256-point
   tree-vs-old-truth gate must pass; v_c(8 kpc) must be within 150–350 km/s; the 0.5-kpc sphere at
   the Sun must match `density_truth_bubbles.json["0.5"]`.
3. **GPU calibration + correctness gate** (one short job, n ∈ {50, 2000}, 1 chunk):
  - (a) one vmapped member must match an un-vmapped `loo_vs_chi.make_full_fn` run on the same s0
   data/seeds (w = 1) to ≲1e-4 relative at epochs 0/10/100. That's the LOO runbook's GPU
   tolerance: batching changes the float summation order, and late epochs are expected to drift
   apart;
  - (b) the vmapped evaluation must reproduce `make_full_fn`'s `gacc_b2`/`flux_b2` at the last epoch;
  - (c) record seconds per chunk and peak memory, then set the chunk size and `--time`.
4. **Submit the full array** via `run_all.sh`. The notebooks can be run at any point.
5. **After it finishes:** run notebooks 01–04 and send the figures plus a short results table to
  Discord and `STATUS.md`. Copy the PDFs into the paper repo only on your go.

---



## 8. Decisions (confirmed by Pablo 2026-10-07: all defaults)

- Noise-free (`s0`), 100 independent catalogs.
- 100 catalogs × 10 inits; individual = all 1,000 members, ensemble = 10-member mean per catalog.
- NFW = the PINN's fixed analytic baseline, plus an NFW-alone reference line.
- 0.5-kpc spheres along the Sun–GC line (midplane, y = 0).

**Smaller defaults I'm keeping unless you object:**

- 11 n-values;
- 2500 epochs, last epoch kept, for every n;
- signed (not absolute) density errors, so bias is visible;
- Sun-relative acceleration error as the headline (absolute in the diagnostics);
- only m12i (no other sims).

---



## 9. Verification

- **Input gates (step 2) and trainer equivalence gate (step 3a/b):** the job stops if any fails.
- **Sanity checks on the results:**
  - clean-data errors ≤ the noisy `nfw_d_rel` numbers at matching n;
  - NFW-alone reproduces 23.1% / −69% / −216%;
  - ensemble error ≤ the median individual error.
- **Coverage:** the notebooks print shard coverage. `run_all.sh --status` lists missing (n, chunk)
pairs.

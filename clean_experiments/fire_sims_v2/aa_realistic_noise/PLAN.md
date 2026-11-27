# Realistic-noise recovery vs n: plan for review

Target: §Results "Realistic noise" and "Dark matter density" (`accelerations-paper/sections/results.tex:9-14`, both empty
TODOs). Code and outputs go in `galactoPINNs/clean_experiments/fire_sims_v2/aa_realistic_noise/` (empty now).
Status: **approved 2026-10-08; being implemented** (see STATUS.md).

---

## 1. Context

`clean_data/` (noise-free, NFW PINN IV, 11 n × 100 catalogs × 10 inits, fixed 2500 epochs) **finished tonight**: 110/110
shards, figures and `results/summary.md`. This experiment is the same grid, with three changes:
- **realistic pulsar noise**;
- **χ-stop** in place of the fixed budget;
- a **10% baryon uncertainty** propagated into ρ_DM.

**Your assumptions, checked:**
- **Rejection-sampled catalogs: yes, and they already exist.** `clean_data/inputs/pool_count_t100.npz` holds the joint
  S_r·S_δ count-weighted pools for the 47-pulsar Donlon+2025 sample (r_s = 0.474 kpc): 100 pools of 3,047–3,276 stars, all
  gates passed. They are reused in place (sha-pinned), together with `truth_extra.npz` (rings, 0.5-kpc spheres), so no new
  CPU job is needed.
- **Noise from the real catalog: yes.** The `het` family resamples each mock pulsar's σ(a_LOS), with replacement, from the 47
  real per-pulsar values (median 1.51 mm/s/yr; p10/p90 0.48/7.2; range 0.12–18.2). The noise is Gaussian, ε·σ along the
  LOS.
  - The real σ's show no dependence on distance, |b|, |z|, l or channel (all Spearman p > 0.1), so iid resampling is
  defensible.
  - The mock's noisy |a_LOS| distribution matches the real catalog's (KS p = 0.55). The median true S/N is about 0.45: 69% of
  mock pulsars have σ > |signal|.
- **Exact clean twins come for free.** Positions depend only on the catalog index, not on the noise family (`draw.py:73`).
  With the clean run's seeds, every noisy model (c, k, n) has a noise-free twin with identical positions, init and
  collocation points. Only the labels and the loss weights differ.

**Clean reference** (`clean_data/results/summary.md`; median [5, 95]%):

| n | gacc ind | ρ_tot ind | ρ_DM ind | ρ_DM ens10 |
|---|---|---|---|---|
| 50 | 5.7 [4.5, 8.8] | +12 [−7, +39] | +37 [−23, +120] | +33 [−19, +111] |
| 200 | 3.7 [3.3, 4.4] | +5 [−2, +11] | +15 [−6, +35] | +14 [0, +32] |
| 2000 | 2.7 [2.3, 3.1] | +1.6 [−1.8, +5.2] | +4.9 [−5.6, +16] | +5.1 [+1.0, +9.0] |

**Old noisy reference** (hetW + χ-stop, NFW, 6 trials, median), at n = 50 / 200 / 2000:
- gacc 10.4 / 6.5 / 4.5%;
- ρ_tot +11 / +5 / +3%;
- ρ_DM +33 / +17 / +10%.

---

## 2. Decisions (confirmed by Pablo 2026-10-07; 2500 cap re-confirmed 2026-10-08 after the clean 10k-epoch test)

| Topic | Decision |
|---|---|
| Data | `het` noise on `pool_count_t100`. Same 11 n, 100 catalogs × 10 members, and the same (c,k) seeds as clean. Members share their catalog's noise draw (there is one Milky Way catalog). |
| Baseline / loss | NFW (`nfw_d_rel`). Sun-relative LOS L1 whitened by W = (1/σ)/⟨1/σ⟩, so the data term *is* n·χ/⟨1/σ⟩. Exact Sun anchor (λ=1), ρ≥0 hinge. This is the recipe of every earlier noisy run (`loo_vs_chi.py:469-475`). |
| χ-stop | The paper rule: stop at the first epoch with χ = ⟨\|r_i\|/σ_i⟩ ≤ √(2/π), computed after each update; max 2500 epochs, else the last epoch. **Latch + keep training:** each model snapshots at its own crossing and trains on to 2500, and both models are evaluated and stored. |
| Baryons | 10% on total ρ_b (gas + stars), with one fully correlated factor for all spheres, added in quadrature. Shown as **convolved bands + a budget panel**. Also applied to the clean results. |
| Extras | None: no plain-weights arm, no noise replicates, no noisy Sun anchor, no distance errors. |

---

## 3. Things you didn't mention

All of these are handled in the design below, except where marked "flag only".

1. **Ensembles average init noise, not data noise.**
   - All 10 members see the same noisy catalog, so the 10-member spread under-covers the true error.
   - The honest error bar for the real 47-pulsar analysis is the **across-catalog scatter**. That is σ_PINN in the
   quadrature budget.
   - A coverage diagnostic reports how often the member spread covers the ensemble's actual error.
0. **New overnight: the 2500-epoch cap is probably too short at large n.** **Decision (Pablo, 2026-10-08): keep 2500.**
   This matches `methods.tex` and the finished clean run. Large-n "χ-stop" is reported as a fixed 2500-epoch budget that is
   likely under-trained, and the crossed fraction is shown.
   - In the clean run's 10k-epoch test, n=2000 keeps improving to about epoch 8000: gacc 2.65% → 1.87%, ρ_DM bias +4.9% →
   +0.7%. Meanwhile n=50 over-trains (5.4% → 7.9%).
   - So the noisy runs' failure to cross χ* at large n is probably partly under-training, not only FIRE texture.
   - χ-stop is itself a truth-free per-n stopping rule. A longer cap lets it act at large n, while small n still stops
   early.
   - With true baryons, ρ_DM error = 3.105 × ρ_tot error exactly at 2 kpc. **The baryon uncertainty is what makes ρ_DM more
   than a rescaling.**
2. **At large n, "χ-stop" means "train 2500 epochs" (if the cap stays at 2500).**
   - χ plateaus at 0.80–0.84. Old runs crossed 6/6 at n = 50 and 200, 2/6 at 1000 and 1/6 at 2000.
   - For models that never cross, the χ-stop and @2500 models are the same, so the "effect of χ-stop" is zero by
   construction. It is also reported conditional on crossing.
   - We'll **test the cause**: the clean twin's prediction scored against the noisy labels. If even the noise-free fit can't
   get below √(2/π), the plateau is FIRE's small-scale texture.
3. **The realized noise level decides small-n stopping.**
   - A perfect model has χ_noise = mean|ε|, with sd 0.603/√n: ±0.085 at n=50, which is like a ±11% misestimate of σ.
   - So at n≈50, catalogs with lucky noise under-train and unlucky ones fit noise. That explains why the old oracle epoch sat
   at χ ≈ 0.74.
   - We compute χ_noise per catalog and correlate it with e_chi and with the error.
4. **One pulsar dominates the information.** J1713+0747 (σ = 0.118) carries 52% of Σ1/σ² in the real catalog.
   - With iid resampling, 34% of n=50 catalogs contain no copy of it, while n=2000 contains about 43 copies.
   - We store Σ1/σ² and n_eff per catalog and plot the error against them. Large n means "n pulsars with today's precision
   distribution".
5. **The baryon term is large, and it dominates early.**
   - 0.1 ρ_b/ρ_DM is 21.05% at the 2-kpc sphere (18.8% at 0.5 kpc, 14.1% at 4 kpc). Along R it runs from 2.7% at R = 12.1
   to **61% at R = 7.1**, a gas clump.
   - Expected crossover where σ_PINN = σ_b: clean n≈100, noisy n≈300–1000.
   - At the real catalog size (n≈47) the baryon term adds only ~3–12% to the noisy total. **The headline is network-limited
   today and baryon-limited at n ≳ 10³.**
   - A single shared factor doesn't change any one sphere's band. It does change the *shape* of ρ_DM(R), so the density figure
   also draws the coherent truth ∓0.1 ρ_b(R) curves.
6. **Shot noise in the density truth is a shared bias, not scatter.**
   - Every model is compared with the same particle realization. With true baryons subtracted, the floor is the *total* shot
   noise: 9.5% of ρ_DM at the 0.5-kpc Sun sphere, 1.3% at 2 kpc, and 6–12% along R.
   - Clean's plot uses dark-only shot noise; we use total.
   - Consequences: the R=0.5 bias is undetermined at about ±9.5%, so **R=2 is the headline**. At R ≥ 10 kpc, shot noise exceeds
   the baryon term.
7. **"Noise-weighting effects" (results.tex TODO) can't be measured without a plain-weights arm.**
   - "Cost of noise" therefore means "with σ-weighting".
   - We report only the information side: error vs Σ1/σ² and n_eff.
   - A plain arm on a small grid would cost about 15 min of GPU if you want it later.
8. **Flag only: the 10% has no citation.**
   - `methods.tex:287` is commented out with `\todo{cite}`, and `references.bib` has no McKee or Bovy entry.
   - For a 2-kpc sphere the relevant number is effectively the uncertainty on the baryon *surface* density.
   - 10% is optimistic inside the solar circle (bar, arms, gas). This goes in the caption.
9. **Flag only: not simulated.**
   - Distance errors: the real σ_d/d has median 17%, and a 17% error at 1 kpc is about 0.3 mm/s/yr.
   - Outliers and a correlated spin-down-model offset.
   - σ misreporting is already being tested by the `loo_sigmis` jobs.
10. **Flag only: inherited from the clean run.**
    - The v_c jump at R = r_s = 15.6 kpc is an artefact.
    - Late crossing epochs (n ≥ 100) aren't bit-reproducible across hardware or batching (±~100 epochs). The distributions are
    robust to this.
11. **Flag only, paper text:**
    - `methods.tex:297` says "six trials" and "IQR". It needs one reporting convention.
    - The `methods.tex:221` χ-figure caption says "validation within 4 kpc" (rec4). The new history logs the 2-kpc gacc. I'll
    regenerate the paper figure exactly from the existing LOO `n0050_t00` shard (which has rec4) and make the new population
    version separately.
    - The LOO comparison TODO (`methods.tex:253`) is answered by the existing LOO run, not by this one.

---

## 4. Experimental design

**Grid**
- n ∈ {50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000}; catalogs c = 0…99; members k = 0…9.
- Seeds: init `10000+10c+k`, collocation `20000+10c+k`, identical to clean.
- Noise comes from `draw_trial(pool, c, n, "het")`, with σ seed `9000+137c+n` and ε seed `7000+1009c+31n+4`.
  - It is fresh at each n (not nested), just as the clean positions are.
  - Catalogs 0–9 carry the same noisy data as the LOO runs, and 0–5 as the old 6-trial runs.

**Two stored models per member**
- **χ:** the snapshot at e_chi, which is the end model if χ never crosses.
- **end:** the model at epoch 2500.

**Paired comparisons per (c, k, n)**

| Comparison | Definition |
|---|---|
| Cost of realistic noise (with σ-weighting) | Δ_noise = noisy@end − clean |
| Effect of χ-stop | Δ_stop = noisy@χ − noisy@end |
| End-to-end, the paper's number | Δ_total = noisy@χ − clean |

We also report **n_equiv**, the clean n that matches the noisy χ-stop median error.

**Ensembles**
- The ensemble is the mean of the 10 members' **χ snapshots**. This is exact, because the raw keys are linear in φ.
- End-model ensembles and K = 1, 2, 5, 10 are also computed.
- **Ensemble χ** comes from the stored training-point predictions, and per-epoch ensemble χ is computed inside the scan
  (`chi_ens`; nearly free).
- By Jensen, ensemble χ ≤ the mean member χ, so an ensemble-level rule would stop *earlier*. This is checked as an invariant.

**Metrics**
- Identical to clean, and computed by the byte-identical evaluation code:
  - 2-kpc Sun-relative and absolute acceleration;
  - Gauss-flux ρ_tot and ρ_DM at R = 0.5 / 2 / 4;
  - the 17 line spheres;
  - full-ring and Sun-wedge rotation curves;
  - the midplane Laplacian.
- New diagnostics:
  - per-epoch χ; e_chi, crossed, χ_end, min χ;
  - χ_noise per catalog;
  - the noise-absorption slope β = Σ(pred−y_true)(y_noisy−y_true)/σ² ÷ Σ(y_noisy−y_true)²/σ², which tests "fitting the
  noise";
  - pulls by σ decile;
  - χ_twin (clean twin vs noisy labels);
  - Σ1/σ² and both n_eff's.

**Baryon post-processing.** One function serves both the noisy and the clean results.
- **Per sphere:** s_b = 0.1 ρ_b,true / ρ_DM,true (Sun spheres from the json, line spheres from `truth_extra`).
- **Convolved quantiles:** for model errors {e_i} (1,000 individuals or 100 ensembles), solve
  F(x) = (1/M) Σ_i Φ((x − e_i)/s_b) = p by exact bisection.
  - Smooth tails, no Monte Carlo.
  - It is **never divided by √K**: the term is a shared systematic.
  - Report the convolved median too. It shifts slightly toward the mean, because small-n errors are skewed.
- **Budget per n** (noisy χ and clean; individuals and K=10):
  - **bias** = median, with a catalog-bootstrap CI;
  - **σ_PINN** = (q84 − q16)/2 across catalogs, with a CI from bootstrapping catalogs as clusters;
  - **σ_b**;
  - **total = √(σ_PINN² + σ_b²)**;
  - "rms incl. bias" as a table-only column;
  - the **crossover**: the first n where σ_PINN ≤ σ_b, with its CI, flagged if non-monotonic.

---

## 5. Figures (`aa_realistic_noise/figs/*.pdf`, paper style as in clean `plots.py`)

Every figure works on partial results. Notebooks 01–04 wrap `plots.py`, and each first prints the shard coverage.

| # | Figure | Content |
|---|---|---|
| 01 | `noisy_error_vs_n` | gacc, ρ_tot and ρ_DM (2 kpc) vs n. Noisy χ-stop individuals and 10-member ensembles (median, 50/90% bands); clean twin median + 50% outline; NFW-alone line; n=47 "real catalog" marker; crossed % along the top. |
| 01 | `noisy_cost_of_noise` | Top: χ-stop vs @2500 vs clean, medians + 50% bands. Bottom: paired Δ_noise, Δ_stop and Δ_total, median + 50/90%. |
| 02 | `chi_stop_stats` | Crossed fraction vs n (members; catalogs with all / any / none crossed); e_chi distribution; χ_end and min χ vs χ*, with χ_noise and χ_twin overlaid; ensemble χ vs member χ; β at χ vs @2500. |
| 02 | `chi_stop_overfit` | The paper figure regenerated exactly from LOO `n0050_t00` (χ and rec4), plus a population version from this run: median χ(e) and gacc(e) for n = 50 / 200 / 2000. |
| 03 | `baryon_budget` | R = 0.5 / 2 / 4. Top: σ_PINN vs n (noisy, clean; individuals, K=10) with CIs, the σ_b line, the quadrature total dashed, the crossover marked. Bottom: bias with CI and the total-shot band. |
| 03 | `rhodm_vs_n_baryon` | ρ_DM error vs n. True-baryon bands are primary; the baryon-convolved 90% band is drawn as a light outline. Rows: noisy, clean. |
| 03 | `density_vs_R` (noisy and clean) | ρ_tot(R) and ρ_DM(R) in the 0.5-kpc spheres, n = 50 / 200 / 2000. The ρ_DM row adds the convolved band, the coherent truth ∓0.1 ρ_b(R) curves and the total-shot band. Caption caveats: inside the solar circle, and R ≥ 10 kpc. |
| 04 | `noisy_rotation_curve_sun`, `noisy_diagnostics` | v_c in the Sun wedge plus the clean-twin median. Error vs Σ1/σ²; error vs χ_noise; ensemble coverage; convergence; K-dependence. |

`summarize.py` writes `results/summary.md`: the clean tables plus χ-stop stats, plus the **ρ_DM table for §Dark matter
density**:
- rows: n ∈ {50, 100, 200, 500, 1000, 2000} × {clean, noisy χ} × {ind, K=10} × R = 0.5 / 2 / 4;
- columns: bias ± CI, σ_PINN ± CI, σ_b, total, convolved 90% interval, crossed %.

It posts the summary to Discord.

---

## 6. Code layout (all new files in `aa_realistic_noise/`; nothing existing is edited)

| File | What it does |
|---|---|
| `train_clean_645d0c99.py`, `clean_common_54102513.py` | **Byte-identical vendored copies** of `clean_data/train_clean.py` (the exact code behind all 110 clean shards) and the *current* `clean_data/common.py`. The current `common.py` (2026-10-07 22:05) includes the audit fixes: disjoint K-subsets for ensemble size, observer-referenced Sun-wedge v_c, and v_c² < 0 → NaN. Their sha is verified against the pin at startup. Vendoring is used because another session is still editing `clean_data/`, and a live import would abort mid-array on any edit. They sit directly in `aa_realistic_noise/` so their `V2 = HERE.parent` stays correct. All input paths are passed explicitly as `clean_data/inputs/...`. |
| `train_noisy.py` | GPU trainer + gates. Takes `setup`, the evaluation functions (`scalars`, `final`) and constants from the vendored clean trainer; the metrics are therefore the same functions as the clean twins'. New parts are described under the table. |
| `common.py` | Uses the vendored clean `common` (`load_truth`, `metrics`, `process_shard`, quantile and style helpers). Loads the clean shards into **its own** `cache_clean/`, and never calls clean's `load_results`, `missing_shards` or `savefig` defaults, which write into `clean_data/`. Adds the noisy loader (one cache pickle per shard holding both variants), pairing asserts (seeds, positions and pool indices equal the twin's, only at chunk size 10), paired differences, χ-stop stats, χ_noise, β, coverage, n_eff stats and the baryon functions. |
| `plots.py`, `summarize.py`, `make_notebooks.py` + 4 notebooks | New, or copied and modified. Clean's `plots.py` is never imported, because its `import common` would collide. |
| `run_all.sh`, `slurm/{smoke,gate,train,finish}.sbatch` | Copied and modified from clean: `status \| smoke \| gate \| train \| finish \| all`. Job prefix `rn_`. Discord via `engaging_run/notify.sh`. |
| `PLAN.md`, `STATUS.md` | This plan, and a one-page STATUS / BLOCKERS / ACTION ITEMS. |

**What `train_noisy.py` adds:**
- **`fac`:** from `noise.sigma_scale_factor(cfg)`. It is the same `a_transformer` as `c["fac"]`, and gate (c) asserts that.
- **`chunk_data`:** `loo_vs_chi.py:473-475,522` verbatim, computed in float64 and then cast. This gives the noisy absolute
  labels, invsig = 1/(σ·fac) and W, per catalog, with shapes (B, n). The Sun-relative residual is formed inside `los_residual`
  against the truth-cache `a_obs`, not from draw_trial's `y_los`.
- **Loss:** the clean loss plus W, keeping `make_full_fn`'s term order (data terms, then the Laplacian).
- **Scan carry** `(params, opt, snapshot, crossed, e_chi)`. Each step:
  1. update;
  2. compute χ post-update, returning the residuals too;
  3. compute `chi_ens` per catalog;
  4. set `newly = ~crossed & (χ ≤ χ*)` and latch the snapshot.
  - No `donate_argnums`.
- **Epoch convention:** row e = state after e+1 updates, as in `loo_vs_chi`.
- **History schedule**, built from the arguments: truth metrics every 5 epochs up to 300, then every 50. That is a superset of
  clean's grid, so the two pair directly. Two scan compilations.
- **Finalize:**
  - snapshot = end model where χ never crossed;
  - `final()` on the snapshot *and* the end model;
  - training-point predictions `pred_chi`, `pred_end`, and `pred_clean` (the clean twin's end params at the same x), all via
  `lax.map`.
- **Params:** end + snapshot states, written to `/orcd/data/mki_aryeh/001/pablomer/galactopinns_realistic_noise/params/`.

**Shard** `results/shards/n{n:04d}_c{c0:03d}-{c1:03d}.npz` (10 catalogs × 10 members) contains:
- clean's raw keys ×2: `{key}_chi`, `{key}_end`;
- `chi` (2500, B), `chi_ens` (2500, 10);
- `e_chi`, `crossed`, `chi_end`;
- `hist` (104 rows, B, 5);
- `pred_chi`, `pred_end`, `pred_clean` (B, n);
- per catalog: `sigma_mmsyr`, `eps_std`, `invsig`, `w`, `y_noisy`, `y_true`, Σ1/σ² [(mm/s/yr)⁻²], n_eff_w and
  inverse-variance n_eff;
- seeds, `x_cat`, `pool_idx`;
- config JSON (input and code shas, including `run_noise_vmap` and `val_split_check`, and every unit conversion).

Writes are atomic (tmp + rename), and existing shards are skipped on resubmit.

---

## 7. Gates

All gates run in one GPU job before the array. Any failure means: exit, no shards written, and the array is cancelled
(`afterok` + `--kill-on-invalid-dep`).

| Gate | Check |
|---|---|
| **0. pins** | sha256 of the inputs, the vendored clean code, `nfw_alone.npz`, and the LOO reference files. Pins are mode-dependent: t100 pool for production, t10 for the LOO replay. |
| **(c) data identity** | `chunk_data`'s labels, invsig and W equal an independent replay of `loo_vs_chi`'s noisy path (bit-exact). `fac` equal; mean(W) = 1. Seeds, positions and pool indices equal the clean twin shard, which proves the pairing. |
| **(e) eval identity** | `final()` on clean params `n0050`/`n2000_c000-009` reproduces that clean shard's raw keys: ≤ 1e-6 relative, ≤ 1e-5 for `lap_pix`; exact zero is expected and logged. |
| **(b) LOO replay** | Old LOO seeds (init = c, colloc `PRNGKey(1000+c)`), t10 pool, n=50, c = 0–9, 300 epochs. Must give e_chi = [94, 16, 96, 21, 28, 23, 27, 28, 293, 59] exactly for the early crossings. c0 may be 93: its margin is 1e-5, a near-tie. c8 (293) is informational. χ and loss at epochs 0/10/100 must agree to 1e-4. Snapshot params vs LOO's saved χ-checkpoints: rel ≤ 1e-3 where e ≤ 100. |
| **(a) vmapped vs single** | Member (0,0) vs un-vmapped `make_full_fn` with the *real* W and invsig, at n = 2000 and 50. Loss and χ at epochs 0/10/100 to 1e-4. Periodic metrics at epochs 4/9/49/99 by history-epoch lookup, to 1e-4, with `sun_off` normalized by \|a_sun\| (the lesson from the clean gate). Metrics on the reference's χ-model (its snapshot if it crossed, **else its end params**) to 1e-4 (dex 1e-3). Early e_chi equal. **For every model:** e_chi = first crossing of the stored χ; never-crossed models have χ-keys == end-keys bit-exact; post-hoc χ from `pred_chi` matches `chi[e_chi]`; Jensen holds. On pass it writes the first two production shards. |
| **(d) timing / memory** | Peak < 40 GiB; projected task time < half the limit. |

A CPU smoke job runs first (~30 min) with short versions of (c), (b) and (a): t10 pool, `--hist-fine-until 100`, twin
asserts skipped at chunk size ≠ 10. It also runs all plots on smoke + clean results.

---

## 8. Compute, storage, schedule

- **GPU:** the same setup as clean.
  - `mit_normal_gpu` with `mit_amf_advanced_gpu` (premium), L40S, `%4`.
  - Deterministic XLA ops, `precision=highest`, `.venv/bin/python`.
  - 22 array tasks (11 n × 2), each 5 chunks of 100 models, largest n first.
- **Time:** clean measured 3.44 GPU-h. The noisy run adds the χ forward pass (≲12% at n=2000), the second final eval, the
  predictions and the finer early history.
  - **≈ 4.3 GPU-h ≈ 70 min of wall-clock on 4 L40S.**
  - The longest task is about 16 min; the limit is 1 h.
  - Plus the smoke job (~30 min CPU) and the gate job (~15 min GPU).
- **Queue:** empty now (the clean array is done), so there is no dependency. 23 GPU jobs is well under MaxSubmitPU = 64.
- **Storage:**
  - shards ≈ 1.0 GB on pool (at 87–88%; fine);
  - params ≈ 7.3 GB on group storage (151 TB free).
- **Realistic turnaround: figures about half a day after your go.** Most of that is writing the code and passing the gates.

---

## 9. Execution steps (after you approve)

1. **Write the code**, `PLAN.md` and `STATUS.md`. Vendor the clean files and verify their shas. On the login node, only
   `py_compile` (no jax). Ping Discord at every submission and when each job finishes.
2. **`run_all.sh smoke`** (CPU). Go/no-go: all smoke checks pass, and the plots render.
3. **`run_all.sh gate`** (GPU). Go/no-go: gates 0, c, e, b, a pass, and d is within limits.
4. **`run_all.sh train`**: the array plus a finish job (afterany).
5. **Finish:** `summary.md` and figures to Discord and `STATUS.md`. Copy figures into `accelerations-paper/figures/` only
   on your go.

---

## 10. Verification

**Invariants (a failure blocks paper use):**
- 110/110 shards; the pairing asserts hold for all 11,000 models.
- The latch is consistent everywhere:
  - crossed ⇒ χ[e_chi] ≤ χ* < χ[e_chi − 1];
  - not crossed ⇒ min χ > χ*, and the χ-keys equal the end-keys.
- Jensen (ensemble χ ≤ mean member χ) holds for every catalog.
- Clean numbers computed through the new loader equal `clean_data/results/summary.md` exactly.
- NFW alone gives 23.1% / −69% / −216%.
- s_b = 0.1882 / 0.2105 / 0.1409. The mixture unit tests pass: M=1, e=0 → ±0.674 s / ±1.645 s; Gaussian errors →
  μ ± z√(σ²+s²).

**Expected outcomes (flagged, not blocking, if off):**

| Quantity | n=50 | n=200 | n=1000 | n=2000 |
|---|---|---|---|---|
| Noisy χ-stop gacc (median) | 10–12% | ≈ 6.5% | ≈ 5.4% | ≈ 4.5% |
| Noisy χ-stop ρ_DM (median) | +30 to +50% (σ 40–80%) | — | — | ≈ +10% |
| Noisy @2500 | gacc ≥ 18–21%, ρ_DM ≈ +70% | — | — | — |
| Δ_noise (gacc) | +13–15 pp | — | — | +1.8 pp |
| Δ_stop (gacc) | ≈ −9 pp | ≈ −3 pp | ≈ 0 | ≈ 0 |
| Crossed fraction | ≥ 90% | ≥ 90% | 15–50% | 5–35% |
| Median e_chi | 15–60 | 120–450 | — | — |

- **Crossed fraction at n=500:** 40–80%.
- **χ_end:** 0.80–0.84 at n ≥ 1000, and above χ_noise for ≥ 90% of non-crossers.
- **n_equiv:** noisy n=2000 ≈ clean n≈90.
- **Baryon crossover:** clean ≈ 100; noisy χ ≈ 300–1000. At n≈47 the baryon term adds only ~3–12% to the noisy total.
- **Per-catalog vs LOO** (catalogs 0–9, n ∈ {50, 100, 150, 200}): the LOO model behaves like an 11th member, so it should fall
  inside the 10-member min–max for about 33 of 40 (flag if < 28).
- **Ensembles:** K=10 ≤ individual holds for gacc and dex only. Signed ρ medians can go either way.

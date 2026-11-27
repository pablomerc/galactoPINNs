# clean_ab: does a better analytic baseline improve the recovery (clean and realistic noise)?

Pablo asked on 2026-10-14 to swap the NFW for MW2022 in the clean-data run. Background and the
CPU probe that motivated this are in `../clean_data/STATUS.md` (Q&A 2026-10-14) and `../clean_data/ab_probe/`.

## Design
This is an exact twin of `clean_data/`: 11 n (50–2000) × 100 noise-free catalogs × 10 members, 2500 epochs, last epoch kept.
- Same positions, labels, init and collocation seeds, loss, optimizer and metrics. The code is the
  byte-identical, sha-pinned `train_clean_645d0c99.py`.
- Only φ_AB changes, so every model has a paired NFW twin (same n, c, k).

| Arm | φ_AB | Information it uses |
|---|---|---|
| `nfw` | the clean run's NFW (5.4e11, 15.62) | equivalence gate only (n=50, chunk 0) |
| `mw22` | galax `MilkyWayPotential2022` as published | the MW's own calibration (a different galaxy) |
| `mw22m12i` | MW2022 recipe on m12i (`fit_ab.py --global`) | m12i's rotation curve R = 2–20 kpc and the local vertical force K_z(\|z\| ≤ 1.2 kpc), smoothed truth, no noise |
| `mw22fit` | MW2022 shape fit per catalog to its own n pulsars (`fit_ab.py --n`) | only the training data |
| `mw22_ownu` (pilot) | `mw22`, with u* recomputed from this AB | scaling sensitivity; n = 50/200/2000, chunk 0 only |

**Why `mw22m12i` looks like this:** MW2022 was built from three kinds of data (galax docstring):
- the disk's radial profile from the Eilers+19 rotation curve;
- its vertical structure from the solar-neighbourhood phase spiral (Darragh-Ford+23);
- the other parameters from enclosed masses at 10 pc–150 kpc.

The m12i analog uses the true ring rotation curve and the local K_z(z). It deliberately gets the
same kind of local vertical information MW2022 has. This makes it the "real MW situation" arm, and it
is idealized (no measurement errors).

The halo r_s is fixed at MW2022's 15.626 kpc. Within 20 kpc the rotation curve can't bound it: a free fit
runs to r_s = 80 kpc with m_halo = 3.3e12, at the same fit quality. Fit quality: RC rms 1.1%, K_z rms 3%.

**Scaling decision:** the main arms keep the clean run's non-dimensionalization, u* = max|u_pool − u_NFW| = 0.0644.
- Then scaled data, labels and the NN output scale are identical across arms, and only φ_AB differs.
- The galactoPINNs recipe, u* = max|u − u_AB|, would make u* 11× smaller for MW2022 (0.0057). That
  rescales the NN's physical output amplitude and effective learning rate, which is a confound.
- It is tested separately in the `mw22_ownu` pilot.

**`mw22fit` fits:**
- Six free parameters: m_disk, h_R, h_z, m_halo, r_s, m_bulge. The nucleus is fixed.
- Data: the Sun-relative LOS residuals plus the 3 Sun-anchor components (the trainer's term weights).
- Loss: soft-L1, f_scale = 1e-3 |a_⊙|, starting from MW2022.
- Bounds: log m_disk 9–12, h_R 1–10, h_z 0.05–3, log m_halo 10–13, r_s 2–80, log m_bulge 7–11.
- All 1,100 fits converged; at most 5% of catalogs have a parameter at a bound.

## Baseline alone (network output 0), vs the m12i truth

| Arm | gacc, 2 kpc | ρ_tot, 2-kpc sphere | v_c error at 4 / 8 / 12 kpc |
|---|---|---|---|
| nfw | 23.1% | −69.5% | −55 / −39 / −31% |
| mw22 | 9.1% | −5.6% | −17 / −5 / −5% |
| mw22m12i | 7.0% | −2.3% | −2 / +1 / +1% |
| mw22fit (median over catalogs) | 7.5% (n=50) → 7.0% (n≥300) | −11% (n=50) → +11% (n=2000) | see `logs/fit_n*.log` |

## Realistic-noise half (added 2026-10-14 at Pablo's request)
The same three baselines on `aa_realistic_noise`'s hetW + χ-stop run (`train_ab_noisy.py`). The code is
`aa_realistic_noise/train_noisy.py` vendored byte-identical as `train_noisy_f5e5a4fc.py` (the code behind
all 110 noisy shards).
- Same noisy labels, W weights, exact Sun anchor, χ-stop latch (both the 'chi' and 'end' models), seeds and
  schedule. Only φ_AB differs, so every noisy model has an NFW twin and a clean_ab twin.
- `mw22fit` is refit to each catalog's **noisy** labels with the trainer's W = (1/σ)/mean(1/σ) term
  weights (`fit_ab.py --family het` → `inputs/ab_fit_noisy/`).
- The `mw22` and `mw22m12i` baselines are the same as in the clean half; they use no pulsar data.
- Gate: ab `nfw` must reproduce the noisy shard's hist / χ / e_χ / crossed exactly. Every ab: vmapped ==
  train_noisy's trainer over 2 updates, and the baseline alone matches the fits.
- Array: 3 ab × 5 n-groups ({2000,50}, {1500,75}, {1000,100}, {750,150}, {500,300,200}) = 15 tasks,
  because MaxSubmitPU = 64 is shared with the clean array.
- Output: `results/noisy_<ab>/`.

## Implementation
- `train_ab.py` = the clean trainer with the model's non-Param state (which holds the galax potential)
  stacked and vmapped per model, instead of closed over.
- Gates (`slurm/gate.sbatch`):
  - arm `nfw` reproduces the clean shard n0050_c000-009 at epochs 49/99, and `nfw_alone.npz`;
  - for every arm, the stacked-AB model equals a directly built one, and the baseline-alone metrics
    equal `fit_ab.py`'s float64 values.
- Each shard also stores the baseline-alone outputs per catalog (`ab_*` keys).

## Outputs
- Shards: `results/<arm>/shards/`. Params: `/orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_ab/params/<arm>/`.
- `compare.py` → `figs/ab_error_vs_n`, `figs/ab_convergence`, `figs/ab_rotation_curve`, `results/summary.md`.

Cost: the clean grid was 3.4 L40S-h per arm. Run as 33 array tasks, one per (arm, n), at most 4 concurrent.

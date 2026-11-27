# Oort constants and the local tidal tensor from pulsar accelerations: scoping + pilot plan

Status: **updated 2026-10-13 with Pablo's decisions (§0b); Stage 1 DONE (results in §4).** Nothing trained yet. Scoping numbers
come from small CPU scripts in `scoping/` (see §7). The asymmetry numbers in §3b use all 22k existing models
(`primer/asym_summary.json`). Primer PDF: `primer/tidal_tensor_primer.pdf`.

Units: tensor components in (km/s/kpc)². 1000 (km/s/kpc)² × 1 kpc ≈ 1.02 mm/s/yr of a_los.

## 0b. Decisions (Pablo, 2026-10-13, in STATUS.md)

| Question | Decision |
|---|---|
| Goal | A **section of the accelerations paper**, with an argument about **asymmetry in the MW** if we can make one. |
| Target | **Sphere averages**: top-hat ⟨T⟩_R = (3/R)⟨a ⊗ n̂⟩. The point Hessian is exploratory only. |
| Oort constants | **From accelerations only**, by two routes: "direct" (from the NN's acceleration field) and "tensor" (from ⟨T⟩_R). Velocity-based kinematic A, B, C, K are allowed as m12i ground truth only, not as a paper result or for the MW. |
| Compute | CPU and GPU jobs approved. |
| Signs | Flip T_xy for MW comparisons; quote \|T_xz\| and \|T_yz\| only. Low priority. |
| Real-data choices (S47/S52, PB/PS, outliers, 3-kpc cut) | Deferred ("ignore for now"). |

---

## 0. Short answer

- **The pasted physics is right to first order.** It needs four caveats (§1):
  - a_los must be the Sun-relative acceleration.
  - The Taylor expansion fails vertically beyond the disk scale height.
  - The trace gives total ρ, not ρ_DM.
  - "Traceless = mass outside the region" is exact only for ball averages, and "outside" includes the local disk.
- **"Acceleration Oort constants" = the in-plane tidal tensor.** For an axisymmetric, midplane-symmetric potential with circular
  orbits, these are the Heisler & Tremaine (1986) relations, checked numerically to machine precision:

  T = diag( (A−B)(3A+B),  −(A−B)²,  −[4πGρ + 2(A²−B²)] ),  all off-diagonals 0

  The inverse is Ω = √(−T_yy), A = (T_xx − T_yy)/(4Ω), B = A − Ω.
  - For in-plane pulsars: a_los/d = (A²−B²) + 2AΩ cos 2l + T_xy sin 2l.
  - Frame: x toward the GC, y along rotation, z to the NGP.
- **What T adds beyond A and B:**
  - the density, via the trace;
  - three asymmetry terms with no Oort counterpart: T_xy (bar/spiral), T_xz and T_yz (tilt, warp, corrugation).
  - B (vorticity), C and K have no tidal counterpart. They connect to T only through Euler's equation: for a cold,
    steady flow, T = G² + (v·∇)G, verified to 2e-12. Comparing kinematic and dynamical Oort constants is therefore a test of
    equilibrium and axisymmetry.
- **Donlon et al. 2024 did not really measure two Oort constants.**
  - Their A and B come from one rotation-curve slope β, with V_LSR = 232.8 km/s and R₀ = 8.178 kpc held fixed, so A − B ≡ 28.5 by
    construction (arXiv:2401.15808, Eqs. 26–28).
  - Their "local expansion" is a diagonal, separable, three-term version of T.
  - No one has fit the full 6-component tensor from pulsars, as far as we could find (§2).
- **Is it promising?**
  - **As a cheap, well-posed extension of the PINN paper: yes.** It is "what else the learned Φ tells you": Gauss ρ (the l = 0
    part, which we already have) plus the l = 2 part, which carries the dynamical Oort constants and the asymmetry terms. FIRE truth
    lets us calibrate it. Stage 1 below needs **no retraining**.
  - **As a competitive Milky Way measurement with today's 47 pulsars: no.**
    - Pulsar A and B are at best ±2–4 km/s/kpc, versus ±0.4 from Gaia kinematics.
    - The off-diagonals are below the noise: forecast σ ≈ 160–330, expected ≲ 100–200.
    - The kinematic–dynamical gap in Milky Way models is only ~1–2 km/s/kpc.

## 1. Check of the pasted claims

| Claim | Verdict | Note |
|---|---|---|
| a(x⊙+r) − a(x⊙) ≈ T r, with T_ij = ∂a_i/∂x_j = −∂²Φ/∂x_i∂x_j | ✔ (1st order) | In-plane the error is 2–10% at 1 kpc and 6–21% at 2 kpc. Vertically it fails beyond the disk scale height. For MW2022 the z-series converges only for \|z\| < b = 0.207 kpc; the linear/exact a_z ratio is 1.35 at 0.2 kpc and 3.8 at 1 kpc. |
| T symmetric, so 6 components | ✔ | Split: 1 trace + 5 traceless. In n̂ᵀTn̂ these are exactly the l = 0 and l = 2 sky harmonics. The next Taylor order is odd in n̂ (l = 1, 3), so on our lopsided sky it leaks into the fitted T. |
| a_los ≈ d n̂ᵀTn̂ | ✔ if a_los is Sun-relative | The catalog ALOS sign matches n̂·(a_psr − a⊙): χ² = 542 vs MW2022, against 1301 for the flipped sign. |
| ρ⊙ = −tr T/(4πG) | ✔ exact (Poisson) | It is the *total* ρ at a *point*. Finite-d data measure ball averages. In MW2022 the 0.25-kpc ball is already 24% below the point value. |
| Traceless part reflects mass outside the region, so it is not unique to local DM | ✔ but misleading | For a top-hat ball, ⟨T⟩_R = −(4πG/3) ρ̄_in 𝟙 + Σ_{\|s\|>R} Gm(3ŝŝ − 𝟙)/s³ exactly. Interior mass is isotropic only. But the disk just outside the ball dominates the traceless zz component: 4567 of 4778 in MW2022. The halo enters mostly in-plane: 43% of T_yy. |
| "Analogy is direct" (1/time vs 1/time²) | ~ | The units are right, but the analogy is not one-to-one; see §0 (vorticity, C, K). |

**Key practical consequence: a direct Taylor fit to real pulsars is badly biased.** At the real 47 positions, noise-free
MW2022 a_los fit with a linear T gives:

| | ρ (M☉/pc³) | T_zz | T_xy |
|---|---|---|---|
| Linear-T fit | 0.0585 | −2823 | −318 |
| Truth | 0.129 | −7035 | 0 |
| Bias | — | +7σ | −2σ |

- ρ_fit stays near 0.055–0.06 *whatever the true ρ* (tested on 0.098–0.19).
- The axisymmetric 3-parameter fit gives (Ω, A, B) = (36.2, 11.8, −24.4), against the truth (28.2, 14.7, −13.5).
- This is consistent with D25's statement that linear "α" models underestimate the Oort limit by 40–70%.
- The fitted T is effectively a ~1-kpc smoothed tensor. For a uniform ball, a linear LSQ fit is exactly the (R² − r²)-weighted
  ball average of ∇a.

## 2. Literature (what exists)

- **Donlon+2024** (D24, arXiv:2401.15808), 26 binaries:
  - "First Oort constants from accelerations": A = 15.4 ± 2.6, B = −13.1 ± 2.6. This is one measured number (β); A − B is fixed by
    V_LSR/R₀.
  - Local expansion, Eq. 23: a diagonal, separable da_R/dR, da_φ/dφ, da_z/dz, with no cross terms.
  - A non-parametric GPR a_los map (Sec. VII), which is not curl-free and not Poisson-consistent. This is the natural flexible
    baseline for us to beat.
- **Donlon+2025** (D25, arXiv:2501.03409): our catalog. Lorentzian intrinsic scatter ξ ≈ 1.6 mm/s/yr. The linear-model
  ρ bias appears in their Fig. 9.
- **Donlon, Widrow & Chakrabarti 2025b** (arXiv:2511.15865): the divergence-theorem ρ̄(r), i.e. l = 0 (= our Gauss metric), plus
  l = 1 (N–S asymmetry). They do **not** compute l = 2.
  - Their "ρ⊙ = 0.026 ± 0.002" is a 1-kpc-sphere mean.
  - Radial-only data on a sphere cannot give the traceless tensor at kpc radii: even a full-sky LOS-only quadratic fit biases B by
    4–6 km/s/kpc. You need data integrated along rays, which is what a curl-free model does.
- **Other pulsar work:**
  - Chakrabarti+2021 (arXiv:2010.04018): α₁ = ν², three diagonal gradients.
  - Moran+2024 (arXiv:2306.13137): two diagonal components (a′_x, a′_z), with no T_yy.
  - Phillips+2021: one amplitude ≈ Ω².
  - Bovy 2020 (arXiv:2012.02169): dynamical A and B *without* V_LSR, using the Gaia a⊙. A = 13.8 ± 4.7, B = −15.6 ± 4.7. This is
    already a kinematic-vs-dynamical comparison.
- **Kinematic Oort references:**
  - Bovy 2017: A 15.3, B −11.9, C −3.2, K −3.3, all ±0.4–0.6.
  - Nelson & Widrow 2022, a GP velocity field evaluated at the Sun (the kinematic analogue of "Hessian of a flexible model"):
    16.2 / −11.7 / −3.1 / −3.0.
- **Novelty:** we found no paper that fits the full 6-component T, or its off-diagonals, from pulsars. One unread abstract:
  Donlon, 2024 AAS, "Characterizing the Local Gravitational Potential from Pulsar Accelerations" (2024AAS...24312907D).

## 3. Evidence from scoping (preliminary)

**Feasibility for the real catalog** (S47, the repo's sample: PB if present, else PS):

- Linear 6-parameter Fisher σ(T) = (234, 332, 566, 157, 202, 332) for (xx, yy, zz, xy, xz, yz); σ(ρ) = 0.011.
- Two pulsars carry 71% of the (d/σ)² weight: B1913+16 44%, J1713+0747 27%.
- With D25's intrinsic ξ = 1.6, the axisymmetric σ(Ω, A, B) becomes (9.7, 4.2, 8.0) km/s/kpc.
- A naive 6-parameter fit to the real data gives χ²/dof = 8.7 and unphysical off-diagonals (T_xz ≈ +1600, T_yz ≈ −2400) that
  swing with the subset.

**m12i truth tensor**, from an LSQ fit to the 2048 uniform bubble points (`bubbles_r2.npz`):

| R | T_xx | T_yy | T_zz | T_xy | T_xz | T_yz | ρ_LSQ | (Ω, A, B) via HT |
|---|---|---|---|---|---|---|---|---|
| 1 kpc | 1247 | −950 | −2270 | 198 | 165 | 51 | 0.037 | (30.8, 17.8, −13.0) |
| 2 kpc | 909 | −934 | −1929 | 57 | 75 | 10 | 0.036 | (30.6, 15.1, −15.5) |

- The off-diagonals are strongly scale-dependent: at 0.5 kpc they are 200–400.
- The "true" m12i Oort constants depend on the estimator by ±3 km/s/kpc: the ring finite difference at R = 8 gives (18.1, −12.1),
  the Sun wedge (19.2, −10.8). **We must fix one estimator and scale.**

**PINN tensor at no cost** (LSQ on each model's stored `bub_a` at the same 2048 points, against T_R=2; 300 models = 30 catalogs ×
10 members; MAE in (km/s/kpc)²):

| run | n | T_xx | T_yy | T_zz | T_xy | T_xz | T_yz | (Ω, A, B) MAE |
|---|---|---|---|---|---|---|---|---|
| noisy, χ-stop | 50 | 277 | 153 | 362 | 109 | 142 | 149 | 2.5, 2.3, 3.5 |
| linear Taylor fit, same catalogs | 50 | 220 | 263 | 331 | 170 | 178 | 240 | 4.2, 1.9, 3.7 |
| noisy, χ-stop | 2000 | 37 | 39 | 45 | 28 | 39 | 31 | 0.6, 0.3, 0.6 |
| linear Taylor fit | 2000 | 91 | 83 | 138 | 59 | 81 | 60 | — |
| clean | 2000 | 19 | 12 | 15 | 14 | 8 | 6 | — |

- **At n = 50 (today's catalog size) the PINN is bias-dominated, not variance-dominated.**
  - Its traceless part shrinks toward the NFW-only prior: T_xx bias −235, T_zz +233, A −1.8, B −2.9. The NFW prior's own T_R2 is
    (149, −330, −331).
  - It does not beat the Taylor fit on T_xx, T_zz or A at n = 50. It wins clearly on every component from n ≳ 200.
  - Epoch-2500 models are less biased but noisier.
- **The mocks' noise is optimistic.** They have Gaussian σ only: no intrinsic ξ, no distance errors (median σ_d/d = 0.17), and no
  PS outliers.
- **m12i caveats:**
  - The observer sits ~0.25 kpc above the local *force* midplane: a_z⊙ = −0.66 mm/s/yr.
  - Old stars lag v_c by ~36 km/s (206 vs 242).
  - The disk is thicker than the MW at R ≲ 1 kpc. At R = 2 the ball densities agree: m12i 0.031, MW2022 0.029.
- **Sign conventions:** m12i rotates the opposite way to the MW in the mock (l, b) frame, so T_xy must be flipped. "North" in m12i
  is arbitrary, so only |T_xz| and |T_yz| can be compared with the MW. Donlon's frame also reverses x.

## 3b. Can T measure asymmetry? (all 22k existing models, 2026-10-13)

**Three null tests.** T_xy, T_xz and T_yz vanish for a potential that is axisymmetric and N–S symmetric about the Sun's plane:
- T_xy = Φ_Rφ/R − Φ_φ/R²: bar or spiral arms.
- T_xz = Φ_Rz: tilted or offset midplane. In MW2022, z⊙ alone gives −52.
- T_yz = −Φ_φz/R: warp or corrugation.

A fourth test is −T_yy − Ω_c² = Φ_φφ/R². It needs the absolute a⊙ (from Gaia for real data). The odd N–S asymmetry that
Donlon measures, a(+z) − a(−z), is a third-derivative effect and is NOT in T.

**Signal sizes:**
- m12i at 2 kpc: 57 / 75 / 10. At 1 kpc: 198 / 165 / 51. At 0.5 kpc: 200–400.
- MW (order of magnitude): a spiral arm gives ~10²–7×10²; the bar gives ≲ tens.

**Recovery on m12i** (2-kpc bubble LSQ tensor; scatter = std across 100 catalog ensembles):

| n | PINN noisy (χ-stop) scatter | S/N | Taylor noisy scatter | PINN clean scatter | S/N clean |
|---|---|---|---|---|---|
| 50 | 203 / 208 / 226 | 0.3 / 0.4 / 0.0 | 283 / 307 / 330 | 77 / 81 / 79 | 0.7 / 0.9 / 0.1 |
| 200 | 102 / 155 / 118 | 0.6 / 0.5 / 0.1 | 146 / 244 / 186 | 28 / 26 / 19 | 2.0 / 2.9 / 0.5 |
| 2000 | 36 / 41 / 37 | 1.6 / 1.9 / 0.3 | 88 / 93 / 88 | 6 / 6 / 4 | 9.5 / 12 / 2.5 |

Each cell lists T_xy / T_xz / T_yz.

**Real catalog (S47, linear Fisher):** σ(T_xy, T_xz, T_yz) = 157 / 202 / 332, or 296 / 525 / 636 with D25's ξ = 1.6 mm/s/yr.

**Answer.**
- Today: a bound, not a detection. The ~2σ limit is |T_off| ≲ 300–1300, comparable to |T_xx| ≈ 900. That is enough to test the
  large values a naive Taylor fit to the real data gives (T_xz ≈ +1600, T_yz ≈ −2400) and claims of strong local disequilibrium.
  It cannot see FIRE-like asymmetry, which needs O(10³) pulsars at today's per-pulsar precision.
- At R = 1 kpc the asymmetry is larger, but the PINN underestimates it: by ≈100 at noisy n = 2000 and 20–60 when clean.
- **The paper argument this supports:**
  - (i) a PINN-calibrated upper limit on the MW's local tidal asymmetry;
  - (ii) the FIRE context: how much asymmetry a MW-mass disk has at Sun-like positions (Stage 2a);
  - (iii) the n needed to detect it.

## 4. Pilot, revised after the decisions

### Stage 1 results (2026-10-13): see `stage1/results/summary.md`, `stage1/figs/`, STATUS.md

Done: truth (job 25733822) + sweep of 335 params files + NFW-alone (arrays 25734860, 25735375). Code: `stage1/build_truth.py`,
`stage1/model_sweep.py`, `stage1/analyze.py`.

- **Tensor and ρ̄ at R = 2 are recovered.** Noisy χ-stop at n = 2000 is within ~50 (km/s/kpc)² on the diagonal; ρ̄ is +4.8%.
- **Oort constants.** The tensor and direct-sphere routes agree. Noisy n = 200 gives A, B = 15.0 ± 1.2, −14.9 ± 2.4, against a
  truth of 15.3, −14.3. The ring-based "direct" variant probes ±0.5 kpc, i.e. a different, sub-kpc truth.
- **Asymmetry.**
  - Noise-free: resolved down to R = 0.25 kpc, with detection at R = 0.5 in 75–81% of catalogs at n = 500 and 100% at n ≥ 1000.
  - Realistic noise: ≤ 23% detection at n ≤ 2000 at every R. The limit is per-pulsar precision.
- **FIRE context** (16 observers): median |T_off| ≈ 20 (2 kpc), 30–70 (1 kpc), 60–140 (0.5 kpc).
- **Proposed next:** a per-pulsar σ-scaling arm (σ × 1, ½, ¼, 1/10; n = 50–500; GPU) to find the precision a MW detection needs.
  Awaiting go-ahead in STATUS.

### Stage 1: m12i calibration of ⟨T⟩_R and the Oort constants (start now)

**1A. Truth** (SLURM CPU, ~32 CPU, 128 GB, < 1 h, `ou_mki -C rocky8`). Tree accelerations (`fire_truth.tree_fields`, with the
same softening and a_frame as `clean_data/build_inputs.py`) at:
- 2048-point Fibonacci spheres around x⊙ with R = 0.25, 0.5, 1, 2, 4 kpc. This gives the top-hat ⟨T⟩_R (6 components).
  - Gate: the trace must match `density_truth_bubbles.json` (0.0306 / 0.0310 / 0.0236 at R = 0.5 / 2 / 4).
- A vertical line through the Sun, z ∈ [−0.6, +0.4] kpc, with 0.25/0.5-kpc spheres along it. This locates the force midplane
  (the observer sits ~0.25 kpc above it) and gives T_zz(z).
- Fine midplane rings at R = 7.6–8.6 kpc (Δ = 0.1, 360 azimuths), plus a Sun wedge. These give the truth for the
  direct-route Oort constants at R⊙ = 8.1. The current rings jump from 8.0 to 8.5.
- Sun-like observers: the same spheres at 16 azimuths on the R⊙ ring. This feeds Stage 2a and the same job covers it.
- Optional ground truth only: kinematic A, B, C, K from snapshot-600 star velocities, if cheap.

**1B. Model sweep** (GPU or CPU; ~22k models, no retraining): clean, noisy χ-stop and noisy epoch-2500 models, plus NFW-alone
and `params_long`. For each model:
- ⟨T⟩_R at the same spheres, from params (Hessian unit factor T = −H_s·x_fac/a_fac; sphere tensor
  (3/R)⟨a ⊗ n̂⟩/a_fac).
- **Oort, tensor route:** Ω = √(−T_yy), A = (T_xx − T_yy)/4Ω, B = A − Ω, from ⟨T⟩_R. This uses gradients only.
- **Oort, direct route:**
  - v_c(R) = √(R·(−a_R)) along the Sun–GC line and in the Sun wedge, using the observer-referenced field
    a − â(x⊙) + a⊙. In mocks a⊙ is the true anchor; for the MW it would come from Gaia.
  - A, B = ½(v_c/R ∓ dv_c/dR) at R⊙. This uses the absolute anchor plus gradients.
  - Direct minus tensor ≈ Φ_φφ/R², i.e. the fourth asymmetry test.
- The point Hessian at x⊙ and along the vertical line (exploratory).
- Gates:
  - the R = 2 trace equals the stored `flux_sun` to ≤ 1e-6 (it already passes at 3e-7);
  - the Hessian equals the Jacobian of the acceleration output;
  - T is symmetric.

**1C. Analysis:**
- Bias and 16–84% scatter vs n for each component, each derived quantity and each R, for individuals and 10-member ensembles.
- The PINN compared with a linear Taylor fit, Taylor + quadratic, and NFW-alone (the "data-informed fraction").
- Asymmetry S/N vs n and R.
- Products: notebook + figures + a short report.

### Stage 2σ: noise-level arm (approved by Pablo 2026-10-13, running)

Pablo's spec: "keep the noise at the realistic catalog noise level and evaluate that as a function of n, and maybe also
1/2 noise".

- **σ × 1** (realistic catalog noise) uses the existing 11k aa_realistic_noise models at n = 50–2000, plus **new n = 3000**.
  The smallest pool holds 3047 stars, so every catalog fits.
- **σ × ½** is an exact paired twin of aa_realistic_noise at every n = 50 … 3000: same catalogs, seeds, σ draws and ε draws,
  with the per-pulsar σ halved. This affects the labels and χ-stop; the W weights are invariant.
- **Implementation.** `stage2/train_sigma.py` wraps `train_noisy.py` without editing it (its sha pins are still checked) and
  scales the drawn σ.
- **Gate.** σ × 1 at n = 50, chunk 0 must reproduce the aa_realistic_noise shard bit for bit (L40S, deterministic XLA). Check
  with `stage2/gate_compare.py`.
- **Outputs** (group storage `galactopinns_tensor/`): `params_s{0.5,1.0}/`, `results_s{0.5,1.0}/shards/`.
- **Evaluation.** Stage-1 sweep and analysis with the new variants (`chi05`/`end05`, `chi1x`/`end1x`). Main products:
  - asymmetry detection fraction vs n at σ × 1 and σ × ½;
  - the tensor and Oort constants vs n at both noise levels.
- **Cost.** About 5 L40S-hours, ≤ 4 GPUs concurrently.

### Stage 2: asymmetry calibration for the MW argument (after 1A/1B gates)

- **2a. FIRE context.** The distribution of ⟨T⟩_R off-diagonals over 16 Sun-like observers in m12i (from 1A). Optionally also
  the other 6 Latte sims (truth caches exist in `galactopinns_multisim/`; one tree job each). Question answered: what |T_off| is
  typical for a MW-mass disk at R = 1–2 kpc?
- **2b. Real-geometry arm** (GPU training).
  - Data: m12i labels at the real 47 (l, b, d) positions for each of the 16 observers, i.e. the catalog rotated about z.
    This needs new tree labels, which can go in the 1A job.
  - Noise: real σ + Lorentzian ξ = 1.6 mm/s/yr + distance errors.
  - Training: PINN ensembles with the same trainer/protocol as aa_realistic_noise.
  - Output: a calibrated bias and σ for the asymmetry terms and dynamical A, B at today's geometry. This is the machinery for an
    honest upper limit.
- **2c. Thin-disk arm** (GPU). An analytic MW2022 mock at the real geometry, with exact truth. It checks that the PINN's ⟨T⟩_R
  and ρ̄_R are unbiased in a thin disk at R ≈ 1 kpc, where Taylor fits collapse.

### Stage 3: real data (later; real-data choices deferred)

PINN ensembles on the real catalog. Outputs: upper limits on |T_xy|, |T_xz|, |T_yz| at R = 1 and 2 kpc, the dynamical A and B
(both routes), and the Φ_φφ test using Gaia's a⊙.

## 5. Risks / things that could kill it

- **No detection is possible today.** The MW result is an upper limit at roughly the |T_xx| level. Whether that is interesting
  depends on what Stage 2a says is typical for FIRE disks, and on whether the limit beats the large values from naive Taylor fits.
- **Prior dominance at n ~ 50.** The PINN tensor shrinks toward the NFW baseline. Stage 1C checks this against the NFW-alone prior,
  and the chi-stop vs epoch-2500 comparison helps separate it.
- **Resolution.** The asymmetry is largest at ≲ 1 kpc, where the PINN under-resolves it.
- **One observer, one galaxy.** That is why Stage 2a uses 16 observers and optionally the other sims.

## 6. Open questions for Pablo

- None blocking. Stage 2b/2c train new models (GPU). Covered by "CPUs and GPUs no problem"; I'll still flag it in STATUS before
  submitting.

## 7. Files

- `primer/`:
  - `tidal_tensor_primer.pdf`: the primer sent to Discord.
  - `asym_data.py`: off-diagonal recovery from all 22k shards, plus the S47 Fisher forecast. It writes `asym_summary.json`
    and `asym_data.npz`.
  - `make_figs.py` and `make_pdf.py`: the primer's figures and the PDF itself.

- `scoping/physics/`: the JAX MW2022 re-implementation (matches gala to 4e-13), HT/Poisson/Euler checks, the ball-average
  identity, truncation tables.
- `scoping/feasibility/`: s1 Fisher, s2 truncation bias, s4 m12i truth, s5 m12i mock Taylor fits, s6 PINN-from-shards tensor
  (`s6_log.txt`), s7 real-data channel fits.
- `scoping/codemap/`: `model_tensor_pilot*.py`, which rebuilds the PINN from params and takes the Hessian and sphere tensors
  (Stage 1 prototype).
- `scoping/referee/` and `scoping/verify_physics/`: the adversarial re-derivations.
- `scoping/lit/txt/`: extracted text of D24, D25, D25b, D25c, C21, Phillips+21, Bovy 2020 and Nelson & Widrow 2022.
- `scoping/scoping_workflow_result.json`: full agent outputs.

Scripts were written in a session scratchpad, so some hard-code `/tmp/...` output paths. Treat them as reference, not as
entry points.

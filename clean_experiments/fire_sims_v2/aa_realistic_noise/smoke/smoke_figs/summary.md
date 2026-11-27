# Realistic-noise recovery: summary

Convention: [5,95] for summaries, 16-84 for the budget.

gacc = Sun-relative acceleration error in the 2-kpc bubble [%]; rho2 / rhodm2 = signed error of <rho_tot> / <rho_DM> (true baryons) in the 2-kpc Sun sphere [%]. het noise (sigma resampled from the 47 real pulsars), sigma-weighted (W) loss; chi-stop = the first epoch with chi <= sqrt(2/pi) after an update, max 2500 epochs (else the epoch-2500 model); every member also trains on to 2500 ('@2500'). Clean = the noise-free twin run (same positions, inits and collocation points). Ensembles: K = 10 (one per catalog; all members share the catalog's noise draw).

## Coverage

| n | models | of | catalogs | crossed | twins |
|---|---|---|---|---|---|
| 50 | 2 | 1000 | 1 | 1.0 | 0 |
| 75 | 0 | 1000 | 0 | nan | 0 |
| 100 | 0 | 1000 | 0 | nan | 0 |
| 150 | 0 | 1000 | 0 | nan | 0 |
| 200 | 0 | 1000 | 0 | nan | 0 |
| 300 | 0 | 1000 | 0 | nan | 0 |
| 500 | 0 | 1000 | 0 | nan | 0 |
| 750 | 0 | 1000 | 0 | nan | 0 |
| 1000 | 0 | 1000 | 0 | nan | 0 |
| 1500 | 0 | 1000 | 0 | nan | 0 |
| 2000 | 0 | 1000 | 0 | nan | 0 |

Invariants (all 0 for paper use): {'shards': 1, 'models': 2, 'latch_bad': 0, 'keys_bad': 0, 'jensen_bad': 0, 'posthoc_chi_bad': 0, 'posthoc_end_bad': 0, 'max_posthoc_rel': 8.873593386748979e-07}

Twin pairing: 0/1 shards have a clean twin; seeds / catalogs / x_cat / pool_idx identical for 0/0 with a twin file.

Clean reference reproduced from clean_data/results/summary.md: yes

NFW alone: gacc 23.1%, rho2 -69%, rhodm2 -216%

GPU time (train + eval): 0.00 h

## Errors vs n

### Noisy, chi-stop models (the paper's number)

| n | gacc ind | rho2 ind | rhodm2 ind | gacc ens2 | rho2 ens2 | rhodm2 ens2 |
|---|---|---|---|---|---|---|
| 50 | 9.29 [9.03, 9.55] | +12.0 [+10.3, +13.7] | +37.2 [+32.0, +42.4] | 9.24 [9.24, 9.24] | +12.0 [+12.0, +12.0] | +37.2 [+37.2, +37.2] |

### Noisy, epoch-2500 models

| n | gacc ind | rho2 ind | rhodm2 ind | gacc ens2 | rho2 ens2 | rhodm2 ens2 |
|---|---|---|---|---|---|---|
| 50 | 8.50 [8.36, 8.64] | +17.1 [+13.3, +21.0] | +53.2 [+41.2, +65.2] | 8.41 [8.41, 8.41] | +17.1 [+17.1, +17.1] | +53.2 [+53.2, +53.2] |

### Clean run (noise-free, all catalogs; = clean_data/results/summary.md)

| n | gacc ind | rho2 ind | rhodm2 ind | gacc ens10 | rho2 ens10 | rhodm2 ens10 |
|---|---|---|---|---|---|---|
| 50 | 5.72 [4.48, 8.75] | +11.8 [-7.4, +38.7] | +36.6 [-22.9, +120.2] | 5.44 [4.26, 8.29] | +10.8 [-6.1, +35.6] | +33.4 [-18.9, +110.6] |
| 75 | 5.00 [3.92, 7.32] | +9.2 [-4.1, +30.7] | +28.7 [-12.8, +95.4] | 4.67 [3.82, 6.81] | +9.4 [-2.3, +29.1] | +29.0 [-7.1, +90.5] |
| 100 | 4.30 [3.59, 5.79] | +6.1 [-2.2, +22.2] | +19.1 [-6.8, +68.8] | 4.01 [3.46, 5.26] | +6.2 [+0.1, +21.3] | +19.3 [+0.3, +66.2] |
| 150 | 3.85 [3.41, 4.82] | +4.9 [-2.4, +12.7] | +15.3 [-7.4, +39.5] | 3.68 [3.25, 4.35] | +5.1 [-0.1, +11.4] | +15.8 [-0.4, +35.5] |
| 200 | 3.68 [3.28, 4.42] | +4.7 [-1.9, +11.1] | +14.6 [-5.8, +34.6] | 3.45 [3.06, 3.98] | +4.4 [+0.0, +10.2] | +13.5 [+0.0, +31.7] |
| 300 | 3.39 [3.08, 3.86] | +3.7 [-1.4, +8.7] | +11.6 [-4.4, +26.9] | 3.14 [2.83, 3.58] | +3.8 [+0.6, +7.1] | +11.8 [+1.9, +22.1] |
| 500 | 3.14 [2.74, 3.52] | +2.7 [-1.6, +7.1] | +8.5 [-5.0, +22.0] | 2.84 [2.54, 3.09] | +2.8 [+0.0, +4.9] | +8.8 [+0.1, +15.1] |
| 750 | 2.98 [2.57, 3.35] | +2.5 [-1.9, +6.3] | +7.6 [-5.9, +19.5] | 2.62 [2.41, 2.87] | +2.4 [+0.8, +4.0] | +7.4 [+2.4, +12.4] |
| 1000 | 2.89 [2.42, 3.27] | +2.0 [-1.8, +6.2] | +6.3 [-5.7, +19.2] | 2.51 [2.27, 2.84] | +2.0 [+0.4, +3.6] | +6.3 [+1.4, +11.2] |
| 1500 | 2.79 [2.32, 3.17] | +1.8 [-1.6, +5.4] | +5.5 [-4.9, +16.8] | 2.39 [2.21, 2.63] | +1.8 [+0.4, +3.0] | +5.7 [+1.3, +9.3] |
| 2000 | 2.67 [2.25, 3.12] | +1.6 [-1.8, +5.2] | +4.9 [-5.6, +16.1] | 2.32 [2.16, 2.51] | +1.6 [+0.3, +2.9] | +5.1 [+1.0, +9.0] |

## Twin-paired differences

No noisy shard with a clean twin on disk.

## n_equiv

The clean n whose median gacc equals the noisy chi-stop median (log-n interpolation on the clean median curve).

| n | level | noisy_gacc_median | n_equiv | status |
|---|---|---|---|---|
| 50 | ind | 9.29 | - | below_grid |

## chi-stop statistics

chi* = sqrt(2/pi) = 0.7979; epochs counted from 1 (epoch = e_chi + 1 updates); models that never cross keep the epoch-2500 model. Median [5th, 95th].

| n | models | crossed % | catalogs all / any / none % | chi-stop epoch (crossers) | ens10 crossed % | ens10 epoch (median) | Spearman e_chi vs chi_noise (catalogs) | latch / Jensen bad |
|---|---|---|---|---|---|---|---|---|
| 50 | 2 | 100 | 100 / 100 / 0 | 86 [84, 89] | 100 | 77 | - | 0 / 0 |

chi_noise = mean|eps| of the catalog (a perfect model's chi); chi_twin = the noise-free twin scored on the noisy labels (> chi* at large n: the plateau is FIRE texture + under-training, not only noise); beta = noise-absorption slope (0: ignores the noise, 1: reproduces it).

| n | chi @2500 | min chi | chi_noise | non-crossers above chi_noise % | chi_twin | twins <= chi* % | ens10 chi (chi-stop) | beta chi / @2500 / twin |
|---|---|---|---|---|---|---|---|---|
| 50 | 0.769 [0.755, 0.784] | 0.758 [0.754, 0.763] | 0.875 [0.875, 0.875] | - | - | - | 0.793 [0.793, 0.793] | 0.180 / 0.193 / - |

## rho_DM error budget (paper table, Dark matter density)

Signed rho_DM error [%] in the R kpc Sun sphere. bias = median with its 68% catalog-bootstrap CI; sigma_PINN = (q84 - q16)/2 across all models with its 68% CI (catalogs resampled as clusters, 1000 draws); sigma_b = 0.1 rho_b / rho_DM (one fully correlated factor: never divided by sqrt(K)); total = sqrt(sigma_PINN^2 + sigma_b^2); rms = sqrt(bias^2 + total^2) (table only); conv. 90% = 5th-95th percentile of the error distribution convolved with N(0, sigma_b) (exact mixture quantiles); crossed = member crossed fraction (noisy).

### R = 0.5 kpc

| n | run | level | models | bias [68%] | sigma_PINN [68%] | sigma_b | total | rms | conv. 90% | crossed % |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 | clean | ind | 1000 | +95.6 [+92.3, +98.1] | 31.2 [29.1, 33.9] | 18.8 | 36.4 | 102.3 | [+25, +149] | - |
| 50 | clean | ens10 | 100 | +95.4 [+91.0, +101.2] | 28.1 [25.0, 32.5] | 18.8 | 33.9 | 101.2 | [+28, +144] | - |
| 50 | noisy chi | ind | 2 | +37.1 [+37.1, +37.1] | 4.7 [4.7, 4.7] | 18.8 | 19.4 | 41.9 | [+4, +70] | 100 |
| 100 | clean | ind | 1000 | +97.0 [+94.4, +99.1] | 26.1 [23.6, 28.5] | 18.8 | 32.2 | 102.2 | [+29, +147] | - |
| 100 | clean | ens10 | 100 | +95.7 [+94.1, +97.9] | 21.7 [19.9, 24.8] | 18.8 | 28.7 | 99.9 | [+38, +143] | - |
| 200 | clean | ind | 1000 | +96.6 [+94.6, +99.1] | 25.2 [23.8, 27.1] | 18.8 | 31.5 | 101.6 | [+29, +142] | - |
| 200 | clean | ens10 | 100 | +94.7 [+93.2, +97.1] | 19.5 [17.9, 22.0] | 18.8 | 27.1 | 98.5 | [+42, +136] | - |
| 500 | clean | ind | 1000 | +61.3 [+57.9, +64.2] | 37.9 [36.7, 39.1] | 18.8 | 42.3 | 74.5 | [-1, +125] | - |
| 500 | clean | ens10 | 100 | +61.1 [+59.6, +68.9] | 25.0 [21.8, 26.5] | 18.8 | 31.3 | 68.6 | [+11, +109] | - |
| 1000 | clean | ind | 1000 | +35.8 [+34.3, +37.2] | 31.1 [29.6, 32.3] | 18.8 | 36.3 | 51.0 | [-14, +106] | - |
| 1000 | clean | ens10 | 100 | +38.6 [+36.2, +41.7] | 16.8 [14.8, 19.5] | 18.8 | 25.3 | 46.1 | [+0, +84] | - |
| 2000 | clean | ind | 1000 | +23.5 [+21.9, +25.1] | 22.6 [21.6, 23.4] | 18.8 | 29.4 | 37.7 | [-18, +84] | - |
| 2000 | clean | ens10 | 100 | +27.0 [+26.6, +27.8] | 10.8 [10.1, 11.5] | 18.8 | 21.7 | 34.7 | [-7, +65] | - |

### R = 2 kpc

| n | run | level | models | bias [68%] | sigma_PINN [68%] | sigma_b | total | rms | conv. 90% | crossed % |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 | clean | ind | 1000 | +36.6 [+31.8, +40.9] | 41.7 [38.0, 45.4] | 21.1 | 46.7 | 59.3 | [-34, +131] | - |
| 50 | clean | ens10 | 100 | +33.4 [+31.5, +37.4] | 38.0 [34.9, 43.2] | 21.1 | 43.5 | 54.8 | [-30, +132] | - |
| 50 | noisy chi | ind | 2 | +37.2 [+37.2, +37.2] | 3.9 [3.9, 3.9] | 21.1 | 21.4 | 42.9 | [+1, +73] | 100 |
| 100 | clean | ind | 1000 | +19.1 [+17.1, +20.9] | 20.7 [17.9, 22.5] | 21.1 | 29.5 | 35.1 | [-25, +80] | - |
| 100 | clean | ens10 | 100 | +19.3 [+17.1, +20.9] | 19.5 [16.4, 21.3] | 21.1 | 28.7 | 34.6 | [-22, +79] | - |
| 200 | clean | ind | 1000 | +14.6 [+13.7, +15.3] | 11.3 [10.8, 11.9] | 21.1 | 23.9 | 28.0 | [-25, +55] | - |
| 200 | clean | ens10 | 100 | +13.5 [+13.0, +14.6] | 8.5 [7.4, 9.3] | 21.1 | 22.7 | 26.4 | [-23, +53] | - |
| 500 | clean | ind | 1000 | +8.5 [+8.0, +8.9] | 8.2 [7.7, 8.4] | 21.1 | 22.6 | 24.1 | [-29, +46] | - |
| 500 | clean | ens10 | 100 | +8.8 [+8.2, +9.1] | 4.5 [4.1, 4.8] | 21.1 | 21.5 | 23.3 | [-27, +44] | - |
| 1000 | clean | ind | 1000 | +6.3 [+5.9, +6.7] | 7.0 [6.7, 7.3] | 21.1 | 22.2 | 23.1 | [-30, +43] | - |
| 1000 | clean | ens10 | 100 | +6.3 [+6.0, +6.9] | 3.2 [3.0, 3.5] | 21.1 | 21.3 | 22.2 | [-29, +41] | - |
| 2000 | clean | ind | 1000 | +4.9 [+4.6, +5.2] | 6.4 [6.1, 6.6] | 21.1 | 22.0 | 22.5 | [-31, +41] | - |
| 2000 | clean | ens10 | 100 | +5.1 [+4.7, +5.4] | 2.3 [2.0, 2.6] | 21.1 | 21.2 | 21.8 | [-30, +40] | - |

### R = 4 kpc

| n | run | level | models | bias [68%] | sigma_PINN [68%] | sigma_b | total | rms | conv. 90% | crossed % |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 | clean | ind | 1000 | +55.4 [+44.7, +62.3] | 89.7 [81.8, 94.4] | 14.1 | 90.8 | 106.4 | [-69, +284] | - |
| 50 | clean | ens10 | 100 | +56.7 [+47.3, +66.0] | 78.8 [69.7, 91.5] | 14.1 | 80.1 | 98.1 | [-51, +265] | - |
| 50 | noisy chi | ind | 2 | +119.1 [+119.1, +119.1] | 0.9 [0.9, 0.9] | 14.1 | 14.1 | 119.9 | [+96, +142] | 100 |
| 100 | clean | ind | 1000 | +16.3 [+11.0, +21.1] | 50.1 [46.5, 54.9] | 14.1 | 52.0 | 54.5 | [-67, +127] | - |
| 100 | clean | ens10 | 100 | +14.8 [+9.0, +20.1] | 46.6 [40.9, 49.4] | 14.1 | 48.7 | 50.9 | [-53, +117] | - |
| 200 | clean | ind | 1000 | +4.2 [+2.4, +7.3] | 32.9 [30.5, 34.7] | 14.1 | 35.8 | 36.1 | [-55, +70] | - |
| 200 | clean | ens10 | 100 | +3.6 [+0.0, +6.2] | 22.3 [19.7, 25.9] | 14.1 | 26.4 | 26.6 | [-41, +58] | - |
| 500 | clean | ind | 1000 | +19.6 [+17.7, +21.6] | 22.0 [21.0, 23.2] | 14.1 | 26.1 | 32.7 | [-23, +67] | - |
| 500 | clean | ens10 | 100 | +20.3 [+18.1, +21.1] | 15.5 [13.8, 16.5] | 14.1 | 21.0 | 29.2 | [-14, +56] | - |
| 1000 | clean | ind | 1000 | +19.8 [+18.7, +21.1] | 16.1 [15.4, 17.0] | 14.1 | 21.4 | 29.2 | [-13, +58] | - |
| 1000 | clean | ens10 | 100 | +21.7 [+20.1, +22.9] | 11.3 [10.4, 13.4] | 14.1 | 18.0 | 28.2 | [-9, +52] | - |
| 2000 | clean | ind | 1000 | +13.5 [+12.8, +14.2] | 10.3 [10.0, 10.6] | 14.1 | 17.5 | 22.1 | [-15, +43] | - |
| 2000 | clean | ens10 | 100 | +13.9 [+13.1, +14.6] | 6.9 [6.1, 7.4] | 14.1 | 15.7 | 20.9 | [-12, +39] | - |

## Baryon crossover (first n with sigma_PINN <= sigma_b)

log-n interpolation; CI from the same paired catalog-bootstrap draws as the budget ('-' = the draw never crosses in range).

| run | level | R | n_cross | 68% CI | non-monotonic | draws below / none % |
|---|---|---|---|---|---|---|
| noisy chi | ind | 0.5 | <= 50 | [50, 50] | no | 100 / 0 |
| noisy chi | ind | 2 | <= 50 | [50, 50] | no | 100 / 0 |
| noisy chi | ind | 4 | <= 50 | [50, 50] | no | 100 / 0 |
| clean | ind | 0.5 | none in range | - | no | 0 / 100 |
| clean | ind | 2 | 99 | [91, 107] | no | 0 / 0 |
| clean | ind | 4 | 1197 | [1143, 1250] | no | 0 / 0 |
| clean | ens10 | 0.5 | 126 | [114, 599] | yes | 0 / 0 |
| clean | ens10 | 2 | 93 | [83, 101] | no | 0 / 0 |
| clean | ens10 | 4 | 558 | [486, 608] | no | 0 / 0 |

## LOO reproduction

LOO chi-stop model (loo_vs_chi seeds) inside the 10-member min-max of this run's chi-stop gacc: 0/1 (expect ~33/40)  **FLAG**; same noisy data as the LOO shard for 1/1 (catalogs 0-9, n = 50 / 100 / 150 / 200; the LOO n = 50 run had a 1500-epoch budget).

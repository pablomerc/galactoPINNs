"""Per-fold GPU vs CPU held-out residual z_k(e) for the step-2 check shards:
is a CV mismatch systematic (all folds) or a few folds' rounding 'kicks'?
usage (from fire_sims_v2/): ../../.venv/bin/python engaging_run/fold_divergence.py"""
import numpy as np
for name in ["n0020_t00", "n0020_t01", "n0050_t00", "n0050_t01"]:
    g = np.load(f"results/loo_vs_chi/results_loo_vs_chi_gpucheck/shards/{name}.npz")["Z"].astype(np.float64)
    c = np.load(f"results/loo_vs_chi/results_loo_vs_chi_cpucheck/shards/{name}.npz")["Z"].astype(np.float64)
    rd = np.abs(g - c) / np.maximum(np.abs(c), 1e-3)          # (epochs, folds)
    n = g.shape[1]
    med = np.median(rd, axis=1)
    bad = [k for k in range(n) if rd[100, k] > 1e-3]
    cv_g, cv_c = np.abs(g[100]).mean(), np.abs(c[100]).mean()
    cv_wo = (np.abs(np.delete(g[100], bad)).mean(), np.abs(np.delete(c[100], bad)).mean())
    print(f"{name}: median-fold rel diff e=0/10/50/100: {med[0]:.1e} {med[10]:.1e} {med[50]:.1e} {med[100]:.1e}")
    print(f"   folds off by >1e-3 at e=100: {len(bad)}/{n} {bad}; z gpu/cpu there: "
          + ", ".join(f"{g[100,k]:+.3f}/{c[100,k]:+.3f}" for k in bad))
    print(f"   CV(100) gpu {cv_g:.5f} cpu {cv_c:.5f} (rel {abs(cv_g-cv_c)/cv_c:.1e}); "
          f"without those folds: rel {abs(cv_wo[0]-cv_wo[1])/cv_wo[1]:.1e}")

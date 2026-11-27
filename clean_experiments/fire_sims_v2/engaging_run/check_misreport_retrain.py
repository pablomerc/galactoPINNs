"""Retrain-with-misreported-sigma (train_misreported.py, CPU) vs the CPU baselines:
does training really not change, and does the derived chi-stop epoch match the retrain's?
  n=20,50 t0 (with folds)      vs results/loo_vs_chi/results_loo_vs_chi_cpucheck
  n=200,500 t0-5 (full-only)   vs results/loo_vs_chi/results_loo_vs_chi_cpufull
usage (from fire_sims_v2/): ../../.venv/bin/python engaging_run/check_misreport_retrain.py"""
from pathlib import Path
import numpy as np

V2 = Path(__file__).resolve().parents[1]
R = V2 / "results/loo_vs_chi"
CHI_STAR = 0.7978845608
RULES = ("chi", "loo", "loo1se", "iwloo", "iwloo1se")

for f in (1.2, 0.8):
    print(f"\n=== f = sigma_true/sigma_reported = {f}")
    for p in sorted((R / f"sigma_misreport/retrain_check_cpu/f{f}/shards").glob("n*_t*.npz")):
        n = int(p.stem[1:5])
        base = R / ("results_loo_vs_chi_cpucheck" if n <= 50 else "results_loo_vs_chi_cpufull") / "shards" / p.name
        a, b = np.load(p), np.load(base)
        cols = list(a["full_cols"]); ic = cols.index("chi_fit")
        other = [i for i in range(len(cols)) if i != ic]
        same_traj = np.array_equal(a["full"][:, other], b["full"][:, other])
        chi_rd = np.max(np.abs(a["full"][:, ic] - f * b["full"][:, ic].astype(np.float64))
                        / np.abs(f * b["full"][:, ic]))
        chi_d = f * b["full"][:, ic].astype(np.float64)                      # the derivation
        below = np.flatnonzero(chi_d <= CHI_STAR)
        e_der = int(below[0]) if below.size else len(chi_d) - 1
        e_ret = int(a["e_chi"])
        line = (f"{p.stem}: trajectory (all cols but chi_fit) bit-identical to baseline: {same_traj}; "
                f"chi_fit vs f*baseline max rel {chi_rd:.1e}; e_chi retrain {e_ret}"
                f"{'' if a['chi_crossed'] else '*'} vs derived {e_der} (baseline {int(b['e_chi'])})"
                f" {'OK' if e_ret == e_der else 'DIFF'}")
        if np.isfinite(a["Z"]).all():
            z_rd = np.max(np.abs(a["Z"] - f * b["Z"].astype(np.float64)) / np.maximum(np.abs(f * b["Z"]), 1e-6))
            loo_same = all(int(a[f"e_{k}"]) == int(b[f"e_{k}"]) for k in RULES[1:])
            line += f"; Z vs f*baseline max rel {z_rd:.1e}; LOO-family epochs unchanged: {loo_same}"
        print(line)

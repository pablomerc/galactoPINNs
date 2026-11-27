"""Counterfactual grid: the catalog misreports every sigma by a uniform factor.

f = sigma_true / sigma_reported. f = 1.2: catalog says 0.5 where the truth is 0.6
(under-reported); f = 0.8: catalog says 0.5, truth 0.4 (over-reported). The mock data
keep their true-sigma noise (same draws as the baseline); only what the analysis is told
about sigma changes. Valid for a UNIFORM misreport only (a per-pulsar misreport would change
the weights). In loo_vs_chi.py the reported sigma enters in exactly three places:
  1. training weights arm_weights(sigma, 'W') = (1/sigma) / mean(1/sigma): a uniform factor
     cancels. Checked bit-identical in float32 for all 70 full fits and 12,700 folds at f=1.2
     and 0.8, so the FULL and FOLD trajectories are the baseline ones (GPU runs are bitwise
     reproducible with --xla_gpu_deterministic_ops).
  2. chi_fit = mean|r|/sigma_reported = f * chi_fit_baseline  -> chi-stop moves.
  3. held-out z_k = r_k/sigma_reported = f * z_k  -> CV and its SE both scale by f, so the
     loo / loo1se / iwloo / iwloo1se epochs cannot move (asserted below).
Each baseline shard is rewritten with chi_fit*f, Z*f (float64), sigma/f, eps_std*f,
e_chi/chi_crossed recomputed and seconds_* set to NaN (nothing was timed; no checkpoints); analyze_loo_vs_chi.py then re-derives every rule from
these curves and asserts they match the stored epochs.
usage (from fire_sims_v2/): ../../.venv/bin/python engaging_run/sigma_misreport.py --factor 1.2 --out <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2))
from analyze_loo_vs_chi import CHI_STAR, argmin_and_1se, cv_curves   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--factor", type=float, required=True, help="sigma_true / sigma_reported")
ap.add_argument("--base", type=Path, default=V2 / "results/loo_vs_chi/results_loo_vs_chi/shards")
ap.add_argument("--out", type=Path, required=True, help="writes <out>/shards/")
args = ap.parse_args()
f = args.factor
(args.out / "shards").mkdir(parents=True, exist_ok=True)

moved = []
for p in sorted(args.base.glob("n*_t*.npz")):
    z = dict(np.load(p, allow_pickle=False))
    cols = [str(c) for c in z["full_cols"]]
    full = z["full"].astype(np.float64)
    full[:, cols.index("chi_fit")] *= f
    Z = z["Z"].astype(np.float64) * f
    chi = full[:, cols.index("chi_fit")]
    below = np.flatnonzero(chi <= CHI_STAR)
    e_chi, crossed = (int(below[0]), True) if below.size else (len(chi) - 1, False)

    # the LOO family must be unchanged (CV and SE both scale by f)
    cv, se = cv_curves(Z)
    e = dict(zip(("loo", "loo1se"), argmin_and_1se(cv, se)))
    om = z["omega"]
    e.update(zip(("iwloo", "iwloo1se"), argmin_and_1se(*cv_curves(Z, om)) if om.sum() > 0
                 else (e["loo"], e["loo1se"])))
    for k, v in e.items():
        assert v == int(z[f"e_{k}"]), f"{p.name}: {k} moved {int(z[f'e_{k}'])} -> {v}"

    cfg = json.loads(str(z["config"]))
    cfg["sigma_misreport"] = dict(
        factor=f, definition="factor = sigma_true / sigma_reported; data keep true-sigma noise; "
                             "derived from the baseline shard by engaging_run/sigma_misreport.py",
        baseline_shard=str(p), baseline_e_chi=int(z["e_chi"]))
    z.update(full=full, Z=Z, sigma_mmsyr=z["sigma_mmsyr"] / f, eps_std=z["eps_std"] * f,
             e_chi=e_chi, chi_crossed=crossed, config=json.dumps(cfg),
             seconds_folds=np.nan, seconds_full=np.nan)
    np.savez_compressed(args.out / "shards" / p.name, **z)
    moved.append((p.stem, int(cfg["sigma_misreport"]["baseline_e_chi"]), e_chi, crossed))

print(f"f = {f}: wrote {len(moved)} shards to {args.out / 'shards'}; LOO-family epochs unchanged in all")
d = [b - a for _, a, b, _ in moved]
print(f"chi-stop epoch shift (misreported - baseline): median {np.median(d):+.0f}, "
      f"range [{min(d):+d}, {max(d):+d}]; crossed {sum(c for *_, c in moved)}/{len(moved)}")

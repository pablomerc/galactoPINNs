"""Gate for the sigma arm: the S = 1 wrapper must reproduce aa_realistic_noise's shard bit for bit."""
import sys
import numpy as np
name = sys.argv[1] if len(sys.argv) > 1 else "n0050_c000-009"
a = np.load(f"/orcd/data/mki_aryeh/001/pablomer/galactopinns_tensor/results_s1.0/shards/{name}.npz")
b = np.load(f"/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/fire_sims_v2/aa_realistic_noise/results/shards/{name}.npz")
keys = ["seeds", "sigma_mmsyr", "eps_std", "y_noisy", "e_chi", "crossed", "chi", "pred_chi", "pred_end",
        "bub_a_chi", "bub_a_end", "flux_sun_chi", "flux_sun_end", "a_sun_chi", "hist"]
worst = 0.0
for k in keys:
    x, y = np.asarray(a[k]), np.asarray(b[k])
    d = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.dtype != bool else float((x != y).sum())
    worst = max(worst, d)
    print(f"{k:14s} shape {x.shape} max|diff| {d:.3e}")
print("GATE", "PASS (bit-identical)" if worst == 0 else f"max|diff| = {worst:.3e}")

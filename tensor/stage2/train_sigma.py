#!/usr/bin/env python
"""Stage 2 (sigma arm): aa_realistic_noise's trainer, unchanged, with every catalog's per-pulsar sigma scaled by
--sigma-scale S. Same catalogs, seeds, sigma draws and eps draws as aa_realistic_noise, so each model is an exact
paired twin of the S = 1 run:
  labels    a_noisy = a + eps * (S sigma) * fac * nhat
  weights   W = (1/sigma)/<1/sigma> per catalog (invariant under a uniform scale)
  chi-stop  chi = <|r_i| / (S sigma_i)> against sqrt(2/pi)
Implemented by wrapping mock_catalog.draw.draw_trial inside train_noisy (no file of aa_realistic_noise is edited;
its sha pins are still checked). All train_noisy CLI flags pass through; --outdir / --params-dir must be given.
Gate: S = 1 must reproduce an existing aa_realistic_noise shard bit for bit (same GPU type, deterministic XLA).
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AA = REPO / "clean_experiments/fire_sims_v2/aa_realistic_noise"

argv = sys.argv[1:]
if "--sigma-scale" not in argv:
    raise SystemExit("--sigma-scale S is required")
i = argv.index("--sigma-scale")
SCALE = float(argv[i + 1])
del argv[i:i + 2]
for flag in ("--outdir", "--params-dir"):
    if flag not in argv:
        raise SystemExit(f"{flag} is required (never write into aa_realistic_noise)")
sys.argv = [str(AA / "train_noisy.py")] + argv
sys.path.insert(0, str(AA))
import train_noisy as TN  # noqa: E402

_draw = TN.draw_trial


def draw_scaled(pool, c, n, family):
    d = dict(_draw(pool, c, n, family))
    d["sigma_mmsyr"] = d["sigma_mmsyr"] * SCALE
    return d


TN.draw_trial = draw_scaled
out = Path(argv[argv.index("--outdir") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "sigma_scale.json").write_text(json.dumps({"sigma_scale": SCALE, "trainer": str(AA / "train_noisy.py")}))
print(f"[sigma] per-pulsar sigma scaled by {SCALE}", flush=True)
TN.main()

"""Retrain loo_vs_chi.py on a catalog whose sigmas are misreported by a uniform factor.

f = sigma_true / sigma_reported. f = 1.2: the catalog says 0.5 where the truth is 0.6
(under-reported); f = 0.8: the catalog says 0.5 where the truth is 0.4 (over-reported).
The mock data keep their true-sigma noise; the trainer is handed sigma_true / f.

Implemented by wrapping loo_vs_chi.draw_trial (no tracked file is edited): sigma_mmsyr ->
sigma/f and eps_std -> eps_std*f, so the injected noise eps_std*sigma*fac is unchanged after the float32 cast
(float64 products can differ in the last bit; the float32 values matched in every check).
This is the spot check of sigma_misreport.py, which derives the same thing exactly from
the baseline shards. usage (repo root):
  .venv/bin/python <this> --factor 1.2 --n-list 20,50 --trials 0 --outdir <dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # fire_sims_v2/
import loo_vs_chi as L                                                 # noqa: E402


def main():
    i = sys.argv.index("--factor")
    f = float(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    draw = L.draw_trial

    def draw_misreported(pool, trial, n, family):
        d = dict(draw(pool, trial, n, family))
        d["sigma_mmsyr"] = d["sigma_mmsyr"] / f
        d["eps_std"] = d["eps_std"] * f
        return d

    L.draw_trial = draw_misreported
    print(f"sigma misreport: f = sigma_true/sigma_reported = {f}", flush=True)
    L.main()


if __name__ == "__main__":
    main()

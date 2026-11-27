"""GPU (production shards) vs CPU (--full-only on Engaging x86) FULL trajectories
for the frozen-table rows: e_chi on each, and the first epoch where the two
trajectories separate (rel diff > 1e-4 / 1e-3 in chi_fit or rec4).
usage (from fire_sims_v2/): ../../.venv/bin/python engaging_run/traj_divergence.py"""
from pathlib import Path
import numpy as np
from check_frozen import FROZEN

HERE = Path(__file__).resolve().parents[1]

def first_sep(a, b, tol):
    rd = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
    idx = np.flatnonzero(rd > tol)
    return int(idx[0]) if idx.size else None

print(f"{'row':10s} {'frozen':>7s} {'cpu':>7s} {'gpu':>7s}   sep>1e-4  sep>1e-3   rec4@e_chi cpu/gpu/frozen")
for (n, t), (e0, r0) in FROZEN.items():
    if n == 50:
        continue
    g = HERE / Path(f"results/loo_vs_chi/results_loo_vs_chi/shards/n{n:04d}_t{t:02d}.npz")
    c = HERE / Path(f"results/loo_vs_chi/results_loo_vs_chi_cpufull/shards/n{n:04d}_t{t:02d}.npz")
    if not (g.exists() and c.exists()):
        print(f"n={n} t{t}: missing ({'gpu' if not g.exists() else 'cpu'})"); continue
    zg, zc = np.load(g), np.load(c)
    cols = list(zg["full_cols"])
    Fg, Fc = zg["full"].astype(np.float64), zc["full"].astype(np.float64)
    seps = []
    for tol in (1e-4, 1e-3):
        s = [first_sep(Fg[:, cols.index(k)], Fc[:, cols.index(k)], tol) for k in ("chi_fit", "rec4")]
        s = [x for x in s if x is not None]
        seps.append(min(s) if s else None)
    fmt = lambda z: f"{int(z['e_chi'])}" + ("" if bool(z["chi_crossed"]) else "*")
    r4 = lambda z: z["full"][int(z["e_chi"]), cols.index("rec4")]
    print(f"n={n:3d} t{t}   {str(e0) if e0 else 'never':>7s} {fmt(zc):>7s} {fmt(zg):>7s}   "
          f"{str(seps[0]):>8s}  {str(seps[1]):>8s}   {r4(zc):.4f}/{r4(zg):.4f}/{r0:.4f}")

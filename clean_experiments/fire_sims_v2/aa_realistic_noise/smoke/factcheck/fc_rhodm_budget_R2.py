"""Independent fact-check: rho_DM error budget at R=2 kpc + baryon crossover.
Written from definitions only; does not import project code."""
import json
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

BASE = "/orcd/pool/007/pablomer/galactoPINNs/clean_experiments/fire_sims_v2"
NOISY = f"{BASE}/aa_realistic_noise/results/shards"
CLEAN = f"{BASE}/clean_data/results/shards"
NGRID = [50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]
CHUNKS = [(c, c + 9) for c in range(0, 100, 10)]
J = 1  # R = 2 kpc index in (0.5, 2, 4)

dens = json.load(open(f"{BASE}/loo_inputs/density_truth_bubbles.json"))["R_grid"]["2.0"]
bary, dark = dens["baryons"][0], dens["dark"][0]
sigma_b = 100.0 * 0.1 * bary / dark


def load(n, run):
    """Return (ind errors [%] (1000,), ens10 errors [%] (100,))."""
    ind, ens = [], []
    for c0, c1 in CHUNKS:
        name = f"n{n:04d}_c{c0:03d}-{c1:03d}.npz"
        if run == "noisy":
            d = np.load(f"{NOISY}/{name}")
            flux = d["flux_sun_chi"][:, J].astype(np.float64)
        else:
            d = np.load(f"{CLEAN}/{name}")
            flux = d["flux_sun"][:, J].astype(np.float64)
        cfg = json.loads(str(d["config"]))
        f2r = cfg["flux_to_rho_sun"][J]
        seeds = d["seeds"]
        rho = flux * f2r
        ind.append(100.0 * (rho - bary - dark) / dark)
        cats = np.unique(seeds[:, 0])
        assert len(cats) == 10, (name, cats)
        for cat in cats:
            m = seeds[:, 0] == cat
            assert m.sum() == 10
            rho_e = flux[m].mean() * f2r
            ens.append(100.0 * (rho_e - bary - dark) / dark)
        d.close()
    ind, ens = np.concatenate(ind), np.array(ens)
    assert ind.size == 1000 and ens.size == 100
    return ind, ens


def mix_q(e, s, p):
    F = lambda x: norm.cdf((x - e) / s).mean() - p
    lo, hi = e.min() - 10 * s, e.max() + 10 * s
    return brentq(F, lo, hi, xtol=1e-10)


def stats(e):
    q16, q50, q84 = np.percentile(e, [16, 50, 84])
    sp = (q84 - q16) / 2
    tot = np.hypot(sp, sigma_b)
    return dict(bias=q50, sigma_pinn=sp, total=tot,
                c05=mix_q(e, sigma_b, 0.05), c95=mix_q(e, sigma_b, 0.95))


out = {"sigma_b": sigma_b, "budget": {}, "sp_grid": {}}
for run in ("noisy", "clean"):
    for n in NGRID:
        ind, ens = load(n, run)
        si, se = stats(ind), stats(ens)
        out["budget"][f"{n}|{run}|ind"] = si
        out["budget"][f"{n}|{run}|ens10"] = se
        out["sp_grid"].setdefault(run, []).append(si["sigma_pinn"])


def crossover(sp):
    sp = np.asarray(sp)
    for k, n in enumerate(NGRID):
        if sp[k] <= sigma_b:
            if k == 0:
                return float(n)
            x0, x1 = np.log(NGRID[k - 1]), np.log(n)
            y0, y1 = sp[k - 1] - sigma_b, sp[k] - sigma_b
            return float(np.exp(x0 + (x1 - x0) * y0 / (y0 - y1)))
    return None


out["cross"] = {run: crossover(out["sp_grid"][run]) for run in ("noisy", "clean")}
json.dump(out, open(__file__.replace(".py", ".json"), "w"), indent=1)
print(f"sigma_b = {sigma_b:.4f}")
for k, v in out["budget"].items():
    n = int(k.split("|")[0])
    if n in (50, 200, 1000, 2000):
        print(k, " ".join(f"{a}={b:+.3f}" for a, b in v.items()))
for run in ("noisy", "clean"):
    print(run, "sp grid:", " ".join(f"{n}:{s:.2f}" for n, s in zip(NGRID, out["sp_grid"][run])))
print("crossover", out["cross"])

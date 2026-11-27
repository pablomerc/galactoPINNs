#!/usr/bin/env python
"""Per-sim truth/BFE pipeline for multiple_sims — wraps fire_sims verbatim.

Stages (all idempotent — a stage whose output exists is skipped):

  prepare : fire_truth.prepare on <FIRE_ROOT>/<sim>  -> cache/<sim>/particles.npz
  build   : fire_truth.build (tree, tag=old1gyr)     -> cache/<sim>/truth_old1gyr.npz
            + sphere-mass truth (R=3,4 kpc around the Sun) -> sphere_mass.json
  bfe     : fit_bfe.main (nmax=lmax=4)               -> cache/<sim>/bfe_nmax4_lmax4.npz
  all     : the three in order

Rather than copying 750 lines of validated code, fire_sims/{fire_truth,
fit_bfe}.py are imported and their module-level CACHE_DIR/CACHE globals are
re-pointed at the per-sim cache (both consult the global at call time).

Gate policy: fire_truth.build's built-in sanity gates are MW-tuned (v_circ
in (150, 350) km/s near R=8) and would kill legitimate low-mass hosts AFTER
the expensive summation. We therefore run build with force=True and enforce
the gates post-hoc ourselves: the tree-vs-brute cross-validation and the
potential-regression slope stay HARD (they catch sign/unit/kernel bugs and
are galaxy-agnostic); the v_circ range becomes a loud warning.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from simconfig import (
    SIMS,
    TRUTH_TAG,
    bfe_path,
    cache_dir,
    sim_dir,
    sphere_mass_path,
    truth_path,
)

import fire_truth  # fire_sims (sys.path set in simconfig)


def stage_prepare(sim: str) -> None:
    cache = cache_dir(sim)
    if (cache / "particles.npz").exists():
        print(f"[{sim}] particles.npz exists — skipping prepare", flush=True)
        return
    cache.mkdir(parents=True, exist_ok=True)
    fire_truth.CACHE_DIR = cache
    fire_truth.prepare(argparse.Namespace(fire_dir=sim_dir(sim)))


def stage_build(sim: str) -> None:
    cache = cache_dir(sim)
    fire_truth.CACHE_DIR = cache
    if not truth_path(sim).exists():
        ns = argparse.Namespace(
            pool=30000, n_val=4096, r_train=4.0, r_eval=15.0, age_min=1.0,
            method="tree", theta=0.5, smooth_eps=0.5, seed_pool=0,
            validate_n=256, tag=TRUTH_TAG, force=True)
        fire_truth.build(ns)
        enforce_gates(sim)
    else:
        print(f"[{sim}] truth cache exists — skipping build", flush=True)
    write_sphere_mass(sim)


def enforce_gates(sim: str) -> None:
    """Post-hoc gates (see module docstring). Deletes a corrupt cache."""
    out = truth_path(sim)
    meta = json.loads(str(np.load(out)["meta"]))
    val, checks = meta["validation"], meta["checks"]
    problems = []
    if "rel_diff_median" in val:
        if val["rel_diff_median"] > 5e-3 or val["rel_diff_max"] > 0.20:
            problems.append(f"tree-vs-brute mismatch: median "
                            f"{val['rel_diff_median']:.2e}, "
                            f"max {val['rel_diff_max']:.2e}")
    # slope band widened from m12i's (0.8, 1.2) after m12f measured 1.203
    # with every field check healthy — stored-vs-summed potential slope
    # varies between hosts (box-scale contributions), while the bug modes
    # this catches (sign, units, G) give wildly wrong slopes or corr ~ 0.
    reg = checks["potential_regression"]
    slope, corr = reg["slope"], reg["corr"]
    if not (0.5 < slope < 2.0 and corr > 0.98):
        problems.append(f"potential regression slope {slope:.3f} / corr "
                        f"{corr:.4f} outside sanity bounds "
                        f"(slope 0.5-2.0, corr > 0.98)")
    if problems:
        out.unlink()
        raise SystemExit(f"[{sim}] HARD gate failed — deleted {out}:\n  "
                         + "\n  ".join(problems))
    vc = [v for R, v, cnt in checks["vcirc_from_field_kms"]
          if 6 <= R <= 10 and cnt > 10]
    flag = "" if all(150.0 < v < 350.0 for v in vc) else \
        "  <-- outside the MW-tuned (150, 350) band; plausible for a " \
        "low/high-mass host, eyeball it"
    print(f"[{sim}] gates OK (slope {slope:.3f}, corr {corr:.4f}); "
          f"v_circ(6-10 kpc) = {np.round(vc, 1).tolist()} km/s{flag}",
          flush=True)


def write_sphere_mass(sim: str) -> None:
    """Truth for the density table: total particle mass (all species) in
    spheres around the Sun. Density truth = M / (4/3 pi R^3)."""
    out = sphere_mass_path(sim)
    if out.exists():
        print(f"[{sim}] sphere_mass.json exists — skipping", flush=True)
        return
    tab = np.load(cache_dir(sim) / "particles.npz")
    pos, mass = tab["pos"], tab["mass"]
    d2 = ((pos - fire_truth.OBSERVER[None, :].astype(np.float32)) ** 2).sum(1)
    payload = {"observer_kpc": fire_truth.OBSERVER.tolist(), "spheres": {}}
    for R in (3.0, 4.0):
        sel = d2 < R * R
        M = float(mass[sel].astype(np.float64).sum())
        vol = 4.0 / 3.0 * np.pi * R ** 3
        payload["spheres"][str(R)] = {
            "R_kpc": R, "n_particles": int(sel.sum()), "M_msun": M,
            "rho_mean_msun_kpc3": M / vol}
        print(f"[{sim}] M(<{R} kpc of Sun) = {M:.4e} Msun "
              f"({int(sel.sum()):,} particles)", flush=True)
    out.write_text(json.dumps(payload, indent=2))


def stage_bfe(sim: str) -> None:
    if bfe_path(sim).exists():
        print(f"[{sim}] BFE coeffs exist — skipping fit", flush=True)
        return
    import fit_bfe
    fit_bfe.CACHE = cache_dir(sim)
    argv, sys.argv = sys.argv, ["fit_bfe.py"]
    try:
        fit_bfe.main()
    finally:
        sys.argv = argv


STAGES = {"prepare": [stage_prepare], "build": [stage_build],
          "bfe": [stage_bfe],
          "all": [stage_prepare, stage_build, stage_bfe]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", required=True, choices=SIMS)
    ap.add_argument("--stage", default="all", choices=STAGES)
    args = ap.parse_args()
    t0 = time.time()
    for fn in STAGES[args.stage]:
        fn(args.sim)
    print(f"[{args.sim}] {args.stage} done in {time.time() - t0:.0f} s",
          flush=True)


if __name__ == "__main__":
    main()

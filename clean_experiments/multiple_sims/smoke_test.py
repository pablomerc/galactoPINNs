#!/usr/bin/env python
"""End-to-end smoke test on a synthetic miniature 'galaxy'.

Builds a fake particles.npz (Hernquist halo + exponential disk, ~205k
particles) for sim name m12i under throwaway GPINN_* override dirs, then
exercises every production stage EXCEPT gizmo_analysis reading and the
pytreegrav tree (brute summation instead):

    fire_truth.build (brute) -> sphere_mass -> fit_bfe -> run_multi nfw
    -> run_multi bfe -> make_tables

Run:  GPINN_CACHE_ROOT=<tmp>/cache GPINN_RESULTS_DIR=<tmp>/results \
      python smoke_test.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

assert os.environ.get("GPINN_CACHE_ROOT") and os.environ.get(
    "GPINN_RESULTS_DIR"), "set GPINN_CACHE_ROOT and GPINN_RESULTS_DIR"

from simconfig import cache_dir  # noqa: E402  (reads the env overrides)
import fire_truth  # noqa: E402
import truth_multi  # noqa: E402

SIM = "m12i"
rng = np.random.default_rng(42)


def hernquist_r(n, a):
    u = rng.uniform(size=n)
    return a * np.sqrt(u) / (1.0 - np.sqrt(u))


def iso_dirs(n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_particles():
    cache = cache_dir(SIM)
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / "particles.npz"
    if out.exists():
        print("fake particles.npz exists"); return

    n_gas, n_dark, n_dark2, n_star = 20000, 120000, 5000, 60000
    r_d = np.clip(hernquist_r(n_dark, 15.0), 0.05, 290.0)
    pos_dark = r_d[:, None] * iso_dirs(n_dark)
    pos_dark2 = np.clip(hernquist_r(n_dark2, 200.0), 300.0, 1900.0
                        )[:, None] * iso_dirs(n_dark2)

    def disk(n):
        R = rng.gamma(2.0, 3.0, size=n)              # ~exponential disk Rd=3
        th = rng.uniform(0, 2 * np.pi, size=n)
        z = rng.normal(0, 0.3, size=n)
        return np.stack([R * np.cos(th), R * np.sin(th), z], axis=1)

    pos_gas, pos_star = disk(n_gas), disk(n_star)
    pos = np.concatenate([pos_gas, pos_dark, pos_dark2, pos_star]
                         ).astype(np.float32)
    mass = np.concatenate([np.full(n_gas, 1e5), np.full(n_dark, 6e6),
                           np.full(n_dark2, 1e7), np.full(n_star, 2e5)]
                          ).astype(np.float32)
    eps = np.concatenate([np.full(n_gas, 0.004), np.full(n_dark, 0.040),
                          np.full(n_dark2, 0.040), np.full(n_star, 0.004)]
                         ).astype(np.float32)
    star_lo = n_gas + n_dark + n_dark2
    star_age = rng.uniform(0.0, 10.0, size=n_star).astype(np.float32)

    # crude spherical-enclosed-mass potential for the stored-potential column
    r_star = np.linalg.norm(pos_star, axis=1)
    r_all = np.linalg.norm(pos, axis=1)
    order = np.argsort(r_all)
    cum = np.cumsum(mass[order].astype(np.float64))
    M_enc = cum[np.searchsorted(r_all[order], r_star)
                .clip(1, len(cum)) - 1]
    phi = -fire_truth.G * M_enc / np.maximum(r_star, 0.1)
    star_pot_stored = (phi / fire_truth.KMS2_TO_KPC2MYR2).astype(np.float32)

    meta = {"source": "SMOKE TEST fake galaxy", "counts":
            {"gas": n_gas, "dark": n_dark, "dark2": n_dark2, "star": n_star},
            "vphi_profile": {"r_edges_kpc": [], "median_vphi_kms": [],
                             "count": [], "cut": "stub"}}
    np.savez(out, pos=pos, mass=mass, eps=eps, star_age=star_age,
             star_pot_stored=star_pot_stored,
             star_offset=np.array([star_lo, star_lo + n_star]),
             meta=np.array(json.dumps(meta)))
    print(f"wrote fake {out} ({pos.shape[0]:,} particles)")


def main():
    here = Path(__file__).resolve().parent
    t0 = time.time()
    make_particles()

    fire_truth.CACHE_DIR = cache_dir(SIM)
    if not (cache_dir(SIM) / "truth_old1gyr.npz").exists():
        fire_truth.build(argparse.Namespace(
            pool=1500, n_val=300, r_train=4.0, r_eval=15.0, age_min=1.0,
            method="brute", theta=0.5, smooth_eps=0.5, seed_pool=0,
            validate_n=8, tag="old1gyr", force=True))
    truth_multi.write_sphere_mass(SIM)
    truth_multi.stage_bfe(SIM)

    env = dict(os.environ, JAX_PLATFORMS="cpu")
    for bl in ("nfw", "bfe"):
        print(f"--- run_multi {bl} ---", flush=True)
        subprocess.run(
            [sys.executable, str(here / "run_multi.py"), "--sim", SIM,
             "--baseline", bl, "--trials", "2", "--epochs", "30",
             "--n-grid", "20,40", "--n-val", "256", "--n-colloc", "64"],
            check=True, env=env, cwd=here)
    subprocess.run([sys.executable, str(here / "make_tables.py")],
                   check=True, env=env, cwd=here)
    print(f"SMOKE TEST PASSED in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

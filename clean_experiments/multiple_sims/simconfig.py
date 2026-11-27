"""Shared configuration for the multiple_sims experiment (ORCD Engaging).

Seven FIRE-2 m12 hosts, snapshot 600 (z=0), transferred from the public
release via Globus (see /home/pablomer/orcd/pool/transfer_fire_sims.sh).
Heavy per-sim caches (particle table ~2.5 GB, truth cache, BFE coeffs) live
on the mki_aryeh group storage, NOT in pool (pool quota is ~93% full).

Everything else (geometry, seeds, tracer cut) mirrors fire_sims exactly so
per-sim results are directly comparable with the existing m12i runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRE_SIMS_DIR = HERE.parent / "fire_sims"

# fire_sims modules (fire_truth, fit_bfe, datasets, noise, run_*_vmap) are
# imported by path; keep fire_sims FIRST on sys.path so their sibling
# imports (`from datasets import ...`) resolve to fire_sims/datasets.py.
if str(FIRE_SIMS_DIR) not in sys.path:
    sys.path.insert(0, str(FIRE_SIMS_DIR))

SIMS = ("m12i", "m12b", "m12c", "m12f", "m12m", "m12r", "m12w")

# env overrides exist for the smoke test only (smoke_test.py points them at
# a throwaway miniature cache); production runs use the defaults
import os  # noqa: E402

FIRE_ROOT = Path(os.environ.get(
    "GPINN_FIRE_ROOT", "/orcd/data/mki_aryeh/001/pablomer/fire_sims"))
CACHE_ROOT = Path(os.environ.get(
    "GPINN_CACHE_ROOT",
    "/orcd/data/mki_aryeh/001/pablomer/galactopinns_multisim"))

RESULTS_DIR = Path(os.environ.get("GPINN_RESULTS_DIR", HERE / "results"))
TRUTH_TAG = "old1gyr"

# density-error evaluation: sphere around the Sun (analysis request
# 2026-08-12: acceleration error in the sun4 ball, total-density error in an
# R=3 kpc sphere — inside the 4 kpc training region, away from its edge)
DENSITY_R_KPC = 3.0


def sim_dir(sim: str) -> Path:
    return FIRE_ROOT / sim


def cache_dir(sim: str) -> Path:
    return CACHE_ROOT / sim


def truth_path(sim: str) -> Path:
    return cache_dir(sim) / f"truth_{TRUTH_TAG}.npz"


def bfe_path(sim: str) -> Path:
    return cache_dir(sim) / "bfe_nmax4_lmax4.npz"


def sphere_mass_path(sim: str) -> Path:
    return cache_dir(sim) / "sphere_mass.json"

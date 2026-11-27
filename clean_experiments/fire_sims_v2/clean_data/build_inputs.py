#!/usr/bin/env python
"""Inputs of the clean-data run that do not exist yet: the 100-trial pool gate and
the truth for the two new metrics. Run after build_pool.py (slurm/inputs.sbatch).

1. Pool gate. Trials 0-9 of inputs/pool_count_t100.npz must reproduce
   loo_inputs/pool_count_t10.npz: identical positions and per-trial pools, labels
   to 1e-10 (the t10 file was summed on the laptop; laptop-vs-Engaging tree sums
   agree to ~1e-13).
2. Rotation curve. Tree accelerations with build_pool's recipe (frozen theta,
   spline softening = 2.8 x Plummer eps, a -> a - a_frame) on midplane rings
   R = 2..20 kpc (step 0.5), N_PHI azimuths; v_c^2 = R <-a_R>_phi.
3. 0.5-kpc spheres on the Sun-GC line (midplane, y = 0), centred at
   R = 4.1..12.1 kpc (step 0.5, so 8.1 is the Sun): particle mass per component /
   volume, compound-Poisson shot noise sqrt(sum m^2)/V (nb04's recipe).

Gates (nothing is written if one fails):
  - re-summing the first 256 frozen pool particles and the observer reproduces
    the truth cache to 1e-6 (build_pool's gate);
  - v_c in 150-350 km/s for R in 6-10 kpc (fire_truth's sanity band);
  - the R = 8.1 sphere (the Sun's) reproduces density_truth_bubbles.json["0.5"].

Output: inputs/truth_extra.npz
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                      # clean_data/
V2 = HERE.parent                                            # fire_sims_v2/
sys.path.insert(0, str(V2.parent / "fire_sims"))
import fire_truth as ft                                     # noqa: E402

M12I = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_multisim/m12i")
OBSERVER = np.array([-8.1, 0.0, 0.0])
RING_R = np.round(np.arange(2.0, 20.0 + 1e-9, 0.5), 6)       # 37 radii [kpc]
N_PHI = 360
SPH_RAD = 0.5                                               # kpc
SPH_R = np.round(np.arange(4.1, 12.1 + 1e-9, 0.5), 6)        # 17 centres, x = -R
N_GATE = 256
KPCMYR_TO_KMS = 977.79222                                   # 1 kpc/Myr in km/s
COMPONENTS = ("gas", "dark", "dark2", "star")                # particles.npz block order
# density groups as indices into COMPONENTS (dark2 has no particle within 500 kpc)
GROUPS = dict(gas=[0], star=[3], dark=[1, 2], baryons=[0, 3], total=[0, 1, 2, 3])


def ring_points():
    phi = (np.arange(N_PHI) + 0.5) * 2.0 * np.pi / N_PHI
    R, P = np.meshgrid(RING_R, phi, indexing="ij")           # (37, N_PHI)
    return np.stack([R * np.cos(P), R * np.sin(P), np.zeros_like(R)], -1), phi


def gate_pool(p100: Path, p10: Path) -> dict:
    a, b = np.load(p100), np.load(p10)
    n10 = json.loads(str(b["meta"]))["n_trials"]
    n100 = json.loads(str(a["meta"]))["n_trials"]
    worst = 0.0
    for t in range(n10):
        ia, ib = a[f"idx|{t}"], b[f"idx|{t}"]
        if not np.array_equal(a["x_union"][ia], b["x_union"][ib]):
            raise SystemExit(f"[gate] pool trial {t}: positions differ from {p10.name}")
        aa, ab = a["a_union"][ia], b["a_union"][ib]
        worst = max(worst, float(np.max(np.linalg.norm(aa - ab, axis=1)
                                        / np.linalg.norm(ab, axis=1))))
    rel_obs = float(np.linalg.norm(a["a_obs"] - b["a_obs"]) / np.linalg.norm(b["a_obs"]))
    same_sig = np.array_equal(a["sigma_pool_mmsyr"], b["sigma_pool_mmsyr"])
    sizes = [int(a[f"idx|{t}"].size) for t in range(n100)]
    print(f"[gate] pool: {n100} trials (sizes {min(sizes)}-{max(sizes)}); trials 0-{n10 - 1} "
          f"positions identical, labels max rel diff {worst:.1e}, a_obs {rel_obs:.1e}, "
          f"sigma pool identical {same_sig}", flush=True)
    if worst > 1e-10 or rel_obs > 1e-10 or not same_sig:
        raise SystemExit("[gate] FAILED: pool_count_t100 does not reproduce pool_count_t10")
    return dict(n_trials=n100, min_size=min(sizes), max_size=max(sizes),
                labels_max_rel=worst, a_obs_rel=rel_obs)


def sphere_masses(pos, mass, offsets, centres, radius):
    """Mass, N and sum m^2 per component in spheres of `radius` around `centres`."""
    lo = centres.min(0) - radius - 1e-3
    hi = centres.max(0) + radius + 1e-3
    box = np.ones(pos.shape[0], dtype=bool)
    for k in range(3):
        box &= (pos[:, k] > lo[k]) & (pos[:, k] < hi[k])
    ib = np.flatnonzero(box)
    pb = pos[ib].astype(np.float64)
    mb = mass[ib].astype(np.float64)
    comp = np.empty(ib.size, dtype=np.int8)
    for j, c in enumerate(COMPONENTS):
        s, e = offsets[c]
        comp[(ib >= s) & (ib < e)] = j
    vol_pc3 = 4.0 / 3.0 * np.pi * radius**3 * 1e9
    out = {c: np.zeros((len(centres), 3)) for c in GROUPS}   # (mean, shot_std, N) as the json
    for i, cen in enumerate(centres):
        inside = np.linalg.norm(pb - cen[None, :], axis=1) < radius
        for c, sel in GROUPS.items():
            m = mb[inside & np.isin(comp, sel)]
            out[c][i] = (m.sum() / vol_pc3, np.sqrt(np.sum(m**2)) / vol_pc3, m.size)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--particles", type=Path, default=M12I / "particles.npz")
    ap.add_argument("--truth", type=Path, default=V2 / "loo_inputs" / "truth_old1gyr.npz")
    ap.add_argument("--pool", type=Path, default=HERE / "inputs" / "pool_count_t100.npz")
    ap.add_argument("--pool-ref", type=Path, default=V2 / "loo_inputs" / "pool_count_t10.npz")
    ap.add_argument("--density-ref", type=Path,
                    default=V2 / "loo_inputs" / "density_truth_bubbles.json")
    ap.add_argument("--out", type=Path, default=HERE / "inputs" / "truth_extra.npz")
    args = ap.parse_args()
    t0 = time.time()

    pool_gate = gate_pool(args.pool, args.pool_ref)

    z = np.load(args.truth)
    meta_truth = json.loads(str(z["meta"]))
    fr = meta_truth["checks"]["frame"]
    a_frame = np.asarray(fr["a_frame_kpcmyr2"], dtype=np.float64)
    theta = float(meta_truth["theta"])

    tab = np.load(args.particles)
    pmeta = json.loads(str(tab["meta"]))
    offsets, i0 = {}, 0
    for c in COMPONENTS:
        offsets[c] = (i0, i0 + int(pmeta["counts"][c]))
        i0 += int(pmeta["counts"][c])
    assert tuple(tab["star_offset"]) == offsets["star"], "unexpected particle block order"
    pos, mass = tab["pos"], tab["mass"]
    print(f"[load] {pos.shape[0]:,} particles ({time.time() - t0:.0f} s)", flush=True)

    # ---- 0.5-kpc spheres on the Sun-GC line ---------------------------------------
    centres = np.stack([-SPH_R, np.zeros_like(SPH_R), np.zeros_like(SPH_R)], -1)
    sph = sphere_masses(pos, mass, offsets, centres, SPH_RAD)
    ref = json.loads(args.density_ref.read_text())["R_grid"]["0.5"]
    i_sun = int(np.argmin(np.abs(SPH_R - 8.1)))
    worst = 0.0
    for c in GROUPS:
        got, want = sph[c][i_sun], np.asarray(ref[c], dtype=np.float64)
        worst = max(worst, float(np.max(np.abs(got - want) / np.abs(want))))
    print(f"[gate] Sun 0.5-kpc sphere vs {args.density_ref.name}: max rel diff {worst:.1e} "
          f"(total {sph['total'][i_sun, 0]:.5f}, dark {sph['dark'][i_sun, 0]:.5f} Msun/pc^3)",
          flush=True)
    if worst > 1e-6:
        raise SystemExit("[gate] FAILED: the Sun sphere does not reproduce the density truth")
    for i, R in enumerate(SPH_R):
        print(f"  sphere R={R:5.2f}: total {sph['total'][i, 0]:.5f}  baryons "
              f"{sph['baryons'][i, 0]:.5f}  dark {sph['dark'][i, 0]:.5f} "
              f"(+-{sph['dark'][i, 1]:.5f}, N_dm={int(sph['dark'][i, 2])})", flush=True)

    # ---- rotation curve: tree accelerations on the rings --------------------------
    xr, phi = ring_points()
    x_gate = np.asarray(z["x_pool"], dtype=np.float64)[:N_GATE]
    x_q = np.vstack([xr.reshape(-1, 3), x_gate, OBSERVER[None, :]])
    n_ring = xr.shape[0] * xr.shape[1]
    soft = (tab["eps"] * ft.SPLINE_PER_PLUMMER).astype(np.float64)
    print(f"[truth] {x_q.shape[0]:,} query points; tree over {pos.shape[0]:,} particles "
          f"(theta={theta})...", flush=True)
    t1 = time.time()
    a_q, _ = ft.tree_fields(x_q, pos.astype(np.float64), mass.astype(np.float64), soft,
                            theta, quadrupole=True)
    print(f"[truth] done in {time.time() - t1:.0f} s", flush=True)
    a_q = a_q - a_frame[None, :]
    a_old = np.asarray(z["a_pool"])[:N_GATE]
    rel_a = float(np.max(np.linalg.norm(a_q[n_ring:n_ring + N_GATE] - a_old, axis=1)
                         / np.linalg.norm(a_old, axis=1)))
    a_obs_old = np.asarray(z["a_obs"], dtype=np.float64)[0]
    rel_obs = float(np.linalg.norm(a_q[-1] - a_obs_old) / np.linalg.norm(a_obs_old))
    print(f"[gate] frozen pool[:{N_GATE}] max rel diff a {rel_a:.1e}; observer {rel_obs:.1e}",
          flush=True)
    if max(rel_a, rel_obs) > 1e-6:
        raise SystemExit("[gate] FAILED: tree sum does not reproduce the frozen truth labels")

    a_ring = a_q[:n_ring].reshape(xr.shape)                          # (37, N_PHI, 3)
    rhat = xr[..., :2] / RING_R[:, None, None]
    aR = np.sum(a_ring[..., :2] * rhat, axis=-1)                     # (37, N_PHI)
    vc2 = RING_R * np.mean(-aR, axis=1)                              # kpc^2/Myr^2
    vc = np.sqrt(np.maximum(vc2, 0.0)) * KPCMYR_TO_KMS
    for R, v in zip(RING_R, vc):
        if R in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0):
            print(f"  v_c({R:4.1f} kpc) = {v:6.1f} km/s", flush=True)
    solar = vc[(RING_R >= 6.0) & (RING_R <= 10.0)]
    if not np.all((solar > 150.0) & (solar < 350.0)):
        raise SystemExit(f"[gate] FAILED: v_c(6-10 kpc) = {solar} outside 150-350 km/s")

    meta = dict(
        created=time.strftime("%Y-%m-%d %H:%M"), particles=str(args.particles),
        truth=str(args.truth), pool=str(args.pool), theta=theta,
        a_frame_kpcmyr2=a_frame.tolist(), pytreegrav=importlib.metadata.version("pytreegrav"),
        gates=dict(pool=pool_gate, tree_rel_a=rel_a, tree_rel_obs=rel_obs,
                   sun_sphere_rel=worst),
        units="rho Msun/pc^3 (mean, shot_std, N); a kpc/Myr^2; v_c km/s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, ring_R=RING_R, ring_phi=phi, ring_x=xr, ring_a=a_ring, ring_aR_mean=np.mean(aR, 1),
        ring_vc_kms=vc, sph_R=SPH_R, sph_centres=centres, sph_radius=SPH_RAD,
        **{f"sph_rho|{c}": v for c, v in sph.items()}, meta=np.asarray(json.dumps(meta)))
    tmp.rename(args.out)
    print(f"[done] wrote {args.out} ({time.time() - t0:.0f} s total)", flush=True)


if __name__ == "__main__":
    main()

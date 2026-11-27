#!/usr/bin/env python
"""Stage 1A truth for the tidal-tensor pilot (m12i, snapshot 600), CPU / SLURM.

Tree accelerations with clean_data/build_inputs.py's frozen recipe (pytreegrav, theta from the truth cache,
spline softening = 2.8 x Plummer eps, quadrupole, a -> a - a_frame) at:

  sun     2048-pt Fibonacci spheres, R = 0.25, 0.5, 1, 2, 4 kpc, around the observer x_sun = (-8.1, 0, 0)
  obs     16 Sun-like observers on the R = 8.1 kpc midplane ring (phi_k = pi + 2 pi k / 16; k = 0 is the Sun):
          the observer point + 2048-pt spheres at R = 0.5, 1, 2 kpc
  vline   the vertical line x = (-8.1, 0, z), z = -0.6 .. +0.4 (step 0.025), and 1024-pt spheres of
          R = 0.25, 0.5 centred at z = -0.4 .. +0.2 (step 0.1)
  rings   R = 7.6 .. 8.6 kpc (step 0.1) x 360 azimuths, at z = 0 and z = -0.25
  realgeo the 47-pulsar repo catalog (mock_catalog.catalog.load_catalog) placed around every observer in a
          right-handed MW-like local frame: x toward the GC, y along rotation (m12i has L_z > 0, so y = +phi_hat),
          z = x cross y (= -z_host)

Derived (stored and printed): the top-hat sphere tensor <T>_R = (3/R) <a_i n_j> over each sphere (host Cartesian
axes, (km/s/kpc)^2), its symmetric part and asymmetry, Gauss density -tr/(4 pi G), and particle-mass top-hat
densities for the Sun / observer spheres (compound-Poisson shot noise).

Gates (nothing is written if one fails):
  - the frozen pool[:256] and the observer reproduce the truth cache to 1e-6 (build_inputs' gate);
  - the Sun-sphere particle densities at R = 0.5, 2, 4 reproduce density_truth_bubbles.json to 1e-6;
  - the observer k = 0 spheres reproduce the Sun spheres exactly (same points).
Output: tensor/stage1/truth/truth_tensor.npz + truth_summary.json
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CE = REPO / "clean_experiments"
V2 = CE / "fire_sims_v2"
sys.path.insert(0, str(CE / "fire_sims"))
sys.path.insert(0, str(V2 / "clean_data"))
sys.path.insert(0, str(CE / "mock_catalog"))
import fire_truth as ft                                    # noqa: E402
from build_inputs import COMPONENTS, sphere_masses         # noqa: E402
from catalog import load_catalog                           # noqa: E402

M12I = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_multisim/m12i")
OBSERVER = np.array([-8.1, 0.0, 0.0])
R0 = 8.1
R_SUN = [0.25, 0.5, 1.0, 2.0, 4.0]
R_OBS = [0.5, 1.0, 2.0]
N_OBS = 16
Z_LINE = np.round(np.arange(-0.6, 0.4 + 1e-9, 0.025), 6)
Z_SPH = np.round(np.arange(-0.4, 0.2 + 1e-9, 0.1), 6)
R_VSPH = [0.25, 0.5]
RING_R = np.round(np.arange(7.6, 8.6 + 1e-9, 0.1), 6)
RING_Z = [0.0, -0.25]
N_PHI = 360
N_FIB, N_FIB_V = 2048, 1024
N_GATE = 256
MYR2_TO_KMSKPC2 = 1.0 / 1.045937e-6                        # 1 Myr^-2 in (km/s/kpc)^2
G_KPC = 4.498502151469554e-12                              # kpc^3 / (Msun Myr^2)


def fibonacci_sphere(n):                                   # == loo_vs_chi.fibonacci_sphere
    i = np.arange(n) + 0.5
    ph = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], axis=1)


def sphere_tensor(a, nh, R):
    """a (..., N, 3) kpc/Myr^2 on the sphere of radius R [kpc] with unit normals nh (N, 3) ->
    (..., 3, 3) top-hat ball-averaged d a_i / d x_j in (km/s/kpc)^2 (not symmetrised)."""
    return 3.0 / R * np.einsum("...ki,kj->...ij", a, nh) / nh.shape[0] * MYR2_TO_KMSKPC2


def local_frames():
    """Per observer: host position and the rows (x_hat, y_hat, z_hat) of the MW-like local frame."""
    phi = np.pi + 2 * np.pi * np.arange(N_OBS) / N_OBS
    pos = np.stack([R0 * np.cos(phi), R0 * np.sin(phi), np.zeros(N_OBS)], -1)
    xh = np.stack([-np.cos(phi), -np.sin(phi), np.zeros(N_OBS)], -1)      # toward the GC
    yh = np.stack([-np.sin(phi), np.cos(phi), np.zeros(N_OBS)], -1)       # +phi_hat = rotation (L_z > 0)
    zh = np.cross(xh, yh)                                                 # = -z_host (right-handed)
    return phi, pos, np.stack([xh, yh, zh], 1)                            # (16, 3, 3) rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--particles", type=Path, default=M12I / "particles.npz")
    ap.add_argument("--truth", type=Path, default=V2 / "loo_inputs" / "truth_old1gyr.npz")
    ap.add_argument("--density-ref", type=Path, default=V2 / "loo_inputs" / "density_truth_bubbles.json")
    ap.add_argument("--out", type=Path, default=HERE / "truth" / "truth_tensor.npz")
    ap.add_argument("--dry", action="store_true", help="build the query geometry only (no particles)")
    args = ap.parse_args()
    t0 = time.time()

    # ---------------------------------------------------------------- query geometry
    nh = fibonacci_sphere(N_FIB)
    nhv = fibonacci_sphere(N_FIB_V)
    phi_o, pos_o, frames = local_frames()
    blocks, layout = [], {}

    def add(name, x):
        start = sum(b.shape[0] for b in blocks)
        blocks.append(np.asarray(x, dtype=np.float64).reshape(-1, 3))
        layout[name] = (start, start + blocks[-1].shape[0], np.asarray(x).shape[:-1])

    for R in R_SUN:
        add(f"sun|R{R:g}", OBSERVER + R * nh)
    add("obs|pos", pos_o)
    for R in R_OBS:
        add(f"obs|R{R:g}", pos_o[:, None, :] + R * nh[None])                      # (16, 2048, 3)
    add("vline|pts", np.stack([np.full_like(Z_LINE, OBSERVER[0]), np.zeros_like(Z_LINE), Z_LINE], -1))
    cen_v = np.stack([np.full_like(Z_SPH, OBSERVER[0]), np.zeros_like(Z_SPH), Z_SPH], -1)
    for R in R_VSPH:
        add(f"vline|R{R:g}", cen_v[:, None, :] + R * nhv[None])                   # (7, 1024, 3)
    ring_phi = (np.arange(N_PHI) + 0.5) * 2 * np.pi / N_PHI
    Rg, Pg = np.meshgrid(RING_R, ring_phi, indexing="ij")
    for zr in RING_Z:
        add(f"rings|z{zr:g}", np.stack([Rg * np.cos(Pg), Rg * np.sin(Pg), np.full_like(Rg, zr)], -1))
    cat = load_catalog()
    l, b = np.radians(cat["l_deg"]), np.radians(cat["b_deg"])
    d = np.asarray(cat["d_kpc"], dtype=np.float64)
    n_loc = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], -1)       # (47, 3) local
    n_host = np.einsum("pk,okj->opj", n_loc, frames)                                       # (16, 47, 3)
    add("realgeo|pos", pos_o[:, None, :] + d[None, :, None] * n_host)
    z = np.load(args.truth)
    x_gate = np.asarray(z["x_pool"], dtype=np.float64)[:N_GATE]
    add("gate|pool", x_gate)
    add("gate|obs", OBSERVER[None])
    x_q = np.vstack(blocks)
    print(f"[geom] {x_q.shape[0]:,} query points in {len(layout)} blocks", flush=True)
    if args.dry:
        for k, (s, e, sh) in layout.items():
            print(f"  {k:14s} {e - s:7d} {sh}")
        return

    # ---------------------------------------------------------------- particles + tree
    meta_truth = json.loads(str(z["meta"]))
    a_frame = np.asarray(meta_truth["checks"]["frame"]["a_frame_kpcmyr2"], dtype=np.float64)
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

    # particle-mass top-hat densities (Sun spheres + observer spheres)
    rho = {}
    for R in R_SUN:
        rho[f"sun|R{R:g}"] = sphere_masses(pos, mass, offsets, OBSERVER[None], R)
    for R in R_OBS:
        per = [sphere_masses(pos, mass, offsets, pos_o[k][None], R) for k in range(N_OBS)]
        rho[f"obs|R{R:g}"] = {g: np.concatenate([p[g] for p in per]) for g in per[0]}
    ref = json.loads(args.density_ref.read_text())["R_grid"]
    worst_rho = 0.0
    for key in ("0.5", "2.0", "4.0"):
        got = rho[f"sun|R{float(key):g}"]
        for g in ("gas", "star", "dark", "baryons", "total"):
            want = np.asarray(ref[key][g], dtype=np.float64)
            worst_rho = max(worst_rho, float(np.max(np.abs(got[g][0] - want) / np.abs(want))))
    print(f"[gate] Sun spheres vs {args.density_ref.name}: max rel diff {worst_rho:.1e}", flush=True)
    if worst_rho > 1e-6:
        raise SystemExit("[gate] FAILED: Sun-sphere particle densities do not reproduce the density truth")
    print(f"[rho] particle densities done ({time.time() - t0:.0f} s)", flush=True)

    soft = (tab["eps"] * ft.SPLINE_PER_PLUMMER).astype(np.float64)
    print(f"[truth] tree over {pos.shape[0]:,} particles (theta={theta})...", flush=True)
    t1 = time.time()
    a_q, phi_q = ft.tree_fields(x_q, pos.astype(np.float64), mass.astype(np.float64), soft, theta,
                                quadrupole=True)
    print(f"[truth] done in {time.time() - t1:.0f} s", flush=True)
    a_q = a_q - a_frame[None, :]

    def get(name, arr):
        s, e, sh = layout[name]
        return arr[s:e].reshape(*sh, arr.shape[-1]) if arr.ndim == 2 else arr[s:e].reshape(sh)

    a_old = np.asarray(z["a_pool"])[:N_GATE]
    rel_a = float(np.max(np.linalg.norm(get("gate|pool", a_q) - a_old, axis=1) / np.linalg.norm(a_old, axis=1)))
    a_obs_old = np.asarray(z["a_obs"], dtype=np.float64)[0]
    rel_obs = float(np.linalg.norm(get("gate|obs", a_q)[0] - a_obs_old) / np.linalg.norm(a_obs_old))
    print(f"[gate] frozen pool[:{N_GATE}] max rel diff a {rel_a:.1e}; observer {rel_obs:.1e}", flush=True)
    if max(rel_a, rel_obs) > 1e-6:
        raise SystemExit("[gate] FAILED: tree sum does not reproduce the frozen truth labels")

    # ---------------------------------------------------------------- tensors
    out = dict(nh=nh, nhv=nhv, obs_phi=phi_o, obs_pos=pos_o, obs_frames=frames, z_line=Z_LINE, z_sph=Z_SPH,
               ring_R=RING_R, ring_phi=ring_phi, ring_z=np.asarray(RING_Z), a_frame=a_frame,
               cat_name=np.asarray(cat["name"]), cat_l=np.asarray(cat["l_deg"]), cat_b=np.asarray(cat["b_deg"]),
               cat_d=d, cat_sigma_d=np.asarray(cat["sigma_d_kpc"]), cat_sigma=np.asarray(cat["sigma_mmsyr"]),
               cat_alos=np.asarray(cat["a_los_mmsyr"]), cat_channel=np.asarray(cat["channel"]))
    for name in layout:
        if name.startswith("gate"):
            continue
        out[f"x|{name}"] = get(name, x_q)
        out[f"a|{name}"] = get(name, a_q)
        out[f"u|{name}"] = get(name, phi_q)
    summ = {"units": "T in (km/s/kpc)^2, host Cartesian axes (x toward GC from the Sun; L_z > 0); rho Msun/pc^3",
            "gates": dict(tree_rel_a=rel_a, tree_rel_obs=rel_obs, sun_sphere_rho_rel=worst_rho), "sun": {},
            "obs": {}, "vline": {}}
    four_pi_G = 4 * np.pi * G_KPC * MYR2_TO_KMSKPC2 * 1e9   # (km/s/kpc)^2 per Msun/pc^3
    for R in R_SUN:
        Tm = sphere_tensor(out[f"a|sun|R{R:g}"], nh, R)
        out[f"T|sun|R{R:g}"] = Tm
        Ts = 0.5 * (Tm + Tm.T)
        summ["sun"][f"R{R:g}"] = dict(
            T=np.round(Ts, 1).tolist(), asym_rel=float(np.linalg.norm(Tm - Tm.T) / np.linalg.norm(Tm)),
            rho_gauss=float(-np.trace(Tm) / four_pi_G), rho_particles=float(rho[f"sun|R{R:g}"]["total"][0, 0]),
            rho_particles_shot=float(rho[f"sun|R{R:g}"]["total"][0, 1]))
        print(f"  sun R={R:4.2f}: Txx {Ts[0,0]:8.1f} Tyy {Ts[1,1]:8.1f} Tzz {Ts[2,2]:8.1f} Txy {Ts[0,1]:7.1f} "
              f"Txz {Ts[0,2]:7.1f} Tyz {Ts[1,2]:7.1f} | rho gauss {summ['sun'][f'R{R:g}']['rho_gauss']:.5f} "
              f"particles {summ['sun'][f'R{R:g}']['rho_particles']:.5f}", flush=True)
    for R in R_OBS:
        Tm = sphere_tensor(out[f"a|obs|R{R:g}"], nh, R)                      # (16, 3, 3)
        out[f"T|obs|R{R:g}"] = Tm
        if not np.allclose(Tm[0], out[f"T|sun|R{R:g}"], rtol=0, atol=1e-9):
            raise SystemExit(f"[gate] FAILED: observer 0 sphere R={R} != Sun sphere")
        Tloc = np.einsum("oai,oij,obj->oab", frames, 0.5 * (Tm + np.swapaxes(Tm, 1, 2)), frames)
        out[f"Tloc|obs|R{R:g}"] = Tloc
        off = np.stack([Tloc[:, 0, 1], Tloc[:, 0, 2], Tloc[:, 1, 2]], -1)
        summ["obs"][f"R{R:g}"] = dict(
            Tloc_median=np.round(np.median(Tloc, 0), 1).tolist(),
            offdiag_abs_median=np.round(np.median(np.abs(off), 0), 1).tolist(),
            offdiag_abs_max=np.round(np.max(np.abs(off), 0), 1).tolist(),
            rho_gauss=np.round(-np.trace(Tm, axis1=1, axis2=2) / four_pi_G, 5).tolist(),
            rho_particles=np.round(rho[f"obs|R{R:g}"]["total"][:, 0], 5).tolist())
        print(f"  obs R={R:3.1f}: median |Txy,Txz,Tyz| (local MW-like frame) = "
              f"{summ['obs'][f'R{R:g}']['offdiag_abs_median']}, max = {summ['obs'][f'R{R:g}']['offdiag_abs_max']}",
              flush=True)
    for R in R_VSPH:
        Tm = sphere_tensor(out[f"a|vline|R{R:g}"], nhv, R)
        out[f"T|vline|R{R:g}"] = Tm
        summ["vline"][f"R{R:g}"] = {f"z={zc:+.1f}": dict(Tzz=round(float(Tm[i, 2, 2]), 1),
                                                         Txz=round(float(0.5 * (Tm[i, 0, 2] + Tm[i, 2, 0])), 1),
                                                         rho_gauss=round(float(-np.trace(Tm[i]) / four_pi_G), 5))
                                    for i, zc in enumerate(Z_SPH)}
    az = out["a|vline|pts"][:, 2]
    i0 = np.flatnonzero(np.diff(np.sign(az)) != 0)
    z_mid = [float(Z_LINE[i] - az[i] * (Z_LINE[i + 1] - Z_LINE[i]) / (az[i + 1] - az[i])) for i in i0]
    summ["vline"]["a_z=0 at z"] = z_mid
    print(f"  force midplane (a_z = 0) on the Sun's vertical line at z = {z_mid}", flush=True)
    for k, v in rho.items():
        for g, arr in v.items():
            out[f"rho|{k}|{g}"] = arr
    out["meta"] = json.dumps(dict(
        created=time.strftime("%Y-%m-%d %H:%M"), particles=str(args.particles), truth=str(args.truth),
        theta=theta, a_frame_kpcmyr2=a_frame.tolist(), pytreegrav=importlib.metadata.version("pytreegrav"),
        layout={k: [int(s), int(e), list(sh)] for k, (s, e, sh) in layout.items()},
        units="x kpc; a kpc/Myr^2 (frame-corrected); u kpc^2/Myr^2; T (km/s/kpc)^2 host axes unless 'Tloc'; "
              "rho Msun/pc^3 (mean, shot_std, N)",
        frames="obs_frames[k] rows = (x_hat toward GC, y_hat along rotation, z_hat = x cross y = -z_host)"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.rename(args.out)
    json.dump(summ, open(args.out.with_name("truth_summary.json"), "w"), indent=1)
    print(f"[done] wrote {args.out} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

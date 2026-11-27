#!/usr/bin/env python
"""Density along three lines of sight from the Galactic centre, post hoc (no retraining):
the Sun-GC line (0 deg) and the midplane lines rotated by +-7 and +-14 deg about the GC
(closest approach to the Sun 8.1 sin 7 = 0.99 kpc and 8.1 sin 14 = 1.96 kpc: the latter roughly
tangent to the 2-kpc bubble).
Spheres of 0.5 kpc centred at R = 4.1..12.1 kpc (step 0.5) on each line, as build_inputs.py.

1. Truth (CPU): build_inputs.sphere_masses on the FIRE particles (mass / volume, compound-
   Poisson shot noise). Gate: the 0-deg line reproduces truth_extra.npz's sph_rho|*.
   -> inputs/truth_lines.npz  (skipped if present)
2. Models (GPU): every saved params pickle (PARAMS_DIR, 100 models each) -> Gauss flux
   through the 1024-point Fibonacci surface of every sphere (train_clean's recipe, mean a.n).
   Gate: the 0-deg line reproduces the shard's flux_line. NFW alone (output layer zeroed)
   the same way, gated against results/nfw_alone.npz.
   -> results/lines/n{n:04d}_c{c0:03d}-{c1:03d}.npz, results/lines/nfw_alone.npz
      (outputs already computed for LOS_DEG are skipped, older ones replaced; nothing is written
      for a shard that fails its gate)

Angle convention: centre = R (cos phi, sin phi, 0) with phi = 180 deg + angle, i.e. the Sun
(x = -8.1, phi = 180 deg) is on the 0-deg line and +14 deg is counter-clockwise seen from +z.
Run by slurm/lines.sbatch from the galactoPINNs repo root.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

import build_inputs as BI                                   # also puts fire_sims/ on sys.path
import train_clean as TC                                    # model context; fire_sims_v2 on sys.path

HERE = TC.HERE
LOS_DEG = (0.0, 7.0, -7.0, 14.0, -14.0)   # index 0 must stay the Sun-GC line (the gates)
TRUTH_OUT = HERE / "inputs" / "truth_lines.npz"
OUTDIR = HERE / "results" / "lines"
TOL_TRUTH = 1e-10          # same recipe and particles: identical up to summation order
TOL_RHO = 1e-5             # Msun/pc^3: re-evaluated vs stored 0-deg line (float32, ~0.03% of rho_sun)


def centres():
    """(n_los, n_sph, 3) sphere centres [kpc]; the 0-deg line is truth_extra's exactly."""
    phi = np.pi + np.deg2rad(np.asarray(LOS_DEG))[:, None]
    cen = np.stack([BI.SPH_R * np.cos(phi), BI.SPH_R * np.sin(phi), 0.0 * phi + 0.0 * BI.SPH_R], -1)
    ref = np.load(TC.DEFAULTS["extra"])["sph_centres"]
    assert np.allclose(cen[0], ref, atol=1e-12), "0-deg line != truth_extra's Sun-GC line"
    cen[0] = ref
    return cen


def current(path: Path) -> bool:
    """An output exists and was computed for LOS_DEG (otherwise it is recomputed and replaced)."""
    return path.exists() and np.array_equal(np.load(path)["los_deg"], LOS_DEG)


def truth_stage(particles: Path, out: Path):
    if out.exists() and np.array_equal(np.load(out)["los_deg"], LOS_DEG):
        print(f"[truth] {out.name} exists for these lines, skipping", flush=True)
        return
    t0 = time.time()
    tab = np.load(particles)
    pmeta = json.loads(str(tab["meta"]))
    offsets, i0 = {}, 0
    for c in BI.COMPONENTS:
        offsets[c] = (i0, i0 + int(pmeta["counts"][c]))
        i0 += int(pmeta["counts"][c])
    assert tuple(tab["star_offset"]) == offsets["star"], "unexpected particle block order"
    pos, mass = tab["pos"], tab["mass"]
    print(f"[truth] {pos.shape[0]:,} particles ({time.time() - t0:.0f} s)", flush=True)
    cen = centres()
    sph = [BI.sphere_masses(pos, mass, offsets, c, BI.SPH_RAD) for c in cen]
    ze = np.load(TC.DEFAULTS["extra"])
    worst = max(float(np.max(np.abs(sph[0][c] - ze[f"sph_rho|{c}"]) / np.maximum(np.abs(ze[f"sph_rho|{c}"]), 1e-30)))
                for c in BI.GROUPS)
    print(f"[gate] truth: 0-deg line vs truth_extra.npz max rel diff {worst:.1e} (tol {TOL_TRUTH:g})", flush=True)
    if worst > TOL_TRUTH:
        raise SystemExit("[gate] FAILED: the 0-deg line does not reproduce truth_extra.npz")
    for d, s in zip(LOS_DEG, sph):
        print(f"  {d:+5.1f} deg  total " + " ".join(f"{v:.4f}" for v in s["total"][:, 0]), flush=True)
        print(f"  {'':10s} dark  " + " ".join(f"{v:.4f}" for v in s["dark"][:, 0]), flush=True)
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M"), particles=str(particles), los_deg=LOS_DEG,
                gate_rel=worst, units="rho Msun/pc^3 (mean, shot_std, N)")
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, los_deg=np.asarray(LOS_DEG), sph_R=BI.SPH_R, sph_centres=cen,
                        sph_radius=BI.SPH_RAD,
                        **{f"sph_rho|{c}": np.stack([s[c] for s in sph]) for c in BI.GROUPS},
                        meta=np.asarray(json.dumps(meta)))
    tmp.rename(out)
    print(f"[truth] wrote {out} ({time.time() - t0:.0f} s)", flush=True)


CLEAN_VARIANTS = (("", "state", "flux_line"),)


def model_stage(params_dir: Path, outdir: Path, batch: int, shards_dir: Path = HERE / "results" / "shards",
                variants=CLEAN_VARIANTS, nfw: bool = True):
    """variants: (name, params-pickle key, shard key of the stored 0-deg flux) per stored model of a member;
    output key flux[_name]. The clean run has one; aa_realistic_noise/eval_lines_noisy.py passes 'chi' and
    'end' (each gated against its own shard flux_line_<name>)."""
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from datasets import HALO_RS
    from loo_vs_chi import NFW_M, fibonacci_sphere
    from run_arch_bfe_vmap import make_model_bfe

    jax.config.update("jax_default_matmul_precision", "highest")            # = training
    dev = jax.devices()[0]
    kind = str(getattr(dev, "device_kind", dev))
    print(f"jax {jax.__version__} backend {jax.default_backend()} device {kind}", flush=True)
    paths = {k: v for k, v in TC.DEFAULTS.items() if k != "pool"}
    cfg, _, _, graphdef, rest, geo = TC.setup(paths)
    cen = centres()
    n_los, n_sph = cen.shape[:2]
    nl = fibonacci_sphere(TC.N_SPH_LINE)
    surf = (cen[:, :, None, :] + BI.SPH_RAD * nl[None, None]).reshape(-1, 3)
    surf_x = cfg["x_transformer"].transform(jnp.asarray(surf))
    n0 = geo["line_surf_x"].shape[0]
    assert np.allclose(np.asarray(surf_x[:n0]), np.asarray(geo["line_surf_x"]), rtol=0, atol=1e-6), \
        "0-deg surface points != train_clean's"
    nrm = jnp.asarray(nl)
    to_rho = float(geo["flux_to_rho_line"])

    def flux_one(p):
        a = nnx.merge(graphdef, p, rest)(surf_x)["acceleration"].reshape(n_los, n_sph, -1, 3)
        return jnp.mean(jnp.sum(a * nrm, -1), -1)                            # (n_los, n_sph)

    @jax.jit
    def flux(P):
        return jax.lax.map(flux_one, P, batch_size=min(batch, jax.tree.leaves(P)[0].shape[0]))

    def write(dest, fs, refs, **extra):
        """fs, refs: {output key: (B, n_los, n_sph) fluxes, (B, n_sph) stored 0-deg fluxes}; all gated."""
        d_rho = max(float(np.max(np.abs(fs[k][:, 0] - refs[k])) * abs(to_rho)) for k in fs)
        if d_rho > TOL_RHO:
            raise SystemExit(f"[gate] FAILED {dest.stem}: 0-deg line max |drho| {d_rho:.2e} Msun/pc^3")
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **fs, flux_to_rho=to_rho, los_deg=np.asarray(LOS_DEG), sph_R=BI.SPH_R,
                            gate_max_drho=d_rho, device=kind, **extra)
        tmp.rename(dest)
        return d_rho

    outdir.mkdir(parents=True, exist_ok=True)
    dest = outdir / "nfw_alone.npz"
    if nfw and not current(dest):            # train_clean --nfw-alone's model, verbatim
        p0 = nnx.split(make_model_bfe("IV", cfg, 0, None, NFW_M, HALO_RS), nnx.Param, ...)[1]
        is_out = lambda path: "output_layer" in jax.tree_util.keystr(path)   # noqa: E731
        assert sum(is_out(pth) for pth, _ in jax.tree_util.tree_flatten_with_path(p0)[0]) == 2
        p0 = jax.tree_util.tree_map_with_path(lambda path, v: jnp.zeros_like(v) if is_out(path) else v, p0)
        f = np.asarray(flux(jax.tree.map(lambda v: v[None], p0)), dtype=np.float64)
        ref = np.load(HERE / "results" / "nfw_alone.npz")["flux_line"].astype(np.float64)
        d = write(dest, dict(flux=f), dict(flux=ref))
        print(f"[gate] nfw_alone: 0-deg max |drho| {d:.1e} Msun/pc^3 -> rho at R=8.1 per line "
              + " ".join(f"{v:.5f}" for v in f[0, :, 8] * to_rho), flush=True)

    files = sorted(params_dir.glob("n*_c*.pkl"))
    print(f"[models] {len(files)} params pickles in {params_dir}", flush=True)
    worst, t0 = 0.0, time.time()
    for pk in files:
        dest = outdir / f"{pk.stem}.npz"
        if current(dest):
            continue
        with open(pk, "rb") as fh:
            d = pickle.load(fh)
        shard = np.load(shards_dir / f"{pk.stem}.npz")
        assert np.array_equal(shard["seeds"], d["seeds"]) and int(shard["n"]) == d["n"], pk.stem
        t1 = time.time()
        key = lambda v: f"flux_{v}" if v else "flux"                                     # noqa: E731
        fs = {key(v): np.asarray(flux(jax.tree.map(jnp.asarray, d[pkey])), dtype=np.float64)  # (B, n_los, n_sph)
              for v, pkey, _ in variants}
        refs = {key(v): shard[skey].astype(np.float64) for v, _, skey in variants}
        dr = write(dest, fs, refs, n=d["n"], seeds=d["seeds"], params=str(pk))
        worst = max(worst, dr)
        med = np.median(fs[key(variants[0][0])][:, :, 8], 0) * to_rho
        print(f"{pk.stem}: B={len(d["seeds"])} {time.time() - t1:.1f} s | gate 0-deg max |drho| {dr:.1e} | "
              f"median rho(R=8.1) per line " + " ".join(f"{v:.4f}" for v in med), flush=True)
    print(f"[done] models: worst 0-deg |drho| {worst:.1e} Msun/pc^3 (tol {TOL_RHO:g}), "
          f"{time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", default="all", choices=["truth", "models", "all"])
    ap.add_argument("--particles", type=Path, default=BI.M12I / "particles.npz")
    ap.add_argument("--params-dir", type=Path, default=TC.PARAMS_DIR)
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    ap.add_argument("--batch", type=int, default=8, help="models per lax.map batch (52k points each)")
    args = ap.parse_args()
    if args.stage in ("truth", "all"):
        truth_stage(args.particles, TRUTH_OUT)
    if args.stage in ("models", "all"):
        model_stage(args.params_dir, args.outdir, args.batch)


if __name__ == "__main__":
    main()

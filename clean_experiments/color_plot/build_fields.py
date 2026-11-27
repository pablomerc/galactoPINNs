#!/usr/bin/env python
"""Vector fields for the optical-flow color test (color_plot/flow_colors.ipynb): FIRE m12i truth and the
realistic-noise chi-stop models on three Sun-centred planes, post hoc (no retraining).

1. truth (CPU, ~10 GB): pytreegrav tree summation over all 147 M particles with the frozen recipe of
   fire_sims/05_field_visualizations.ipynb and clean_data/build_inputs.py (theta = 0.5, quadrupoles, spline
   softening = 2.8 x Plummer eps, a -> a - a_frame, Phi -> Phi + a_frame.x - u0) on NG^2 grids over +-LIM kpc
   (nb05's window at 2x its resolution). Gate: re-summing the first 256 frozen pool points and the observer
   reproduces truth_old1gyr.npz to 1e-6.
   -> cache/truth_planes.npz  (skipped if present)
2. models (CPU JAX, seconds): for each --n, the chi-stop network whose 2-kpc Sun-sphere density is the median
   of all 1000 (aa_realistic_noise/field_maps.py's pick), a and Phi on the same points, physical units.
   Gate: the rebuilt network reproduces its shard's Sun-sphere fluxes (field_maps' tolerance).
   -> cache/model_planes_n{n:04d}.npz
Run by fields.sbatch from the galactoPINNs repo root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                      # clean_experiments/color_plot
CE = HERE.parent
V2 = CE / "fire_sims_v2"
RN = V2 / "aa_realistic_noise"
CLEAN = V2 / "clean_data"
sys.path.insert(0, str(RN))
import field_maps as FM                                     # noqa: E402  (pick rule, params dir, plane axes)

M12I = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_multisim/m12i")
TRUTH = V2 / "loo_inputs" / "truth_old1gyr.npz"
CACHE = HERE / "cache"
OBSERVER = FM.OBSERVER                                      # (-8.1, 0, 0) kpc
LIM, NG = 6.0, 240                                          # +-6 kpc, 0.05 kpc pixels
PLANES = FM.PLANES                                          # xy disk, xz meridional, yz transverse
N_GATE = 256
TOL_A = 1e-6
CHUNK = 16384


def plane_points(name):
    """(NG, NG, 3) physical points of a Sun-centred plane, (b, a) pixel order as nb05 / field_maps."""
    g = np.linspace(-LIM, LIM, NG)
    A, B = np.meshgrid(g, g, indexing="xy")
    ia, ib, _ = FM.AXES[name]
    pts = np.zeros((NG, NG, 3))
    pts[..., ia], pts[..., ib] = A, B
    return pts + OBSERVER


def all_points():
    return np.stack([plane_points(p) for p in PLANES]).reshape(-1, 3)


def unpack(v, payload, key):
    """Split the stacked plane block of v into payload[f'{key}|{plane}'] of shape (NG, NG, ...)."""
    for i, p in enumerate(PLANES):
        payload[f"{key}|{p}"] = v[i * NG * NG:(i + 1) * NG * NG].reshape(NG, NG, *v.shape[1:])


def save(out: Path, payload: dict, meta: dict):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload, meta=np.asarray(json.dumps(meta)))
    tmp.rename(out)
    print(f"wrote {out}", flush=True)


# ---------------------------------------------------------------------------
# 1. truth
# ---------------------------------------------------------------------------

def truth_stage(particles: Path, out: Path):
    if out.exists():
        print(f"[truth] {out.name} exists, skipping", flush=True)
        return
    sys.path.insert(0, str(CE / "fire_sims"))
    import fire_truth as ft                                 # noqa: E402
    t0 = time.time()
    z = np.load(TRUTH)
    mt = json.loads(str(z["meta"]))
    fr = mt["checks"]["frame"]
    a_frame = np.asarray(fr["a_frame_kpcmyr2"], dtype=np.float64)
    theta = float(mt["theta"])

    tab = np.load(particles)
    pos, mass = tab["pos"].astype(np.float64), tab["mass"].astype(np.float64)
    soft = (tab["eps"] * ft.SPLINE_PER_PLUMMER).astype(np.float64)
    print(f"[load] {pos.shape[0]:,} particles ({time.time() - t0:.0f} s)", flush=True)

    x_pl = all_points()
    x_gate = np.asarray(z["x_pool"], dtype=np.float64)[:N_GATE]
    x_q = np.vstack([x_pl, x_gate, OBSERVER[None, :]])
    print(f"[truth] {x_q.shape[0]:,} query points (theta={theta})...", flush=True)
    t1 = time.time()
    a_q, phi_q = ft.tree_fields(x_q, pos, mass, soft, theta, quadrupole=True)
    print(f"[truth] tree done in {time.time() - t1:.0f} s", flush=True)
    a_q = a_q - a_frame[None, :]
    phi_q = phi_q + x_q @ a_frame - fr["u0_kpc2myr2"]

    n_pl = x_pl.shape[0]
    a_old = np.asarray(z["a_pool"])[:N_GATE]
    rel_a = float(np.max(np.linalg.norm(a_q[n_pl:n_pl + N_GATE] - a_old, axis=1)
                         / np.linalg.norm(a_old, axis=1)))
    a_obs_old = np.asarray(z["a_obs"], dtype=np.float64).reshape(-1)
    rel_obs = float(np.linalg.norm(a_q[-1] - a_obs_old) / np.linalg.norm(a_obs_old))
    u_old = np.asarray(z["u_pool"], dtype=np.float64).reshape(-1)[:N_GATE]
    rel_u = float(np.max(np.abs(phi_q[n_pl:n_pl + N_GATE] - u_old)) / np.max(np.abs(u_old)))
    print(f"[gate] truth: pool[:{N_GATE}] max rel diff a {rel_a:.1e}, observer {rel_obs:.1e} "
          f"(tol {TOL_A:g}); Phi vs u_pool {rel_u:.1e} (info)", flush=True)
    if max(rel_a, rel_obs) > TOL_A:
        raise SystemExit("[gate] FAILED: tree sum does not reproduce the frozen truth labels")

    payload = {}
    unpack(a_q[:n_pl], payload, "a")
    unpack(phi_q[:n_pl], payload, "phi")
    payload["a_sun"], payload["phi_sun"] = a_q[-1], phi_q[-1]
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M"), particles=str(particles), truth=str(TRUTH),
                LIM=LIM, NG=NG, theta=theta, a_frame_kpcmyr2=a_frame.tolist(),
                gates=dict(rel_a=rel_a, rel_obs=rel_obs, rel_u_info=rel_u),
                units="a kpc/Myr^2, phi kpc^2/Myr^2 (frame/gauge-corrected); (b, a) pixel order, Sun-centred")
    save(out, payload, meta)
    print(f"[truth] total {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------
# 2. models
# ---------------------------------------------------------------------------

def model_stage(ns):
    import jax
    import jax.numpy as jnp
    from flax import nnx

    sys.path.insert(0, str(CLEAN))
    import train_clean as TC                                # noqa: E402  (model context)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()   # noqa: E731
    assert sha(CLEAN / "train_clean.py") == sha(RN / "train_clean_645d0c99.py"), \
        "clean_data/train_clean.py differs from the vendored copy the realistic-noise run was trained with"
    jax.config.update("jax_default_matmul_precision", "highest")            # = training
    print(f"jax {jax.__version__} backend {jax.default_backend()}", flush=True)
    paths = {k: v for k, v in TC.DEFAULTS.items() if k != "pool"}
    cfg, _, _, graphdef, rest, geo = TC.setup(paths)
    x_tf, a_tf, u_tf = cfg["x_transformer"], cfg["a_transformer"], cfg["u_transformer"]
    f2r = [float(v) for v in geo["flux_to_rho_sun"]]
    j2 = list(TC.SUN_R).index(FM.R_PAPER)

    @jax.jit
    def fields(p, xs):
        out = nnx.merge(graphdef, p, rest)(xs)
        return out["acceleration"], out["potential"].reshape(-1)

    @jax.jit
    def flux_sun(p):
        a = nnx.merge(graphdef, p, rest)(geo["sun_surf_x"])["acceleration"].reshape(len(TC.SUN_R), -1, 3)
        return jnp.mean(jnp.sum(a * geo["sun_n"][None], -1), -1)

    x_s = x_tf.transform(jnp.asarray(np.vstack([all_points(), OBSERVER[None, :]])))
    for n in ns:
        out = CACHE / f"model_planes_n{n:04d}.npz"
        if out.exists():
            print(f"[models] {out.name} exists, skipping", flush=True)
            continue
        t0 = time.time()
        stem, i_pick, n_models, rho_all = FM.pick_model(RN / "results" / "shards", f2r[j2], n)
        shard = np.load(RN / "results" / "shards" / f"{stem}.npz")
        seeds = shard["seeds"]
        cat = int(seeds[i_pick, 0])
        print(f"[pick] n={n}: {stem} model {i_pick} (catalog {cat}, member {seeds[i_pick, 1]}): rho(2 kpc) "
              f"{rho_all[n_models // 2]:.5f} = median of {n_models}; crossed={bool(shard['crossed'][i_pick])}, "
              f"e_chi={int(shard['e_chi'][i_pick])}", flush=True)
        with open(FM.PARAMS_DIR / f"{stem}.pkl", "rb") as fh:
            d = pickle.load(fh)
        assert np.array_equal(d["seeds"], seeds) and int(d["n"]) == n, stem
        p = jax.tree.map(lambda v: jnp.asarray(np.asarray(v)[i_pick]), d["state_chi"])

        fl = np.asarray(flux_sun(p), dtype=np.float64)
        d_flux = float(np.max(np.abs(fl - shard["flux_sun_chi"][i_pick]) * np.abs(f2r)))
        print(f"[gate] n={n}: flux_sun max |drho| {d_flux:.1e} Msun/pc^3 (tol {FM.TOL_RHO:g})", flush=True)
        if d_flux > FM.TOL_RHO:
            raise SystemExit("[gate] FAILED: the rebuilt model does not reproduce its shard")

        a_out, u_out = [], []
        for s in range(0, x_s.shape[0], CHUNK):
            blk = x_s[s:s + CHUNK]
            pad = CHUNK - blk.shape[0]
            if pad:
                blk = jnp.concatenate([blk, jnp.repeat(blk[-1:], pad, axis=0)])
            a_b, u_b = fields(p, blk)
            a_out.append(np.asarray(a_b)[:CHUNK - pad])
            u_out.append(np.asarray(u_b)[:CHUNK - pad])
        a_q = np.asarray(a_tf.inverse_transform(jnp.asarray(np.concatenate(a_out))), dtype=np.float64)
        phi_q = np.asarray(u_tf.inverse_transform(jnp.asarray(np.concatenate(u_out))), dtype=np.float64)

        payload = {}
        unpack(a_q[:-1], payload, "a")
        unpack(phi_q[:-1], payload, "phi")
        payload["a_sun"], payload["phi_sun"] = a_q[-1], phi_q[-1]
        j_cat = int(np.flatnonzero(shard["catalogs"] == cat)[0])
        payload["x_cat"] = shard["x_cat"][j_cat]                         # this catalog's n tracers [kpc]
        meta = dict(created=time.strftime("%Y-%m-%d %H:%M"), shard=stem, model=int(i_pick), catalog=cat,
                    member=int(seeds[i_pick, 1]), n=n, variant="chi", crossed=bool(shard["crossed"][i_pick]),
                    e_chi=int(shard["e_chi"][i_pick]), rule=f"median 2-kpc density over {n_models} chi-stop models",
                    gate_flux=d_flux, LIM=LIM, NG=NG,
                    units="a kpc/Myr^2, phi kpc^2/Myr^2 (model gauge); (b, a) pixel order, Sun-centred")
        save(out, payload, meta)
        print(f"[models] n={n}: {x_s.shape[0]:,} points ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--particles", type=Path, default=M12I / "particles.npz")
    ap.add_argument("--n", type=int, nargs="+", default=[50, 2000])
    ap.add_argument("--stage", choices=("all", "truth", "models"), default="all")
    args = ap.parse_args()
    if args.stage in ("all", "truth"):
        truth_stage(args.particles, CACHE / "truth_planes.npz")
    if args.stage in ("all", "models"):
        model_stage(args.n)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()

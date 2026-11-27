#!/usr/bin/env python
"""Stage 1B: sphere-averaged tidal tensors + Oort-constant ingredients for every already-trained m12i PINN (no training).

Models: clean_data (state, epoch 2500), aa_realistic_noise (state_chi = chi-stop snapshot, state_end = epoch 2500),
clean_data params_long (10k epochs, chunk 0), and the NFW-alone reference (network output layer zeroed).
Each params pickle stacks 100 models (10 catalogs x 10 members). The model template is rebuilt exactly as
clean_data/train_clean.setup() (residual context; NFW baseline fixed).

Per model, at the EXACT query points of tensor/stage1/truth/truth_tensor.npz (so truth and models share the estimator):
  sun_M   (5, 3, 3)   <a_i n_j> on the Sun spheres R = 0.25, 0.5, 1, 2, 4   -> <T>_R = (3/R) M / a_fac
  H0      (3, 3)      point Hessian of the scaled potential at x_sun        -> T_point = -H * x_fac / a_fac
  Hv      (41, 3, 3)  point Hessians along the Sun's vertical line
  av      (41, 3)     accelerations along the vertical line (force midplane)
  vM      (2, 7, 3, 3) <a_i n_j> on the vertical-line spheres (R = 0.25, 0.5; 1024 pts)
  ringR   (2, 11, 3)  a_R on the fine rings (z = 0, -0.25; R = 7.6..8.6): full-ring mean, Sun wedge
                      (|phi - pi| < 10 deg) mean, and the Sun line (mean of the two azimuths bracketing pi)
  a_sun   (3,)        model acceleration at x_sun (for the observer-referenced field)
All stored in SCALED model units (float32) with x_fac, a_fac; tensor/stage1/analyze.py converts.
Gates per params file: (3/R) trace at R = 2 reproduces the shard's stored flux_sun[:, 1] (max |diff| <= 1e-5 x median |flux|);
the Hessian equals minus the Jacobian of the acceleration output on model 0 (rel <= 1e-4).

Usage: model_sweep.py --n 2000 [--variants clean,chi,end,long] [--chunks 0-9] [--nfw]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
V2 = REPO / "clean_experiments/fire_sims_v2"
sys.path.insert(0, str(V2 / "clean_data"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from flax import nnx  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
import train_clean as TC  # noqa: E402  (puts fire_sims_v2 + clean_experiments on sys.path)

GS = Path("/orcd/data/mki_aryeh/001/pablomer")
PKL = {"clean": GS / "galactopinns_clean_data/params", "long": GS / "galactopinns_clean_data/params_long",
       "chi": GS / "galactopinns_realistic_noise/params", "end": GS / "galactopinns_realistic_noise/params"}
SHARD = {"clean": V2 / "clean_data/results/shards", "long": None,
         "chi": V2 / "aa_realistic_noise/results/shards", "end": V2 / "aa_realistic_noise/results/shards"}
STATE_KEY = {"clean": "state", "long": "state", "chi": "state_chi", "end": "state_end"}
# Stage 2 sigma arm (tensor/stage2/train_sigma.py): chi05/end05 = sigma x 0.5 (n = 50..3000), chi1x/end1x = sigma x 1
# re-run (n = 3000 only; n <= 2000 at sigma x 1 is the original aa_realistic_noise = chi/end)
GT = GS / "galactopinns_tensor"
for tag, sc in (("05", "0.5"), ("1x", "1.0")):
    for b in ("chi", "end"):
        PKL[b + tag] = GT / f"params_s{sc}"
        SHARD[b + tag] = GT / f"results_s{sc}" / "shards"
        STATE_KEY[b + tag] = f"state_{b}"
BASE = {v: (v[:3] if v[:3] in ("chi", "end") else v) for v in PKL}
R_SUN = [0.25, 0.5, 1.0, 2.0, 4.0]
OUT = HERE / "sweep"


def load_geometry(truth_path):
    z = np.load(truth_path)
    g = dict(sun=[z[f"x|sun|R{R:g}"] for R in R_SUN], nh=z["nh"], nhv=z["nhv"], vline=z["x|vline|pts"],
             vsph=[z["x|vline|R0.25"], z["x|vline|R0.5"]], rings=[z["x|rings|z0"], z["x|rings|z-0.25"]],
             ring_phi=z["ring_phi"], ring_R=z["ring_R"])
    return g


def build(geom, cfg, x_obs, graphdef, rest):
    xt = cfg["x_transformer"].transform
    sun_x = jnp.asarray(np.concatenate(geom["sun"]))                         # (5*2048, 3) phys
    sun_s = xt(sun_x)
    nh = jnp.asarray(geom["nh"])
    nhv = jnp.asarray(geom["nhv"])
    v_s = xt(jnp.asarray(geom["vline"]))
    vs_s = xt(jnp.asarray(np.concatenate([a.reshape(-1, 3) for a in geom["vsph"]])))
    ring_x = np.stack(geom["rings"])                                         # (2, 11, 360, 3)
    rg_s = xt(jnp.asarray(ring_x.reshape(-1, 3)))
    rhat = ring_x[..., :2] / np.linalg.norm(ring_x[..., :2], axis=-1, keepdims=True)
    rhat = jnp.asarray(rhat)
    dphi = np.abs(np.angle(np.exp(1j * (geom["ring_phi"] - np.pi))))
    wedge = jnp.asarray((dphi < np.radians(10.0)).astype(np.float64))
    line = jnp.asarray((dphi < np.radians(0.6)).astype(np.float64))        # the two azimuths 179.5, 180.5
    x0 = x_obs[0]
    nS, nV = len(R_SUN), len(geom["vsph"])
    nzc = geom["vsph"][0].shape[0]

    def one(p):
        m = nnx.merge(graphdef, p, rest)
        acc = lambda x: m(x)["acceleration"]                                # noqa: E731
        pot = lambda x: m(x, mode="potential")["potential"].squeeze()      # noqa: E731
        a_sun_sph = acc(sun_s).reshape(nS, -1, 3)
        sun_M = jnp.einsum("rki,kj->rij", a_sun_sph, nh) / nh.shape[0]
        H0 = jax.hessian(pot)(x0)
        Hv = jax.vmap(jax.hessian(pot))(v_s)
        av = acc(v_s)
        a_vs = acc(vs_s).reshape(nV, nzc, -1, 3)
        vM = jnp.einsum("rcki,kj->rcij", a_vs, nhv) / nhv.shape[0]
        a_r = acc(rg_s).reshape(ring_x.shape)
        aR = jnp.sum(a_r[..., :2] * rhat, -1)                               # (2, 11, 360)
        ringR = jnp.stack([aR.mean(-1), (aR * wedge).sum(-1) / wedge.sum(), (aR * line).sum(-1) / line.sum()], -1)
        a_sun = acc(x0[None])[0]
        return dict(sun_M=sun_M, H0=H0, Hv=Hv, av=av, vM=vM, ringR=ringR, a_sun=a_sun)

    return jax.jit(lambda P: jax.lax.map(one, P, batch_size=10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--variants", default="clean,chi,end")
    ap.add_argument("--chunks", default="0-9")
    ap.add_argument("--nfw", action="store_true", help="also evaluate the NFW-alone reference (once)")
    ap.add_argument("--truth", type=Path, default=HERE / "truth/truth_tensor.npz")
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    cfg, x_obs, a_obs, graphdef, rest, geo = TC.setup(TC.DEFAULTS)
    x_fac, a_fac = float(geo["x_fac"]), float(geo["a_fac"])
    geom = load_geometry(args.truth)
    f_all = build(geom, cfg, x_obs, graphdef, rest)
    print(f"[setup] {time.time() - t0:.1f}s  x_fac={x_fac:.7g} a_fac={a_fac:.7g}  devices={jax.devices()}", flush=True)
    c0, c1 = (int(v) for v in args.chunks.split("-"))
    i_R2 = R_SUN.index(2.0)
    meta = dict(x_fac=x_fac, a_fac=a_fac, x_obs=np.asarray(x_obs[0]).tolist(), a_obs=np.asarray(a_obs[0]).tolist(),
                R_sun=R_SUN, truth=str(args.truth))

    def run_one(P):
        t1 = time.time()
        res = jax.tree.map(lambda v: np.asarray(v, dtype=np.float32), f_all(P))
        jax.block_until_ready(res)
        return res, time.time() - t1

    if args.nfw:
        P = pickle.load(open(PKL["clean"] / f"n{args.n:04d}_c000-009.pkl", "rb"))["state"]
        P = jax.tree.map(lambda v: v[:1], P)
        P = jax.tree_util.tree_map_with_path(
            lambda path, v: jnp.zeros_like(v) if "output_layer" in jax.tree_util.keystr(path) else v, P)
        res, dt = run_one(P)
        np.savez_compressed(OUT / "nfw_alone.npz", meta=json.dumps(meta), **res)
        print(f"[nfw] NFW-alone reference written ({dt:.1f}s)", flush=True)

    for var in args.variants.split(","):
        chunks = [(0, 9)] if var == "long" else [(c, c + 9) for c in range(c0 * 10, c1 * 10 + 1, 10)]
        for (a, b) in chunks:
            tag = f"n{args.n:04d}_c{a:03d}-{b:03d}"
            out = OUT / f"{var}_{tag}.npz"
            if out.exists():
                print(f"[skip] {out.name}", flush=True)
                continue
            pk = PKL[var] / f"{tag}.pkl"
            if not pk.exists():
                print(f"[miss] {pk}", flush=True)
                continue
            d = pickle.load(open(pk, "rb"))
            P = d[STATE_KEY[var]]
            res, dt = run_one(P)
            # gate 1: flux at R = 2 vs the stored shard value (same 2048 Fibonacci points)
            gate = dict()
            if SHARD[var] is not None:
                sh = np.load(SHARD[var] / f"{tag}.npz")
                fkey = "flux_sun" if var == "clean" else f"flux_sun_{BASE[var]}"
                flux_ref = sh[fkey][:, 1].astype(np.float64)
                flux = np.trace(res["sun_M"][:, i_R2].astype(np.float64), axis1=1, axis2=2)
                # scaled by the shard's typical |flux|: overfit epoch-2500 models can have flux ~ 0, where a pure
                # relative gate fails on float32 noise (GPU-trained shard vs CPU recompute, |diff| ~ 1e-7)
                gate["flux_rel"] = float(np.max(np.abs(flux - flux_ref)) / np.median(np.abs(flux_ref)))
                assert np.array_equal(sh["seeds"], d["seeds"]), "seed order mismatch shard vs params"
            # gate 2: Hessian == -Jacobian(acceleration) on model 0
            p0 = jax.tree.map(lambda v: v[0], P)
            m0 = nnx.merge(graphdef, p0, rest)
            J = jax.jacfwd(lambda x: m0(x[None])["acceleration"][0])(x_obs[0])
            H = jax.hessian(lambda x: m0(x, mode="potential")["potential"].squeeze())(x_obs[0])
            gate["hess_jac_rel"] = float(jnp.linalg.norm(H + J) / jnp.linalg.norm(H))
            ok = gate.get("flux_rel", 0.0) <= 1e-5 and gate["hess_jac_rel"] <= 1e-4
            print(f"[{'ok' if ok else 'FAIL'}] {var} {tag}: {dt:.1f}s  gates {gate}", flush=True)
            if not ok:
                raise SystemExit(f"[gate] FAILED for {var} {tag}: {gate}")
            np.savez_compressed(out, meta=json.dumps({**meta, "variant": var, "gates": gate}), seeds=d["seeds"],
                                **res, **({"e_chi": d["e_chi"], "crossed": d["crossed"]} if BASE[var] == "chi" else {}))
    print(f"[done] n={args.n} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

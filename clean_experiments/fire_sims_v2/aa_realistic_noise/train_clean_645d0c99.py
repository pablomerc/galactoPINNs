#!/usr/bin/env python
"""Clean-data recovery vs n: B = catalogs x members PINN IV models trained in one vmap.

Model, loss and optimizer are loo_vs_chi.py's FULL trainer (= val_split_check.py
--baseline nfw --mode LOS+Sun+rho): PINN IV on the fixed MW-tuned NFW, Sun-relative
LOS L1 + exact Sun anchor (lambda 1) + rho >= 0 hinge on 512 collocation points
(lambda 1), full-batch Adam 1e-3, matmul precision 'highest'. Clean data: mock
catalog family 's0' (sigma = 0, exact particle-truth labels), uniform weights, no
chi-stop: a fixed budget of --epochs, last epoch kept.

Design (PLAN.md):
  catalog c   trial pool c of inputs/pool_count_t100.npz, positions draw_trial(pool, c, n, 's0')
  member k    init nnx.Rngs(10000 + 10c + k), collocation PRNGKey(20000 + 10c + k)
              (the same (c, k) seeds at every n, so curves across n are paired)
Every --seg epochs: acc_b2, gacc_b2, flux_b2, sun_off per model (loo_vs_chi recipes).
At the end, per model, the raw linear predictions every metric is built from:
bubble accelerations, a(x_sun), Gauss fluxes through the R = 0.5/2/4 kpc Sun spheres
and the 0.5-kpc spheres on the Sun-GC line, ring-mean a_R (rotation curve), and the
midplane Laplacian. Ensembles are formed offline (common.py) by averaging these.

One shard per (n, chunk of --chunk-size catalogs):
  results/shards/n{n:04d}_c{c0:03d}-{c1:03d}.npz   (atomic write; existing ones are skipped)
  PARAMS_DIR/n{n:04d}_c{c0:03d}-{c1:03d}.pkl       (final params, stacked over members)

Modes:
  (default)     train --n-list x --chunks
  --gate        the same, plus the equivalence gate of member (c0, 0) against an
                un-vmapped loo_vs_chi.make_full_fn run and the timing/memory report
  --nfw-alone   the NFW baseline alone (network output 0) -> results/nfw_alone.npz
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
from flax import nnx

import galax.potential as gp

HERE = Path(__file__).resolve().parent                      # clean_data/
V2 = HERE.parent                                            # fire_sims_v2/
sys.path.insert(0, str(V2))
sys.path.insert(0, str(V2.parent))                          # clean_experiments/ (mock_catalog)

from galactoPINNs.train import los_residual                 # noqa: E402

from datasets import HALO_RS, OBSERVER, sample_colloc_scaled  # noqa: E402
from loo_vs_chi import (FOUR_PI_G, N_EVAL, N_SPHERE, NFW_M, TO_MSUN_PC3,  # noqa: E402
                        eval_geometry, fibonacci_sphere, make_full_fn, sha256)
from mock_catalog.draw import draw_trial, load_pool         # noqa: E402
from run_arch_bfe_vmap import arch_cfg_bfe, build_contexts_bfe, make_model_bfe  # noqa: E402
from run_noise_vmap import stack_states, take_member        # noqa: E402

INPUTS = V2 / "loo_inputs"
DEFAULTS = dict(
    truth=INPUTS / "truth_old1gyr.npz", bubbles=INPUTS / "bubbles_r2.npz",
    grids=INPUTS / "midplane_rho_xy.npz", pool=HERE / "inputs" / "pool_count_t100.npz",
    extra=HERE / "inputs" / "truth_extra.npz")
PARAMS_DIR = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_data/params")
FAMILY = "s0"                       # noiseless
SUN_R = (0.5, 2.0, 4.0)             # Gauss-law spheres around the Sun [kpc]
N_SPH_LINE = 1024                   # Fibonacci points per 0.5-kpc line sphere
HIST_COLS = ("loss", "acc_b2", "gacc_b2", "flux_b2", "sun_off")
SEED_INIT, SEED_COLLOC = 10000, 20000
N_SECTORS = 36                      # azimuthal sectors of the ring a_R output (10 deg each)


# ---------------------------------------------------------------------------
# context and evaluation geometry
# ---------------------------------------------------------------------------

def setup(paths):
    """loo_vs_chi.main's model context, verbatim, plus the clean-data geometry."""
    nfw = gp.NFWPotential(m=NFW_M, r_s=HALO_RS, units="galactic")
    ctxs, _ = build_contexts_bfe(str(paths["truth"]), 4096, nfw)
    c = ctxs["residual"]
    cfg = arch_cfg_bfe("IV", c["cfg"], nfw)
    template = make_model_bfe("IV", cfg, 0, None, NFW_M, HALO_RS)
    graphdef, _, rest = nnx.split(template, nnx.Param, ...)
    geo = eval_geometry(cfg, paths["bubbles"], paths["grids"])
    geo.update(extra_geometry(cfg, paths["extra"]))
    ev4, ev15 = c["val_scaled"]["sun4"], c["val_scaled"]["sun15"]
    geo["x_ev"] = jnp.concatenate([ev4[0][:N_EVAL], ev15[0][:N_EVAL]])
    geo["a_ev"] = jnp.concatenate([ev4[1][:N_EVAL], ev15[1][:N_EVAL]])
    return cfg, c["x_obs"], c["a_obs"], graphdef, rest, geo


def extra_geometry(cfg, extra_path):
    """Final-eval point set: [bubble | Sun spheres | line spheres | rings], scaled."""
    x_tf, a_tf = cfg["x_transformer"], cfg["a_transformer"]
    zt = np.load(extra_path)
    nh = fibonacci_sphere(N_SPHERE)
    sun_surf = np.concatenate([OBSERVER + R * nh for R in SUN_R])
    nl = fibonacci_sphere(N_SPH_LINE)
    cen, rad = zt["sph_centres"], float(zt["sph_radius"])
    line_surf = (cen[:, None, :] + rad * nl[None]).reshape(-1, 3)
    ring_x = np.asarray(zt["ring_x"])                         # (n_R, n_phi, 3)
    ring_rhat = ring_x / np.linalg.norm(ring_x, axis=-1, keepdims=True)
    x_fac = float(x_tf.transform(jnp.ones((1, 3)))[0, 0])
    a_fac = float(a_tf.transform(jnp.ones((1, 3)))[0, 0])
    return dict(
        sun_surf_x=x_tf.transform(jnp.asarray(sun_surf)), sun_n=jnp.asarray(nh),
        line_surf_x=x_tf.transform(jnp.asarray(line_surf)), line_n=jnp.asarray(nl),
        ring_x=x_tf.transform(jnp.asarray(ring_x.reshape(-1, 3))),
        ring_rhat=jnp.asarray(ring_rhat), n_line=cen.shape[0], ring_shape=ring_x.shape[:2],
        x_fac=x_fac, a_fac=a_fac,
        flux_to_rho_sun=[-3.0 / (FOUR_PI_G * R) / a_fac * TO_MSUN_PC3 for R in SUN_R],
        flux_to_rho_line=-3.0 / (FOUR_PI_G * rad) / a_fac * TO_MSUN_PC3)


# ---------------------------------------------------------------------------
# batched trainer and evaluators
# ---------------------------------------------------------------------------

def make_trainer(graphdef, rest, tx, seg, lam_anchor=1.0, lam_rho=1.0):
    """B independent models, one vmap: loo_vs_chi.make_full_fn's loss with w = 1."""

    def loss_fn(p, x, a, nv, colloc, x_obs, a_obs):
        m = nnx.merge(graphdef, p, rest)
        r = los_residual(m, x, a - a_obs, nv, x_obs=x_obs)
        ar = (m(x_obs)["acceleration"] - a_obs).reshape(-1)
        anch = jnp.abs(ar)
        loss = ((jnp.sum(jnp.abs(r)) + lam_anchor * jnp.sum(anch))
                / (x.shape[0] + anch.size))
        lap = m.compute_laplacian(colloc)
        return loss + lam_rho * jnp.mean(jax.nn.relu(-lap))

    vg = jax.vmap(jax.value_and_grad(loss_fn), in_axes=(0, 0, 0, 0, 0, None, None))

    @jax.jit
    def train_seg(P, O, X, A, NV, C, x_obs, a_obs):
        def step(carry, _):
            p, o = carry
            loss, grads = vg(p, X, A, NV, C, x_obs, a_obs)
            updates, o = tx.update(grads, o, p)     # Adam is elementwise: members independent
            return (optax.apply_updates(p, updates), o), loss
        (P, O), L = jax.lax.scan(step, (P, O), None, length=seg)
        return P, O, L                              # L: (seg, B), loss before each update

    return train_seg


def make_evals(graphdef, rest, geo, x_obs, a_obs, batch):
    """Per-model metric blocks, lax.map'ed over the stacked params in batches."""
    bub_x, bub_a = geo["bub_x"], geo["bub_a"]
    surf_x, surf_n = geo["surf_x"], geo["surf_n"]
    n_b, n_s = bub_x.shape[0], geo["sun_surf_x"].shape[0]
    n_l = geo["line_surf_x"].shape[0]
    all_x = jnp.concatenate([bub_x, geo["sun_surf_x"], geo["line_surf_x"], geo["ring_x"]])
    nR, nphi = geo["ring_shape"]

    def scalars_one(p):                 # loo_vs_chi.make_full_fn's recipes, verbatim
        m = nnx.merge(graphdef, p, rest)
        a_b = m(bub_x)["acceleration"]
        a_s = m(x_obs)["acceleration"]
        nb = jnp.linalg.norm(bub_a, axis=1)
        acc_b2 = jnp.mean(jnp.linalg.norm(a_b - bub_a, axis=1) / nb)
        gacc_b2 = jnp.mean(jnp.linalg.norm((a_b - a_s) - (bub_a - a_obs), axis=1) / nb)
        flux = jnp.mean(jnp.sum(m(surf_x)["acceleration"] * surf_n, axis=1))
        return jnp.stack([acc_b2, gacc_b2, flux, jnp.linalg.norm(a_s - a_obs)])

    def final_one(p):
        m = nnx.merge(graphdef, p, rest)
        a = m(all_x)["acceleration"]
        a_bub = a[:n_b]
        a_sun_s = a[n_b:n_b + n_s].reshape(len(SUN_R), -1, 3)
        a_line = a[n_b + n_s:n_b + n_s + n_l].reshape(geo["n_line"], -1, 3)
        a_ring = a[n_b + n_s + n_l:].reshape(nR, nphi, 3)
        return dict(
            bub_a=a_bub, a_sun=m(x_obs)["acceleration"][0],
            flux_sun=jnp.mean(jnp.sum(a_sun_s * geo["sun_n"][None], -1), -1),
            flux_line=jnp.mean(jnp.sum(a_line * geo["line_n"][None], -1), -1),
            ring_aR=jnp.mean(jnp.sum(a_ring * geo["ring_rhat"], -1), -1),
            # a_R in N_SECTORS equal azimuthal sectors (sector j: phi in [j, j+1) x 360/N deg),
            # so the Sun-azimuth (local) rotation curve can be separated from the ring mean
            ring_aR_sec=jnp.mean(jnp.sum(a_ring * geo["ring_rhat"], -1)
                                 .reshape(nR, N_SECTORS, nphi // N_SECTORS), -1),
            lap_pix=m.compute_laplacian(geo["pix_x"]))

    def n_models(P):
        return jax.tree.leaves(P)[0].shape[0]

    @jax.jit
    def scalars(P):
        return jax.lax.map(scalars_one, P, batch_size=min(batch, n_models(P)))

    @jax.jit
    def final(P):         # ~39k points per model: smaller batches
        return jax.lax.map(final_one, P, batch_size=min(max(1, batch // 4), n_models(P)))

    return scalars, final


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def chunk_data(pool, cats, n, members, cfg, n_colloc):
    """Stacked per-model inputs: catalog c's s0 draw, member k's init and colloc."""
    x_tf, a_tf = cfg["x_transformer"], cfg["a_transformer"]
    P, X, A, NV, C, seeds, xs, idxs = [], [], [], [], [], [], [], []
    for c in cats:
        d = draw_trial(pool, c, n, FAMILY)
        assert np.all(d["sigma"] == 0.0)
        x_n = x_tf.transform(jnp.asarray(d["x"]))
        a_n = a_tf.transform(jnp.asarray(d["a"]))
        nv = jnp.asarray(d["n_hat"])
        xs.append(d["x"].astype(np.float32))
        idxs.append(d["idx"])
        for k in range(members):
            si, sc = SEED_INIT + 10 * c + k, SEED_COLLOC + 10 * c + k
            P.append(nnx.split(make_model_bfe("IV", cfg, si, None, NFW_M, HALO_RS),
                               nnx.Param, ...)[1])
            C.append(sample_colloc_scaled(jr.PRNGKey(sc), n_colloc, 0.5, 25.0, x_tf))
            X.append(x_n), A.append(a_n), NV.append(nv), seeds.append((c, k, si, sc))
    return dict(P=stack_states(P), X=jnp.stack(X), A=jnp.stack(A), NV=jnp.stack(NV),
                C=jnp.stack(C), seeds=np.asarray(seeds), x_cat=np.stack(xs),
                pool_idx=np.stack(idxs))


def train_chunk(train_seg, scalars, final, tx, data, epochs, seg, x_obs, a_obs, keep_loss=False):
    P = data["P"]
    O = tx.init(P)
    hist, losses = [], []
    for _ in range(epochs // seg):
        P, O, L = train_seg(P, O, data["X"], data["A"], data["NV"], data["C"], x_obs, a_obs)
        s = np.asarray(scalars(P))                                   # (B, 4)
        hist.append(np.concatenate([np.asarray(L[-1])[:, None], s], 1))
        if keep_loss:
            losses.append(np.asarray(L))
    out = jax.tree.map(np.asarray, final(P))
    jax.block_until_ready(P)
    return P, np.stack(hist), out, (np.concatenate(losses) if keep_loss else None)


# ---------------------------------------------------------------------------
# gate: member (c0, 0) vs an un-vmapped loo_vs_chi.make_full_fn run
# ---------------------------------------------------------------------------

def gate(graphdef, rest, tx, geo, x_obs, a_obs, data, hist, losses, final_fn, epochs, seg):
    n = data["X"].shape[1]
    full_fn = make_full_fn(graphdef, rest, tx, epochs, 4, 1.0, 1.0)
    p0 = take_member(data["P"], 0)
    t0 = time.time()
    ref, _, p_end, _, _ = full_fn(
        p0, data["X"][0], data["A"][0], data["NV"][0], jnp.ones(n), jnp.ones(n), x_obs, a_obs,
        data["C"][0], geo["x_ev"], geo["a_ev"], geo["bub_x"], geo["bub_a"], geo["surf_x"],
        geo["surf_n"], geo["pix_x"], geo["pix_rho_t"], geo["pix_ok"], geo["lap_to_rho"],
        jnp.zeros(4, dtype=jnp.int32))
    ref = np.asarray(ref)
    t_ref = time.time() - t0
    from loo_vs_chi import FULL_COLS
    col = {k: FULL_COLS.index(k) for k in FULL_COLS}
    rel = lambda a, b: float(abs(a - b) / max(abs(b), 1e-30))     # noqa: E731
    rep = dict(n=n, epochs=epochs, seconds_ref_single=t_ref, checks=[])

    def check(name, got, want, tol, scale=None):
        r = rel(got, want) if scale is None else float(abs(got - want) / scale)
        rep["checks"].append(dict(name=name, got=float(got), want=float(want), rel=r, tol=tol,
                                  ok=bool(tol is None or r <= tol)))

    for e in (0, 10, 100):                                          # (a) training ops
        check(f"loss@{e}", losses[e, 0], ref[e, col["loss"]], 1e-4)
    # sun_off = |a(x_sun) - a_sun| is a small difference of near-equal vectors (|a_sun| is ~34x
    # sun_off at n = 50), so its relative error amplifies rounding: compare it relative to |a_sun|
    a_sun_norm = float(np.linalg.norm(np.asarray(a_obs)))
    for j, e in enumerate((seg - 1, 2 * seg - 1)):                  # (b1) periodic metrics
        for k in HIST_COLS[1:]:
            check(f"{k}@{e}" + (" (diff/|a_sun|)" if k == "sun_off" else ""),
                  hist[j, 0, 1 + HIST_COLS[1:].index(k)], ref[e, col[k]], 1e-4,
                  scale=a_sun_norm if k == "sun_off" else None)
    # (b2) the final-eval code on the reference's own end params must give its metrics
    fo = jax.tree.map(np.asarray, final_fn(jax.tree.map(lambda v: v[None], p_end)))
    bub_a, a_obs_np = np.asarray(geo["bub_a"]), np.asarray(a_obs)
    nb = np.linalg.norm(bub_a, axis=1)
    g_end = np.mean(np.linalg.norm((fo["bub_a"][0] - fo["a_sun"][0]) - (bub_a - a_obs_np), axis=1) / nb)
    check("final_eval gacc_b2 (ref params)", g_end, ref[-1, col["gacc_b2"]], 1e-4)
    check("final_eval flux_b2 (ref params)", fo["flux_sun"][0, SUN_R.index(2.0)],
          ref[-1, col["flux_b2"]], 1e-4)
    rho_p = fo["lap_pix"][0] * geo["lap_to_rho"]
    ok = np.asarray(geo["pix_ok"]) & (rho_p > 0)
    dex = np.median(np.abs(np.log10(rho_p[ok] / np.asarray(geo["pix_rho_t"])[ok])))
    check("final_eval dex_b2 (ref params)", dex, ref[-1, col["dex_b2"]], 1e-3)
    # informational: late epochs drift apart (float summation order; AGENT_loo_vs_chi.md)
    check(f"gacc_b2@{epochs - 1} (vmapped vs single, info)", hist[-1, 0, 2],
          ref[-1, col["gacc_b2"]], None)
    rep["ok"] = all(c["ok"] for c in rep["checks"])
    return rep


# ---------------------------------------------------------------------------

def parse_list(spec):
    out = []
    for part in str(spec).split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def shard_name(n, c0, c1):
    return f"n{n:04d}_c{c0:03d}-{c1:03d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=Path, default=v)
    ap.add_argument("--n-list", default="50")
    ap.add_argument("--chunks", default="0", help="chunk indices, e.g. 0-4 or 0,7")
    ap.add_argument("--chunk-size", type=int, default=10, help="catalogs per shard")
    ap.add_argument("--members", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--seg", type=int, default=50, help="epochs between metric snapshots")
    ap.add_argument("--n-colloc", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=25, help="models per eval batch")
    ap.add_argument("--outdir", type=Path, default=HERE / "results")
    ap.add_argument("--params-dir", type=Path, default=PARAMS_DIR)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--nfw-alone", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--matmul-precision", default="highest", choices=["highest", "high", "default"])
    args = ap.parse_args()
    assert args.members <= 10 and args.epochs % args.seg == 0

    jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    dev = jax.devices()[0]
    kind = str(getattr(dev, "device_kind", dev))
    print(f"jax {jax.__version__} backend {jax.default_backend()} device {kind}", flush=True)
    paths = {k: getattr(args, k) for k in DEFAULTS}
    hashes = {k: sha256(v)[:16] for k, v in paths.items() if not (args.nfw_alone and k == "pool")}
    for k, h in hashes.items():
        print(f"input {k:8s} sha256 {h}  {paths[k]}", flush=True)

    cfg, x_obs, a_obs, graphdef, rest, geo = setup(paths)
    tx = optax.adam(1e-3)
    train_seg = make_trainer(graphdef, rest, tx, args.seg)
    scalars, final = make_evals(graphdef, rest, geo, x_obs, a_obs, args.eval_batch)
    conv = dict(x_fac=geo["x_fac"], a_fac=geo["a_fac"], lap_to_rho=geo["lap_to_rho"],
                flux_to_rho_sun=geo["flux_to_rho_sun"], flux_to_rho_line=geo["flux_to_rho_line"],
                sun_r=SUN_R, n_sph_line=N_SPH_LINE, n_sphere=N_SPHERE)
    (args.outdir / "shards").mkdir(parents=True, exist_ok=True)

    if args.nfw_alone:
        p0 = nnx.split(make_model_bfe("IV", cfg, 0, None, NFW_M, HALO_RS), nnx.Param, ...)[1]
        is_out = lambda path: "output_layer" in jax.tree_util.keystr(path)   # noqa: E731
        n_out = sum(is_out(pth) for pth, _ in jax.tree_util.tree_flatten_with_path(p0)[0])
        assert n_out == 2, f"expected the output layer's kernel + bias, found {n_out} leaves"
        p0 = jax.tree_util.tree_map_with_path(
            lambda path, v: jnp.zeros_like(v) if is_out(path) else v, p0)
        P = jax.tree.map(lambda v: v[None], p0)
        out = jax.tree.map(np.asarray, final(P))
        s = np.asarray(scalars(P))[0]
        dest = args.outdir / "nfw_alone.npz"
        np.savez_compressed(dest, **{k: v for k, v in out.items()}, scalars=s,
                            scalar_cols=np.array(HIST_COLS[1:]),
                            config=json.dumps(dict(conv, inputs=hashes, device=kind), default=str))
        rho = s[2] * geo["flux_to_rho_sun"][SUN_R.index(2.0)]
        print(f"NFW alone: acc_b2 {s[0]:.4f} gacc_b2 {s[1]:.4f} rho_tot(2 kpc) {rho:.5f} "
              f"Msun/pc^3 -> wrote {dest}", flush=True)
        return

    pool = load_pool(args.pool)
    n_pools = int(pool["meta"]["n_trials"])
    args.params_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for n in parse_list(args.n_list):
        for ch in parse_list(args.chunks):
            c0, c1 = ch * args.chunk_size, (ch + 1) * args.chunk_size - 1
            if c1 >= n_pools:
                raise SystemExit(f"chunk {ch} needs trial pools up to {c1}; pool has {n_pools}")
            name = shard_name(n, c0, c1)
            dest = args.outdir / "shards" / f"{name}.npz"
            if dest.exists() and not args.overwrite and not args.gate:
                print(f"{name}: exists, skipping", flush=True)
                continue
            t0 = time.time()
            data = chunk_data(pool, range(c0, c1 + 1), n, args.members, cfg, args.n_colloc)
            t_data = time.time() - t0
            t0 = time.time()
            P, hist, out, losses = train_chunk(train_seg, scalars, final, tx, data, args.epochs,
                                               args.seg, x_obs, a_obs, keep_loss=args.gate)
            t_train = time.time() - t0
            try:
                peak = dev.memory_stats().get("peak_bytes_in_use", -1) / 2**30
            except Exception:                                          # noqa: BLE001
                peak = -1.0
            B = data["X"].shape[0]
            g = hist[-1, :, 1 + HIST_COLS[1:].index("gacc_b2")]
            rho = hist[-1, :, 1 + HIST_COLS[1:].index("flux_b2")] * geo["flux_to_rho_sun"][1]
            print(f"{name}: B={B} data {t_data:.0f}s train+eval {t_train:.0f}s "
                  f"({1e3 * t_train / (B * args.epochs):.3f} ms/model-epoch) peak {peak:.1f} GiB | "
                  f"gacc_b2 median {np.median(g):.4f} | rho_tot(2) median {np.median(rho):.5f}",
                  flush=True)

            if args.gate:
                rep = gate(graphdef, rest, tx, geo, x_obs, a_obs, data, hist, losses, final,
                           args.epochs, args.seg)
                rep.update(name=name, device=kind, B=B, seconds_data=t_data,
                           seconds_train=t_train, peak_gib=peak,
                           ms_per_model_epoch=1e3 * t_train / (B * args.epochs))
                gdir = args.outdir / "gate"
                gdir.mkdir(parents=True, exist_ok=True)
                (gdir / f"gate_{name}.json").write_text(json.dumps(rep, indent=1))
                for c in rep["checks"]:
                    tag = "info" if c["tol"] is None else ("OK" if c["ok"] else "FAIL")
                    print(f"  [gate] {c['name']:40s} got {c['got']:.6g} want {c['want']:.6g} "
                          f"rel {c['rel']:.1e}  {tag}", flush=True)
                print(f"  [gate] {name}: {'PASS' if rep['ok'] else 'FAIL'}", flush=True)
                if not rep["ok"]:
                    raise SystemExit(f"[gate] FAILED for {name}; no shard written")

            pk = args.params_dir / f"{name}.pkl"
            with open(pk.with_suffix(".tmp"), "wb") as fh:
                pickle.dump(dict(state=jax.tree.map(np.asarray, P), seeds=data["seeds"], n=n,
                                 epochs=args.epochs), fh)
            pk.with_suffix(".tmp").rename(pk)
            config = dict(vars(args), inputs=hashes, jax=jax.__version__, device=kind,
                          family=FAMILY, nfw_m=NFW_M, halo_rs=HALO_RS, hist_cols=HIST_COLS,
                          seed_init=SEED_INIT, seed_colloc=SEED_COLLOC, params=str(pk), **conv)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp, n=n, catalogs=np.arange(c0, c1 + 1), members=args.members,
                seeds=data["seeds"], hist=hist.astype(np.float32),
                hist_epochs=np.arange(args.seg - 1, args.epochs, args.seg),
                hist_cols=np.array(HIST_COLS), x_cat=data["x_cat"], pool_idx=data["pool_idx"],
                seconds=t_train, device=kind,
                **{k: v.astype(np.float32) for k, v in out.items()},
                config=json.dumps(config, default=str))
            tmp.rename(dest)
    print(f"total {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()

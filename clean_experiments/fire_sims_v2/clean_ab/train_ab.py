#!/usr/bin/env python
"""clean_ab: the clean-data recovery run (clean_data/) with the NFW analytic baseline swapped.

Everything except the analytic baseline (AB) is the clean run's code, imported from the
byte-identical, sha-pinned copy train_clean_645d0c99.py (the code behind all 110 clean shards):
data (catalog c's s0 draw), seeds (init 10000+10c+k, colloc 20000+10c+k), loss (Sun-relative LOS
L1 + Sun anchor + rho >= 0 hinge), Adam 1e-3, 2500 epochs, the evaluation geometry and the metric
recipes. So model (arm, n, c, k) is the exact twin of clean model (n, c, k): same positions, labels,
init and collocation points; only phi_AB differs.

Fixed-AB arms (nfw, mw22, mw22m12i) run the clean trainer's own make_trainer / make_evals /
train_chunk with the AB's rest state closed over: the identical program to clean_data's, so the nfw
arm reproduces the clean shards bit for bit. The per-catalog arm (mw22fit) needs a per-model AB: the
model's non-Param state (`rest`, which holds the galax potential) is stacked over models and vmapped
with the params. A different program -> float32 rounding differs and Adam's sign-like early steps
amplify it, so per-model trajectories are not bit-identical to the closed-over version; the gate
checks the two agree over the first 2 Adam steps.

Arms (--arm; ab_family.py):
  nfw        the clean run's fixed NFW (5.4e11, 15.62) - equivalence gate only
  mw22       galax MilkyWayPotential2022 as published
  mw22m12i   MW2022 recipe applied to m12i (fit_ab.py --global: m12i RC + local K_z(z), r_s fixed)
  mw22fit    MW2022 family fit to each catalog's own n pulsars (fit_ab.py --n)
Scaling (--ustar):
  nfw   (default) the clean run's non-dimensionalization, u* = max|u_pool - u_NFW| = 0.0644:
        identical scaled data / NN output scale in every arm, so only phi_AB changes
  own   u* = max|u_pool - u_AB| (galactoPINNs.data.scale_data's rule) for a fixed-AB arm: the
        recipe-consistent scaling (mw22: 0.0057, 11x smaller) - scaling sensitivity pilot

Per shard, besides the clean keys: ab_params (n_cat, 7) and the baseline-alone outputs (network
output layer zeroed, one per catalog) under 'ab_' + the clean raw keys, plus ab_scalars.

  results/<tag>/shards/n{n:04d}_c{c0:03d}-{c1:03d}.npz, tag = arm (+ '_ownu')
  PARAMS_ROOT/<tag>/n..._c....pkl

Modes:
  (default)  train --n-list x --chunks
  --gate     + checks, written to results/<tag>/gate/gate_<shard>.json (non-zero exit on failure,
             no shard written):
             arm nfw: hist rows at epochs 49 / 99 / 2499 and the final raw outputs vs the clean
               shard of the same name; baseline alone vs clean_data/results/nfw_alone.npz
             any arm: stacked-rest model == a directly built model with that catalog's AB (bubble
               accelerations), baseline-alone gacc_b2 / rho(2 kpc) vs fit_ab.py's float64 values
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
import numpy as np
import optax
from flax import nnx

import galax.potential as gp

HERE = Path(__file__).resolve().parent                      # clean_ab/
V2 = HERE.parent                                            # fire_sims_v2/
for _p in (V2.parent, V2, HERE):                            # HERE ends up first on sys.path
    sys.path.insert(0, str(_p))

import train_clean_645d0c99 as CT                          # noqa: E402  (vendored clean trainer)
from ab_family import ARMS, arm_params, make_pot            # noqa: E402

from galactoPINNs.train import los_residual                 # noqa: E402

from datasets import HALO_RS                                # noqa: E402
from loo_vs_chi import NFW_M, eval_geometry, sha256         # noqa: E402
from mock_catalog.draw import load_pool                     # noqa: E402
from run_arch_bfe_vmap import arch_cfg_bfe, build_contexts_bfe, make_model_bfe  # noqa: E402
from run_noise_vmap import stack_states                     # noqa: E402

PARAMS_ROOT = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_ab/params")
CLEAN = V2 / "clean_data" / "results"
HIST_COLS = CT.HIST_COLS
SUN_R = CT.SUN_R


# ---------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------

def setup(paths, ustar_ab=None):
    """CT.setup (u* from the NFW); with ustar_ab, the same with u* = max|u_pool - u_ab|."""
    if ustar_ab is None:
        return CT.setup(paths) + (None,)
    z = np.load(paths["truth"])
    u_ab = np.asarray(jax.jit(lambda x: ustar_ab.potential(x, t=0.0))(jnp.asarray(z["x_pool"])))
    u_star = float(np.max(np.abs(np.asarray(z["u_pool"]) - u_ab)))
    nfw = gp.NFWPotential(m=NFW_M, r_s=HALO_RS, units="galactic")   # CT.setup, verbatim, + u* override
    ctxs, _ = build_contexts_bfe(str(paths["truth"]), 4096, nfw, u_star_res=u_star)
    c = ctxs["residual"]
    cfg = arch_cfg_bfe("IV", c["cfg"], nfw)
    template = make_model_bfe("IV", cfg, 0, None, NFW_M, HALO_RS)
    graphdef, _, rest = nnx.split(template, nnx.Param, ...)
    geo = eval_geometry(cfg, paths["bubbles"], paths["grids"])
    geo.update(CT.extra_geometry(cfg, paths["extra"]))
    ev4, ev15 = c["val_scaled"]["sun4"], c["val_scaled"]["sun15"]
    geo["x_ev"] = jnp.concatenate([ev4[0][:CT.N_EVAL], ev15[0][:CT.N_EVAL]])
    geo["a_ev"] = jnp.concatenate([ev4[1][:CT.N_EVAL], ev15[1][:CT.N_EVAL]])
    return cfg, c["x_obs"], c["a_obs"], graphdef, rest, geo, u_star


def ab_pot(arm, p):
    return gp.NFWPotential(m=NFW_M, r_s=HALO_RS, units="galactic") if arm == "nfw" else make_pot(p)


def split_with_ab(cfg, pot, seed=0):
    """(graphdef, params, rest) of the clean template with phi_AB = pot."""
    return nnx.split(make_model_bfe("IV", dict(cfg, ab_potential=pot), seed, None, NFW_M, HALO_RS),
                     nnx.Param, ...)


# ---------------------------------------------------------------------------
# CT.make_trainer / CT.make_evals with the rest state as a vmapped argument (otherwise verbatim)
# ---------------------------------------------------------------------------

def make_trainer(graphdef, tx, seg, lam_anchor=1.0, lam_rho=1.0):
    def loss_fn(p, r, x, a, nv, colloc, x_obs, a_obs):
        m = nnx.merge(graphdef, p, r)
        res = los_residual(m, x, a - a_obs, nv, x_obs=x_obs)
        ar = (m(x_obs)["acceleration"] - a_obs).reshape(-1)
        anch = jnp.abs(ar)
        loss = ((jnp.sum(jnp.abs(res)) + lam_anchor * jnp.sum(anch))
                / (x.shape[0] + anch.size))
        lap = m.compute_laplacian(colloc)
        return loss + lam_rho * jnp.mean(jax.nn.relu(-lap))

    vg = jax.vmap(jax.value_and_grad(loss_fn), in_axes=(0, 0, 0, 0, 0, 0, None, None))

    @jax.jit
    def train_seg(P, R, O, X, A, NV, C, x_obs, a_obs):
        def step(carry, _):
            p, o = carry
            loss, grads = vg(p, R, X, A, NV, C, x_obs, a_obs)
            updates, o = tx.update(grads, o, p)     # Adam is elementwise: members independent
            return (optax.apply_updates(p, updates), o), loss
        (P, O), L = jax.lax.scan(step, (P, O), None, length=seg)
        return P, O, L

    return train_seg


def make_evals(graphdef, geo, x_obs, a_obs, batch):
    bub_x, bub_a = geo["bub_x"], geo["bub_a"]
    surf_x, surf_n = geo["surf_x"], geo["surf_n"]
    n_b, n_s = bub_x.shape[0], geo["sun_surf_x"].shape[0]
    n_l = geo["line_surf_x"].shape[0]
    all_x = jnp.concatenate([bub_x, geo["sun_surf_x"], geo["line_surf_x"], geo["ring_x"]])
    nR, nphi = geo["ring_shape"]
    NS = CT.N_SECTORS

    def scalars_one(pr):
        m = nnx.merge(graphdef, *pr)
        a_b = m(bub_x)["acceleration"]
        a_s = m(x_obs)["acceleration"]
        nb = jnp.linalg.norm(bub_a, axis=1)
        acc_b2 = jnp.mean(jnp.linalg.norm(a_b - bub_a, axis=1) / nb)
        gacc_b2 = jnp.mean(jnp.linalg.norm((a_b - a_s) - (bub_a - a_obs), axis=1) / nb)
        flux = jnp.mean(jnp.sum(m(surf_x)["acceleration"] * surf_n, axis=1))
        return jnp.stack([acc_b2, gacc_b2, flux, jnp.linalg.norm(a_s - a_obs)])

    def final_one(pr):
        m = nnx.merge(graphdef, *pr)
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
            ring_aR_sec=jnp.mean(jnp.sum(a_ring * geo["ring_rhat"], -1)
                                 .reshape(nR, NS, nphi // NS), -1),
            lap_pix=m.compute_laplacian(geo["pix_x"]))

    def n_models(P):
        return jax.tree.leaves(P)[0].shape[0]

    @jax.jit
    def scalars(P, R):
        return jax.lax.map(scalars_one, (P, R), batch_size=min(batch, n_models(P)))

    @jax.jit
    def final(P, R):
        return jax.lax.map(final_one, (P, R), batch_size=min(max(1, batch // 4), n_models(P)))

    return scalars, final


def train_chunk(train_seg, scalars, final, tx, data, epochs, seg, x_obs, a_obs):
    P, R = data["P"], data["R"]
    O = tx.init(P)
    hist = []
    for _ in range(epochs // seg):
        P, O, L = train_seg(P, R, O, data["X"], data["A"], data["NV"], data["C"], x_obs, a_obs)
        s = np.asarray(scalars(P, R))                                # (B, 4)
        hist.append(np.concatenate([np.asarray(L[-1])[:, None], s], 1))
    out = jax.tree.map(np.asarray, final(P, R))
    jax.block_until_ready(P)
    return P, np.stack(hist), out


def zero_output(p):
    is_out = lambda path: "output_layer" in jax.tree_util.keystr(path)   # noqa: E731
    n_out = sum(is_out(pth) for pth, _ in jax.tree_util.tree_flatten_with_path(p)[0])
    assert n_out == 2, f"expected the output layer's kernel + bias, found {n_out} leaves"
    return jax.tree_util.tree_map_with_path(lambda path, v: jnp.zeros_like(v) if is_out(path) else v, p)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k, v in CT.DEFAULTS.items():
        ap.add_argument(f"--{k}", type=Path, default=v)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--ustar", default="nfw", choices=["nfw", "own"])
    ap.add_argument("--n-list", default="50")
    ap.add_argument("--chunks", default="0", help="chunk indices, e.g. 0-4 or 0,7")
    ap.add_argument("--chunk-size", type=int, default=10, help="catalogs per shard")
    ap.add_argument("--members", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--seg", type=int, default=50)
    ap.add_argument("--n-colloc", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=25)
    ap.add_argument("--outdir", type=Path, default=None, help="default results/<tag>")
    ap.add_argument("--params-dir", type=Path, default=None, help="default PARAMS_ROOT/<tag>")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--matmul-precision", default="highest", choices=["highest", "high", "default"])
    args = ap.parse_args()
    assert args.members <= 10 and args.epochs % args.seg == 0
    if args.ustar == "own" and args.arm in ("nfw", "mw22fit"):
        raise SystemExit("--ustar own needs a fixed non-NFW AB (mw22 or mw22m12i)")
    tag = args.arm + ("_ownu" if args.ustar == "own" else "")
    shared = args.arm != "mw22fit"           # one AB for all models -> the clean trainer verbatim
    outdir = args.outdir or HERE / "results" / tag
    params_dir = args.params_dir or PARAMS_ROOT / tag

    jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    dev = jax.devices()[0]
    kind = str(getattr(dev, "device_kind", dev))
    print(f"jax {jax.__version__} backend {jax.default_backend()} device {kind} | arm {args.arm} "
          f"ustar {args.ustar}", flush=True)
    paths = {k: getattr(args, k) for k in CT.DEFAULTS}
    hashes = {k: sha256(v)[:16] for k, v in paths.items()}
    ab_files = [HERE / "ab_family.py"] + ([HERE / "inputs/ab_global.json"] if args.arm == "mw22m12i" else [])
    hashes.update({f.name: sha256(f)[:16] for f in ab_files})
    for k, h in hashes.items():
        print(f"input {k:16s} sha256 {h}", flush=True)

    ustar_ab = ab_pot(args.arm, arm_params(args.arm, cats=[0])[0]) if args.ustar == "own" else None
    cfg, x_obs, a_obs, graphdef0, _, geo, u_star = setup(paths, ustar_ab)
    print(f"u* = {u_star if u_star is not None else 'clean (NFW)'}; a_fac {geo['a_fac']:.6g}", flush=True)
    tx = optax.adam(1e-3)
    conv = dict(x_fac=geo["x_fac"], a_fac=geo["a_fac"], lap_to_rho=geo["lap_to_rho"],
                flux_to_rho_sun=geo["flux_to_rho_sun"], flux_to_rho_line=geo["flux_to_rho_line"],
                sun_r=SUN_R, n_sph_line=CT.N_SPH_LINE, n_sphere=CT.N_SPHERE)
    (outdir / "shards").mkdir(parents=True, exist_ok=True)
    pool = load_pool(args.pool)
    n_pools = int(pool["meta"]["n_trials"])
    params_dir.mkdir(parents=True, exist_ok=True)
    fns = {}                                   # graphdef of this arm's AB class -> compiled fns
    t_start = time.time()
    for n in CT.parse_list(args.n_list):
        for ch in CT.parse_list(args.chunks):
            c0, c1 = ch * args.chunk_size, (ch + 1) * args.chunk_size - 1
            if c1 >= n_pools:
                raise SystemExit(f"chunk {ch} needs trial pools up to {c1}; pool has {n_pools}")
            name = CT.shard_name(n, c0, c1)
            dest = outdir / "shards" / f"{name}.npz"
            if dest.exists() and not args.overwrite and not args.gate:
                print(f"{name}: exists, skipping", flush=True)
                continue
            t0 = time.time()
            cats = list(range(c0, c1 + 1))
            abp = arm_params(args.arm, n=n, cats=cats)                      # (n_cat, 7) or None
            pots = [ab_pot(args.arm, None if abp is None else abp[i]) for i in range(len(cats))]
            splits = [split_with_ab(cfg, pot) for pot in pots]
            graphdef = splits[0][0]
            R_cat = [s[2] for s in splits]
            data = CT.chunk_data(pool, cats, n, args.members, cfg, args.n_colloc)   # the clean run's P, X, A, NV, C
            assert np.array_equal(data["seeds"][:, 0], np.repeat(cats, args.members))
            P0 = stack_states([zero_output(splits[i][1]) for i in range(len(cats))])  # baseline alone
            if shared:
                # one AB for every model: the clean run's own trainer / evaluators with the AB's rest
                # state closed over (the identical program to clean_data's, only phi_AB differs)
                if abp is not None:
                    assert np.all(abp == abp[0])
                if "shared" not in fns:
                    fns["shared"] = (CT.make_trainer(graphdef, R_cat[0], tx, args.seg),
                                     *CT.make_evals(graphdef, R_cat[0], geo, x_obs, a_obs, args.eval_batch))
                train_seg, scalars, final = fns["shared"]
                ab_s = np.asarray(scalars(P0))
                ab_out = jax.tree.map(np.asarray, final(P0))
                t_data = time.time() - t0
                t0 = time.time()
                P, hist, out, _ = CT.train_chunk(train_seg, scalars, final, tx, data, args.epochs,
                                                 args.seg, x_obs, a_obs)
            else:
                # per-catalog AB: the rest state stacked over models and vmapped with the params
                if "vmapped" not in fns:
                    fns.update(g=graphdef, vmapped=(make_trainer(graphdef, tx, args.seg),
                                                    *make_evals(graphdef, geo, x_obs, a_obs, args.eval_batch)))
                assert graphdef == fns["g"]
                train_seg, scalars, final = fns["vmapped"]
                data["R"] = stack_states([R_cat[i] for i in range(len(cats)) for _ in range(args.members)])
                Rc = stack_states(R_cat)
                ab_s = np.asarray(scalars(P0, Rc))
                ab_out = jax.tree.map(np.asarray, final(P0, Rc))
                t_data = time.time() - t0
                t0 = time.time()
                P, hist, out = train_chunk(train_seg, scalars, final, tx, data, args.epochs, args.seg,
                                           x_obs, a_obs)
            t_train = time.time() - t0
            try:
                peak = dev.memory_stats().get("peak_bytes_in_use", -1) / 2**30
            except Exception:                                                # noqa: BLE001
                peak = -1.0
            B = data["X"].shape[0]
            frho = geo["flux_to_rho_sun"][SUN_R.index(2.0)]
            g = hist[-1, :, 1 + HIST_COLS[1:].index("gacc_b2")]
            rho = hist[-1, :, 1 + HIST_COLS[1:].index("flux_b2")] * frho
            print(f"{name}: B={B} data {t_data:.0f}s train+eval {t_train:.0f}s "
                  f"({1e3 * t_train / (B * args.epochs):.3f} ms/model-epoch) peak {peak:.1f} GiB | "
                  f"gacc_b2 median {np.median(g):.4f} (AB alone {np.median(ab_s[:, 1]):.4f}) | "
                  f"rho_tot(2) median {np.median(rho):.5f} (AB alone {np.median(ab_s[:, 2] * frho):.5f})",
                  flush=True)

            if args.gate:
                rep = dict(name=name, arm=args.arm, ustar=args.ustar, device=kind, B=B, checks=[],
                           seconds_data=t_data, seconds_train=t_train, peak_gib=peak,
                           ms_per_model_epoch=1e3 * t_train / (B * args.epochs))

                def check(cname, got, want, tol):
                    r = float(np.max(np.abs(np.asarray(got) - np.asarray(want))
                                     / np.maximum(np.abs(np.asarray(want)), 1e-30)))
                    rep["checks"].append(dict(name=cname, rel=r, tol=tol, ok=bool(tol is None or r <= tol)))

                # the vmapped (per-model AB) trainer == the clean trainer with that catalog's AB closed
                # over, over 2 Adam steps (loss before each), first and last catalog of the chunk; run
                # for every arm so the vmapped code is also validated with the NFW and MW2022
                vm = make_trainer(graphdef, tx, 2)
                Rst = stack_states([R_cat[i] for i in range(len(cats)) for _ in range(args.members)])
                Pi = CT.chunk_data(pool, cats, n, args.members, cfg, args.n_colloc)["P"]    # fresh init
                _, _, Lv = vm(Pi, Rst, tx.init(Pi), data["X"], data["A"], data["NV"], data["C"], x_obs, a_obs)
                for i in (0, len(cats) - 1):
                    sl = slice(i * args.members, (i + 1) * args.members)
                    Ps = jax.tree.map(lambda v: v[sl], Pi)
                    _, _, Lc = CT.make_trainer(splits[i][0], R_cat[i], tx, 2)(
                        Ps, tx.init(Ps), data["X"][sl], data["A"][sl], data["NV"][sl], data["C"][sl], x_obs, a_obs)
                    check(f"vmapped-AB == clean trainer, cat {cats[i]}, loss@0", Lv[0, sl], Lc[0], 1e-5)
                    check(f"vmapped-AB == clean trainer, cat {cats[i]}, loss@1", Lv[1, sl], Lc[1], 1e-4)
                    m_dir = nnx.merge(splits[i][0], jax.tree.map(lambda v: v[0], Ps), R_cat[i])
                    m_stk = nnx.merge(graphdef, jax.tree.map(lambda v: v[0], Ps),
                                      jax.tree.map(lambda v: v[sl.start], Rst))
                    check(f"stacked-rest == direct model, cat {cats[i]}",
                          m_stk(geo["bub_x"][:256])["acceleration"], m_dir(geo["bub_x"][:256])["acceleration"], 1e-6)
                (outdir / "gate").mkdir(parents=True, exist_ok=True)
                np.savez(outdir / "gate" / f"diag_{name}.npz", hist=hist, ab_scalars=ab_s, seeds=data["seeds"])
                if args.arm == "nfw":
                    zc = np.load(CLEAN / "shards" / f"{name}.npz")
                    assert np.array_equal(zc["seeds"], data["seeds"]) and zc["hist"].shape == hist.shape
                    for e_row in (0, 1):
                        for j, col in enumerate(HIST_COLS):
                            check(f"hist {col}@{(e_row + 1) * args.seg - 1} vs clean shard",
                                  hist[e_row, :, j], zc["hist"][e_row, :, j], 1e-4)
                    for j, col in enumerate(HIST_COLS):     # late epochs: GPU float order (info)
                        check(f"hist {col}@{args.epochs - 1} vs clean shard (info)",
                              hist[-1, :, j], zc["hist"][-1, :, j], None)
                    for k in ("bub_a", "flux_sun", "ring_aR"):
                        check(f"final {k} vs clean shard (info)", out[k], zc[k], None)
                    zn = np.load(CLEAN / "nfw_alone.npz")
                    check("AB alone scalars vs clean nfw_alone.npz", ab_s[0], zn["scalars"], 1e-5)
                else:                                     # vs fit_ab.py (float64, numpy)
                    if args.arm == "mw22fit":
                        zf = np.load(HERE / "inputs/ab_fit" / f"n{n:04d}.npz")
                        want_g, want_r = zf["ab_gacc"][cats], zf["ab_rho_tot"][cats]
                    else:
                        gj = json.loads((HERE / "inputs/ab_global.json").read_text())["ab_alone"][args.arm]
                        want_g, want_r = np.full(len(cats), gj["gacc"]), np.full(len(cats), gj["rho_tot"])
                    rho_t = json.loads((V2 / "loo_inputs/density_truth_bubbles.json").read_text()
                                       )["R_grid"]["2.0"]["total"][0]
                    if args.ustar == "nfw":
                        check("AB alone gacc_b2 vs fit_ab.py", ab_s[:, 1], want_g, 2e-3)
                        check("AB alone rho_tot(2 kpc) error vs fit_ab.py (abs)",
                              1 + (ab_s[:, 2] * frho / rho_t - 1 - want_r), np.ones(len(cats)), 2e-3)
                    else:
                        check("AB alone gacc_b2 vs fit_ab.py (own u*)", ab_s[:, 1], want_g, 2e-3)
                rep["ok"] = all(c["ok"] for c in rep["checks"])
                gdir = outdir / "gate"
                gdir.mkdir(parents=True, exist_ok=True)
                (gdir / f"gate_{name}.json").write_text(json.dumps(rep, indent=1))
                for c in rep["checks"]:
                    tg = "info" if c["tol"] is None else ("OK" if c["ok"] else "FAIL")
                    print(f"  [gate] {c['name']:50s} rel {c['rel']:.1e}  {tg}", flush=True)
                print(f"  [gate] {tag} {name}: {'PASS' if rep['ok'] else 'FAIL'}", flush=True)
                if not rep["ok"]:
                    raise SystemExit(f"[gate] FAILED for {tag} {name}; no shard written")

            pk = params_dir / f"{name}.pkl"
            with open(pk.with_suffix(".tmp"), "wb") as fh:
                pickle.dump(dict(state=jax.tree.map(np.asarray, P), seeds=data["seeds"], n=n,
                                 epochs=args.epochs, arm=args.arm, ustar=args.ustar, ab_params=abp), fh)
            pk.with_suffix(".tmp").rename(pk)
            config = dict({k: v for k, v in vars(args).items()}, inputs=hashes, jax=jax.__version__,
                          device=kind, family=CT.FAMILY, nfw_m=NFW_M, halo_rs=HALO_RS, hist_cols=HIST_COLS,
                          seed_init=CT.SEED_INIT, seed_colloc=CT.SEED_COLLOC, params=str(pk), tag=tag,
                          u_star=u_star, **conv)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp, n=n, catalogs=np.arange(c0, c1 + 1), members=args.members,
                seeds=data["seeds"], hist=hist.astype(np.float32),
                hist_epochs=np.arange(args.seg - 1, args.epochs, args.seg),
                hist_cols=np.array(HIST_COLS), x_cat=data["x_cat"], pool_idx=data["pool_idx"],
                seconds=t_train, device=kind,
                ab_params=np.zeros((len(cats), 7)) if abp is None else abp, ab_scalars=ab_s,
                **{k: v.astype(np.float32) for k, v in out.items()},
                **{f"ab_{k}": v.astype(np.float32) for k, v in ab_out.items()},
                config=json.dumps(config, default=str))
            tmp.rename(dest)
    print(f"total {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()

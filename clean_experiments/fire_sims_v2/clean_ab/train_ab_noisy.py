#!/usr/bin/env python
"""clean_ab, noisy half: aa_realistic_noise's hetW + chi-stop run with the NFW analytic baseline swapped.

The noisy twin of train_ab.py. Everything except phi_AB is aa_realistic_noise/train_noisy.py, vendored
byte-identical as train_noisy_f5e5a4fc.py (sha16 f5e5a4fc6d44e387 = the code behind all 110 noisy
shards): the same noisy labels draw_trial(pool, c, n, 'het'), W weights, exact Sun anchor, rho >= 0
hinge, chi-stop latch ('chi' and 'end' models), seeds, metric schedule and evaluators. So model
(ab, n, c, k) is the exact twin of noisy model (n, c, k), and of clean_ab model (ab, n, c, k).

Baselines (--ab; ab_family.py):
  nfw, mw22, mw22m12i   one AB for every model: train_noisy's own make_trainer / make_pred /
                        train_chunk and the clean evaluators, with the AB's rest state closed over
                        (the identical program; ab nfw reproduces the noisy shards bit for bit)
  mw22fit               the MW2022 family fit to each catalog's own NOISY pulsars with train_noisy's
                        W weights (fit_ab.py --family het -> inputs/ab_fit_noisy/); per-model AB:
                        train_noisy's trainer / predictor with the rest state vmapped, bound per chunk
                        into train_noisy.train_chunk unchanged
Scaling: the noisy (= clean) run's NFW u*, so the noise scale fac and every scaled quantity are unchanged.

Shards: results/noisy_<ab>/shards/ in train_noisy's format (config 'arm' stays the loss arm 'W'; the
baseline is config 'ab'), plus ab_params, ab_scalars and ab_<raw key> (baseline alone, per catalog).
--gate: ab nfw: hist / chi / chi_ens / e_chi / crossed vs the noisy shard of the same name (exact);
        every ab: vmapped trainer == train_noisy's trainer over 2 updates (loss and chi, first and last
        catalog), stacked-rest == direct model, baseline alone vs fit_ab.py.
"""
from __future__ import annotations

import argparse
import functools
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

HERE = Path(__file__).resolve().parent                      # clean_ab/
V2 = HERE.parent
for _p in (V2.parent, V2, HERE):
    sys.path.insert(0, str(_p))

import train_noisy_f5e5a4fc as NT                          # noqa: E402  (vendored noisy trainer)
import train_clean_645d0c99 as CT                          # noqa: E402  (vendored clean trainer)
import train_ab as TA                                      # noqa: E402  (ab_pot, split_with_ab, ...)
from ab_family import ARMS, arm_params                     # noqa: E402

from galactoPINNs.train import los_residual                # noqa: E402

from datasets import HALO_RS                               # noqa: E402
from loo_vs_chi import NFW_M, sha256                       # noqa: E402
from mock_catalog.draw import load_pool                    # noqa: E402
from run_noise_vmap import stack_states                    # noqa: E402
from val_split_check import CHI_STAR                       # noqa: E402

NOISY = V2 / "aa_realistic_noise" / "results"
PARAMS_ROOT = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_ab/params")


def noisy_ab_params(ab, n, cats):
    if ab == "mw22fit":
        z = np.load(HERE / "inputs" / "ab_fit_noisy" / f"n{n:04d}.npz")
        assert int(z["n"]) == n
        return np.asarray(z["p"])[np.asarray(cats)]
    return arm_params(ab, n=n, cats=cats)


# ---------------------------------------------------------------------------
# NT.make_trainer / NT.make_pred with the rest state as a vmapped argument (otherwise verbatim)
# ---------------------------------------------------------------------------

def make_trainer_v(graphdef, tx, lam_anchor=1.0, lam_rho=1.0):
    def losfn(m, x, a, nv, x_obs, a_obs):
        return los_residual(m, x, a - a_obs, nv, x_obs=x_obs)

    def loss_fn(p, r, x, a, nv, w, colloc, x_obs, a_obs):
        m = nnx.merge(graphdef, p, r)
        res = losfn(m, x, a, nv, x_obs, a_obs)
        perlos = w * jnp.abs(res)
        ar = (m(x_obs)["acceleration"] - a_obs).reshape(-1)
        anch = jnp.abs(ar)
        loss = ((jnp.sum(perlos) + lam_anchor * jnp.sum(anch))
                / (x.shape[0] + anch.size))
        lap = m.compute_laplacian(colloc)
        return loss + lam_rho * jnp.mean(jax.nn.relu(-lap))

    def resid_one(p, r, x, a, nv, x_obs, a_obs):
        return losfn(nnx.merge(graphdef, p, r), x, a, nv, x_obs, a_obs)

    vg = jax.vmap(jax.value_and_grad(loss_fn), in_axes=(0, 0, 0, 0, 0, 0, 0, None, None))
    vres = jax.vmap(resid_one, in_axes=(0, 0, 0, 0, 0, None, None))

    @functools.partial(jax.jit, static_argnames=("seg", "members"))
    def train_seg(carry, e0, R, X, A, NV, W, IS, C, x_obs, a_obs, *, seg, members):
        def step(carry, e):
            p, o, snap, crossed, e_chi = carry
            loss, grads = vg(p, R, X, A, NV, W, C, x_obs, a_obs)
            updates, o = tx.update(grads, o, p)
            p = optax.apply_updates(p, updates)
            r = vres(p, R, X, A, NV, x_obs, a_obs)
            chi = jnp.mean(jnp.abs(r) * IS, axis=1)
            r_ens = r.reshape(-1, members, r.shape[1]).mean(1)
            chi_ens = jnp.mean(jnp.abs(r_ens) * IS[::members], axis=1)
            newly = jnp.logical_and(jnp.logical_not(crossed), chi <= CHI_STAR)
            snap = jax.tree.map(
                lambda s, q: jnp.where(newly.reshape((-1,) + (1,) * (q.ndim - 1)), q, s), snap, p)
            e_chi = jnp.where(newly, e, e_chi)
            crossed = jnp.logical_or(crossed, chi <= CHI_STAR)
            return (p, o, snap, crossed, e_chi), (loss, chi, chi_ens)

        carry, (L, CHI, CHIE) = jax.lax.scan(step, carry, e0 + jnp.arange(seg, dtype=jnp.int32))
        return carry, L, CHI, CHIE

    return train_seg


def make_pred_v(graphdef, x_obs, batch):
    def pred_one(t):
        p, r, x, nv = t
        m = nnx.merge(graphdef, p, r)
        return jnp.sum((m(x)["acceleration"] - m(jnp.reshape(x_obs, (1, 3)))["acceleration"])
                       * nv, axis=1)

    @jax.jit
    def pred(P, R, X, NV):
        return jax.lax.map(pred_one, (P, R, X, NV), batch_size=min(batch, X.shape[0]))
    return pred


def carry0(P):
    B = jax.tree.leaves(P)[0].shape[0]
    return (P, None, P, jnp.zeros(B, dtype=bool), jnp.full(B, -1, dtype=jnp.int32))


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k, v in NT.DEFAULTS.items():
        ap.add_argument(f"--{k}", type=Path, default=v)
    ap.add_argument("--ab", required=True, choices=ARMS)
    ap.add_argument("--n-list", default="50")
    ap.add_argument("--chunks", default="0")
    ap.add_argument("--chunk-size", type=int, default=10)
    ap.add_argument("--members", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--seg", type=int, default=50)
    ap.add_argument("--hist-fine-until", type=int, default=300)
    ap.add_argument("--hist-fine-seg", type=int, default=5)
    ap.add_argument("--n-colloc", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=25)
    ap.add_argument("--outdir", type=Path, default=None, help="default results/noisy_<ab>")
    ap.add_argument("--params-dir", type=Path, default=None, help="default PARAMS_ROOT/noisy_<ab>")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--matmul-precision", default="highest", choices=["highest", "high", "default"])
    args = ap.parse_args()
    tag = f"noisy_{args.ab}"
    outdir = args.outdir or HERE / "results" / tag
    params_dir = args.params_dir or PARAMS_ROOT / tag
    sched = NT.schedule(args.epochs, args.hist_fine_until, args.hist_fine_seg, args.seg)
    shared = args.ab != "mw22fit"

    jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    dev = jax.devices()[0]
    kind = str(getattr(dev, "device_kind", dev))
    print(f"jax {jax.__version__} backend {jax.default_backend()} device {kind} | ab {args.ab} "
          f"({'shared: train_noisy verbatim' if shared else 'per-catalog: vmapped rest'})", flush=True)
    NT.check_code_pins()
    paths = {k: getattr(args, k) for k in NT.DEFAULTS}
    hashes = NT.check_input_pins(paths, NT.INPUT_PINS["pool"])
    code = NT.code_record()
    for f in ("train_ab_noisy.py", "train_ab.py", "ab_family.py", "train_noisy_f5e5a4fc.py"):
        code[f] = sha256(HERE / f)[:16]
    if args.ab == "mw22m12i":
        code["inputs/ab_global.json"] = sha256(HERE / "inputs" / "ab_global.json")[:16]

    cfg, x_obs, a_obs, _, _, geo, fac = NT.setup(paths)
    tx = optax.adam(1e-3)
    conv = dict(x_fac=geo["x_fac"], a_fac=geo["a_fac"], lap_to_rho=geo["lap_to_rho"],
                flux_to_rho_sun=geo["flux_to_rho_sun"], flux_to_rho_line=geo["flux_to_rho_line"],
                sun_r=NT.SUN_R, n_sph_line=CT.N_SPH_LINE, n_sphere=CT.N_SPHERE, fac=fac)
    pool = load_pool(args.pool)
    n_pools = int(pool["meta"]["n_trials"])
    fns = {}
    t_start = time.time()
    for n in CT.parse_list(args.n_list):
        for ch in CT.parse_list(args.chunks):
            c0, c1 = ch * args.chunk_size, (ch + 1) * args.chunk_size - 1
            if c1 >= n_pools:
                raise SystemExit(f"chunk {ch} needs trial pools up to {c1}; pool has {n_pools}")
            cats = list(range(c0, c1 + 1))
            name = CT.shard_name(n, c0, c1)
            dest = outdir / "shards" / f"{name}.npz"
            if dest.exists() and not args.overwrite and not args.gate:
                print(f"{name}: exists, skipping", flush=True)
                continue
            t0 = time.time()
            abp = noisy_ab_params(args.ab, n, cats)
            splits = [TA.split_with_ab(cfg, TA.ab_pot(args.ab, None if abp is None else abp[i]))
                      for i in range(len(cats))]
            graphdef, R_cat = splits[0][0], [s[2] for s in splits]
            data = NT.chunk_data(pool, cats, n, args.members, cfg, fac, x_obs, a_obs,
                                 args.n_colloc, "clean")
            assert np.array_equal(data["seeds"][:, 0], np.repeat(cats, args.members))
            P0 = stack_states([TA.zero_output(splits[i][1]) for i in range(len(cats))])
            if shared:
                if abp is not None:
                    assert np.all(abp == abp[0])
                if "shared" not in fns:
                    fns["shared"] = (NT.make_trainer(graphdef, R_cat[0], tx),
                                     *CT.make_evals(graphdef, R_cat[0], geo, x_obs, a_obs, args.eval_batch),
                                     NT.make_pred(graphdef, R_cat[0], x_obs, args.eval_batch))
                train_seg, scalars, final, pred = fns["shared"]
                ab_s, ab_out = np.asarray(scalars(P0)), jax.tree.map(np.asarray, final(P0))
                t_data = time.time() - t0
                t0 = time.time()
                res = NT.train_chunk(train_seg, scalars, final, pred, tx, data, sched, x_obs, a_obs)
            else:
                if "v" not in fns:
                    fns.update(g=graphdef, v=(make_trainer_v(graphdef, tx),
                                              *TA.make_evals(graphdef, geo, x_obs, a_obs, args.eval_batch),
                                              make_pred_v(graphdef, x_obs, args.eval_batch)))
                assert graphdef == fns["g"]
                tsv, scv, fiv, prv = fns["v"]
                R = stack_states([R_cat[i] for i in range(len(cats)) for _ in range(args.members)])
                Rc = stack_states(R_cat)
                ab_s, ab_out = np.asarray(scv(P0, Rc)), jax.tree.map(np.asarray, fiv(P0, Rc))
                t_data = time.time() - t0
                t0 = time.time()
                res = NT.train_chunk(lambda carry, e0, *a, **k: tsv(carry, e0, R, *a, **k),
                                     lambda P: scv(P, R), lambda P: fiv(P, R),
                                     lambda P, X, NV: prv(P, R, X, NV), tx, data, sched, x_obs, a_obs)
            t_train = time.time() - t0
            try:
                peak = dev.memory_stats().get("peak_bytes_in_use", -1) / 2**30
            except Exception:                                          # noqa: BLE001
                peak = -1.0
            B = data["X"].shape[0]
            ms = 1e3 * t_train / (B * args.epochs)
            gi = 1 + NT.HIST_COLS[1:].index("gacc_b2")
            print(f"{name}: B={B} data {t_data:.0f}s train+eval {t_train:.0f}s ({ms:.3f} ms/model-epoch) "
                  f"peak {peak:.1f} GiB | crossed {res['crossed'].mean():.2f} | median e_chi "
                  f"{np.median(res['e_chi']):.0f} | gacc_b2 end median {np.median(res['hist'][-1, :, gi]):.4f} "
                  f"(AB alone {np.median(ab_s[:, 1]):.4f})", flush=True)

            if args.gate:
                rep = NT.Report(gate="ab_noisy", name=name, ab=args.ab, device=kind, B=B, n=n,
                                seconds_data=t_data, seconds_train=t_train, peak_gib=peak,
                                ms_per_model_epoch=ms)
                mx = lambda a, b: float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))  # noqa: E731
                                               / np.maximum(np.abs(np.asarray(b, np.float64)), 1e-30)))
                tsv2 = make_trainer_v(graphdef, tx)
                Rst = stack_states([R_cat[i] for i in range(len(cats)) for _ in range(args.members)])
                Pi = data["P"]                                     # the initial params (immutable)
                cv = carry0(Pi)
                cv = (cv[0], tx.init(Pi)) + cv[2:]
                _, Lv, CHIv, _ = tsv2(cv, jnp.int32(0), Rst, data["X"], data["A"], data["NV"], data["W"],
                                      data["IS"], data["C"], x_obs, a_obs, seg=2, members=args.members)
                for i in (0, len(cats) - 1):
                    sl = slice(i * args.members, (i + 1) * args.members)
                    Ps = jax.tree.map(lambda v: v[sl], Pi)
                    cc = carry0(Ps)
                    cc = (cc[0], tx.init(Ps)) + cc[2:]
                    _, Lc, CHIc, _ = NT.make_trainer(splits[i][0], R_cat[i], tx)(
                        cc, jnp.int32(0), data["X"][sl], data["A"][sl], data["NV"][sl], data["W"][sl],
                        data["IS"][sl], data["C"][sl], x_obs, a_obs, seg=2, members=args.members)
                    rep.check(f"vmapped == train_noisy trainer, cat {cats[i]}: loss (2 upd)",
                              mx(Lv[:, sl], Lc), 0.0, 1e-4, scale=1.0)
                    rep.check(f"vmapped == train_noisy trainer, cat {cats[i]}: chi (2 upd)",
                              mx(CHIv[:, sl], CHIc), 0.0, 1e-4, scale=1.0)
                    p0 = jax.tree.map(lambda v: v[0], Ps)
                    rep.check(f"stacked-rest == direct model, cat {cats[i]}",
                              mx(nnx.merge(graphdef, p0, jax.tree.map(lambda v: v[sl.start], Rst))(geo["bub_x"][:256])["acceleration"],
                                 nnx.merge(splits[i][0], p0, R_cat[i])(geo["bub_x"][:256])["acceleration"]),
                              0.0, 1e-6, scale=1.0)
                if args.ab == "nfw":
                    zc = np.load(NOISY / "shards" / f"{name}.npz")
                    assert np.array_equal(zc["seeds"], data["seeds"])
                    for key in ("hist", "chi", "chi_ens"):
                        rep.check(f"{key} == noisy shard (max rel)", mx(res[key].astype(np.float32), zc[key]),
                                  0.0, 1e-6, scale=1.0)
                    for key in ("e_chi", "crossed"):
                        rep.check(f"{key} == noisy shard", bool(np.array_equal(res[key], zc[key])), True,
                                  None, exact=True)
                    zn = np.load(V2 / "clean_data" / "results" / "nfw_alone.npz")
                    rep.check("AB alone scalars vs clean nfw_alone.npz", mx(ab_s[0], zn["scalars"]),
                              0.0, 1e-5, scale=1.0)
                else:
                    if args.ab == "mw22fit":
                        zf = np.load(HERE / "inputs" / "ab_fit_noisy" / f"n{n:04d}.npz")
                        want_g = zf["ab_gacc"][cats]
                    else:
                        gj = json.loads((HERE / "inputs" / "ab_global.json").read_text())["ab_alone"][args.ab]
                        want_g = np.full(len(cats), gj["gacc"])
                    rep.check("AB alone gacc_b2 vs fit_ab.py (max rel)", mx(ab_s[:, 1], want_g), 0.0, 2e-3,
                              scale=1.0)
                rep.write(outdir / "gate", f"gate_{name}")
                if not rep.ok:
                    raise SystemExit(f"[gate] FAILED for {tag} {name}; no shard written")

            params_dir.mkdir(parents=True, exist_ok=True)
            pk = params_dir / f"{name}.pkl"
            with open(pk.with_suffix(".tmp"), "wb") as fh:
                pickle.dump(dict(state_end=jax.tree.map(np.asarray, res["states"]["end"]),
                                 state_chi=jax.tree.map(np.asarray, res["states"]["chi"]),
                                 e_chi=res["e_chi"], crossed=res["crossed"], seeds=data["seeds"],
                                 n=n, epochs=args.epochs, code=code, ab=args.ab, ab_params=abp), fh)
            pk.with_suffix(".tmp").rename(pk)
            config = dict({k: v for k, v in vars(args).items()}, inputs=hashes, code=code,
                          jax=jax.__version__, device=kind, family=NT.FAMILY, arm=NT.ARM,
                          chi_star=CHI_STAR, nfw_m=NFW_M, halo_rs=HALO_RS, hist_cols=NT.HIST_COLS,
                          schedule=sched, seed_init=CT.SEED_INIT, seed_colloc=CT.SEED_COLLOC,
                          variants=NT.VARIANTS, raw_keys=NT.RAW_KEYS, epoch_convention=NT.EPOCH_CONVENTION,
                          params=str(pk), tag=tag, clean_twin=None, **conv)
            per = data["per"]
            arrays = dict(
                n=n, catalogs=np.asarray(cats), members=args.members, seed_scheme="clean",
                seeds=data["seeds"], hist=res["hist"].astype(np.float32),
                hist_epochs=res["hist_epochs"], hist_cols=np.array(NT.HIST_COLS),
                chi=res["chi"].astype(np.float32), chi_ens=res["chi_ens"].astype(np.float32),
                e_chi=res["e_chi"], crossed=res["crossed"],
                chi_end=res["chi"][-1].astype(np.float32), chi_min=res["chi"].min(0).astype(np.float32),
                pred_chi=res["preds"]["chi"].astype(np.float32),
                pred_end=res["preds"]["end"].astype(np.float32),
                seconds=t_train, device=kind, config=json.dumps(config, default=str),
                ab_params=np.zeros((len(cats), 7)) if abp is None else abp, ab_scalars=ab_s,
                **{f"ab_{k}": v.astype(np.float32) for k, v in ab_out.items()})
            arrays.update({k: (v.astype(np.float32) if v.dtype == np.float64 and k in
                               ("invsig", "w", "y_noisy", "y_true") else v) for k, v in per.items()})
            for v in NT.VARIANTS:
                arrays.update({f"{k}_{v}": res["out"][v][k].astype(np.float32) for k in NT.RAW_KEYS})
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.rename(dest)
    print(f"total {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()

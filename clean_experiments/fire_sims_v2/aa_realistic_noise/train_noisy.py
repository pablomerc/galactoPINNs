#!/usr/bin/env python
"""Realistic-noise recovery vs n: B = catalogs x members PINN IV models, hetW + chi-stop, one vmap.

The noisy twin of clean_data/train_clean.py (PLAN.md). Everything except the labels,
the loss weights and the stopping rule is the clean run's code, imported from the
byte-identical, sha-pinned copy train_clean_645d0c99.py (the code behind all 110 clean
shards): the model context (setup), the evaluation geometry and the evaluators
(scalars / final). So every metric is computed by the same function as its clean twin.

Data, loss and stopping rule = loo_vs_chi.py (every earlier noisy NFW run):
  labels     draw_trial(pool, c, n, 'het'): catalog sigma resampled from the 47 Donlon+2025
             pulsars, eps ~ N(0, 1) along the LOS; a_noisy = a + eps*sigma*fac*nhat (scaled),
             loo_vs_chi.py:473-475 verbatim. Exact Sun anchor (lambda 1), rho >= 0 hinge.
  weights    W = (1/sigma) / mean(1/sigma) per catalog (noise.arm_weights(sig, 'W')),
             so the data term is n * chi / <1/sigma>
  chi-stop   chi = mean_i |r_i| / sigma_i (Sun-relative LOS residual, data term only),
             computed AFTER each update (loo_vs_chi.py:192-202). The params at the first
             epoch with chi <= sqrt(2/pi) are latched; training continues to --epochs.
             Never crossed -> the end model, e_chi = epochs - 1 (loo_vs_chi.py:530-531).
  epochs     row e of every per-epoch array = the state after e+1 Adam updates

Design (PLAN.md):
  catalog c   trial pool c of clean_data/inputs/pool_count_t100.npz (used in place)
  member k    init nnx.Rngs(10000 + 10c + k), collocation PRNGKey(20000 + 10c + k):
              the clean run's seeds, so model (c, k, n) has an exact noise-free twin
              (same positions, init and collocation points; only labels + weights differ)
Two models are stored per member: 'chi' (the chi-stop snapshot) and 'end' (epoch --epochs).
Per member also the training-point predictions of both, and of its clean twin ('pred_clean').

One shard per (n, chunk of --chunk-size catalogs):
  results/shards/n{n:04d}_c{c0:03d}-{c1:03d}.npz   (atomic write; existing ones are skipped)
  PARAMS_DIR/n{n:04d}_c{c0:03d}-{c1:03d}.pkl       (end + chi params, stacked over members)

Modes (gates write results/gate/*.json and exit non-zero on failure, before any shard):
  (default)     train --n-list x --chunks
  --check-only  sha pins of the vendored clean code and of the inputs, then exit
  --gate-data   (c) labels/invsig/W bit-identical to an independent replay of loo_vs_chi's
                noisy path; seeds/positions/pool rows equal the clean twin shard; (e) final()
                on the clean twin's params reproduces the clean shard's raw keys
  --gate-loo    (b) LOO replay: --seed-scheme loo, members 1, the t10 pool -> the LOO e_chi
                and chi trajectories, and the LOO chi-stop checkpoints (no shards written)
  --gate        (a) member (c0, 0) vs an un-vmapped loo_vs_chi.make_full_fn run with the real
                W / invsig; latch consistency for all B; (d) timing and memory. Writes the
                production shard on pass.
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
import jax.random as jr
import numpy as np
import optax
from flax import nnx

import galax.potential as gp

HERE = Path(__file__).resolve().parent                      # aa_realistic_noise/
V2 = HERE.parent                                            # fire_sims_v2/
for _p in (V2.parent, V2, HERE):                            # HERE ends up first on sys.path
    sys.path.insert(0, str(_p))

import train_clean_645d0c99 as CT                          # noqa: E402  (vendored clean trainer)

from galactoPINNs.train import los_residual                 # noqa: E402

from datasets import HALO_RS, sample_colloc_scaled          # noqa: E402
from loo_vs_chi import FULL_COLS, NFW_M, first_crossing, make_full_fn, sha256  # noqa: E402
from mock_catalog.draw import draw_trial, load_pool         # noqa: E402
from noise import arm_weights, sigma_scale_factor           # noqa: E402
from run_arch_bfe_vmap import arch_cfg_bfe, build_contexts_bfe, make_model_bfe  # noqa: E402
from run_noise_vmap import stack_states, take_member        # noqa: E402
from val_split_check import CHI_STAR                        # noqa: E402

CLEAN = V2 / "clean_data"
INPUTS = V2 / "loo_inputs"
DEFAULTS = dict(
    truth=INPUTS / "truth_old1gyr.npz", bubbles=INPUTS / "bubbles_r2.npz",
    grids=INPUTS / "midplane_rho_xy.npz", pool=CLEAN / "inputs" / "pool_count_t100.npz",
    extra=CLEAN / "inputs" / "truth_extra.npz")
POOL_T10 = INPUTS / "pool_count_t10.npz"
# sha256[:16] pins: the inputs of all 110 clean shards (their config 'inputs'), the t10 pool of
# the LOO runs, and the vendored clean code (= clean_data/{train_clean,common}.py at the run)
INPUT_PINS = dict(truth="75c883a227c6cc5e", bubbles="b923e301034446ee", grids="8f9b94524c5215fb",
                  pool="95977656c4b04356", extra="1eb74f2682d5bb4a")
POOL_T10_PIN = "e9de5c5d3ec8b388"
CODE_PINS = {"train_clean_645d0c99.py": "645d0c99725e30e3",
             "clean_common_54102513.py": "541025131d313465"}
CODE_RECORD = ("loo_vs_chi.py", "noise.py", "datasets.py", "run_arch_bfe_vmap.py",
               "run_noise_vmap.py", "val_split_check.py")
CLEAN_RESULTS = CLEAN / "results"
CLEAN_PARAMS = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_data/params")
LOO_DIR = V2 / "results" / "loo_vs_chi" / "results_loo_vs_chi"
PARAMS_DIR = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_realistic_noise/params")

FAMILY, ARM = "het", "W"            # catalog noise, whitened L1 (= loo_vs_chi.FAMILY, ARM)
VARIANTS = ("chi", "end")
RAW_KEYS = ("bub_a", "a_sun", "flux_sun", "flux_line", "ring_aR", "ring_aR_sec", "lap_pix")
HIST_COLS = CT.HIST_COLS            # loss, acc_b2, gacc_b2, flux_b2, sun_off
SUN_R = CT.SUN_R
LOO_E_CHI_N50 = (94, 16, 96, 21, 28, 23, 27, 28, 293, 59)   # results_loo_vs_chi shards n0050_t00..09
EPOCH_CONVENTION = ("row e of chi / chi_ens / hist = state after e+1 Adam updates; hist 'loss' = "
                    "loss before update e; e_chi = first e with chi[e] <= chi_star (snapshot = "
                    "params after e_chi+1 updates); never crossed: e_chi = epochs-1, snapshot = end")


# ---------------------------------------------------------------------------
# pins and context
# ---------------------------------------------------------------------------

def sha16(path):
    return sha256(path)[:16]


def check_code_pins():
    for fname, pin in CODE_PINS.items():
        got = sha16(HERE / fname)
        if got != pin:
            raise SystemExit(f"[pins] {fname}: sha256 {got} != pinned {pin} (vendored clean code changed)")
    return dict(CODE_PINS)


def check_input_pins(paths, mode_pool_pin):
    hashes = {k: sha16(v) for k, v in paths.items()}
    want = dict(INPUT_PINS, pool=mode_pool_pin)
    bad = {k: (hashes[k], want[k]) for k in want if hashes[k] != want[k]}
    for k, h in hashes.items():
        print(f"input {k:8s} sha256 {h}  {paths[k]}", flush=True)
    if bad:
        raise SystemExit(f"[pins] input sha mismatch (got, pinned): {bad}")
    return hashes


def code_record():
    rec = {f: sha16(V2 / f) for f in CODE_RECORD}
    rec["mock_catalog/draw.py"] = sha16(V2.parent / "mock_catalog" / "draw.py")
    rec["train_noisy.py"] = sha16(Path(__file__).resolve())
    rec.update(CODE_PINS)
    return rec


def setup(paths):
    """The clean trainer's context, verbatim, plus the noise scale factor.
    fac = scaled units per mm/s/yr from the IV cfg's a_transformer, which is the residual
    context's own object (arch_cfg_bfe makes a shallow dict copy), so this equals
    build_contexts_bfe(...)['residual']['fac'] = loo_vs_chi's fac (asserted by --gate-data)."""
    cfg, x_obs, a_obs, graphdef, rest, geo = CT.setup(paths)
    fac = sigma_scale_factor(cfg)
    return cfg, x_obs, a_obs, graphdef, rest, geo, fac


def seeds_for(c, k, scheme):
    if scheme == "clean":
        return CT.SEED_INIT + 10 * c + k, CT.SEED_COLLOC + 10 * c + k
    if scheme == "loo":                     # loo_vs_chi.py:476-479 (one model per catalog)
        assert k == 0, "seed scheme 'loo' has one member per catalog"
        return c, 1000 + c
    raise ValueError(scheme)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def noisy_catalog(pool, c, n, cfg, fac):
    """Catalog c's het draw -> scaled x, noisy absolute labels, nhat, invsig, W
    (loo_vs_chi.py:469-475 and :522, the same operations in the same order)."""
    d = draw_trial(pool, c, n, FAMILY)                      # physical units
    x_n = cfg["x_transformer"].transform(jnp.asarray(d["x"]))
    a_n = cfg["a_transformer"].transform(jnp.asarray(d["a"]))
    nv = jnp.asarray(d["n_hat"])
    sig = d["sigma_mmsyr"]
    a_noisy = a_n + jnp.asarray(d["eps_std"] * sig * fac)[:, None] * nv
    invsig = jnp.asarray(1.0 / (sig * fac))               # scaled units
    w = arm_weights(sig, ARM)
    return d, x_n, a_n, nv, a_noisy, invsig, w


def chunk_data(pool, cats, n, members, cfg, fac, x_obs, a_obs, n_colloc, scheme):
    """Stacked per-model inputs (B = len(cats) * members, catalog-major) and per-catalog arrays."""
    x_tf = cfg["x_transformer"]
    P, X, A, NV, W, IS, C, seeds = [], [], [], [], [], [], [], []
    per = {k: [] for k in ("x_cat", "pool_idx", "sigma_mmsyr", "eps_std", "invsig", "w",
                           "y_noisy", "y_true")}
    for c in cats:
        d, x_n, a_n, nv, a_noisy, invsig, w = noisy_catalog(pool, c, n, cfg, fac)
        per["x_cat"].append(d["x"].astype(np.float32))
        per["pool_idx"].append(d["idx"])
        per["sigma_mmsyr"].append(d["sigma_mmsyr"])
        per["eps_std"].append(d["eps_std"])
        per["invsig"].append(np.asarray(invsig))
        per["w"].append(np.asarray(w))
        # Sun-relative LOS labels in scaled units: the target term of los_residual
        per["y_noisy"].append(np.asarray(jnp.sum((a_noisy - a_obs) * nv, axis=1)))
        per["y_true"].append(np.asarray(jnp.sum((a_n - a_obs) * nv, axis=1)))
        for k in range(members):
            si, sc = seeds_for(c, k, scheme)
            P.append(nnx.split(make_model_bfe("IV", cfg, si, None, NFW_M, HALO_RS),
                               nnx.Param, ...)[1])
            C.append(sample_colloc_scaled(jr.PRNGKey(sc), n_colloc, 0.5, 25.0, x_tf))
            X.append(x_n), A.append(a_noisy), NV.append(nv), W.append(w), IS.append(invsig)
            seeds.append((c, k, si, sc))
    per = {k: np.stack(v) for k, v in per.items()}
    s = per["sigma_mmsyr"]
    iv = 1.0 / s**2
    per.update(sum_inv_sig2=iv.sum(1),                                   # (mm/s/yr)^-2
               n_eff_w=per["w"].sum(1) ** 2 / (per["w"] ** 2).sum(1),    # W-weighted
               n_eff_iv=iv.sum(1) ** 2 / (iv ** 2).sum(1),               # inverse-variance
               mean_inv_sig=(1.0 / s).mean(1),                           # (mm/s/yr)^-1
               chi_noise=np.abs(per["eps_std"]).mean(1))                 # chi of the truth
    return dict(P=stack_states(P), X=jnp.stack(X), A=jnp.stack(A), NV=jnp.stack(NV),
                W=jnp.stack(W), IS=jnp.stack(IS), C=jnp.stack(C), seeds=np.asarray(seeds),
                per=per, members=members)


# ---------------------------------------------------------------------------
# batched trainer with the chi latch, and the training-point predictor
# ---------------------------------------------------------------------------

def make_trainer(graphdef, rest, tx, lam_anchor=1.0, lam_rho=1.0):
    """B independent models, one vmap: loo_vs_chi.make_full_fn's loss (data terms, then the
    Laplacian) with per-model W, and its post-update chi + latch, per model."""

    def losfn(m, x, a, nv, x_obs, a_obs):
        return los_residual(m, x, a - a_obs, nv, x_obs=x_obs)

    def loss_fn(p, x, a, nv, w, colloc, x_obs, a_obs):
        m = nnx.merge(graphdef, p, rest)
        r = losfn(m, x, a, nv, x_obs, a_obs)
        perlos = w * jnp.abs(r)
        ar = (m(x_obs)["acceleration"] - a_obs).reshape(-1)
        anch = jnp.abs(ar)
        loss = ((jnp.sum(perlos) + lam_anchor * jnp.sum(anch))
                / (x.shape[0] + anch.size))
        lap = m.compute_laplacian(colloc)
        return loss + lam_rho * jnp.mean(jax.nn.relu(-lap))

    def resid_one(p, x, a, nv, x_obs, a_obs):
        return losfn(nnx.merge(graphdef, p, rest), x, a, nv, x_obs, a_obs)

    vg = jax.vmap(jax.value_and_grad(loss_fn), in_axes=(0, 0, 0, 0, 0, 0, None, None))
    vres = jax.vmap(resid_one, in_axes=(0, 0, 0, 0, None, None))

    @functools.partial(jax.jit, static_argnames=("seg", "members"))
    def train_seg(carry, e0, X, A, NV, W, IS, C, x_obs, a_obs, *, seg, members):
        def step(carry, e):
            p, o, snap, crossed, e_chi = carry
            loss, grads = vg(p, X, A, NV, W, C, x_obs, a_obs)
            updates, o = tx.update(grads, o, p)     # Adam is elementwise: members independent
            p = optax.apply_updates(p, updates)
            r = vres(p, X, A, NV, x_obs, a_obs)                         # (B, n), post-update
            chi = jnp.mean(jnp.abs(r) * IS, axis=1)                     # loo_vs_chi.py:199
            # a catalog's members share x, labels and invsig, so the mean residual is the
            # residual of the ensemble-mean prediction: chi of the K = members ensemble
            r_ens = r.reshape(-1, members, r.shape[1]).mean(1)
            chi_ens = jnp.mean(jnp.abs(r_ens) * IS[::members], axis=1)  # (n_cat,)
            newly = jnp.logical_and(jnp.logical_not(crossed), chi <= CHI_STAR)
            snap = jax.tree.map(
                lambda s, q: jnp.where(newly.reshape((-1,) + (1,) * (q.ndim - 1)), q, s), snap, p)
            e_chi = jnp.where(newly, e, e_chi)
            crossed = jnp.logical_or(crossed, chi <= CHI_STAR)
            return (p, o, snap, crossed, e_chi), (loss, chi, chi_ens)

        carry, (L, CHI, CHIE) = jax.lax.scan(step, carry, e0 + jnp.arange(seg, dtype=jnp.int32))
        return carry, L, CHI, CHIE                  # L, CHI: (seg, B); CHIE: (seg, n_cat)

    return train_seg


def make_pred(graphdef, rest, x_obs, batch):
    """Sun-relative LOS prediction at the training points: los_residual's prediction term."""
    def pred_one(t):
        p, x, nv = t
        m = nnx.merge(graphdef, p, rest)
        return jnp.sum((m(x)["acceleration"] - m(jnp.reshape(x_obs, (1, 3)))["acceleration"])
                       * nv, axis=1)

    @jax.jit
    def pred(P, X, NV):
        return jax.lax.map(pred_one, (P, X, NV), batch_size=min(batch, X.shape[0]))
    return pred


def schedule(epochs, fine_until, fine_seg, seg):
    """[(segment length, count)]: metrics every fine_seg epochs up to fine_until, then every seg."""
    if not (0 < fine_until <= epochs and fine_until % fine_seg == 0
            and (epochs - fine_until) % seg == 0):
        raise SystemExit(f"bad schedule: epochs {epochs}, fine {fine_seg} to {fine_until}, then {seg}")
    sched = [(fine_seg, fine_until // fine_seg)]
    if epochs > fine_until:
        sched.append((seg, (epochs - fine_until) // seg))
    return sched


def bmask(mask, q):
    return mask.reshape((-1,) + (1,) * (q.ndim - 1))


def train_chunk(train_seg, scalars, final, pred, tx, data, sched, x_obs, a_obs, keep_loss=False):
    P = data["P"]
    B, members = data["X"].shape[0], data["members"]
    carry = (P, tx.init(P), P, jnp.zeros(B, dtype=bool), jnp.full(B, -1, dtype=jnp.int32))
    hist, hist_ep, chis, chies, losses = [], [], [], [], []
    e0 = 0
    for seg_len, count in sched:
        for _ in range(count):
            carry, L, CHI, CHIE = train_seg(carry, jnp.int32(e0), data["X"], data["A"], data["NV"],
                                            data["W"], data["IS"], data["C"], x_obs, a_obs,
                                            seg=seg_len, members=members)
            e0 += seg_len
            s = np.asarray(scalars(carry[0]))                           # (B, 4)
            hist.append(np.concatenate([np.asarray(L[-1])[:, None], s], 1))
            hist_ep.append(e0 - 1)
            chis.append(np.asarray(CHI))
            chies.append(np.asarray(CHIE))
            if keep_loss:
                losses.append(np.asarray(L))
    epochs = e0
    P_end, _, snap, crossed_j, e_chi_j = carry
    crossed = np.asarray(crossed_j)
    # never crossed -> the end model (loo_vs_chi.py:530-531)
    SNAP = jax.tree.map(lambda s, q: jnp.where(bmask(crossed_j, q), s, q), snap, P_end)
    e_chi = np.where(crossed, np.asarray(e_chi_j), epochs - 1).astype(np.int32)
    states = dict(chi=SNAP, end=P_end)
    out = {v: jax.tree.map(np.asarray, final(st)) for v, st in states.items()}
    preds = {v: np.asarray(pred(st, data["X"], data["NV"])) for v, st in states.items()}
    jax.block_until_ready(P_end)
    return dict(states=states, out=out, preds=preds, crossed=crossed, e_chi=e_chi,
                hist=np.stack(hist), hist_epochs=np.asarray(hist_ep),
                chi=np.concatenate(chis), chi_ens=np.concatenate(chies),
                losses=np.concatenate(losses) if keep_loss else None)


# ---------------------------------------------------------------------------
# gate helpers
# ---------------------------------------------------------------------------

class Report:
    def __init__(self, **kw):
        self.d = dict(kw, checks=[])

    def check(self, name, got, want, tol, scale=None, exact=False):
        if exact:
            ok, r = bool(got == want), float(got != want)
        else:
            r = (float(abs(got - want) / max(abs(want), 1e-30)) if scale is None
                 else float(abs(got - want) / scale))
            ok = bool(tol is None or r <= tol)
        self.d["checks"].append(dict(name=name, got=_num(got), want=_num(want), rel=r, tol=tol,
                                     ok=ok, info=tol is None and not exact))
        return ok

    def info(self, name, value):
        self.d["checks"].append(dict(name=name, got=_num(value), want=None, rel=None, tol=None,
                                     ok=True, info=True))

    @property
    def ok(self):
        return all(c["ok"] for c in self.d["checks"])

    def write(self, gdir, name):
        gdir.mkdir(parents=True, exist_ok=True)
        self.d["ok"] = self.ok
        (gdir / f"{name}.json").write_text(json.dumps(self.d, indent=1, default=str))
        for c in self.d["checks"]:
            tag = "info" if c["info"] else ("OK" if c["ok"] else "FAIL")
            want = "" if c["want"] is None else f" want {c['want']}"
            rel = "" if c["rel"] is None else f" rel {c['rel']:.1e}"
            print(f"  [gate] {c['name']:52s} got {c['got']}{want}{rel}  {tag}", flush=True)
        print(f"  [gate] {name}: {'PASS' if self.ok else 'FAIL'}", flush=True)


def _num(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


def max_rel_tree(a, b):
    """max over leaves of max|a - b| / max|b|."""
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb)
    return max(float(np.max(np.abs(np.asarray(x) - np.asarray(y))) / max(np.max(np.abs(np.asarray(y))), 1e-30))
               for x, y in zip(la, lb))


def load_clean_twin(name, results_dir, params_dir):
    sh, pk = results_dir / "shards" / f"{name}.npz", params_dir / f"{name}.pkl"
    if not (sh.exists() and pk.exists()):
        return None
    with open(pk, "rb") as fh:
        prm = pickle.load(fh)
    return dict(shard=np.load(sh), state=jax.tree.map(jnp.asarray, prm["state"]),
                seeds=np.asarray(prm["seeds"]))


def twin_checks(rep, data, twin):
    z = twin["shard"]
    rep.check("twin seeds == clean shard seeds", bool(np.array_equal(data["seeds"], z["seeds"])),
              True, None, exact=True)
    rep.check("twin seeds == clean params seeds", bool(np.array_equal(data["seeds"], twin["seeds"])),
              True, None, exact=True)
    rep.check("twin x_cat == clean x_cat", bool(np.array_equal(data["per"]["x_cat"], z["x_cat"])),
              True, None, exact=True)
    rep.check("twin pool_idx == clean pool_idx",
              bool(np.array_equal(data["per"]["pool_idx"], z["pool_idx"])), True, None, exact=True)


def gate_data(rep, paths, pool, cats, n, data, cfg, fac, x_obs, a_obs, replay_ctx):
    """(c) labels / invsig / W bit-identical to an independent replay of loo_vs_chi's path."""
    cfg_r, fac_r, x_obs_r, a_obs_r = replay_ctx
    rep.check("fac == build_contexts_bfe residual fac", float(fac), float(fac_r), None, exact=True)
    rep.check("x_obs identical", bool(np.array_equal(np.asarray(x_obs), np.asarray(x_obs_r))),
              True, None, exact=True)
    rep.check("a_obs identical", bool(np.array_equal(np.asarray(a_obs), np.asarray(a_obs_r))),
              True, None, exact=True)
    M = data["members"]
    same = dict(x=True, a=True, nv=True, invsig=True, w=True)
    wmean = []
    for j, c in enumerate(cats):
        d = draw_trial(pool, c, n, FAMILY)                    # loo_vs_chi.py:469-475, 522
        x_n = cfg_r["x_transformer"].transform(jnp.asarray(d["x"]))
        a_n = cfg_r["a_transformer"].transform(jnp.asarray(d["a"]))
        nv = jnp.asarray(d["n_hat"])
        sig = d["sigma_mmsyr"]
        a_noisy = a_n + jnp.asarray(d["eps_std"] * sig * fac_r)[:, None] * nv
        invsig = jnp.asarray(1.0 / (sig * fac_r))
        w = arm_weights(sig, ARM)
        b = j * M
        same["x"] &= bool(np.array_equal(np.asarray(data["X"][b]), np.asarray(x_n)))
        same["a"] &= bool(np.array_equal(np.asarray(data["A"][b]), np.asarray(a_noisy)))
        same["nv"] &= bool(np.array_equal(np.asarray(data["NV"][b]), np.asarray(nv)))
        same["invsig"] &= bool(np.array_equal(np.asarray(data["IS"][b]), np.asarray(invsig)))
        same["w"] &= bool(np.array_equal(np.asarray(data["W"][b]), np.asarray(w)))
        wmean.append(float(np.mean(np.asarray(w))))
        # members of a catalog carry identical data
        for k in range(1, M):
            same["a"] &= bool(np.array_equal(np.asarray(data["A"][b + k]), np.asarray(data["A"][b])))
    for k, v in same.items():
        rep.check(f"replay {k} bit-identical (all catalogs)", v, True, None, exact=True)
    rep.check("max |mean(W) - 1|", max(abs(m - 1.0) for m in wmean), 0.0, 1e-6, scale=1.0)


def gate_eval_identity(rep, final, twin, hard):
    """(e) final() on the clean twin's params reproduces the clean shard's raw keys."""
    out = jax.tree.map(np.asarray, final(twin["state"]))
    z = twin["shard"]
    for k in RAW_KEYS:
        ref = z[k].astype(np.float64)
        d = float(np.max(np.abs(out[k].astype(np.float32).astype(np.float64) - ref))
                  / max(np.max(np.abs(ref)), 1e-30))
        tol = (1e-5 if k == "lap_pix" else 1e-6) if hard else None
        rep.check(f"eval identity {k} (max|d|/max|ref|)", d, 0.0, tol, scale=1.0)


def gate_vs_single(rep, graphdef, rest, tx, geo, x_obs, a_obs, data, res, final, epochs):
    """(a) member (c0, 0) vs an un-vmapped loo_vs_chi.make_full_fn run with the real W / invsig."""
    full_fn = make_full_fn(graphdef, rest, tx, epochs, 4, 1.0, 1.0)
    p0 = take_member(data["P"], 0)
    t0 = time.time()
    ref, snap_ref, p_end_ref, crossed_ref, _ = full_fn(
        p0, data["X"][0], data["A"][0], data["NV"][0], data["W"][0], data["IS"][0], x_obs, a_obs,
        data["C"][0], geo["x_ev"], geo["a_ev"], geo["bub_x"], geo["bub_a"], geo["surf_x"],
        geo["surf_n"], geo["pix_x"], geo["pix_rho_t"], geo["pix_ok"], geo["lap_to_rho"],
        jnp.zeros(4, dtype=jnp.int32))
    ref = np.asarray(ref)
    rep.d["seconds_ref_single"] = time.time() - t0
    col = {k: FULL_COLS.index(k) for k in FULL_COLS}
    chi_ref = ref[:, col["chi_fit"]]
    e_ref, cr_ref = first_crossing(chi_ref)
    assert cr_ref == bool(crossed_ref)
    losses, chi = res["losses"], res["chi"]
    for e in (0, 10, 100):
        if e < epochs:
            rep.check(f"loss@{e}", losses[e, 0], ref[e, col["loss"]], 1e-4)
            rep.check(f"chi@{e}", chi[e, 0], chi_ref[e], 1e-4)
    a_sun_norm = float(np.linalg.norm(np.asarray(a_obs)))
    hep = list(res["hist_epochs"])
    for e in (4, 9, 49, 99):
        if e in hep:
            j = hep.index(e)
            for k in HIST_COLS[1:]:
                rep.check(f"{k}@{e}" + (" (diff/|a_sun|)" if k == "sun_off" else ""),
                          res["hist"][j, 0, 1 + HIST_COLS[1:].index(k)], ref[e, col[k]], 1e-4,
                          scale=a_sun_norm if k == "sun_off" else None)
    # e_chi: hard only for an early crossing that is not a near-tie (late epochs drift apart)
    margin = abs(chi_ref[e_ref] - CHI_STAR) if cr_ref else np.inf
    prev = (chi_ref[e_ref - 1] - CHI_STAR) if (cr_ref and e_ref > 0) else np.inf
    hard = cr_ref and e_ref <= 150 and margin > 1e-4 and prev > 1e-4
    rep.check(f"e_chi member0 vs single (crossed_ref={cr_ref}, e_ref={e_ref})",
              int(res["e_chi"][0]), int(e_ref) if cr_ref else epochs - 1,
              None if not hard else 0, scale=1.0)
    # the final-eval code on the reference's chi-stop model (its snapshot if it crossed,
    # else its end params; loo_vs_chi.py:530-531) gives its metrics at that epoch
    st = snap_ref if cr_ref else p_end_ref
    e_eff = e_ref if cr_ref else epochs - 1
    fo = jax.tree.map(np.asarray, final(jax.tree.map(lambda v: v[None], st)))
    bub_a, a_obs_np = np.asarray(geo["bub_a"]), np.asarray(a_obs)
    nb = np.linalg.norm(bub_a, axis=1)
    g = np.mean(np.linalg.norm((fo["bub_a"][0] - fo["a_sun"][0]) - (bub_a - a_obs_np), axis=1) / nb)
    rep.check("final_eval gacc_b2 (ref chi model)", g, ref[e_eff, col["gacc_b2"]], 1e-4)
    rep.check("final_eval flux_b2 (ref chi model)", fo["flux_sun"][0, SUN_R.index(2.0)],
              ref[e_eff, col["flux_b2"]], 1e-4)
    rho_p = fo["lap_pix"][0] * geo["lap_to_rho"]
    ok = np.asarray(geo["pix_ok"]) & (rho_p > 0)
    dex = np.median(np.abs(np.log10(rho_p[ok] / np.asarray(geo["pix_rho_t"])[ok])))
    rep.check("final_eval dex_b2 (ref chi model)", dex, ref[e_eff, col["dex_b2"]], 1e-3)
    rep.check(f"gacc_b2@{epochs - 1} vmapped vs single (info)",
              res["hist"][-1, 0, 1 + HIST_COLS[1:].index("gacc_b2")], ref[-1, col["gacc_b2"]], None)


def latch_checks(rep, data, res, epochs):
    """Latch consistency for every model, post-hoc chi, Jensen for the ensemble chi."""
    chi, e_chi, crossed = res["chi"], res["e_chi"], res["crossed"]
    B = chi.shape[1]
    bad_first = bad_flag = bad_same = 0
    for b in range(B):
        e, cr = first_crossing(chi[:, b])
        bad_first += int(e != e_chi[b])
        bad_flag += int(cr != bool(crossed[b]))
        if not crossed[b]:
            bad_same += int(not all(np.array_equal(res["out"]["chi"][k][b], res["out"]["end"][k][b])
                                    for k in RAW_KEYS))
    rep.check("e_chi == first crossing of stored chi (models off)", bad_first, 0, None, exact=True)
    rep.check("crossed == any(chi <= chi*) (models off)", bad_flag, 0, None, exact=True)
    rep.check("never-crossed: chi raw keys == end raw keys (models off)", bad_same, 0, None, exact=True)
    M = data["members"]
    per = data["per"]
    y = np.repeat(per["y_noisy"], M, axis=0)
    isg = np.repeat(per["invsig"], M, axis=0)
    chi_post = np.mean(np.abs(res["preds"]["chi"] - y) * isg, axis=1)
    chi_at = chi[e_chi, np.arange(B)]
    rep.check("post-hoc chi from pred_chi vs chi[e_chi] (max rel)",
              float(np.max(np.abs(chi_post - chi_at) / chi_at)), 0.0, 1e-4, scale=1.0)
    chi_post_end = np.mean(np.abs(res["preds"]["end"] - y) * isg, axis=1)
    rep.check("post-hoc chi from pred_end vs chi[-1] (max rel)",
              float(np.max(np.abs(chi_post_end - chi[-1]) / chi[-1])), 0.0, 1e-4, scale=1.0)
    mem_mean = chi.reshape(chi.shape[0], -1, M).mean(-1)                  # (epochs, n_cat)
    viol = float(np.max(res["chi_ens"] - mem_mean * (1 + 1e-6)))
    rep.check("Jensen: chi_ens <= mean member chi (max excess)", max(viol, 0.0), 0.0, 0.0, scale=1.0)
    rep.info("crossed fraction", float(crossed.mean()))
    rep.info("median e_chi (crossed)", float(np.median(e_chi[crossed])) if crossed.any() else -1)


def gate_loo(rep, res, cats, n, loo_dir, epochs):
    """(b) LOO replay: e_chi, chi / loss trajectories and the chi-stop checkpoints."""
    states = res["states"]["chi"]
    for j, c in enumerate(cats):
        sh = loo_dir / "shards" / f"n{n:04d}_t{c:02d}.npz"
        z = np.load(sh)
        full = z["full"]
        cols = list(z["full_cols"])
        e_ref = int(z["e_chi"])
        chi_ref, loss_ref = full[:, cols.index("chi_fit")], full[:, cols.index("loss")]
        lim = min(e_ref, 100, epochs - 1)
        rc = float(np.max(np.abs(res["chi"][:lim + 1, j] - chi_ref[:lim + 1]) / chi_ref[:lim + 1]))
        rep.check(f"n={n} c{c}: chi[0..{lim}] max rel vs LOO", rc, 0.0, 1e-4, scale=1.0)
        for e in (0, 10, 100):
            if e < epochs:
                rep.check(f"n={n} c{c}: loss@{e}", res["losses"][e, j], loss_ref[e], 1e-4)
        got = int(res["e_chi"][j])
        if e_ref >= epochs:                                   # beyond this replay's budget
            rep.check(f"n={n} c{c}: e_chi (LOO {e_ref} > budget; info)", got, e_ref, None)
            continue
        if n == 50 and c == 0:                                # near-tie: chi(93) - chi* = 1.0e-5
            ok = got in (93, 94)
            rep.check(f"n={n} c{c}: e_chi in {{93, 94}} (near-tie)", ok, True, None, exact=True)
        elif e_ref > 150:                                     # late crossing: rounding-sensitive
            rep.check(f"n={n} c{c}: e_chi (late; info)", got, e_ref, None)
        else:
            rep.check(f"n={n} c{c}: e_chi", got, e_ref, None, exact=True)
        if got == e_ref and e_ref <= 100:
            ck = loo_dir / "checkpoints" / "chi" / f"n{n:04d}_t{c:02d}.pkl"
            with open(ck, "rb") as fh:
                st_ref = pickle.load(fh)["state"]
            d = max_rel_tree(take_member(states, j), st_ref)
            rep.check(f"n={n} c{c}: chi-stop params vs LOO checkpoint (max rel)", d, 0.0, 1e-3, scale=1.0)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=Path, default=v)
    ap.add_argument("--n-list", default="50")
    ap.add_argument("--chunks", default="0", help="chunk indices, e.g. 0-4 or 0,7")
    ap.add_argument("--chunk-size", type=int, default=10, help="catalogs per shard")
    ap.add_argument("--members", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--seg", type=int, default=50, help="epochs between metric snapshots (late)")
    ap.add_argument("--hist-fine-until", type=int, default=300)
    ap.add_argument("--hist-fine-seg", type=int, default=5)
    ap.add_argument("--n-colloc", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=25, help="models per eval batch")
    ap.add_argument("--seed-scheme", default="clean", choices=["clean", "loo"])
    ap.add_argument("--outdir", type=Path, default=HERE / "results")
    ap.add_argument("--params-dir", type=Path, default=PARAMS_DIR)
    ap.add_argument("--clean-results", type=Path, default=CLEAN_RESULTS)
    ap.add_argument("--clean-params", type=Path, default=CLEAN_PARAMS)
    ap.add_argument("--loo-dir", type=Path, default=LOO_DIR)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--gate-data", action="store_true")
    ap.add_argument("--gate-loo", action="store_true")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--eval-identity-info", action="store_true",
                    help="gate (e) informational only (CPU smoke: the clean shards are from the GPU)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--matmul-precision", default="highest", choices=["highest", "high", "default"])
    args = ap.parse_args()
    sched = schedule(args.epochs, args.hist_fine_until, args.hist_fine_seg, args.seg)
    if args.gate_loo:
        if args.seed_scheme != "loo" or args.members != 1:
            raise SystemExit("--gate-loo needs --seed-scheme loo --members 1")
    if args.seed_scheme == "loo" and not args.gate_loo:
        raise SystemExit("--seed-scheme loo is only for --gate-loo (it would mix seeds into production)")

    jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    dev = jax.devices()[0]
    kind = str(getattr(dev, "device_kind", dev))
    print(f"jax {jax.__version__} backend {jax.default_backend()} device {kind}", flush=True)
    code = check_code_pins()
    paths = {k: getattr(args, k) for k in DEFAULTS}
    pool_pin = POOL_T10_PIN if Path(args.pool).resolve() == POOL_T10.resolve() else INPUT_PINS["pool"]
    hashes = check_input_pins(paths, pool_pin)
    if args.check_only:
        print("[pins] code and inputs OK", flush=True)
        return
    code = code_record()

    cfg, x_obs, a_obs, graphdef, rest, geo, fac = setup(paths)
    tx = optax.adam(1e-3)
    train_seg = make_trainer(graphdef, rest, tx)
    scalars, final = CT.make_evals(graphdef, rest, geo, x_obs, a_obs, args.eval_batch)
    pred = make_pred(graphdef, rest, x_obs, args.eval_batch)
    conv = dict(x_fac=geo["x_fac"], a_fac=geo["a_fac"], lap_to_rho=geo["lap_to_rho"],
                flux_to_rho_sun=geo["flux_to_rho_sun"], flux_to_rho_line=geo["flux_to_rho_line"],
                sun_r=SUN_R, n_sph_line=CT.N_SPH_LINE, n_sphere=CT.N_SPHERE, fac=fac)
    gdir = args.outdir / "gate"
    pool = load_pool(args.pool)
    n_pools = int(pool["meta"]["n_trials"])
    twin_ok = (args.seed_scheme == "clean" and args.chunk_size == 10 and args.members == 10
               and pool_pin == INPUT_PINS["pool"])
    replay_ctx = None
    if args.gate_data:
        nfw = gp.NFWPotential(m=NFW_M, r_s=HALO_RS, units="galactic")
        ctxs, _ = build_contexts_bfe(str(paths["truth"]), 4096, nfw)   # independent of CT.setup
        cc = ctxs["residual"]
        replay_ctx = (arch_cfg_bfe("IV", cc["cfg"], nfw), cc["fac"], cc["x_obs"], cc["a_obs"])

    t_start = time.time()
    failed = []
    for n in CT.parse_list(args.n_list):
        for ch in CT.parse_list(args.chunks):
            c0, c1 = ch * args.chunk_size, (ch + 1) * args.chunk_size - 1
            if c1 >= n_pools:
                raise SystemExit(f"chunk {ch} needs trial pools up to {c1}; pool has {n_pools}")
            cats = list(range(c0, c1 + 1))
            name = CT.shard_name(n, c0, c1)
            dest = args.outdir / "shards" / f"{name}.npz"
            production = not (args.gate_data or args.gate_loo)
            if production and dest.exists() and not args.overwrite and not args.gate:
                print(f"{name}: exists, skipping", flush=True)
                continue
            t0 = time.time()
            data = chunk_data(pool, cats, n, args.members, cfg, fac, x_obs, a_obs,
                              args.n_colloc, args.seed_scheme)
            t_data = time.time() - t0
            twin = (load_clean_twin(name, args.clean_results, args.clean_params)
                    if twin_ok else None)

            if args.gate_data:                                  # (c) + (e), no training
                rep = Report(gate="data", name=name, device=kind, n=n)
                gate_data(rep, paths, pool, cats, n, data, cfg, fac, x_obs, a_obs, replay_ctx)
                if twin is not None:
                    twin_checks(rep, data, twin)
                    gate_eval_identity(rep, final, twin, hard=not args.eval_identity_info)
                else:
                    rep.info("clean twin", "not available (chunk size / members / pool / files)")
                rep.write(gdir, f"gate_data_{name}")
                if not rep.ok:
                    failed.append(f"data {name}")
                continue

            if twin is not None:                                # the pairing is a hard invariant
                rep_t = Report()
                twin_checks(rep_t, data, twin)
                if not rep_t.ok:
                    raise SystemExit(f"{name}: data does not match the clean twin: "
                                     f"{[c['name'] for c in rep_t.d['checks'] if not c['ok']]}")
            elif production and not args.gate:
                print(f"{name}: no clean twin available (pred_clean not stored)", flush=True)

            t0 = time.time()
            res = train_chunk(train_seg, scalars, final, pred, tx, data, sched, x_obs, a_obs,
                              keep_loss=args.gate or args.gate_loo)
            t_train = time.time() - t0
            try:
                peak = dev.memory_stats().get("peak_bytes_in_use", -1) / 2**30
            except Exception:                                          # noqa: BLE001
                peak = -1.0
            B = data["X"].shape[0]
            ms = 1e3 * t_train / (B * args.epochs)
            gi = 1 + HIST_COLS[1:].index("gacc_b2")
            print(f"{name}: B={B} data {t_data:.0f}s train+eval {t_train:.0f}s ({ms:.3f} ms/model-epoch) "
                  f"peak {peak:.1f} GiB | crossed {res['crossed'].mean():.2f} | median e_chi "
                  f"{np.median(res['e_chi']):.0f} | gacc_b2 end median {np.median(res['hist'][-1, :, gi]):.4f}",
                  flush=True)

            if args.gate_loo:                                   # (b)
                rep = Report(gate="loo", name=name, device=kind, n=n, epochs=args.epochs)
                gate_loo(rep, res, cats, n, args.loo_dir, args.epochs)
                rep.write(gdir, f"gate_loo_{name}")
                if not rep.ok:
                    failed.append(f"loo {name}")
                continue

            if args.gate:                                       # (a) + latch + (d)
                rep = Report(gate="vs_single", name=name, device=kind, B=B, n=n,
                             seconds_data=t_data, seconds_train=t_train, peak_gib=peak,
                             ms_per_model_epoch=ms)
                gate_vs_single(rep, graphdef, rest, tx, geo, x_obs, a_obs, data, res, final,
                               args.epochs)
                latch_checks(rep, data, res, args.epochs)
                rep.check("peak GPU memory [GiB] < 40", peak, 0.0, 40.0, scale=1.0)
                rep.write(gdir, f"gate_{name}")
                if not rep.ok:
                    raise SystemExit(f"[gate] FAILED for {name}; no shard written")

            pred_clean = None
            if twin is not None:
                pred_clean = np.asarray(pred(twin["state"], data["X"], data["NV"]))

            args.params_dir.mkdir(parents=True, exist_ok=True)
            pk = args.params_dir / f"{name}.pkl"
            with open(pk.with_suffix(".tmp"), "wb") as fh:
                pickle.dump(dict(state_end=jax.tree.map(np.asarray, res["states"]["end"]),
                                 state_chi=jax.tree.map(np.asarray, res["states"]["chi"]),
                                 e_chi=res["e_chi"], crossed=res["crossed"], seeds=data["seeds"],
                                 n=n, epochs=args.epochs, code=code), fh)
            pk.with_suffix(".tmp").rename(pk)
            config = dict(vars(args), inputs=hashes, code=code, jax=jax.__version__, device=kind,
                          family=FAMILY, arm=ARM, chi_star=CHI_STAR, nfw_m=NFW_M, halo_rs=HALO_RS,
                          hist_cols=HIST_COLS, schedule=sched, seed_init=CT.SEED_INIT,
                          seed_colloc=CT.SEED_COLLOC, variants=VARIANTS, raw_keys=RAW_KEYS,
                          epoch_convention=EPOCH_CONVENTION, params=str(pk),
                          clean_twin=(str(args.clean_results / "shards" / f"{name}.npz")
                                      if twin is not None else None), **conv)
            per = data["per"]
            arrays = dict(
                n=n, catalogs=np.asarray(cats), members=args.members, seed_scheme=args.seed_scheme,
                seeds=data["seeds"], hist=res["hist"].astype(np.float32),
                hist_epochs=res["hist_epochs"], hist_cols=np.array(HIST_COLS),
                chi=res["chi"].astype(np.float32), chi_ens=res["chi_ens"].astype(np.float32),
                e_chi=res["e_chi"], crossed=res["crossed"],
                chi_end=res["chi"][-1].astype(np.float32), chi_min=res["chi"].min(0).astype(np.float32),
                pred_chi=res["preds"]["chi"].astype(np.float32),
                pred_end=res["preds"]["end"].astype(np.float32),
                seconds=t_train, device=kind, config=json.dumps(config, default=str))
            arrays.update({k: (v.astype(np.float32) if v.dtype == np.float64 and k in
                               ("invsig", "w", "y_noisy", "y_true") else v) for k, v in per.items()})
            if pred_clean is not None:
                arrays["pred_clean"] = pred_clean.astype(np.float32)
            for v in VARIANTS:
                arrays.update({f"{k}_{v}": res["out"][v][k].astype(np.float32) for k in RAW_KEYS})
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.rename(dest)
    print(f"total {time.time() - t_start:.0f}s", flush=True)
    if failed:
        raise SystemExit(f"[gate] FAILED: {failed}")


if __name__ == "__main__":
    main()

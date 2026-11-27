#!/usr/bin/env python
"""Invariants of the realistic-noise run, checked on every shard and every model (PLAN.md section 10).

Standalone (numpy only, reads the shards directly; no jax, no common.py), so it can audit the run
independently of the analysis code. Hard checks (any failure -> exit 1, nothing may go to the paper):

  provenance   every shard ran the same train_noisy.py (config code sha, = --expect-sha if given), the
               pinned inputs, the same code record, epochs / schedule / seed scheme / members, one device
  twin         the clean twin exists and seeds / catalogs / x_cat / pool_idx are bit-identical to it;
               pred_clean is stored
  finite       every stored float array is finite
  latch        e_chi = first epoch with chi <= chi*, crossed = any crossing, chi[e_chi - 1] > chi*,
               never-crossed models: chi-variant raw keys and pred_chi bit-identical to the end ones;
               chi_end = chi[-1], chi_min = min chi
  post-hoc     chi recomputed from pred_chi / pred_end, y_noisy and invsig equals chi[e_chi] / chi[-1]
               (rel <= 1e-5) and is closer to it than half the step to the neighbouring epoch
               (discriminating: a snapshot one epoch off fails; steps too small to tell are counted)
  chi_ens      chi_ens[-1] equals the chi of the members' mean pred_end (rel <= 1e-5); Jensen
               chi_ens <= mean member chi at every epoch (relative slack 2e-6: equality holds at early
               epochs when all residuals share a sign, and float32 rounding decides the last ulp)
  hist         hist_epochs = 4, 9, .., 299, 349, .., 2499 (a superset of the clean grid)
  LOO refs     the LOO reference shards still hold the pinned n=50 e_chi used by the gate

Writes results/verify.json (+ a short report on stdout).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
CLEAN_SHARDS = V2 / "clean_data" / "results" / "shards"
LOO_SHARDS = V2 / "results" / "loo_vs_chi" / "results_loo_vs_chi" / "shards"
CHI_STAR = 0.7978845608                 # = val_split_check.CHI_STAR
INPUT_PINS = dict(truth="75c883a227c6cc5e", bubbles="b923e301034446ee", grids="8f9b94524c5215fb",
                  pool="95977656c4b04356", extra="1eb74f2682d5bb4a")      # = train_noisy.INPUT_PINS
LOO_E_CHI_N50 = (94, 16, 96, 21, 28, 23, 27, 28, 293, 59)
RAW_KEYS = ("bub_a", "a_sun", "flux_sun", "flux_line", "ring_aR", "ring_aR_sec", "lap_pix")
N_GRID = (50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000)
HIST_EPOCHS = np.concatenate([np.arange(4, 300, 5), np.arange(349, 2500, 50)])
CHECK_FIELDS = ("epochs", "schedule", "seed_scheme", "members", "chunk_size", "hist_fine_until",
                "hist_fine_seg", "seg", "n_colloc", "family", "arm", "chi_star", "matmul_precision")


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def first_crossing(chi):                 # = loo_vs_chi.first_crossing, vectorised over models
    below = chi <= CHI_STAR
    crossed = below.any(0)
    e = np.where(crossed, below.argmax(0), chi.shape[0] - 1)
    return e, crossed


def check_shard(path, expect_sha):
    z = np.load(path)
    cfg = json.loads(str(z["config"]))
    name = path.stem
    bad = []                             # (check, detail)
    info = {}

    # provenance
    if expect_sha and cfg["code"]["train_noisy.py"] != expect_sha:
        bad.append(("code sha", cfg["code"]["train_noisy.py"]))
    if cfg["inputs"] != INPUT_PINS:
        bad.append(("inputs", cfg["inputs"]))
    prov = {k: cfg.get(k) for k in CHECK_FIELDS}
    prov.update(code=cfg["code"], device=cfg["device"], jax=cfg["jax"])

    # twin
    tw = CLEAN_SHARDS / path.name
    if cfg.get("clean_twin") is None or "pred_clean" not in z.files or not tw.exists():
        bad.append(("twin missing", str(tw)))
    else:
        zc = np.load(tw)
        for k in ("seeds", "catalogs", "x_cat", "pool_idx"):
            if not np.array_equal(z[k], zc[k]):
                bad.append(("twin differs", k))

    # finite
    for k in z.files:
        a = z[k]
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            bad.append(("non-finite", f"{k}: {int((~np.isfinite(a)).sum())}"))

    # latch
    chi = z["chi"].astype(np.float64)
    E, B = chi.shape
    M = int(z["members"])
    e_ref, cr_ref = first_crossing(chi)
    e_chi, crossed = z["e_chi"].astype(int), z["crossed"].astype(bool)
    if E != 2500:
        bad.append(("epochs", E))
    if not np.array_equal(e_ref, e_chi):
        bad.append(("e_chi != first crossing", int((e_ref != e_chi).sum())))
    if not np.array_equal(cr_ref, crossed):
        bad.append(("crossed flag", int((cr_ref != crossed).sum())))
    early = crossed & (e_chi > 0)
    if (chi[e_chi[early] - 1, np.flatnonzero(early)] <= CHI_STAR).any():
        bad.append(("chi[e_chi-1] <= chi*", "latched late"))
    nc = np.flatnonzero(~crossed)
    for k in RAW_KEYS:
        if nc.size and not np.array_equal(z[f"{k}_chi"][nc], z[f"{k}_end"][nc]):
            bad.append(("never-crossed keys differ", k))
    if nc.size and not np.array_equal(z["pred_chi"][nc], z["pred_end"][nc]):
        bad.append(("never-crossed preds differ", ""))
    if not np.array_equal(z["chi_end"], z["chi"][-1]) or not np.array_equal(z["chi_min"], z["chi"].min(0)):
        bad.append(("chi_end / chi_min", ""))

    # post-hoc chi from the stored predictions (discriminating against the neighbouring epoch)
    y = np.repeat(z["y_noisy"].astype(np.float64), M, 0)
    isg = np.repeat(z["invsig"].astype(np.float64), M, 0)
    idx = np.arange(B)
    undetermined = 0
    for tag, pred, e in (("chi", z["pred_chi"], e_chi), ("end", z["pred_end"], np.full(B, E - 1))):
        post = np.mean(np.abs(pred.astype(np.float64) - y) * isg, 1)
        at = chi[e, idx]
        rel = np.abs(post - at) / at
        info[f"posthoc_{tag}_max_rel"] = float(rel.max())
        if (rel > 1e-5).any():
            bad.append((f"post-hoc {tag} rel > 1e-5", float(rel.max())))
        ok_e = e > 0
        step = np.full(B, np.inf)
        step[ok_e] = np.abs(chi[e[ok_e], idx[ok_e]] - chi[e[ok_e] - 1, idx[ok_e]])
        tell = step > 4 * np.abs(post - at) + 1e-12     # a step large enough to resolve
        undetermined += int((~tell).sum())
        if (np.abs(post - at)[tell] >= 0.5 * step[tell]).any():
            bad.append((f"post-hoc {tag} closer to a neighbouring epoch", ""))
    info["posthoc_undetermined"] = undetermined

    # chi_ens: value at the last epoch, and Jensen at every epoch
    ens_pred = z["pred_end"].astype(np.float64).reshape(-1, M, z["pred_end"].shape[1]).mean(1)
    ce = np.mean(np.abs(ens_pred - z["y_noisy"]) * z["invsig"], 1)
    r = float(np.max(np.abs(ce - z["chi_ens"][-1]) / ce))
    info["chi_ens_end_max_rel"] = r
    if r > 1e-5:
        bad.append(("chi_ens[-1] vs pred_end ensemble", r))
    mem = chi.reshape(E, -1, M).mean(-1)
    jrel = (z["chi_ens"].astype(np.float64) - mem) / mem
    info["jensen_max_rel_excess"] = float(jrel.max())
    if jrel.max() > 2e-6:
        bad.append(("Jensen", float(jrel.max())))

    if not np.array_equal(z["hist_epochs"], HIST_EPOCHS):
        bad.append(("hist_epochs", ""))
    info.update(n=int(z["n"]), models=B, crossed=int(crossed.sum()))
    return dict(shard=name, bad=bad, info=info, prov=prov)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=HERE / "results")
    ap.add_argument("--expect-sha", default=None,
                    help="train_noisy.py sha256[:16] every shard must carry (default: all equal)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    files = sorted(p for p in (args.results / "shards").glob("n*_c*.npz") if ".tmp" not in p.name)
    rows = [check_shard(p, args.expect_sha) for p in files]

    problems = [(r["shard"], b) for r in rows for b in r["bad"]]
    provs = {json.dumps(r["prov"], sort_keys=True, default=str) for r in rows}
    if len(provs) > 1:
        problems.append(("all shards", ("provenance differs between shards", len(provs))))
    expected = {f"n{n:04d}_c{c:03d}-{c + 9:03d}" for n in N_GRID for c in range(0, 100, 10)}
    have = {r["shard"] for r in rows}
    if have != expected:
        problems.append(("all shards", ("coverage", f"missing {sorted(expected - have)[:5]}..., "
                                                    f"extra {sorted(have - expected)[:5]}")))
    loo = [int(np.load(LOO_SHARDS / f"n0050_t{c:02d}.npz")["e_chi"]) for c in range(10)]
    if tuple(loo) != LOO_E_CHI_N50:
        problems.append(("LOO refs", ("pinned e_chi changed", loo)))

    agg = dict(
        shards=len(rows), models=int(sum(r["info"]["models"] for r in rows)),
        crossed=int(sum(r["info"]["crossed"] for r in rows)),
        posthoc_max_rel=max((max(r["info"]["posthoc_chi_max_rel"], r["info"]["posthoc_end_max_rel"])
                             for r in rows), default=None),
        posthoc_undetermined=int(sum(r["info"]["posthoc_undetermined"] for r in rows)),
        chi_ens_end_max_rel=max((r["info"]["chi_ens_end_max_rel"] for r in rows), default=None),
        jensen_max_rel_excess=max((r["info"]["jensen_max_rel_excess"] for r in rows), default=None),
        provenance=json.loads(next(iter(provs))) if len(provs) == 1 else None,
        problems=[dict(shard=s, check=b[0], detail=str(b[1])) for s, b in problems],
        ok=not problems)
    out = args.out or args.results / "verify.json"
    out.write_text(json.dumps(agg, indent=1, default=str))
    print(f"verify: {agg['shards']} shards, {agg['models']} models, {agg['crossed']} crossed | "
          f"post-hoc max rel {agg['posthoc_max_rel']:.1e} ({agg['posthoc_undetermined']} undetermined) | "
          f"chi_ens max rel {agg['chi_ens_end_max_rel']:.1e} | Jensen max rel excess "
          f"{agg['jensen_max_rel_excess']:.1e} | {'PASS' if agg['ok'] else 'FAIL'}")
    for p in agg["problems"][:30]:
        print(f"  FAIL {p['shard']}: {p['check']} {p['detail']}")
    print(f"wrote {out}")
    sys.exit(0 if agg["ok"] else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""FAKE noisy shards from clean shards, to test common.py's noisy loader without a GPU run.

NOT RESULTS: every shard written here has config['fake'] = True. For each clean shard
clean_data/results/shards/{name}.npz -> smoke/fake/shards/{name}.npz with the noisy schema of
train_noisy.py main():
  per catalog   the real het draw (mock_catalog.draw_trial on the t100 pool: x, pool_idx, sigma,
                eps), asserted equal to the clean shard's x_cat / pool_idx (the twin pairing);
                y_true = the pool's LOS acceleration x a_fac (scaled), y_noisy = y_true + eps sigma fac
  raw keys      {k}_end = the clean raw keys (bit-exact, so noisy@end == clean: d_noise = 0);
                {k}_chi = {k}_end x (1 + N(0, 0.03)) per crossed model, == {k}_end otherwise
  predictions   pred = y_true + beta (y_noisy - y_true) + s z sigma fac, with known beta:
                crossed: chi 0.25 (s 0.3), end 0.6 (s 0.2); never crossed: 0.05 (s 0.7);
                pred_clean: 0 (mismatch 0.3 mm/s/yr)
  chi (epochs, B)  synthetic, consistent with the latch: chi[e_chi] = post-hoc chi of pred_chi,
                chi[-1] = that of pred_end, first crossing at a drawn e_chi; chi_ens = 0.97 x the
                member mean (Jensen holds), last row = chi of the catalog-mean pred_end (as the scan)
  hist          the clean hist interpolated onto the noisy history epochs (5 to 300, then 50)
Run from anywhere: .venv/bin/python .../smoke/make_fake_noisy.py [names...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SMOKE = Path(__file__).resolve().parent                     # aa_realistic_noise/smoke/
V2 = SMOKE.parent.parent                                    # fire_sims_v2/
sys.path.insert(0, str(V2.parent))                          # clean_experiments/ (mock_catalog)
from mock_catalog.draw import draw_trial, load_pool          # noqa: E402  (numpy only)

CLEAN_SHARDS = V2 / "clean_data" / "results" / "shards"
POOL = V2 / "clean_data" / "inputs" / "pool_count_t100.npz"
OUT = SMOKE / "fake" / "shards"
NAMES = ("n0050_c000-009", "n0200_c000-009", "n2000_c000-009")
RAW_KEYS = ("bub_a", "a_sun", "flux_sun", "flux_line", "ring_aR", "ring_aR_sec", "lap_pix")
CHI_STAR = 0.7978845608
EPOCHS = 2500
CROSS_P = {50: 0.9, 200: 0.7, 2000: 0.2}                    # crossed fraction to draw
E_CHI_RANGE = {50: (15, 80), 200: (100, 450), 2000: (800, 2400)}
KPCMYR2_TO_MMSYR = 977.79222


def chi_of(pred, y, invsig):
    return float(np.mean(np.abs(pred - y) * invsig))


def make_pred(rng, y_true, y_noisy, sig_sc, beta, s, cond, tries=200):
    """y_true + beta (y_noisy - y_true) + s z sigma (scaled), redrawn until cond(chi) holds."""
    invsig = 1.0 / sig_sc
    for _ in range(tries):
        p = y_true + beta * (y_noisy - y_true) + s * rng.normal(size=y_true.shape) * sig_sc
        if cond(chi_of(p, y_noisy, invsig)):
            return p
    raise RuntimeError("could not draw a prediction with the wanted chi")


def fake_shard(name, pool, rng):
    z = np.load(CLEAN_SHARDS / f"{name}.npz")
    conv = json.loads(str(z["config"]))
    n, seeds, cats = int(z["n"]), z["seeds"], z["catalogs"]
    M, B, n_cat = int(z["members"]), len(z["seeds"]), len(z["catalogs"])
    a_fac = conv["a_fac"]
    fac = a_fac / KPCMYR2_TO_MMSYR                          # scaled units per mm/s/yr (= 0.24808)
    cs32 = np.float32(CHI_STAR)

    per = {k: [] for k in ("x_cat", "pool_idx", "sigma_mmsyr", "eps_std", "invsig", "w", "y_noisy", "y_true")}
    for j, c in enumerate(cats):
        d = draw_trial(pool, int(c), n, "het")
        assert np.array_equal(d["x"].astype(np.float32), z["x_cat"][j]), f"{name} c{c}: x != clean x_cat"
        assert np.array_equal(d["idx"], z["pool_idx"][j]), f"{name} c{c}: pool_idx != clean"
        sig = d["sigma_mmsyr"]
        y_true = d["y_los_true"] * a_fac
        per["x_cat"].append(d["x"].astype(np.float32))
        per["pool_idx"].append(d["idx"])
        per["sigma_mmsyr"].append(sig)
        per["eps_std"].append(d["eps_std"])
        per["invsig"].append((1.0 / (sig * fac)).astype(np.float32))
        per["w"].append(((1.0 / sig) / np.mean(1.0 / sig)).astype(np.float32))
        per["y_true"].append(y_true.astype(np.float32))
        per["y_noisy"].append((y_true + d["eps_std"] * sig * fac).astype(np.float32))
    per = {k: np.stack(v) for k, v in per.items()}
    s = per["sigma_mmsyr"]
    iv = 1.0 / s**2
    per.update(sum_inv_sig2=iv.sum(1), n_eff_w=per["w"].sum(1) ** 2 / (per["w"] ** 2).sum(1),
               n_eff_iv=iv.sum(1) ** 2 / (iv**2).sum(1), mean_inv_sig=(1.0 / s).mean(1),
               chi_noise=np.abs(per["eps_std"]).mean(1))

    crossed = rng.random(B) < CROSS_P[n]
    lo, hi = E_CHI_RANGE[n]
    T = rng.integers(lo, hi, size=B)
    P = {v: np.zeros((B, n), np.float32) for v in ("chi", "end", "clean")}
    chi = np.zeros((EPOCHS, B), np.float64)
    e = np.arange(EPOCHS)
    for b in range(B):
        j = b // M
        yt, yn = per["y_true"][j].astype(np.float64), per["y_noisy"][j].astype(np.float64)
        isg = per["invsig"][j].astype(np.float64)
        sig_sc = 1.0 / isg
        if crossed[b]:
            pc = make_pred(rng, yt, yn, sig_sc, 0.25, 0.3, lambda x: x <= CHI_STAR - 0.005)
            pe = make_pred(rng, yt, yn, sig_sc, 0.6, 0.2, lambda x: True)
        else:
            pe = make_pred(rng, yt, yn, sig_sc, 0.05, 0.7, lambda x: x >= CHI_STAR + 0.005)
            pc = pe
        P["chi"][b], P["end"][b] = pc, pe
        P["clean"][b] = yt + 0.3 * fac * rng.normal(size=n)
        c_chi = chi_of(P["chi"][b].astype(np.float64), yn, isg)
        c_end = chi_of(P["end"][b].astype(np.float64), yn, isg)
        if crossed[b]:
            t = T[b]
            pre = CHI_STAR + 0.002 + (2.0 - CHI_STAR) * ((t - 1 - e[:t]) / max(t - 1, 1)) ** 2
            post = np.interp(e[t:], [t, EPOCHS - 1], [c_chi, c_end])
            chi[:, b] = np.concatenate([pre, post])
        else:
            chi[:, b] = c_end + (2.0 - c_end) * ((EPOCHS - 1 - e) / (EPOCHS - 1)) ** 2
    chi = chi.astype(np.float32)
    below = chi <= cs32
    e_chi = np.where(below.any(0), below.argmax(0), EPOCHS - 1).astype(np.int32)
    assert np.array_equal(below.any(0), crossed) and np.array_equal(e_chi[crossed], T[crossed])
    chi_ens = (0.97 * chi.reshape(EPOCHS, n_cat, M).mean(-1)).astype(np.float32)
    pe = P["end"].astype(np.float64).reshape(n_cat, M, n).mean(1)          # the catalog-mean end prediction
    chi_ens[-1] = [chi_of(pe[j], per["y_noisy"][j].astype(np.float64), per["invsig"][j].astype(np.float64))
                   for j in range(n_cat)]

    raw_end = {k: z[k] for k in RAW_KEYS}
    fct = np.where(crossed, 1.0 + 0.03 * rng.normal(size=B), 1.0)
    raw_chi = {k: np.where(crossed.reshape((-1,) + (1,) * (v.ndim - 1)),
                           (v * fct.reshape((-1,) + (1,) * (v.ndim - 1))).astype(np.float32), v)
               for k, v in raw_end.items()}

    ep_new = np.concatenate([np.arange(4, 300, 5), np.arange(349, EPOCHS, 50)])
    h_old, ep_old = z["hist"], z["hist_epochs"]
    hist = np.empty((len(ep_new), B, h_old.shape[2]), np.float32)
    for b in range(B):
        for k in range(h_old.shape[2]):
            hist[:, b, k] = np.interp(ep_new, ep_old, h_old[:, b, k])

    config = dict(conv, fake=True, fac=fac, chi_star=CHI_STAR, epochs=EPOCHS, family="het", arm="W",
                  schedule=[[5, 60], [50, 44]], variants=["chi", "end"], raw_keys=list(RAW_KEYS),
                  seed_scheme="clean", clean_twin=str(CLEAN_SHARDS / f"{name}.npz"),
                  epoch_convention="FAKE shard from smoke/make_fake_noisy.py")
    arrays = dict(n=n, catalogs=cats, members=M, seed_scheme="clean", seeds=seeds, hist=hist,
                  hist_epochs=ep_new, hist_cols=z["hist_cols"], chi=chi, chi_ens=chi_ens,
                  e_chi=e_chi, crossed=crossed, chi_end=chi[-1], chi_min=chi.min(0),
                  pred_chi=P["chi"], pred_end=P["end"], pred_clean=P["clean"],
                  seconds=float(z["seconds"]), device="FAKE", config=json.dumps(config, default=str), **per)
    for v, raw in (("chi", raw_chi), ("end", raw_end)):
        arrays.update({f"{k}_{v}": raw[k] for k in RAW_KEYS})
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{name}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(dest)
    print(f"{dest.name}: n={n} B={B} crossed {crossed.mean():.2f} median e_chi(crossed) "
          f"{np.median(e_chi[crossed]) if crossed.any() else -1:.0f}", flush=True)
    return dict(crossed=crossed, e_chi=e_chi)


def main():
    names = sys.argv[1:] or NAMES
    pool = load_pool(POOL)
    for i, name in enumerate(names):
        fake_shard(name, pool, np.random.default_rng(1000 + i))


if __name__ == "__main__":
    main()

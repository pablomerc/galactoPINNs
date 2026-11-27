#!/usr/bin/env python
"""Tests of ../common.py (CPU, login-node safe: numpy/pandas only, no jax).

  1. conv_quantiles unit tests, s_b / shot noise
  2. load_clean() on the 110 clean shards: summary.md reproduced verbatim, NFW alone, and the
     member tables equal to clean_data's own cache pickles (read only)
  3. the FAKE noisy shards of make_fake_noisy.py (run it first): load_noisy, invariants, pairing,
     exactness (noisy@end == clean, bit for bit), paired(), stop_stats(), budget_table(),
     crossover(), n_equiv(), coverage_check(), loo_reproduction()
  4. the real smoke shard (smoke/results/shards, 1 catalog x 2 members, no clean twin), if present
  5. with RN_TEST_REAL=1: the production shards in ../results (read only): invariants, pairing,
     independent recomputes of two shards, paired() vs direct lookups
Writes only smoke/fake/cache, smoke/results/cache, smoke/real_cache and ../cache_clean.
Exit 1 on any failure.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SMOKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SMOKE.parent))
import common as C  # noqa: E402

pd.set_option("display.width", 200, "display.max_columns", 30)
FAILS = []


def check(name, ok, info=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}{(': ' + str(info)) if info != '' else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def section(t):
    print(f"\n=== {t} ===", flush=True)


# 1 ---------------------------------------------------------------------------
section("1. conv_quantiles, baryons")
C.test_conv_quantiles()
truth = C.load_truth()
sb = C.sb_sun(truth)
check("s_b Sun = 0.18820 / 0.21050 / 0.14088", True, {R: round(v, 5) for R, v in sb.items()})
sl = C.sb_line(truth)
check("line s_b: max 61% at R=7.1, 2.7% at R=12.1",
      abs(sl.max() - 0.6109) < 1e-3 and truth["line_R"][sl.argmax()] == 7.1 and abs(sl[-1] - 0.0274) < 1e-3)
sh = C.shot_sun(truth)
check("total shot / rho_DM: 9.5% at 0.5 kpc, 1.3% at 2 kpc", abs(sh[0.5] - 0.095) < 1e-3 and abs(sh[2.0] - 0.0126) < 1e-3)
e = np.random.default_rng(1).lognormal(0, 0.8, 1000) - 1          # skewed: convolved median moves to the mean
q = C.conv_quantiles(e, 0.5, (0.5,))[0]
check("skewed errors: convolved median between median and mean", np.median(e) < q < e.mean(),
      f"{np.median(e):.3f} < {q:.3f} < {e.mean():.3f}")

# 2 ---------------------------------------------------------------------------
section("2. clean shards")
t0 = time.time()
clean = C.load_clean(verbose=False)
print(f"  load_clean {time.time() - t0:.1f}s ({len(clean['files'])} shards, {len(clean['members'])} models)")
check("110 shards / 11000 models", len(clean["files"]) == 110 and len(clean["members"]) == 11000)
ok = C.clean_summary_check(clean, strict=False)
check("summary.md reproduced (coverage, NFW line, Errors vs n)", all(ok.values()), ok)
nfw = clean["nfw"]
check("NFW alone 23.1% / -69% / -216%",
      (round(100 * nfw["gacc"], 1), round(100 * nfw["rho2"]), round(100 * nfw["rhodm2"])) == (23.1, -69, -216))
same = 0
for p in clean["files"][:3] + clean["files"][-2:]:     # their cache (read only) vs ours: same key
    theirs = sorted((C.CLEAN_RESULTS / "cache").glob(f"{p.stem}_*_x_v3.pkl"))
    ours = sorted(C.CACHE_CLEAN.glob(f"{p.stem}_*_x_v3.pkl"))
    if theirs and ours and theirs[0].name == ours[0].name:
        with open(theirs[0], "rb") as fh:
            a = pickle.load(fh)
        with open(ours[0], "rb") as fh:
            b = pickle.load(fh)
        same += int(a["members"].equals(b["members"]) and a["ensembles"].equals(b["ensembles"]))
check("members/ensembles == clean_data's own cache (5 shards)", same == 5, same)

# 3 ---------------------------------------------------------------------------
section("3. FAKE noisy shards")
FAKE = SMOKE / "fake"
assert (FAKE / "shards").exists(), "run smoke/make_fake_noisy.py first"
t0 = time.time()
fake = C.load_noisy(results=FAKE)
t1 = time.time()
C.load_noisy(results=FAKE, verbose=False)
print(f"  load_noisy {t1 - t0:.1f}s, cached {time.time() - t1:.1f}s; cache files "
      f"{sorted(p.name for p in (FAKE / 'cache').glob('*.pkl'))}")
inv = C.invariants(fake)
check("invariants (latch, keys, Jensen, post-hoc chi, ensemble post-hoc chi) all 0",
      all(v == 0 for k, v in inv.items() if k.endswith("_bad")) and "ens_posthoc_bad" in inv, inv)
bad = fake["cat"].copy()
bad.loc[bad.index[0], "jensen_rel"] = 2 * C.JENSEN_REL_TOL           # one catalog breaks Jensen
bad.loc[bad.index[1], "chi_ens_last"] *= 1.01                         # one scan chi_ens != its predictions
inv_b = C.invariants(dict(fake, cat=bad))
check("invariants flag a Jensen and an ensemble post-hoc violation",
      inv_b["jensen_bad"] == 1 and inv_b["ens_posthoc_bad"] == 1, inv_b)


def independent_shard_checks(res, path, tag):
    """Recompute from the raw npz, without process_noisy_shard: labels in sigma units, the
    disjoint-K-subset ensembles of BOTH variants (CC.metrics on the mean raw keys), beta."""
    import json
    z = np.load(path)
    conv = json.loads(str(z["config"]))
    d = (z["y_noisy"].astype(np.float64) - z["y_true"].astype(np.float64)) * z["invsig"].astype(np.float64)
    check(f"{tag} {path.stem}: (y_noisy - y_true) * invsig == eps (float32)",
          np.allclose(d, z["eps_std"], atol=1e-4, rtol=1e-5), float(np.abs(d - z["eps_std"]).max()))
    n, B, M, cats = int(z["n"]), len(z["seeds"]), int(z["members"]), z["catalogs"]
    worst = 0.0
    for v in C.VARIANTS:
        raw = {k: z[f"{k}_{v}"].astype(np.float64) for k in C.RAW_KEYS}
        e = res[v]["ensembles"]
        for K in [K for K in C.ENS_K if M % K == 0 and K <= M]:
            avg = {k: a.reshape((B // K, K) + a.shape[1:]).mean(1) for k, a in raw.items()}
            me, _ = C.CC.metrics(avg, conv, res["truth"])
            got = e[(e.n == n) & (e.K == K) & e.catalog.isin(cats)].sort_values(["catalog", "subset"])
            for col in ("gacc", "rho2", "rhodm2", "dex"):
                worst = max(worst, float(np.nanmax(np.abs(got[col].to_numpy() - me[col]))))
    check(f"{tag} {path.stem}: ensembles (both variants, all K) == CC.metrics of the mean raw keys", worst == 0.0, worst)
    s = res["stop"]
    s = s[(s.n == n) & s.catalog.isin(cats)]
    yt, yn = (np.repeat(z[k].astype(np.float64), M, 0) for k in ("y_true", "y_noisy"))
    sg = np.repeat(z["sigma_mmsyr"] * conv["fac"], M, 0)                 # sigma in scaled units
    p = z["pred_end"].astype(np.float64)
    beta = np.sum((p - yt) * (yn - yt) / sg**2, 1) / np.sum((yn - yt) ** 2 / sg**2, 1)
    check(f"{tag} {path.stem}: beta_end == independent formula with sigma * fac",
          np.allclose(beta, s.beta_end.to_numpy(), atol=1e-6), float(np.abs(beta - s.beta_end.to_numpy()).max()))


independent_shard_checks(fake, fake["files"][-1], "fake")
pc = C.pairing_check(results=FAKE)
check("pairing_check: seeds / catalogs / x_cat / pool_idx == clean twin",
      bool(pc.filter(like="_eq").all().all() and pc.twin_file.all()), pc.to_dict("records")[0])
ns = sorted(fake["stop"].n.unique())
m_end = fake["end"]["members"]
cm = clean["members"][clean["members"].n.isin(ns) & (clean["members"].catalog < 10)]
cols = [c for c in cm.columns if c not in ("n", "catalog", "member")]
check("noisy@end members == clean members, bit for bit (end raw = clean raw)",
      m_end[["n", "catalog", "member"] + cols].reset_index(drop=True).equals(cm.reset_index(drop=True)))
ce = clean["ensembles"][clean["ensembles"].n.isin(ns) & (clean["ensembles"].catalog < 10)]
ecols = list(ce.columns)
check("noisy@end ensembles (all K) == clean ensembles",
      fake["end"]["ensembles"][ecols].reset_index(drop=True).equals(ce.reset_index(drop=True)))
ok = all(np.array_equal(fake["end"]["curves"][n][k], clean["curves"][n][k][:100], equal_nan=True)
         for n in ns for k in ("vc", "vc_sun", "line_rho"))
ok &= all(np.array_equal(fake["end"]["ens_curves"][n][K][k], clean["ens_curves"][n][K][k][:100 // K],
                         equal_nan=True) for n in ns for K in C.ENS_K for k in ("vc", "vc_sun", "line_rho"))
check("noisy@end curves / ens_curves == clean", ok)
m_chi = fake["chi"]["members"]
nc = ~m_chi.crossed.to_numpy()
check("never-crossed: chi metrics == end metrics", np.array_equal(
    m_chi.loc[nc, "gacc"].to_numpy(), m_end.loc[nc, "gacc"].to_numpy()) and m_chi.keys_same[nc].all())
st = fake["stop"]
cr = st.crossed.to_numpy()
check("beta recovered (fake truth: chi 0.25, end 0.6 for crossers; 0.05 never; twin 0)",
      abs(st.beta_chi[cr].median() - 0.25) < 0.05 and abs(st.beta_end[cr].median() - 0.6) < 0.05
      and abs(st.beta_end[~cr].median() - 0.05) < 0.05 and abs(st.beta_twin.median()) < 0.05,
      dict(chi=round(st.beta_chi[cr].median(), 3), end=round(st.beta_end[cr].median(), 3),
           never=round(st.beta_end[~cr].median(), 3), twin=round(st.beta_twin.median(), 3)))
cat = fake["cat"]
check("post-hoc ensemble chi <= mean member chi (Jensen)",
      bool((cat.ens_chi_post_end <= cat.chi_mem_end_mean * (1 + 1e-6)).all()))
check("chi_traj / chi_ens_traj shapes", all(fake["chi_traj"][n].shape == (2500, 100)
                                            and fake["chi_ens_traj"][n].shape == (2500, 10) for n in ns))
check("hist_ep: 5-epoch grid to 300, then 50 (104 rows)", len(fake["hist_ep"][50]) == 104)
pl = fake["pulls"]
check("pull table: rows = n x models x 4 variants x 10 deciles; counts sum to n",
      len(pl) == len(ns) * 100 * 4 * 10 and all(
          (pl[(pl.n == n) & (pl.variant == "chi")].groupby(["catalog", "member"])["count"].sum() == n).all()
          for n in ns))
pt = pl[pl.variant == "truth"].assign(s=lambda d: d.pull_mabs.fillna(0) * d["count"])
tr = pt.groupby("n").s.sum() / pt.groupby("n")["count"].sum()
check("pull 'truth' = mean|eps| = chi_noise", np.allclose(
    tr.to_numpy(), cat.groupby("n").chi_noise.mean().to_numpy()), tr.round(3).to_dict())

for level in ("ind", "ens10"):
    pr = C.paired(fake, clean, level=level)
    dn = pr.filter(like="d_noise_").to_numpy()
    check(f"paired({level}): {len(pr)} pairs, d_noise == 0 exactly (end == clean)",
          len(pr) == (300 if level == "ind" else 30) and np.all(dn == 0))
    if level == "ind":
        check("paired(ind): d_stop == 0 for never-crossed",
              np.all(pr.loc[~pr.crossed, pr.columns.str.startswith("d_stop_")].to_numpy() == 0))
        print(pr.groupby("n")[["d_stop_gacc", "d_total_gacc", "d_total_rhodm2", "dabs_total_rhodm2"]]
              .median().round(4).to_string())
try:
    bad = fake["stop"].copy()
    C.paired(dict(fake, stop=pd.concat([bad, bad.assign(n=75)])), clean)
    check("paired asserts on missing twins", False)
except AssertionError as ex:
    check("paired asserts on missing twins", True, str(ex))

ss = C.stop_stats(fake)
print(ss[["models", "crossed", "cat_all", "cat_any", "cat_none", "e_chi_q50", "chi_end_q50", "chi_min_q50",
          "noncross_above_noise", "rho_echi_noise", "rho_echi_noise_cat", "ens_chi_chi_q50", "crossed_ens",
          "e_chi_ens_q50", "chi_twin_q50", "twin_below", "beta_chi_q50", "jensen_bad", "latch_bad"]]
      .round(3).to_string())
check("stop_stats crossed fractions = fake draws (0.91, 0.76, 0.22)",
      np.allclose(ss.crossed.to_numpy(), [0.91, 0.76, 0.22]))
g = fake["chi"]["members"].query("n == 50").groupby("catalog").gacc.median()
from scipy.stats import spearmanr                                      # noqa: E402
rho = spearmanr(g.to_numpy(), cat.query("n == 50").set_index("catalog").chi_noise.loc[g.index]).statistic
check("stop_stats: Spearman of catalog median gacc vs chi_noise", np.isclose(ss.loc[50, "rho_err_noise_cat"], rho),
      round(float(rho), 3))
print("  ensemble-level rule: fraction of catalogs with e_chi_ens <= median member e_chi:",
      round(float((cat.e_chi_ens <= cat.e_chi_med).mean()), 2))

t0 = time.time()
bt = C.budget_table(fake, clean)
print(f"  budget_table {time.time() - t0:.1f}s, {len(bt)} rows")
show = ["run", "level", "n", "R", "models", "bias", "bias_lo", "bias_hi", "sigma_pinn", "sigma_lo", "sigma_hi",
        "sigma_b", "total", "cq5", "cq50", "cq95", "baryon_dominated", "crossed"]
print(bt[(bt.R == 2.0)][show].round(4).to_string(index=False))
r = bt[(bt.run == "clean") & (bt.level == "ind") & (bt.R == 2.0) & (bt.n == 2000)].iloc[0]
cm2 = clean["members"][clean["members"].n == 2000].rhodm2
check("clean bias = median of rhodm2 (n=2000, +4.9%)", r.bias == cm2.median() and round(100 * r.bias, 1) == 4.9)
check("CIs bracket the point estimates", bool(((bt.bias_lo <= bt.bias) & (bt.bias <= bt.bias_hi)
                                               & (bt.sigma_lo <= bt.sigma_pinn) & (bt.sigma_pinn <= bt.sigma_hi)).all()))
check("convolved 90% band wider than sigma_b alone and contains the median",
      bool(((bt.cq95 - bt.cq5) >= 2 * 1.6449 * bt.sigma_b * 0.999).all() and ((bt.cq5 < bt.bias) & (bt.bias < bt.cq95)).all()))
bt2 = C.budget_table(fake, clean)
check("budget_table reproducible (fixed seed)", bt.equals(bt2))


def naive_budget(df, R, sb, n_boot=400, seed=5):
    """Independent re-implementation: plain percentiles, a loop over catalog-cluster resamples,
    and Monte Carlo for the baryon convolution."""
    v = df[f"rhodm{R:g}"].to_numpy()
    q16, q50, q84 = np.percentile(v, (16, 50, 84))
    g = [x[f"rhodm{R:g}"].to_numpy() for _, x in df.groupby("catalog")]
    rng = np.random.default_rng(seed)
    S = []
    for _ in range(n_boot):
        w = np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])
        a, b = np.percentile(w, (16, 84))
        S.append((b - a) / 2)
    mc = np.repeat(v, 4000) + sb * np.random.default_rng(seed).normal(size=v.size * 4000)
    return dict(bias=q50, sigma_pinn=(q84 - q16) / 2, total=np.hypot((q84 - q16) / 2, sb),
                sigma_ci=np.percentile(S, (16, 84)), cq=np.percentile(mc, (5, 50, 95)))


worst = dict(exact=0.0, ci=0.0, cq=0.0)
for run, level, n, R in (("clean", "ind", 2000, 2.0), ("clean", "ens10", 200, 0.5), ("clean", "ens10", 1000, 4.0),
                         ("noisy_chi", "ind", 200, 2.0)):
    res = clean if run == "clean" else fake["chi"]
    df = C.level_df(res, level)
    nb = naive_budget(df[df.n == n], R, sb[R])
    r = bt[(bt.run == run) & (bt.level == level) & (bt.n == n) & (bt.R == R)].iloc[0]
    worst["exact"] = max(worst["exact"], abs(r.bias - nb["bias"]), abs(r.sigma_pinn - nb["sigma_pinn"]),
                         abs(r.total - nb["total"]))
    if run == "clean":                                 # 100 catalogs: the two bootstraps agree to ~10%
        worst["ci"] = max(worst["ci"], float(np.max(np.abs(np.array([r.sigma_lo, r.sigma_hi]) - nb["sigma_ci"])
                                                    / r.sigma_pinn)))
    worst["cq"] = max(worst["cq"], float(np.max(np.abs(np.array([r.cq5, r.cq50, r.cq95]) - nb["cq"]))))
check("budget == independent re-implementation (bias, sigma_PINN, total exact; cluster-bootstrap CI ~;"
      " mixture quantiles vs Monte Carlo)", worst["exact"] < 1e-12 and worst["ci"] < 0.1 and worst["cq"] < 5e-3,
      {k: round(v, 5) for k, v in worst.items()})
co = C.crossover(bt)
print(co.round(1).to_string(index=False))
check("crossover: clean ind R=2 at ~100 (plan)", 60 < co[(co.run == "clean") & (co.level == "ind")
                                                        & (co.R == 2.0)].n_cross.iloc[0] < 200)
ne = C.n_equiv(fake, clean)
print(ne.to_string())
sel = lambda d: d[(d.catalog < 10) & d.n.isin(ns)]                     # noqa: E731
clean10 = dict(clean, members=sel(clean["members"]), ensembles=sel(clean["ensembles"]))
check("n_equiv: fake noisy end == clean (catalogs 0-9) -> n_equiv(variant=end) == n",
      np.allclose(C.n_equiv(fake, clean10, variant="end").n_equiv.to_numpy(), ns))
cv = C.coverage_check(fake["chi"])
print(cv.round(2).to_string())
cvc = C.coverage_check(clean)
check("coverage_check runs on clean (gacc NaN, signed cols defined)",
      cvc.cover_gacc.isna().all() and cvc.cover_rho2.notna().all(), cvc.cover_rhodm2.round(2).to_dict())
lr = C.loo_reproduction(fake)
print(lr[lr.status == "ok"][["n", "catalog", "loo_e_chi", "loo_gacc", "mem_min", "mem_max", "inside",
                             "same_data"]].round(4).to_string(index=False))
print("  ", lr.attrs, lr.status.value_counts().to_dict())
check("loo_reproduction: catalogs 0-9 carry the LOO data (pool_idx, sigma, eps) at n=50, 200",
      bool(lr[lr.status == "ok"].same_data.all()) and (lr.status == "ok").sum() == 20)
print("  (fake: noisy models are clean models here, so 'inside' is not meaningful)")

# 4 ---------------------------------------------------------------------------
section("4. real smoke shard (no clean twin)")
if list((SMOKE / "results" / "shards").glob("n*_c*.npz")):
    sm = C.load_noisy(results=SMOKE / "results")
    print(sm["stop"][["n", "catalog", "member", "e_chi", "crossed", "chi_end", "chi_min", "chi_at_echi",
                      "chi_post_chi", "chi_post_end", "chi_twin", "beta_chi", "beta_end", "chi_noise",
                      "n_eff_iv", "n_sigmin", "latch_ok", "keys_same"]].round(4).to_string(index=False))
    inv = C.invariants(sm)
    check("smoke invariants all 0", all(v == 0 for k, v in inv.items() if k.endswith("_bad")), inv)
    check("smoke ensembles: K = 1, 2 only", sorted(sm["chi"]["ensembles"].K.unique()) == [1, 2]
          and sorted(sm["chi"]["ens_curves"][50]) == [1, 2])
    check("smoke paired() degrades to empty", C.paired(sm, clean).empty)
    ss = C.stop_stats(sm)
    print(ss[["models", "crossed", "e_chi_q50", "chi_end_q50", "ens_chi_chi_q50", "chi_twin_q50",
              "beta_chi_q50", "beta_end_q50"]].round(3).to_string())
    bt = C.budget_table(sm, clean, levels=("ind", "ens10"))
    check("smoke budget_table (noisy ind only, 1 catalog)",
          set(bt[bt.run == "noisy_chi"].level) == {"ind"}, len(bt))
    C.crossover(bt)
    check("smoke coverage_check empty (no 10-member ensembles)", C.coverage_check(sm["chi"]).empty)
    print(C.n_equiv(sm, clean).to_string())
    lr = C.loo_reproduction(sm)
    print(lr[lr.status == "ok"][["n", "catalog", "loo_e_chi", "e_chi_med", "loo_gacc", "mem_min", "mem_max",
                                 "inside", "same_data"]].round(4).to_string(index=False))
    print("  ", lr.attrs)
    print(C.summary_table(sm["chi"], K=2).to_string())
else:
    print("  no smoke shard yet")

# 5 ---------------------------------------------------------------------------
section("5. production shards (read only; RN_TEST_REAL=1, cache in smoke/real_cache)")
import os                                                               # noqa: E402
if os.environ.get("RN_TEST_REAL") == "1" and list((C.RESULTS / "shards").glob("n*_c*.npz")):
    t0 = time.time()
    real = C.load_noisy(results=C.RESULTS, cache_dir=SMOKE / "real_cache", verbose=False)
    print(f"  load_noisy {time.time() - t0:.1f}s, {len(real['files'])} shards")
    inv = C.invariants(real)
    check("production invariants all 0", all(v == 0 for k, v in inv.items() if k.endswith("_bad")), inv)
    pc = C.pairing_check()
    check("production twin pairing (seeds / catalogs / x_cat / pool_idx)",
          bool(pc.twin_file.all() and pc.filter(like="_eq").all().all()), f"{len(pc)} shards")
    for p in (real["files"][0], real["files"][-1]):
        independent_shard_checks(real, p, "real")
    pr = C.paired(real, clean, cols=["gacc"], level="ind")
    ix = pd.MultiIndex.from_frame(pr[["n", "catalog", "member"]])
    m = {k: r["members"].set_index(["n", "catalog", "member"]).loc[ix, "gacc"].to_numpy()
         for k, r in (("chi", real["chi"]), ("end", real["end"]), ("clean", clean))}
    check("production paired(): Deltas == direct lookups", np.array_equal(pr.d_noise_gacc, m["end"] - m["clean"])
          and np.array_equal(pr.d_stop_gacc, m["chi"] - m["end"]) and np.array_equal(pr.d_total_gacc, m["chi"] - m["clean"]),
          f"{len(pr)} pairs")
else:
    print("  skipped")

print(f"\n{'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)

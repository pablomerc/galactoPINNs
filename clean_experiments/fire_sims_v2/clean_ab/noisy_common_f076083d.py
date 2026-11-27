"""Shared loader and analysis helpers for the realistic-noise notebooks (PLAN.md sections 4, 5, 10).

The noisy counterpart of clean_data/common.py. Every metric is computed by the clean run's own
code, imported from the byte-identical, sha-pinned copy clean_common_54102513.py (CC below):
CC.metrics on the raw predictions, the same disjoint-K-subset ensembles, the same quantile and
style helpers. Nothing here writes into clean_data/: the clean shards are processed into this
directory's cache_clean/ (CC.process_shard deletes stale cache files in the dir it is given), and
CC.load_results / CC.missing_shards / CC.savefig (default paths) are never called.

load_noisy(results) -> dict (works on partial runs and on shards without a clean twin):
  chi, end   one dict per stored model, shaped exactly like clean load_results():
               members    one row per model: n, catalog, member, variant, the CC.metrics columns
                          (acc, gacc, sun_off, rhohat{R}, rho{R}, rhodm{R}, dex, negfrac) and the
                          per-model stop columns of `stop` below (e_chi, crossed, chi_end, ...)
               ensembles  one row per (n, catalog, K, subset): disjoint K-subsets of the catalog's
                          members (K = 10: the catalog's ensemble), + variant, gacc_spread
               curves[n]['vc' | 'vc_sun' | 'line_rho'], ens_curves[n][K][...], hist, hist_ep,
               R_gal, r_sun, seconds, truth, conv, nfw, nfw_curves
             so clean summary/plot code runs unchanged on noisy['chi'] (the chi-stop models,
             the paper's number) or noisy['end'] (the epoch-2500 models)
  members, ensembles   both variants stacked, told apart by the 'variant' column
  stop       one row per model (variant-free): e_chi, crossed, chi_end, chi_min, chi_at_echi,
             latch_ok, keys_same, chi_post_{chi,end,twin} (chi of the stored training-point
             predictions vs the noisy labels; chi_twin = chi_post_twin, the clean twin scored
             against the noisy labels), chi_true_{chi,end,twin} (same vs the true labels),
             beta_{chi,end,twin} (noise-absorption slope), has_twin, and the per-catalog
             data columns chi_noise, sum_inv_sig2, n_eff_w, n_eff_iv, mean_inv_sig, n_sigmin
  cat        one row per (n, catalog): the data columns, members, n_crossed, all/any_crossed,
             e_chi_med, chi_ens_last / chi_ens_min / e_chi_ens / crossed_ens (per-epoch chi of
             the catalog-mean prediction, its first crossing), chi_mem_end_mean, jensen_excess
             (max over epochs of chi_ens - mean member chi) and jensen_rel (same / mean member
             chi of that epoch: the gate's convention), ens_chi_post_{v}, ens_chi_true_{v},
             ens_beta_{v} (v = chi, end, twin: the mean
             prediction over the catalog's members), gacc_spread_{chi,end}
  pulls      tidy: n, catalog, member, variant (chi, end, twin, truth), decile, count,
             pull_mabs = mean |pull|, pull_rms; pull = (pred - y_noisy) / sigma, deciles of the
             47-pulsar sigma distribution (SIG_EDGES); 'truth' = pred y_true, i.e. -eps
  chi_traj[n]       (epochs, models) per-epoch member chi; column j <-> row j of stop[stop.n == n]
  chi_ens_traj[n]   (epochs, catalogs) per-epoch ensemble chi; column j <-> row j of cat[cat.n == n]
  hist, hist_ep, hist_epochs, hist_cols   training trajectories (shared by both variants)
  data[n]    per-catalog arrays: catalog, pool_idx, sigma_mmsyr, eps_std  (n_cat, n)
  truth, files, conv, chi_star, nfw, nfw_curves, R_gal, r_sun, seconds

Errors are fractions everywhere (plots scale by 100). Baryons (one set of functions for noisy
and clean): s_b = 0.1 rho_b / rho_DM per sphere, a fully correlated factor, so the
model-error distribution is convolved with N(0, s_b) and never divided by sqrt(K).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent                      # aa_realistic_noise/
V2 = HERE.parent                                            # fire_sims_v2/
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import clean_common_54102513 as CC  # noqa: E402  (vendored clean_data/common.py, sha-pinned)

CC_PIN = "541025131d313465"         # sha256[:16] of clean_common_54102513.py (= train_noisy.CODE_PINS)
CLEAN = V2 / "clean_data"
CLEAN_RESULTS = CLEAN / "results"
CLEAN_EXTRA = CLEAN / "inputs" / "truth_extra.npz"
POOL = CLEAN / "inputs" / "pool_count_t100.npz"
LOO_SHARDS = V2 / "results" / "loo_vs_chi" / "results_loo_vs_chi" / "shards"
RESULTS = HERE / "results"
FIGS = HERE / "figs"
CACHE_CLEAN = HERE / "cache_clean"
SMOKE = HERE / "smoke"

N_GRID, ENS_K = CC.N_GRID, CC.ENS_K
N_CATALOGS, MEMBERS, CHUNK = CC.N_CATALOGS, CC.MEMBERS, CC.CHUNK
RAW_KEYS = CC.RAW_KEYS
VARIANTS = ("chi", "end")           # chi-stop snapshot, epoch-2500 model
CHI_STAR = float(np.sqrt(2.0 / np.pi))
SUN_R = (0.5, 2.0, 4.0)
SB_EXPECT = {0.5: 0.18820, 2.0: 0.21050, 4.0: 0.14088}      # 0.1 rho_b / rho_DM (PLAN.md section 10)
CONV_PS = (0.05, 0.16, 0.50, 0.84, 0.95)
N_BOOT, BOOT_SEED = 1000, 20261008
CACHE_VERSION = 3                   # bump when process_noisy_shard's output changes (v3: jensen_rel)
JENSEN_REL_TOL = 1e-6               # = train_noisy latch_checks: chi_ens <= mean member chi (1 + 1e-6), per epoch

# style: the clean palette, plus fixed roles for the series only this run has
PAPER_PALETTE, INK, REF_GREY = CC.PAPER_PALETTE, CC.INK, CC.REF_GREY
C_IND, C_ENS = CC.C_IND, CC.C_ENS
C_END, C_CLEAN, C_BARYON = PAPER_PALETTE[2], PAPER_PALETTE[3], PAPER_PALETTE[4]
QS = CC.QS
quantiles, curve_quantiles, band = CC.quantiles, CC.curve_quantiles, CC.band
summary_table, md_table, apply_style = CC.summary_table, CC.md_table, CC.apply_style


def _sha16(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


if _sha16(CC.__file__) != CC_PIN:
    raise ImportError(f"{CC.__file__}: sha256 != pinned {CC_PIN} (vendored clean code changed)")


# ---------------------------------------------------------------------------
# truth, sigma pool, baryons
# ---------------------------------------------------------------------------

def load_truth():
    """CC.load_truth with the clean run's truth_extra.npz passed explicitly (its default path is
    relative to the vendored file, i.e. this directory, where there is no inputs/)."""
    t = CC.load_truth(extra=CLEAN_EXTRA)
    assert "vc" in t, f"{CLEAN_EXTRA} not loaded"
    sb_sun(t)                                               # asserts s_b against the plan
    return t


_SIG_POOL = None


def sigma_pool():
    """The 47 real per-pulsar sigma(a_LOS) [mm/s/yr] that 'het' resamples (same in t10 and t100)."""
    global _SIG_POOL
    if _SIG_POOL is None:
        _SIG_POOL = np.asarray(np.load(POOL)["sigma_pool_mmsyr"], dtype=np.float64)
    return _SIG_POOL


def sig_edges():
    """11 edges of the sigma deciles of the 47-pulsar distribution (linear interpolation)."""
    return np.quantile(sigma_pool(), np.linspace(0.0, 1.0, 11))


def sig_decile(sigma):
    """Decile 0..9 of each sigma on the fixed 47-pulsar edges (same bins at every n)."""
    return np.searchsorted(sig_edges()[1:-1], sigma, side="right")


def sb_sun(truth) -> dict:
    """s_b = 0.1 rho_b / rho_DM in the Sun spheres (fractional error of rho_DM from a 10% error
    on the total baryon density), asserted against PLAN.md to 1e-4."""
    s = {R: 0.1 * truth["rho"][R]["baryons"] / truth["rho"][R]["dark"] for R in sorted(truth["rho"])}
    for R, want in SB_EXPECT.items():
        assert abs(s[R] - want) < 1e-4, f"s_b(R={R}) = {s[R]:.5f}, expected {want}"
    return s


def sb_line(truth) -> np.ndarray:
    """(17,) s_b of the 0.5-kpc spheres on the Sun-GC line (fraction of rho_DM)."""
    lr = truth["line_rho"]
    return 0.1 * lr["baryons"][:, 0] / lr["dark"][:, 0]


def sb_line_abs(truth) -> np.ndarray:
    """(17,) absolute S_j = 0.1 rho_b,j [Msun/pc^3 units of line_rho]: the coherent truth -/+ S curves."""
    return 0.1 * truth["line_rho"]["baryons"][:, 0]


def shot_sun(truth) -> dict:
    """Total-density shot noise / rho_DM per Sun sphere: with true baryons subtracted, the
    particle realization's floor on the rho_DM bias (a shared bias, not scatter)."""
    return {R: truth["rho_shot"][R]["total"] / truth["rho"][R]["dark"] for R in sorted(truth["rho"])}


def shot_line(truth) -> np.ndarray:
    """(17,) total shot noise / rho_DM on the Sun-GC line."""
    lr = truth["line_rho"]
    return lr["total"][:, 1] / lr["dark"][:, 0]


def line_dm_err(line_rho, truth) -> np.ndarray:
    """(M, 17) predicted <rho_tot> on the line -> fractional rho_DM error (true baryons)."""
    lr = truth["line_rho"]
    return (line_rho - lr["baryons"][:, 0]) / lr["dark"][:, 0] - 1.0


def conv_quantiles(errors, s, ps=CONV_PS, iters=60) -> np.ndarray:
    """Quantiles of the mixture F(x) = (1/M) sum_i Phi((x - e_i) / s): the model-error
    distribution convolved with the baryon term N(0, s). Exact (bisection, no Monte Carlo).
    s is the shared systematic and is NEVER divided by sqrt(K) for ensembles.
    NaN errors are dropped; s = 0 returns the plain (linear-interpolation) quantiles."""
    e = np.asarray(errors, dtype=np.float64).ravel()
    e = e[np.isfinite(e)]
    ps = np.atleast_1d(np.asarray(ps, dtype=np.float64))
    if not e.size:
        return np.full(ps.shape, np.nan)
    if s <= 0:
        return np.quantile(e, ps)
    lo = np.full(ps.shape, e.min() - 8 * s)
    hi = np.full(ps.shape, e.max() + 8 * s)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = ndtr((mid[:, None] - e[None]) / s).mean(1) < ps
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def conv_quantiles_cols(E, s, ps=CONV_PS) -> np.ndarray:
    """(M, J) errors and (J,) s -> (len(ps), J): conv_quantiles per column (line spheres)."""
    return np.stack([conv_quantiles(E[:, j], s[j], ps) for j in range(E.shape[1])], 1)


def baryon_shift(err, xi, s):
    """Error after a coherent baryon misestimate rho_b (1 + 0.1 xi): err - xi s (xi = -1, +1 for
    the coherent truth -/+ 0.1 rho_b curves)."""
    return np.asarray(err) - xi * np.asarray(s)


def test_conv_quantiles(verbose=True) -> dict:
    """Unit tests of conv_quantiles (PLAN.md section 10); raises AssertionError on failure."""
    out = {}
    z = ndtri(np.asarray(CONV_PS))                          # -1.6449, -0.9945, 0, 0.9945, 1.6449
    for s in (1.0, 0.21):                                   # M = 1, e = 0: the Gaussian itself
        got = conv_quantiles([0.0], s, CONV_PS)
        out[f"single s={s}"] = float(np.max(np.abs(got - s * z)))
        assert out[f"single s={s}"] < 1e-12 * max(s, 1), (got, s * z)
    got = conv_quantiles([0.0], 1.0, (0.25, 0.75, 0.05, 0.95))
    assert np.allclose(got, (-0.6745, 0.6745, -1.6449, 1.6449), atol=1e-4), got
    out["+-0.6745, +-1.6449"] = got.round(4).tolist()
    rng = np.random.default_rng(0)                          # Gaussian errors: mu + z sqrt(sig^2 + s^2)
    mu, sig, s, M = 0.3, 0.5, 0.2, 100_000
    got = conv_quantiles(rng.normal(mu, sig, M), s, CONV_PS)
    st = np.hypot(sig, s)
    p = np.asarray(CONV_PS)
    tol = 5 * np.sqrt(p * (1 - p) / M) / np.exp(-0.5 * z**2) * np.sqrt(2 * np.pi) * st   # 5 x MC s.e.
    out["gaussian |got - want| / tol"] = (np.abs(got - (mu + z * st)) / tol).round(3).tolist()
    assert np.all(np.abs(got - (mu + z * st)) <= tol), (got, mu + z * st, tol)
    got = conv_quantiles([1.0, 2.0, np.nan], 0.0, (0.5,))   # s = 0: plain quantiles, NaN dropped
    assert got[0] == 1.5, got
    assert np.allclose(baryon_shift([0.1, 0.1], np.array([-1, 1]), 0.2), [0.3, -0.1])
    out["ok"] = True
    if verbose:
        for k, v in out.items():
            print(f"  [conv] {k}: {v}")
    return out


# ---------------------------------------------------------------------------
# assembly shared by the clean and the noisy loader (= CC.load_results's body)
# ---------------------------------------------------------------------------

def _assemble(parts, truth, files) -> dict:
    """Parts (process_shard-like dicts) -> the dict CC.load_results returns (without nfw).
    Identical to CC.load_results for complete shards; an ensemble size K that no shard formed
    (fewer members than K) is simply absent from ens_curves[n]."""
    out = dict(truth=truth, files=files, members=pd.DataFrame(), ensembles=pd.DataFrame(),
               curves={}, ens_curves={}, hist={}, hist_ep={}, R_gal={}, r_sun={}, seconds={})
    if not parts:
        return out
    out["members"] = pd.concat([p["members"] for p in parts], ignore_index=True)
    out["ensembles"] = pd.concat([p["ensembles"] for p in parts], ignore_index=True)
    out["hist_epochs"], out["hist_cols"] = parts[0]["hist_epochs"], parts[0]["hist_cols"]
    out["conv"] = parts[0]["conv"]
    for n in sorted({p["n"] for p in parts}):
        ps = [p for p in parts if p["n"] == n]
        if "vc" in truth:
            keys = {"vc", "line_rho", "vc_sun"}
            out["curves"][n] = {k: np.concatenate([p["curves"][k] for p in ps if k in p["curves"]])
                                for k in keys if any(k in p["curves"] for p in ps)}
            out["ens_curves"][n] = {K: {k: np.concatenate([p["ens_curves"][K][k] for p in ps
                                                           if k in p["ens_curves"].get(K, {})])
                                        for k in keys if any(k in p["ens_curves"].get(K, {}) for p in ps)}
                                    for K in ENS_K if any(K in p["ens_curves"] for p in ps)}
        out["hist"][n] = np.concatenate([p["hist"] for p in ps], axis=1)
        out["hist_ep"][n] = ps[0]["hist_epochs"]
        out["R_gal"][n] = np.concatenate([p["R_gal"] for p in ps])
        out["r_sun"][n] = np.concatenate([p["r_sun"] for p in ps])
        out["seconds"][n] = sum(p["seconds"] for p in ps)
    return out


def load_nfw(truth, path=CLEAN_RESULTS / "nfw_alone.npz") -> dict:
    """The NFW-alone reference (the clean run's nfw_alone.npz; no data, so the same for both runs),
    exactly as CC.load_results computes it: {'nfw': metrics, 'nfw_curves': curves} or {}."""
    path = Path(path)
    if not path.exists():
        return {}
    z = np.load(path)
    conv = json.loads(str(z["config"]))
    m, cv = CC.metrics({k: z[k].astype(np.float64) for k in RAW_KEYS if k in z.files}, conv, truth)
    nfw = {k: float(v[0]) for k, v in m.items()}
    for R in conv["sun_r"]:       # the NFW halo's own density vs the FIRE DM (a fair DM reference)
        dm = truth["rho"][float(R)]["dark"]
        nfw[f"rhohalo{R:g}"] = (nfw[f"rhohat{R:g}"] - dm) / dm
    return dict(nfw=nfw, nfw_curves={k: v[0] for k, v in cv.items()})


def _shard_files(results):
    return sorted(p for p in (Path(results) / "shards").glob("n*_c*.npz") if ".tmp" not in p.name)


# ---------------------------------------------------------------------------
# clean twins
# ---------------------------------------------------------------------------

def load_clean(results=CLEAN_RESULTS, cache_dir=CACHE_CLEAN, verbose=True) -> dict:
    """The 110 clean shards through CC.process_shard, cached in OUR cache_clean/ (never in
    clean_data/), assembled exactly like CC.load_results, plus the NFW-alone block."""
    truth = load_truth()
    files = _shard_files(results)
    parts = [CC.process_shard(p, truth, Path(cache_dir)) for p in files]
    out = _assemble(parts, truth, files)
    out.update(load_nfw(truth, Path(results) / "nfw_alone.npz"))
    if verbose:
        print(coverage(out).to_string())
    return out


def clean_summary_check(res_clean, summary=CLEAN_RESULTS / "summary.md", strict=True) -> dict:
    """Recompute clean_data/results/summary.md's coverage table, NFW line and 'Errors vs n'
    table (CC.summary_table, as clean summarize.py does) from load_clean() and compare them
    verbatim with the file. strict: AssertionError on any mismatch."""
    text = Path(summary).read_text()
    got = dict(coverage=CC.md_table(coverage(res_clean)[["models", "of", "catalogs"]]))
    if "nfw" in res_clean:
        f = res_clean["nfw"]
        got["nfw"] = (f"NFW alone: gacc {100 * f['gacc']:.1f}%, rho2 {100 * f['rho2']:+.0f}%, "
                      f"rhodm2 {100 * f['rhodm2']:+.0f}%")
    got["errors"] = "## Errors vs n\n\n" + CC.md_table(CC.summary_table(res_clean))
    ok = {k: v in text for k, v in got.items()}
    if strict:
        assert all(ok.values()), f"clean summary differs from {summary}: {ok}"
    return ok


# ---------------------------------------------------------------------------
# noisy shards
# ---------------------------------------------------------------------------

def _chi(pred, y, invsig):
    return np.mean(np.abs(pred - y) * invsig, axis=-1)


def _beta(pred, y_true, y_noisy, invsig):
    """Noise-absorption slope: sum (pred - y_true)(y_noisy - y_true)/sig^2 / sum (y_noisy - y_true)^2/sig^2.
    0 = the prediction ignores the noise, 1 = it reproduces it."""
    dn = (y_noisy - y_true) * invsig                        # = eps
    return np.sum((pred - y_true) * invsig * dn, axis=-1) / np.sum(dn**2, axis=-1)


def _gacc_spread(raw, conv, truth):
    """(M, ...) members of one ensemble -> RMS member deviation from the ensemble mean of the
    Sun-relative 2-kpc field, / |a_true|, averaged over the bubble (ddof = 1): the error the
    member spread would predict for the ensemble's gacc. NaN for one member."""
    if raw["bub_a"].shape[0] < 2:
        return np.nan
    d = (raw["bub_a"] - raw["a_sun"][:, None]) / conv["a_fac"]                  # (K, P, 3)
    dev = np.sum((d - d.mean(0)) ** 2, axis=(0, 2)) / (d.shape[0] - 1)         # (P,)
    return float(np.mean(np.sqrt(dev) / np.linalg.norm(truth["bub_a"], axis=1)))


CAT_DATA = ("chi_noise", "sum_inv_sig2", "n_eff_w", "n_eff_iv", "mean_inv_sig", "n_sigmin")


def process_noisy_shard(path: Path, truth: dict, cache_dir: Path) -> dict:
    """One noisy shard -> both variants' member / ensemble rows and curves, the stop / cat / pull
    tables and the chi trajectories. One cache pickle per shard (both variants), keyed by
    stem + mtime + size + truth flag + versions; stale pickles of the same stem are removed."""
    path, cache_dir = Path(path), Path(cache_dir)
    st = path.stat()
    key = (f"{path.stem}_{int(st.st_mtime)}_{st.st_size}_{'x' if 'vc' in truth else 'n'}"
           f"_v{CC.CACHE_VERSION}.{CACHE_VERSION}.pkl")
    cpath = cache_dir / key
    if cpath.exists():
        with open(cpath, "rb") as fh:
            return pickle.load(fh)
    z = np.load(path)
    conv = json.loads(str(z["config"]))
    n, seeds, M = int(z["n"]), z["seeds"], int(z["members"])
    cats = np.asarray(z["catalogs"])
    cat_of, mem_of = seeds[:, 0], seeds[:, 1]
    B, n_cat = len(seeds), len(cats)
    assert (np.array_equal(cat_of, np.repeat(cats, M))
            and np.array_equal(mem_of, np.tile(np.arange(M), n_cat))), f"{path.name}: not catalog-major"
    has_twin = conv.get("clean_twin") is not None
    chi_star = np.float32(conv["chi_star"])                 # the latch compared float32 chi to it
    chi, chi_ens = z["chi"], z["chi_ens"]                   # (epochs, B), (epochs, n_cat)
    epochs = chi.shape[0]
    e_chi, crossed = z["e_chi"].astype(np.int64), z["crossed"].astype(bool)

    # --- per-catalog data, broadcast to members (catalog-major) ---
    sig = z["sigma_mmsyr"].astype(np.float64)               # (n_cat, n)
    cat_data = dict(chi_noise=z["chi_noise"].astype(np.float64),
                    sum_inv_sig2=z["sum_inv_sig2"].astype(np.float64),
                    n_eff_w=z["n_eff_w"].astype(np.float64), n_eff_iv=z["n_eff_iv"].astype(np.float64),
                    mean_inv_sig=z["mean_inv_sig"].astype(np.float64),
                    n_sigmin=np.sum(sig == sigma_pool().min(), axis=1))      # copies of J1713+0747
    y_noisy, y_true, invsig = (z[k].astype(np.float64) for k in ("y_noisy", "y_true", "invsig"))
    rep = lambda a: np.repeat(a, M, axis=0)                 # noqa: E731  (n_cat, ...) -> (B, ...)
    preds = {v: z[f"pred_{v}"].astype(np.float64) for v in VARIANTS}
    if "pred_clean" in z.files:
        preds["twin"] = z["pred_clean"].astype(np.float64)

    # --- stop table: latch consistency and post-hoc chi / beta per model ---
    below = chi <= chi_star
    first = np.where(below.any(0), below.argmax(0), epochs - 1)
    raw = {v: {k: z[f"{k}_{v}"].astype(np.float64) for k in RAW_KEYS if f"{k}_{v}" in z.files}
           for v in VARIANTS}
    same = np.ones(B, dtype=bool)
    for k in raw["chi"]:
        a, b = raw["chi"][k].reshape(B, -1), raw["end"][k].reshape(B, -1)
        same &= np.all((a == b) | (np.isnan(a) & np.isnan(b)), axis=1)
    stop = dict(n=n, catalog=cat_of, member=mem_of, has_twin=has_twin, e_chi=e_chi, crossed=crossed,
                chi_end=z["chi_end"].astype(np.float64), chi_min=z["chi_min"].astype(np.float64),
                chi_at_echi=chi[e_chi, np.arange(B)].astype(np.float64),
                latch_ok=(first == e_chi) & (below.any(0) == crossed), keys_same=same)
    for v in ("chi", "end", "twin"):
        p = preds.get(v)
        stop[f"chi_post_{v}"] = _chi(p, rep(y_noisy), rep(invsig)) if p is not None else np.full(B, np.nan)
        stop[f"chi_true_{v}"] = _chi(p, rep(y_true), rep(invsig)) if p is not None else np.full(B, np.nan)
        stop[f"beta_{v}"] = (_beta(p, rep(y_true), rep(y_noisy), rep(invsig)) if p is not None
                             else np.full(B, np.nan))
    stop["chi_twin"] = stop["chi_post_twin"]
    stop.update({k: rep(v) for k, v in cat_data.items()})
    stop = pd.DataFrame(stop)

    # --- both variants: members, disjoint-K-subset ensembles, curves (= CC.process_shard) ---
    variants = {}
    for v in VARIANTS:
        m, cv = CC.metrics(raw[v], conv, truth)
        mem = pd.DataFrame(dict(n=n, catalog=cat_of, member=mem_of, variant=v, **m))
        mem = pd.concat([mem, stop.drop(columns=["n", "catalog", "member"])], axis=1)
        ens_rows, ens_curves = [], {}
        for K in ENS_K:           # every disjoint K-subset of a catalog's members (10/K per catalog);
            assert MEMBERS % K == 0   # only complete subsets (a 2-member smoke shard forms K = 1, 2)
            sel = [(c, s) for c in cats for s in range(MEMBERS // K)
                   if np.count_nonzero((cat_of == c) & (mem_of // K == s)) == K]
            if not sel:
                continue
            masks = [(cat_of == c) & (mem_of // K == s) for c, s in sel]
            avg = {k: np.stack([raw[v][k][mk].mean(0) for mk in masks]) for k in raw[v]}
            me, ce = CC.metrics(avg, conv, truth)
            spread = [_gacc_spread({k: raw[v][k][mk] for k in ("bub_a", "a_sun")}, conv, truth)
                      for mk in masks]
            ens_rows.append(pd.DataFrame(dict(n=n, catalog=[c for c, _ in sel], subset=[s for _, s in sel],
                                              K=K, variant=v, **me, gacc_spread=spread)))
            ens_curves[K] = ce
        variants[v] = dict(members=mem, ensembles=pd.concat(ens_rows, ignore_index=True),
                           curves=cv, ens_curves=ens_curves)

    # --- per-catalog table: crossing counts, ensemble chi (per epoch and post hoc), beta ---
    mem_chi = chi.astype(np.float64).reshape(epochs, n_cat, M).mean(-1)      # mean member chi
    below_e = chi_ens <= chi_star
    cat = dict(n=n, catalog=cats, members=M, has_twin=has_twin, **cat_data,
               n_crossed=crossed.reshape(n_cat, M).sum(1),
               all_crossed=crossed.reshape(n_cat, M).all(1), any_crossed=crossed.reshape(n_cat, M).any(1),
               e_chi_med=np.median(e_chi.reshape(n_cat, M), axis=1),
               chi_ens_last=chi_ens[-1].astype(np.float64), chi_ens_min=chi_ens.min(0).astype(np.float64),
               e_chi_ens=np.where(below_e.any(0), below_e.argmax(0), epochs - 1),
               crossed_ens=below_e.any(0), chi_mem_end_mean=mem_chi[-1].astype(np.float64),
               jensen_excess=np.max(chi_ens.astype(np.float64) - mem_chi, axis=0),
               jensen_rel=np.max(chi_ens.astype(np.float64) / mem_chi - 1.0, axis=0))
    for v in ("chi", "end", "twin"):
        p = preds.get(v)
        pe = p.reshape(n_cat, M, -1).mean(1) if p is not None else None       # ensemble-mean prediction
        cat[f"ens_chi_post_{v}"] = _chi(pe, y_noisy, invsig) if pe is not None else np.full(n_cat, np.nan)
        cat[f"ens_chi_true_{v}"] = _chi(pe, y_true, invsig) if pe is not None else np.full(n_cat, np.nan)
        cat[f"ens_beta_{v}"] = _beta(pe, y_true, y_noisy, invsig) if pe is not None else np.full(n_cat, np.nan)
    for v in VARIANTS:
        e10 = variants[v]["ensembles"]
        e10 = e10[e10.K == MEMBERS].set_index("catalog")["gacc_spread"]
        cat[f"gacc_spread_{v}"] = e10.reindex(cats).to_numpy(np.float64)
    cat = pd.DataFrame(cat)

    # --- pulls by sigma decile (fixed 47-pulsar edges), per model ---
    dec = sig_decile(sig)                                                     # (n_cat, n)
    onehot = (dec[..., None] == np.arange(10)).astype(np.float64)            # (n_cat, n, 10)
    count = onehot.sum(1)                                                     # (n_cat, 10)
    pull_rows = []
    for v, p in dict(preds, truth=rep(y_true)).items():
        pull = (p - rep(y_noisy)) * rep(invsig)                               # (B, n)
        w = rep(onehot)
        with np.errstate(invalid="ignore", divide="ignore"):
            mabs = np.einsum("bi,bik->bk", np.abs(pull), w) / rep(count)
            rms = np.sqrt(np.einsum("bi,bik->bk", pull**2, w) / rep(count))
        pull_rows.append(pd.DataFrame(dict(
            n=n, catalog=np.repeat(cat_of, 10), member=np.repeat(mem_of, 10), variant=v,
            decile=np.tile(np.arange(10), B), count=rep(count).ravel().astype(np.int64),
            pull_mabs=mabs.ravel(), pull_rms=rms.ravel())))

    x_cat = z["x_cat"]                                                        # (n_cat, n, 3) kpc
    res = dict(n=n, conv=conv, has_twin=has_twin, variants=variants, stop=stop, cat=cat,
               pulls=pd.concat(pull_rows, ignore_index=True),
               chi=chi, chi_ens=chi_ens, chi_star=float(conv["chi_star"]), epochs=epochs,
               hist=z["hist"], hist_epochs=z["hist_epochs"], hist_cols=list(z["hist_cols"]),
               data=dict(catalog=cats, pool_idx=z["pool_idx"], sigma_mmsyr=sig,
                         eps_std=z["eps_std"].astype(np.float64)),
               R_gal=np.hypot(x_cat[..., 0], x_cat[..., 1]).ravel(),
               r_sun=np.linalg.norm(x_cat - CC.OBSERVER, axis=-1).ravel(),
               seconds=float(z["seconds"]), device=str(z["device"]))
    cache_dir.mkdir(parents=True, exist_ok=True)
    for old in cache_dir.glob(f"{path.stem}_*.pkl"):
        old.unlink()
    with open(cpath, "wb") as fh:
        pickle.dump(res, fh)
    return res


def load_noisy(results=RESULTS, cache_dir=None, verbose=True) -> dict:
    """Everything on disk now (module docstring for the structure). cache_dir defaults to
    <results>/cache. Works on partial runs, on shards without a clean twin and on shards with
    fewer than 10 members (ensembles then only for the complete K-subsets)."""
    truth = load_truth()
    files = _shard_files(results)
    cdir = Path(cache_dir) if cache_dir is not None else Path(results) / "cache"
    parts = [process_noisy_shard(p, truth, cdir) for p in files]
    out = dict(truth=truth, files=files, variants=VARIANTS, chi_star=CHI_STAR,
               stop=pd.DataFrame(), cat=pd.DataFrame(), pulls=pd.DataFrame(),
               chi_traj={}, chi_ens_traj={}, data={})
    nfw = load_nfw(truth)
    for v in VARIANTS:
        vp = [dict(p["variants"][v], hist=p["hist"], hist_epochs=p["hist_epochs"],
                   hist_cols=p["hist_cols"], conv=p["conv"], n=p["n"], R_gal=p["R_gal"],
                   r_sun=p["r_sun"], seconds=p["seconds"]) for p in parts]
        out[v] = _assemble(vp, truth, files)
        out[v].update(nfw)
    out.update(nfw)
    for k in ("members", "ensembles"):
        out[k] = pd.concat([out[v][k] for v in VARIANTS], ignore_index=True)
    for k in ("hist", "hist_ep", "hist_epochs", "hist_cols", "conv", "R_gal", "r_sun", "seconds"):
        if k in out["chi"]:
            out[k] = out["chi"][k]
    if parts:
        out["chi_star"] = parts[0]["chi_star"]
        for k in ("stop", "cat", "pulls"):
            out[k] = pd.concat([p[k] for p in parts], ignore_index=True)
        for n in sorted({p["n"] for p in parts}):
            ps = [p for p in parts if p["n"] == n]
            if len({p["epochs"] for p in ps}) != 1:
                raise ValueError(f"n={n}: shards with different epoch counts {[p['epochs'] for p in ps]}")
            out["chi_traj"][n] = np.concatenate([p["chi"] for p in ps], axis=1)
            out["chi_ens_traj"][n] = np.concatenate([p["chi_ens"] for p in ps], axis=1)
            out["data"][n] = {k: np.concatenate([p["data"][k] for p in ps]) for k in ps[0]["data"]}
    if verbose:
        print(coverage(out).to_string())
    return out


def coverage(res) -> pd.DataFrame:
    """Models and catalogs on disk per n, vs the planned 1000 / 100 (noisy: + crossed fraction)."""
    noisy = "variants" in res
    mem = res["chi"]["members"] if noisy else res["members"]
    rows = []
    for n in N_GRID:
        sel = mem[mem.n == n] if len(mem) else mem
        r = dict(n=n, models=len(sel), of=N_CATALOGS * MEMBERS,
                 catalogs=sel.catalog.nunique() if len(sel) else 0)
        if noisy:
            r["crossed"] = round(float(sel.crossed.mean()), 3) if len(sel) else np.nan
            r["twins"] = int(sel.has_twin.sum()) if len(sel) else 0
        rows.append(r)
    return pd.DataFrame(rows).set_index("n")


def missing_shards(results=RESULTS):
    have = {p.stem for p in _shard_files(results)}
    return [(n, ch) for n in N_GRID for ch in range(N_CATALOGS // CHUNK)
            if f"n{n:04d}_c{ch * CHUNK:03d}-{ch * CHUNK + CHUNK - 1:03d}" not in have]


# ---------------------------------------------------------------------------
# invariants (PLAN.md section 10) and the twin pairing
# ---------------------------------------------------------------------------

def invariants(noisy, rel_tol=1e-4) -> dict:
    """Counts of violations (all 0 for paper use): latch (e_chi = first crossing of the stored chi,
    crossed = any crossing), never-crossed chi-keys == end-keys, Jensen (ensemble chi <= mean
    member chi (1 + 1e-6), every epoch), post-hoc chi of pred_chi / pred_end vs chi[e_chi] /
    chi[-1], and of the catalog-mean pred_end vs the scan's last chi_ens (ens_posthoc_bad)."""
    s, c = noisy["stop"], noisy["cat"]
    if not len(s):
        return dict(models=0)
    return dict(
        shards=len(noisy["files"]), models=len(s),
        latch_bad=int((~s.latch_ok).sum()),
        keys_bad=int((~s.crossed & ~s.keys_same).sum()),
        jensen_bad=int((c.jensen_rel > JENSEN_REL_TOL).sum()),
        posthoc_chi_bad=int((np.abs(s.chi_post_chi / s.chi_at_echi - 1) > rel_tol).sum()),
        posthoc_end_bad=int((np.abs(s.chi_post_end / s.chi_end - 1) > rel_tol).sum()),
        ens_posthoc_bad=int((np.abs(c.ens_chi_post_end / c.chi_ens_last - 1) > rel_tol).sum()),
        max_posthoc_rel=float(np.nanmax(np.abs(s.chi_post_chi / s.chi_at_echi - 1))))


def pairing_check(results=RESULTS, clean_shards=CLEAN_RESULTS / "shards") -> pd.DataFrame:
    """Per noisy shard: does its clean twin exist, and are seeds / catalogs / x_cat / pool_idx
    identical (the pairing asserts; reads only those small npz members)."""
    rows = []
    for p in _shard_files(results):
        z = np.load(p)
        tw = Path(clean_shards) / p.name
        r = dict(shard=p.stem, has_twin=json.loads(str(z["config"])).get("clean_twin") is not None,
                 twin_file=tw.exists())
        if tw.exists():
            zc = np.load(tw)
            for k in ("seeds", "catalogs", "x_cat", "pool_idx"):
                r[f"{k}_eq"] = bool(np.array_equal(z[k], zc[k]))
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# paired differences, stopping statistics
# ---------------------------------------------------------------------------

def level_df(res, level="ind") -> pd.DataFrame:
    """'ind' -> members; 'ens{K}' -> the K-member ensembles (K = 10: one per catalog)."""
    if level == "ind":
        return res["members"]
    e = res["ensembles"]
    return e[e.K == int(level.removeprefix("ens"))] if len(e) else e


def _default_cols(sun_r=SUN_R):
    return (["gacc", "acc", "dex"] + [f"rho{R:g}" for R in sun_r] + [f"rhodm{R:g}" for R in sun_r])


def paired(noisy, clean, cols=None, level="ind") -> pd.DataFrame:
    """Twin-paired differences on (n, catalog, member) ('ind') or (n, catalog) ('ens10'), for the
    noisy models whose shard has a clean twin (has_twin):
       {col}_chi, {col}_end, {col}_clean
       d_noise_{col} = end - clean   (cost of realistic noise, with sigma-weighting)
       d_stop_{col}  = chi - end     (effect of chi-stop)
       d_total_{col} = chi - clean   (end to end: the paper's number)
    Signed columns (rho*, rhodm*) also get dabs_{noise,stop,total}_{col} on |error|.
    Plus crossed / e_chi ('ind') or n_crossed / all_crossed ('ens10'). Asserts complete pairs."""
    cols = list(cols) if cols is not None else _default_cols()
    key = ["n", "catalog", "member"] if level == "ind" else ["n", "catalog"]
    twin = noisy["stop"][noisy["stop"].has_twin] if len(noisy["stop"]) else noisy["stop"]
    if not len(twin):
        print("paired: no noisy shard with a clean twin")
        return pd.DataFrame()
    tk = twin[key].drop_duplicates()
    parts = {}
    for tag, res in (("chi", noisy["chi"]), ("end", noisy["end"]), ("clean", clean)):
        d = level_df(res, level)[key + cols]
        assert not d.duplicated(key).any(), f"paired: duplicate {key} in {tag}"
        d = tk.merge(d, on=key, how="left", indicator=True)
        miss = int((d.pop("_merge") != "both").sum())
        assert miss == 0 and len(d) == len(tk), f"paired: {tag} is missing {miss} of {len(tk)} twins"
        parts[tag] = d.set_index(key).add_suffix(f"_{tag}")
    out = parts["chi"].join(parts["end"]).join(parts["clean"])
    for c in cols:
        ch, en, cl = out[f"{c}_chi"], out[f"{c}_end"], out[f"{c}_clean"]
        out[f"d_noise_{c}"], out[f"d_stop_{c}"], out[f"d_total_{c}"] = en - cl, ch - en, ch - cl
        if c.startswith("rho"):
            out[f"dabs_noise_{c}"] = en.abs() - cl.abs()
            out[f"dabs_stop_{c}"] = ch.abs() - en.abs()
            out[f"dabs_total_{c}"] = ch.abs() - cl.abs()
    extra = (twin.set_index(key)[["crossed", "e_chi"]] if level == "ind"
             else noisy["cat"].set_index(key)[["n_crossed", "all_crossed"]])
    return out.join(extra).reset_index()


def _q(v, q):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if v.size else np.nan


def _spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan, np.nan
    r = spearmanr(a[ok], b[ok])
    return float(r.statistic), float(r.pvalue)


def stop_stats(noisy) -> pd.DataFrame:
    """Per n (index): models; crossed (member fraction); cat_all / cat_any / cat_none (fraction of
    catalogs with all / any / none of their members crossed); e_chi_q{5..95} among crossers;
    chi_end_q*, chi_min_q*; noncross_above_noise (fraction of non-crossers with chi_end >
    chi_noise); rho_echi_noise (Spearman e_chi vs chi_noise over models, e_chi censored at
    epochs-1) and rho_echi_noise_cat / p_echi_noise_cat (catalog-level: median member e_chi; the
    members share chi_noise, so this is the honest p); rho_err_noise_cat / p_err_noise_cat (same
    for the catalog's median chi-stop gacc); ens_chi_chi_q* / ens_chi_end_q50 (post-hoc
    chi of the catalog-mean prediction); crossed_ens and e_chi_ens_q50 (an ensemble-level rule);
    chi_twin_q50 / twin_below (fraction of clean twins with chi <= chi*, among the models that
    have one); beta_{chi,end}_q50, ens_beta_chi_q50; jensen_bad, latch_bad."""
    s, c, mem = noisy["stop"], noisy["cat"], noisy["chi"]["members"]
    rows = []
    if not len(s):
        return pd.DataFrame()
    cs = noisy["chi_star"]
    for n in sorted(s.n.unique()):
        d, dc = s[s.n == n], c[c.n == n]
        r = dict(n=n, models=len(d), crossed=float(d.crossed.mean()),
                 cat_all=float(dc.all_crossed.mean()), cat_any=float(dc.any_crossed.mean()),
                 cat_none=float((~dc.any_crossed).mean()))
        for q in QS:
            r[f"e_chi_q{q}"] = _q(d.e_chi[d.crossed], q)
        for col in ("chi_end", "chi_min"):
            for q in QS:
                r[f"{col}_q{q}"] = _q(d[col], q)
        nc = d[~d.crossed]
        r["noncross_above_noise"] = float((nc.chi_end > nc.chi_noise).mean()) if len(nc) else np.nan
        r["rho_echi_noise"] = _spearman(d.e_chi, d.chi_noise)[0]
        r["rho_echi_noise_cat"], r["p_echi_noise_cat"] = _spearman(dc.e_chi_med, dc.chi_noise)
        g = mem[mem.n == n].groupby("catalog").gacc.median().reindex(dc.catalog)
        r["rho_err_noise_cat"], r["p_err_noise_cat"] = _spearman(g, dc.chi_noise)
        for q in QS:
            r[f"ens_chi_chi_q{q}"] = _q(dc.ens_chi_post_chi, q)
        r["ens_chi_end_q50"] = _q(dc.ens_chi_post_end, 50)
        r["crossed_ens"] = float(dc.crossed_ens.mean())
        r["e_chi_ens_q50"] = _q(dc.e_chi_ens[dc.crossed_ens], 50)
        r["chi_twin_q50"] = _q(d.chi_twin, 50)
        tw = d.chi_twin.dropna()                            # models without a clean twin: not counted
        r["twin_below"] = float((tw <= cs).mean()) if len(tw) else np.nan
        for col in ("beta_chi", "beta_end"):
            r[f"{col}_q50"] = _q(d[col], 50)
        r["ens_beta_chi_q50"] = _q(dc.ens_beta_chi, 50)
        r["jensen_bad"] = int((dc.jensen_rel > JENSEN_REL_TOL).sum())
        r["latch_bad"] = int((~d.latch_ok).sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index("n")


# ---------------------------------------------------------------------------
# error budget with the baryon term, crossover, n_equiv, coverage, LOO
# ---------------------------------------------------------------------------

def _by_catalog(df, col):
    """-> (catalogs, (n_cat, max rows per catalog) NaN-padded values), rows sorted by catalog."""
    g = {c: v[col].to_numpy(np.float64) for c, v in df.groupby("catalog")}
    cats = np.array(sorted(g))
    E = np.full((len(cats), max(len(v) for v in g.values())), np.nan)
    for i, c in enumerate(cats):
        E[i, :len(g[c])] = g[c]
    return cats, E


def _pct(X, qs):
    """Row-wise percentiles (nan-aware only when needed: np.nanpercentile is slow)."""
    return (np.nanpercentile if np.isnan(X).any() else np.percentile)(X, qs, axis=1)


def _run_res(run, noisy, clean):
    return clean if run == "clean" else noisy[run.split("_", 1)[1]]


def budget_table(res_noisy, res_clean, R_list=(0.5, 2, 4), runs=("noisy_chi", "clean"),
                 levels=("ind", "ens10"), n_boot=N_BOOT, seed=BOOT_SEED, ps=CONV_PS) -> pd.DataFrame:
    """rho_DM error budget per (run, level, n, R); run in noisy_chi / noisy_end / clean. Fractions:
       bias            median error; bias_lo / bias_hi: 68% catalog-cluster bootstrap CI
       sigma_pinn      (q84 - q16) / 2 across all models (catalogs x members); sigma_lo / hi: CI
       sigma_b         0.1 rho_b / rho_DM (shared, fully correlated: no sqrt(K))
       total           hypot(sigma_pinn, sigma_b); rms_incl_bias = hypot(bias, total) (table only)
       cq5 .. cq95     quantiles of the baryon-convolved error distribution (conv_quantiles)
       baryon_dominated  sigma_b > sigma_pinn; crossed: member crossed fraction (noisy runs)
    Bootstrap: catalogs resampled with replacement (n_boot draws, fixed seed); the same draws for
    every n, run and level (catalog c shares its trial pool across n), so differences and the
    crossover are paired. attrs['boot'][(run, level, R)] = (ns, sigma_pinn draws (n_boot, len(ns)))."""
    truth = res_clean["truth"]
    sb = sb_sun(truth)
    U = np.random.default_rng(seed).integers(0, 2**62, size=(n_boot, N_CATALOGS))
    rows, boot = [], {}
    for run in runs:
        res = _run_res(run, res_noisy, res_clean)
        stop = res_noisy["stop"] if run != "clean" else None
        for level in levels:
            df = level_df(res, level)
            if not len(df):
                continue
            for R in R_list:
                col, s = f"rhodm{R:g}", sb[float(R)]
                ns = sorted(df.n.unique())
                S = np.full((n_boot, len(ns)), np.nan)
                for j, n in enumerate(ns):
                    cats, E = _by_catalog(df[df.n == n], col)
                    e = E[np.isfinite(E)]
                    q16, q50, q84 = np.percentile(e, (16, 50, 84))
                    bq = _pct(E[U[:, :len(cats)] % len(cats)].reshape(n_boot, -1), (16, 50, 84))
                    S[:, j] = (bq[2] - bq[0]) / 2
                    sp = (q84 - q16) / 2
                    cq = conv_quantiles(e, s, ps)
                    rows.append(dict(
                        run=run, level=level, n=int(n), R=float(R), models=int(e.size), catalogs=len(cats),
                        bias=q50, bias_lo=np.percentile(bq[1], 16), bias_hi=np.percentile(bq[1], 84),
                        sigma_pinn=sp, sigma_lo=np.percentile(S[:, j], 16), sigma_hi=np.percentile(S[:, j], 84),
                        sigma_b=s, total=np.hypot(sp, s), rms_incl_bias=np.hypot(q50, np.hypot(sp, s)),
                        **{f"cq{round(100 * p)}": v for p, v in zip(ps, cq)},
                        baryon_dominated=bool(s > sp),
                        crossed=float(stop[stop.n == n].crossed.mean()) if stop is not None else np.nan))
                boot[(run, level, float(R))] = (np.asarray(ns), S)
    out = pd.DataFrame(rows)
    out.attrs.update(boot=boot, n_boot=n_boot, seed=seed)
    return out


def _cross_n(ns, d):
    """First n with d = sigma_pinn - sigma_b <= 0, log-n interpolated -> (n*, status)."""
    i = np.flatnonzero(d <= 0)
    if not i.size:
        return np.inf, "none"
    i = i[0]
    if i == 0:
        return float(ns[0]), "below_range"
    f = d[i - 1] / (d[i - 1] - d[i])
    return float(np.exp(np.log(ns[i - 1]) + f * (np.log(ns[i]) - np.log(ns[i - 1])))), "interp"


def crossover(budget, boot=None) -> pd.DataFrame:
    """Per (run, level, R): n_cross = first n where sigma_pinn <= sigma_b (log-n interpolation);
    status interp / below_range (already at the smallest n: n_cross = that n) / none (never: inf);
    nonmonotonic = sigma_pinn rises above sigma_b again after the first crossing; n_cross_lo / hi =
    68% bootstrap CI over the paired draws of budget_table (NaN where the draw never crosses), with
    the fraction of draws below_range / none."""
    boot = boot if boot is not None else budget.attrs.get("boot", {})
    rows = []
    for (run, level, R), d in budget.groupby(["run", "level", "R"], sort=False):
        d = d.sort_values("n")
        ns, diff = d.n.to_numpy(float), (d.sigma_pinn - d.sigma_b).to_numpy()
        n_x, status = _cross_n(ns, diff)
        i0 = np.flatnonzero(diff <= 0)
        r = dict(run=run, level=level, R=R, n_cross=n_x, status=status,
                 nonmonotonic=bool(i0.size and np.any(diff[i0[0] + 1:] > 0)))
        if (run, level, R) in boot:
            bns, S = boot[(run, level, R)]
            assert np.array_equal(bns, ns)
            draws = [_cross_n(ns, S[b] - d.sigma_b.to_numpy()) for b in range(len(S))]
            nb = np.array([x for x, _ in draws])
            st = np.array([s for _, s in draws])
            with np.errstate(invalid="ignore"):                 # inf (never crosses) in the draws
                lo, hi = np.percentile(nb, (16, 84))
            r.update(n_cross_lo=lo if np.isfinite(lo) else np.nan, n_cross_hi=hi if np.isfinite(hi) else np.nan,
                     boot_below=float(np.mean(st == "below_range")), boot_none=float(np.mean(st == "none")))
        rows.append(r)
    return pd.DataFrame(rows)


def n_equiv(noisy, clean, col="gacc", level="ind", variant="chi") -> pd.DataFrame:
    """Per noisy n: the clean n whose median `col` equals the noisy (chi-stop) median, by linear
    interpolation in log n on the clean median curve (first bracketing segment). status interp /
    below_grid (worse than clean at the smallest n) / above_grid (better than at the largest);
    n_equiv NaN out of range. clean_monotonic flags a non-monotonic clean curve."""
    qc = level_df(clean, level).groupby("n")[col].median()
    qn = level_df(noisy[variant], level).groupby("n")[col].median()
    x, y = np.log(qc.index.to_numpy(float)), qc.to_numpy()
    mono = bool(np.all(np.diff(y) <= 0) or np.all(np.diff(y) >= 0))
    rows = []
    for n, t in qn.items():
        ne, status = np.nan, None
        for i in range(len(y) - 1):
            a, b = y[i] - t, y[i + 1] - t
            if a == 0 or a * b < 0 or b == 0:
                f = 0.0 if a == 0 else a / (a - b)
                ne, status = float(np.exp(x[i] + f * (x[i + 1] - x[i]))), "interp"
                break
        if status is None:
            status = "below_grid" if (t - y[0]) * (y[0] - y[-1]) > 0 else "above_grid"
        rows.append(dict(n=n, noisy_median=t, n_equiv=ne, status=status, clean_monotonic=mono))
    return pd.DataFrame(rows).set_index("n") if rows else pd.DataFrame()


def coverage_check(res, cols=("gacc", "rho2", "rhodm2"), K=MEMBERS) -> pd.DataFrame:
    """Per n: fraction of catalogs whose K-member ensemble error is covered by its member spread.
    Signed cols: |e_ens| <= std of the K member errors (ddof = 1). gacc: gacc_ens <= gacc_spread
    (RMS member deviation of the Sun-relative field; noisy loader only, NaN for clean).
    Ensembles average init noise only (all members see one noisy catalog), so this under-covers."""
    mem, ens = res["members"], level_df(res, f"ens{K}")
    if not len(ens):
        return pd.DataFrame()
    rows = []
    for n in sorted(ens.n.unique()):
        e = ens[ens.n == n].set_index("catalog")
        m = mem[mem.n == n]
        r = dict(n=n, catalogs=len(e))
        for col in cols:
            if col == "gacc":
                r[f"cover_{col}"] = (float((e.gacc <= e.gacc_spread).mean())
                                     if "gacc_spread" in e and e.gacc_spread.notna().any() else np.nan)
            else:
                sd = m.groupby("catalog")[col].std(ddof=1).reindex(e.index)
                r[f"cover_{col}"] = float((e[col].abs() <= sd).mean())
        rows.append(r)
    return pd.DataFrame(rows).set_index("n")


def loo_reproduction(noisy, loo_shards=LOO_SHARDS, ns=(50, 100, 150, 200), cats=range(10),
                     expect=33, flag_below=28) -> pd.DataFrame:
    """Catalogs 0-9 carry the LOO runs' noisy data (same trial pools, sigma and eps seeds; checked
    per row: same_data). The LOO chi-stop model (loo_vs_chi seeds) behaves like an 11th member, so
    its gacc_b2 at its e_chi should fall inside the 10-member min-max of this run's chi-variant
    gacc for ~33 of 40 (n, catalog). attrs: inside, compared, flag (inside < flag_below scaled
    to the rows compared)."""
    mem = noisy["chi"]["members"]
    rows = []
    for n in ns:
        for c in cats:
            sh = Path(loo_shards) / f"n{n:04d}_t{c:02d}.npz"
            g = mem[(mem.n == n) & (mem.catalog == c)].gacc if len(mem) else pd.Series(dtype=float)
            if not sh.exists() or not len(g):
                rows.append(dict(n=n, catalog=c, status="missing_loo" if not sh.exists() else "missing_noisy"))
                continue
            z = np.load(sh)
            full, fc, e = z["full"], list(z["full_cols"]), int(z["e_chi"])
            lg = float(full[min(e, len(full) - 1), fc.index("gacc_b2")])
            d = noisy["data"][n]
            j = np.flatnonzero(d["catalog"] == c)[0]
            same = bool(np.array_equal(z["pool_idx"], d["pool_idx"][j])
                        and np.array_equal(z["sigma_mmsyr"], d["sigma_mmsyr"][j])
                        and np.array_equal(z["eps_std"], d["eps_std"][j]))
            st = noisy["stop"]
            st = st[(st.n == n) & (st.catalog == c)]
            rows.append(dict(n=n, catalog=c, status="ok", loo_e_chi=e, loo_crossed=bool(z["chi_crossed"]),
                             loo_epochs=len(full), loo_gacc=lg, mem_min=float(g.min()), mem_max=float(g.max()),
                             members=len(g), inside=bool(g.min() <= lg <= g.max()), same_data=same,
                             e_chi_med=float(st.e_chi.median()), crossed=float(st.crossed.mean())))
    out = pd.DataFrame(rows)
    ok = out[out.status == "ok"] if len(out) else out
    inside, comp = (int(ok.inside.sum()), len(ok)) if len(ok) else (0, 0)
    out.attrs.update(inside=inside, compared=comp, expect=f"~{expect}/40",
                     flag=bool(comp and inside < flag_below * comp / 40))
    return out


def savefig(fig, name, figs=FIGS):
    figs = Path(figs)
    figs.mkdir(exist_ok=True)
    fig.savefig(figs / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(figs / f"{name}.png", bbox_inches="tight", dpi=200)
    return figs / f"{name}.pdf"


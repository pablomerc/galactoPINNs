"""Shared loader and plotting helpers for the clean-data notebooks.

load_results() reads whatever shards exist in results/shards/ (so the notebooks work
on partial runs), turns each model's raw predictions into the paper metrics, and forms
the ensembles by averaging the raw predictions of a catalog's members. Every raw
quantity is linear in the potential (a = -grad phi, Gauss fluxes, ring-mean a_R, the
Laplacian), so averaging them is exactly evaluating the ensemble-mean potential.

Metrics (truth = FIRE particles, never used in training):
  gacc      2-kpc bubble, Sun-relative: mean |(a-a_sun)_pred - (a-a_sun)_true| / |a_true|
  acc       same, absolute field (carries the model's Sun offset)
  rho{R}    signed fractional error of <rho_tot> in the R kpc Sun sphere (Gauss law)
  rhodm{R}  same for rho_DM = <rho_tot>_pred - <rho_b>_true, vs <rho_DM>_true
  dex       median |log10 rho_pred/rho_true| over midplane pixels within 2 kpc
  vc        v_c(R) = sqrt(R <-a_R>_phi) on midplane rings R = 2..20 kpc [km/s]
  line_rho  <rho_tot> in 0.5-kpc spheres on the Sun-GC line, R = 4.1..12.1 kpc
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
INPUTS = V2 / "loo_inputs"
RESULTS = HERE / "results"
FIGS = HERE / "figs"

N_GRID = (50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000)
N_CATALOGS, MEMBERS, CHUNK = 100, 10, 10
ENS_K = (1, 2, 5, 10)
N_SECTORS = 36                      # = train_clean.N_SECTORS: 10-degree azimuthal sectors
SUN_SECTORS = [17, 18]              # phi in [170, 190) deg: the 20-degree wedge centred on the Sun
_PHI_W = np.deg2rad(np.arange(10 * SUN_SECTORS[0], 10 * (SUN_SECTORS[-1] + 1)) + 0.5)
SUN_RHAT = np.array([np.cos(_PHI_W).mean(), np.sin(_PHI_W).mean(), 0.0])   # mean outward R-hat of the wedge
KPCMYR_TO_KMS = 977.79222           # 1 kpc/Myr in km/s
KPCMYR2_TO_MMSYR = 977.79222        # 1 kpc/Myr^2 in mm/s/yr
R_EVAL, LIM, NG = 2.0, 6.0, 120     # loo_vs_chi midplane grid
OBSERVER = np.array([-8.1, 0.0, 0.0])

PAPER_PALETTE = ["#638ccc", "#c57c3c", "#ab62c0", "#72a555", "#ca5670"]
INK, REF_GREY = "#1a1a1a", "#7f7f7f"
C_IND, C_ENS = PAPER_PALETTE[0], PAPER_PALETTE[1]


# ---------------------------------------------------------------------------
# truth
# ---------------------------------------------------------------------------

def load_truth(extra=HERE / "inputs" / "truth_extra.npz"):
    zb = np.load(INPUTS / "bubbles_r2.npz")
    zt = np.load(INPUTS / "truth_old1gyr.npz")
    dens = json.loads((INPUTS / "density_truth_bubbles.json").read_text())["R_grid"]
    zg = np.load(INPUTS / "midplane_rho_xy.npz")
    g1 = np.linspace(-LIM, LIM, NG)
    GA, GB = np.meshgrid(g1, g1, indexing="xy")
    rho_t = zg["rho2d|gas|xy"] + zg["rho2d|star|xy"] + zg["rho2d|dark|xy"]
    inb = np.sqrt(GA**2 + GB**2) <= R_EVAL
    pix_rho = np.asarray(rho_t[inb], dtype=np.float64)
    t = dict(
        bub_x=np.asarray(zb[f"x_bubble|{R_EVAL}"]), bub_a=np.asarray(zb[f"a_bubble|{R_EVAL}"]),
        a_obs=np.asarray(zt["a_obs"], dtype=np.float64)[0],
        rho={float(R): {c: dens[R][c][0] for c in ("total", "baryons", "dark")} for R in dens},
        rho_shot={float(R): {c: dens[R][c][1] for c in ("total", "baryons", "dark")} for R in dens},
        pix_rho=np.where(pix_rho > 1e-6, pix_rho, 1.0), pix_ok=pix_rho > 1e-6)
    if Path(extra).exists():
        ze = np.load(extra)
        t.update(ring_R=ze["ring_R"], vc=ze["ring_vc_kms"], line_R=ze["sph_R"],
                 line_rho={c: ze[f"sph_rho|{c}"] for c in ("total", "baryons", "dark", "gas", "star")})
        x, a = ze["ring_x"], ze["ring_a"]                          # (37, 360, 3)
        aR = np.sum(a[..., :2] * x[..., :2], -1) / np.linalg.norm(x[..., :2], axis=-1)
        sec = aR.reshape(aR.shape[0], N_SECTORS, -1).mean(-1)     # (37, 36)
        t["vc_sun"] = _vc(t["ring_R"], sec[:, SUN_SECTORS].mean(-1))
    return t


# ---------------------------------------------------------------------------
# raw predictions -> metrics
# ---------------------------------------------------------------------------

def _vc(R, aR_mean):
    """v_c [km/s] from R [kpc] and an azimuthal mean of a_R [kpc/Myr^2] (outward positive).
    NaN where the mean a_R points outward (v_c^2 < 0: no circular orbit) -- never clipped to 0.
    Inside r_s this happens for <0.2% of models; beyond r_s (input-feature switch) for up to ~50%."""
    vc2 = R * (-aR_mean)
    return np.where(vc2 >= 0, np.sqrt(np.abs(vc2)), np.nan) * KPCMYR_TO_KMS


def metrics(raw: dict, conv: dict, truth: dict) -> dict:
    """raw: stacked (M, ...) predictions in scaled units -> per-model metrics."""
    a_fac = conv["a_fac"]
    bub = raw["bub_a"] / a_fac                              # (M, 2048, 3) kpc/Myr^2
    a_s = raw["a_sun"] / a_fac                              # (M, 3)
    ta, tobs = truth["bub_a"], truth["a_obs"]
    nb = np.linalg.norm(ta, axis=1)
    out = dict(
        acc=np.mean(np.linalg.norm(bub - ta[None], axis=2) / nb, axis=1),
        gacc=np.mean(np.linalg.norm((bub - a_s[:, None]) - (ta - tobs)[None], axis=2) / nb, axis=1),
        sun_off=np.linalg.norm(a_s - tobs[None], axis=1) * KPCMYR2_TO_MMSYR)
    for j, R in enumerate(conv["sun_r"]):
        rho = raw["flux_sun"][:, j] * conv["flux_to_rho_sun"][j]
        tr = truth["rho"][float(R)]
        out[f"rhohat{R:g}"] = rho
        out[f"rho{R:g}"] = (rho - tr["total"]) / tr["total"]
        out[f"rhodm{R:g}"] = (rho - tr["baryons"] - tr["dark"]) / tr["dark"]
    rho_p = raw["lap_pix"] * conv["lap_to_rho"]
    ok = truth["pix_ok"][None] & (rho_p > 0)
    ld = np.where(ok, np.abs(np.log10(np.where(ok, rho_p, 1.0) / truth["pix_rho"][None])), np.nan)
    out["dex"] = np.nanmedian(ld, axis=1)
    out["negfrac"] = np.mean(rho_p <= 0, axis=1)
    curves = {}
    if "ring_R" in truth:
        curves["vc"] = _vc(truth["ring_R"][None], raw["ring_aR"] / a_fac)          # (M, 37)
        if "ring_aR_sec" in raw:                                                  # local: Sun wedge
            # observer-referenced field a - a_pred(x_sun) + a_sun,true (as in gacc): unlike a full ring, a
            # 20-degree wedge does not average out a constant offset, so the soft anchor's drift would leak in
            corr = (tobs[None] - a_s) @ SUN_RHAT                                     # (M,)
            curves["vc_sun"] = _vc(truth["ring_R"][None],
                                   raw["ring_aR_sec"][:, :, SUN_SECTORS].mean(-1) / a_fac + corr[:, None])
        curves["line_rho"] = raw["flux_line"] * conv["flux_to_rho_line"]         # (M, 17)
    return out, curves


RAW_KEYS = ("bub_a", "a_sun", "flux_sun", "flux_line", "ring_aR", "lap_pix", "ring_aR_sec")
CACHE_VERSION = 3                   # bump when process_shard's output changes (v3: observer-referenced vc_sun)


def process_shard(path: Path, truth: dict, cache_dir: Path):
    """One shard -> (member rows, ensemble rows, curves, hist), cached by mtime/size."""
    st = path.stat()
    key = f"{path.stem}_{int(st.st_mtime)}_{st.st_size}_{'x' if 'vc' in truth else 'n'}_v{CACHE_VERSION}.pkl"
    cpath = cache_dir / key
    if cpath.exists():
        with open(cpath, "rb") as fh:
            return pickle.load(fh)
    z = np.load(path)
    conv = json.loads(str(z["config"]))
    n, seeds = int(z["n"]), z["seeds"]                      # seeds: (B, 4) = c, k, init, colloc
    raw = {k: z[k].astype(np.float64) for k in RAW_KEYS if k in z.files}   # ring_aR_sec: newer shards
    m, cv = metrics(raw, conv, truth)
    mem = pd.DataFrame(dict(n=n, catalog=seeds[:, 0], member=seeds[:, 1], **m))
    ens_rows, ens_curves = [], {K: {} for K in ENS_K}
    cats = np.unique(seeds[:, 0])
    for K in ENS_K:               # every disjoint K-subset of a catalog's members (10/K per catalog),
        assert MEMBERS % K == 0   # so K = 1 is all members and no member index is favoured
        sel = [(c, s) for c in cats for s in range(MEMBERS // K)]
        avg = {k: np.stack([raw[k][(seeds[:, 0] == c) & (seeds[:, 1] // K == s)].mean(0)
                            for c, s in sel]) for k in raw}
        me, ce = metrics(avg, conv, truth)
        ens_rows.append(pd.DataFrame(dict(n=n, catalog=[c for c, _ in sel], subset=[s for _, s in sel],
                                          K=K, **me)))
        ens_curves[K] = ce
    x_cat = z["x_cat"]                                       # (n_cat, n, 3) kpc
    res = dict(members=mem, ensembles=pd.concat(ens_rows, ignore_index=True),
               curves=cv, ens_curves=ens_curves, hist=z["hist"], hist_epochs=z["hist_epochs"],
               hist_cols=list(z["hist_cols"]), conv=conv, n=n,
               R_gal=np.hypot(x_cat[..., 0], x_cat[..., 1]).ravel(),
               r_sun=np.linalg.norm(x_cat - OBSERVER, axis=-1).ravel(),
               seconds=float(z["seconds"]), device=str(z["device"]))
    cache_dir.mkdir(parents=True, exist_ok=True)
    for old in cache_dir.glob(f"{path.stem}_*.pkl"):
        old.unlink()
    with open(cpath, "wb") as fh:
        pickle.dump(res, fh)
    return res


def load_results(results=RESULTS, verbose=True):
    """Everything on disk now. Returns a dict with tidy tables and per-n curve arrays:
       members    one row per model (n, catalog, member, metrics...)
       ensembles  one row per (n, catalog, K, subset): mean of members subset*K .. subset*K+K-1
                  (all disjoint K-subsets; K = 10 is one ensemble per catalog)
       curves[n]['vc' | 'vc_sun' | 'line_rho']        (models, R) per member
       ens_curves[n][K]['vc' | 'vc_sun' | 'line_rho'] (catalogs x 10/K, R)
       hist[n]    (n_seg, models, cols) scalar trajectories; nfw = NFW-alone metrics
    """
    truth = load_truth()
    files = sorted(p for p in (Path(results) / "shards").glob("n*_c*.npz") if ".tmp" not in p.name)
    parts = [process_shard(p, truth, Path(results) / "cache") for p in files]
    out = dict(truth=truth, files=files, members=pd.DataFrame(), ensembles=pd.DataFrame(),
               curves={}, ens_curves={}, hist={}, hist_ep={}, R_gal={}, r_sun={}, seconds={})
    if parts:
        out["members"] = pd.concat([p["members"] for p in parts], ignore_index=True)
        out["ensembles"] = pd.concat([p["ensembles"] for p in parts], ignore_index=True)
        out["hist_epochs"], out["hist_cols"] = parts[0]["hist_epochs"], parts[0]["hist_cols"]
        out["conv"] = parts[0]["conv"]
        for n in sorted({p["n"] for p in parts}):
            ps = [p for p in parts if p["n"] == n]
            if "vc" in truth:     # vc_sun only from the shards that carry the sector output
                keys = {"vc", "line_rho", "vc_sun"}
                out["curves"][n] = {k: np.concatenate([p["curves"][k] for p in ps if k in p["curves"]])
                                    for k in keys if any(k in p["curves"] for p in ps)}
                out["ens_curves"][n] = {K: {k: np.concatenate([p["ens_curves"][K][k] for p in ps
                                                               if k in p["ens_curves"][K]])
                                            for k in keys if any(k in p["ens_curves"][K] for p in ps)}
                                        for K in ENS_K}
            out["hist"][n] = np.concatenate([p["hist"] for p in ps], axis=1)
            out["hist_ep"][n] = ps[0]["hist_epochs"]
            out["R_gal"][n] = np.concatenate([p["R_gal"] for p in ps])
            out["r_sun"][n] = np.concatenate([p["r_sun"] for p in ps])
            out["seconds"][n] = sum(p["seconds"] for p in ps)
    nfw = Path(results) / "nfw_alone.npz"
    if nfw.exists():
        z = np.load(nfw)
        conv = json.loads(str(z["config"]))
        m, cv = metrics({k: z[k].astype(np.float64) for k in RAW_KEYS if k in z.files}, conv, truth)
        out["nfw"] = {k: float(v[0]) for k, v in m.items()}
        for R in conv["sun_r"]:   # the NFW halo's own density vs the FIRE DM (a fair DM reference)
            dm = truth["rho"][float(R)]["dark"]
            out["nfw"][f"rhohalo{R:g}"] = (out["nfw"][f"rhohat{R:g}"] - dm) / dm
        out["nfw_curves"] = {k: v[0] for k, v in cv.items()}
    if verbose:
        print(coverage(out).to_string())
    return out


def _line_ensembles(ps, rho):
    """Every disjoint K-subset of a catalog's members (as process_shard): {K: (catalogs x 10/K, L, S)}."""
    return {K: np.stack([r[(p["seeds"][:, 0] == c) & (p["seeds"][:, 1] // K == j)].mean(0)
                         for p, r in zip(ps, rho) for c in np.unique(p["seeds"][:, 0])
                         for j in range(MEMBERS // K)])
            for K in ENS_K}


NOISY = V2 / "aa_realistic_noise"


def load_lines_noisy(res, variant="chi", results=NOISY / "results"):
    """aa_realistic_noise's models on the same lines (its eval_lines_noisy.py): variant 'chi' (the chi-stop
    snapshot, the paper rule) or 'end' (epoch 2500). Returns a res-like dict for the line figures
    (P.fig_density_vs_R(..., los=...)): 'lines' shaped like res['lines'] with the clean run's truth,
    geometry and NFW alone (the label noise changes none of them), and 'R_gal' = the clean twins' (the
    positions are bit-identical; each file's seeds are asserted equal to its clean twin's, which also fixes
    the model order). Needs load_lines(res) first; n is included only when all its shards are evaluated."""
    base, ldir, cdir = res["lines"], Path(results) / "lines", RESULTS / "lines"
    out = dict({k: base[k] for k in ("los_deg", "R", "centres", "truth", "nfw")}, curves={}, ens_curves={})
    for n in base["curves"]:
        names = [f"{p.stem}.npz" for p in res["files"] if p.stem.startswith(f"n{n:04d}_")]
        if not all((ldir / s).exists() for s in names):
            continue
        ps = [np.load(ldir / s) for s in names]
        for s, p in zip(names, ps):
            assert np.array_equal(p["los_deg"], base["los_deg"]), s
            assert np.array_equal(p["seeds"], np.load(cdir / s)["seeds"]), s
        rho = [p[f"flux_{variant}"] * float(p["flux_to_rho"]) for p in ps]
        out["curves"][n] = np.concatenate(rho)
        out["ens_curves"][n] = _line_ensembles(ps, rho)
    return dict(lines=out, R_gal=res["R_gal"], variant=variant)


def load_lines(res, results=RESULTS, truth=HERE / "inputs" / "truth_lines.npz"):
    """eval_lines.py's density along the Sun-GC line and the +-7, +-14 deg lines -> res['lines']:
       los_deg (L,), R (S,), centres (L, S, 3), truth[c] (L, S, 3) as truth_extra's sph_rho,
       curves[n] (models, L, S) and ens_curves[n][K] (catalogs x 10/K, L, S): <rho_tot> [Msun/pc^3]
       in load_results' model order (checked against curves[n]['line_rho'] on the 0-deg line),
       nfw (L, S). Ensembles: every disjoint K-subset of a catalog's members, as process_shard.
    n is included only when all its shards have been evaluated. None if eval_lines.py hasn't run."""
    ldir = Path(results) / "lines"
    if not Path(truth).exists() or not (ldir / "nfw_alone.npz").exists():
        return None
    zt = np.load(truth)
    out = dict(los_deg=zt["los_deg"], R=zt["sph_R"], centres=zt["sph_centres"],
               truth={c: zt[f"sph_rho|{c}"] for c in ("total", "baryons", "dark", "gas", "star")},
               curves={}, ens_curves={})
    z = np.load(ldir / "nfw_alone.npz")
    out["nfw"] = z["flux"][0] * float(z["flux_to_rho"])
    for n in res["curves"]:
        paths = [ldir / f"{p.stem}.npz" for p in res["files"] if p.stem.startswith(f"n{n:04d}_")]
        if not all(p.exists() for p in paths):
            continue
        ps = [np.load(p) for p in paths]
        rho = [p["flux"] * float(p["flux_to_rho"]) for p in ps]                   # (B, L, S) each
        out["curves"][n] = np.concatenate(rho)
        assert np.allclose(out["curves"][n][:, 0], res["curves"][n]["line_rho"], rtol=0, atol=1e-4), n
        out["ens_curves"][n] = _line_ensembles(ps, rho)
    res["lines"] = out
    return out


def coverage(res) -> pd.DataFrame:
    """Models and catalogs on disk per n, vs the planned 1000 / 100."""
    rows = []
    mem = res["members"]
    for n in N_GRID:
        sel = mem[mem.n == n] if len(mem) else mem
        rows.append(dict(n=n, models=len(sel), of=N_CATALOGS * MEMBERS,
                         catalogs=sel.catalog.nunique() if len(sel) else 0))
    return pd.DataFrame(rows).set_index("n")


def missing_shards(results=RESULTS):
    have = {p.stem for p in (Path(results) / "shards").glob("n*_c*.npz") if ".tmp" not in p.name}
    return [(n, ch) for n in N_GRID for ch in range(N_CATALOGS // CHUNK)
            if f"n{n:04d}_c{ch * CHUNK:03d}-{ch * CHUNK + CHUNK - 1:03d}" not in have]


# ---------------------------------------------------------------------------
# summaries and plotting
# ---------------------------------------------------------------------------

QS = (5, 25, 50, 75, 95)


def quantiles(df: pd.DataFrame, col: str, by="n") -> pd.DataFrame:
    g = df.groupby(by)[col]
    return pd.DataFrame({f"q{q}": g.quantile(q / 100) for q in QS})


def summary_table(res, K=10) -> pd.DataFrame:
    """Median [5, 95] per n for individual models and K-member ensembles."""
    if not len(res["members"]):
        return pd.DataFrame()
    ens = res["ensembles"][res["ensembles"].K == K]
    rows = []
    for n in sorted(res["members"].n.unique()):
        r = dict(n=n)
        for tag, df in (("ind", res["members"]), (f"ens{K}", ens)):
            d = df[df.n == n]
            for col, scale in (("gacc", 100), ("rho2", 100), ("rhodm2", 100)):
                v = d[col].to_numpy() * scale
                m, lo, hi = (round(float(x), 2 if col == "gacc" else 1) + 0.0     # + 0.0: no "-0.0"
                             for x in (np.median(v), np.percentile(v, 5), np.percentile(v, 95)))
                r[f"{col} {tag}"] = (f"{m:.2f} [{lo:.2f}, {hi:.2f}]" if col == "gacc"
                                     else f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        rows.append(r)
    return pd.DataFrame(rows).set_index("n")


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    d = df.reset_index()
    cols = [str(c) for c in d.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def apply_style():
    import matplotlib.pyplot as plt
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science", "no-latex"])
    except Exception:                                                        # noqa: BLE001
        pass
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "legend.frameon": False,
                         "axes.grid": True, "grid.color": "0.85", "grid.linewidth": 0.5})


def band(ax, x, q: pd.DataFrame | dict, color, label=None, scale=1.0, lw=1.4, alpha=(0.35, 0.15),
         fill=True, outline=(50, 90)):
    """Median line with 50% (25-75) and 90% (5-95) bands: shaded (fill=True) or, for a second
    series drawn over a shaded one, outlined (50% thin solid, 90% thin dashed) so the two never
    blend into a mixed colour."""
    from matplotlib import patheffects
    g = lambda k: np.asarray(q[k]) * scale                                    # noqa: E731
    if fill:
        ax.fill_between(x, g("q5"), g("q95"), color=color, alpha=alpha[1], lw=0)
        ax.fill_between(x, g("q25"), g("q75"), color=color, alpha=alpha[0], lw=0)
    else:
        for lo, hi, ls in (("q25", "q75", ":"), ("q5", "q95", "--")):
            if {"q25": 50, "q5": 90}[lo] not in outline:
                continue
            ax.plot(x, g(lo), color=color, lw=0.8, ls=ls)
            ax.plot(x, g(hi), color=color, lw=0.8, ls=ls)
    # white halo so overlapping medians stay readable; shaded series' median drawn on top
    ax.plot(x, g("q50"), color=color, lw=lw, label=label, zorder=5 if fill else 4,
            path_effects=[patheffects.withStroke(linewidth=lw + 1.6, foreground="white")])


def curve_quantiles(arr: np.ndarray) -> dict:
    """(models, R) -> {q5..q95: (R,)}, ignoring NaN (v_c undefined where v_c^2 < 0)."""
    with np.errstate(all="ignore"):
        return {f"q{q}": np.nanpercentile(arr, q, axis=0) for q in QS}


SLOPE_WINDOW = (6.1, 9.1)           # kpc: the line spheres inside the pulsars' 5-95% R range at every n


def line_fit(R, y, window=SLOPE_WINDOW, sigma=None, R0=8.1):
    """Least-squares line y = a + b (R - R0) through the spheres with window[0] <= R <= window[1], along
    y's last axis. Returns (b, a, se): slope, value at R0, and the slope's standard error from the residual
    scatter about the line (n - 2 dof) or, given sigma (per-sphere 1-sigma, same shape as y), from sigma alone."""
    m = (R >= window[0] - 1e-6) & (R <= window[1] + 1e-6)
    x = R[m] - R0
    xc = x - x.mean()
    Y = np.asarray(y)[..., m]
    sxx = np.sum(xc**2)
    b = np.sum(Y * xc, -1) / sxx
    ybar = Y.mean(-1)
    a = ybar - b * x.mean()
    if sigma is None:
        r = Y - (ybar[..., None] + b[..., None] * xc)
        se = np.sqrt(np.sum(r**2, -1) / (m.sum() - 2) / sxx)
    else:
        se = np.sqrt(np.sum((xc * np.asarray(sigma)[..., m]) ** 2, -1)) / sxx
    return b, a, se


def los_slopes(res, window=SLOPE_WINDOW, K=10):
    """Fitted slopes d<rho>/dR [Msun/pc^3/kpc] over `window` along each line of res['lines'] (load_lines
    first), for rho_tot and rho_DM = rho_tot - true baryons: one estimator (line_fit) for the truth, every
    model, every K-ensemble and NFW alone. The slope *error* is the same for rho_tot and rho_DM (the fit is
    linear and the same true baryons are subtracted from model and truth); only the truth slope differs.
    Returns {(los, 'total'|'dark'): dict(truth=(b, a, se_scatter, se_shot), nfw=b, ind={n: (M,)}, ens={n: (E,)})}."""
    L = res["lines"]
    R, out = L["R"], {}
    for i, d in enumerate(L["los_deg"]):
        for comp in ("total", "dark"):
            sub = 0.0 if comp == "total" else L["truth"]["baryons"][i, :, 0]
            t = L["truth"][comp][i]
            b, a, se = line_fit(R, t[:, 0], window)
            se_shot = line_fit(R, t[:, 0], window, sigma=t[:, 1])[2]
            out[(float(d), comp)] = dict(
                truth=(float(b), float(a), float(se), float(se_shot)),
                nfw=float(line_fit(R, L["nfw"][i], window)[0]),      # NFW alone = the halo's own density
                ind={n: line_fit(R, L["curves"][n][:, i] - sub, window)[0] for n in sorted(L["curves"])},
                ens={n: line_fit(R, L["ens_curves"][n][K][:, i] - sub, window)[0] for n in sorted(L["curves"])})
    return out


def los_mean_slopes(res, window=SLOPE_WINDOW, K=10, los=None):
    """Slope of the density profile averaged over the lines `los` (default: all), per model and for the truth.
    The fit is linear, so this is exactly the mean of the per-line slopes (los_slopes); it is the slope of
    the wedge-averaged profile, which smooths the gas features that any single line crosses. The truth's
    se is its fit's standard error from the averaged profile's scatter about a straight line.
    Returns {'total'|'dark': dict(truth=(b, a, se), nfw=b, ind={n: (M,)}, ens={n: (E,)})}."""
    L = res["lines"]
    sel = np.ones(len(L["los_deg"]), bool) if los is None else np.isin(L["los_deg"], los)
    R, out = L["R"], {}
    tb = L["truth"]["baryons"][sel, :, 0].mean(0)
    for comp in ("total", "dark"):
        sub = 0.0 if comp == "total" else tb
        b, a, se = line_fit(R, L["truth"][comp][sel, :, 0].mean(0), window)
        out[comp] = dict(
            truth=(float(b), float(a), float(se)),
            nfw=float(line_fit(R, L["nfw"][sel].mean(0), window)[0]),
            ind={n: line_fit(R, L["curves"][n][:, sel].mean(1) - sub, window)[0] for n in sorted(L["curves"])},
            ens={n: line_fit(R, L["ens_curves"][n][K][:, sel].mean(1) - sub, window)[0] for n in sorted(L["curves"])})
    return out


def mean_slope_table(runs: dict, ns=(50, 200, 2000), window=SLOPE_WINDOW) -> pd.DataFrame:
    """{label: res-like dict} -> one row per (rho, n): the truth's line-averaged slope +- its fit SE and each
    run's individual-model median [5th, 95th] and fraction of models with the truth's sign, in 1e-3
    Msun pc^-3 kpc^-1 (los_mean_slopes)."""
    rows = []
    for label, r in runs.items():
        ms = los_mean_slopes(r, window)
        for comp, s in ms.items():
            bt, _, se = s["truth"]
            for n in ns:
                b = s["ind"][n]
                q5, q50, q95 = 1e3 * np.percentile(b, (5, 50, 95))
                rows.append(dict(rho=comp, n=n, run=label, truth=1e3 * bt, truth_se=1e3 * se, median=q50,
                                 q5=q5, q95=q95, right_sign=float(np.mean(np.sign(b) == np.sign(bt)))))
    return pd.DataFrame(rows).set_index(["rho", "n", "run"]).round(2)


def slope_table(slopes) -> pd.DataFrame:
    """One row per (line, rho, n): truth slope and its fit SE, individual models' median [5th, 95th] and
    signed error of the median relative to |truth| [%], 10-member ensembles' median, and the fraction of
    individual models whose slope lies within the truth's +-1 SE."""
    rows = []
    for (d, comp), s in slopes.items():
        bt, _, se, se_shot = s["truth"]
        for n, b in s["ind"].items():
            q5, q50, q95 = np.percentile(b, (5, 50, 95))
            rows.append(dict(line=d, rho=comp, n=n, truth=bt, truth_se=se, truth_se_shot=se_shot, model_median=q50,
                             model_q5=q5, model_q95=q95, err_pct=100 * (q50 - bt) / abs(bt),
                             ens_median=float(np.median(s["ens"][n])),
                             within_1se=float(np.mean(np.abs(b - bt) <= se))))
    return pd.DataFrame(rows)


def savefig(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight", dpi=200)
    return FIGS / f"{name}.pdf"

#!/usr/bin/env python
"""Text summary of whatever noisy shards exist (PLAN.md section 5): coverage and invariants, the
errors vs n for the noisy chi-stop / epoch-2500 models and the clean run, the twin-paired
differences, n_equiv, chi-stop statistics, the rho_DM error budget with the 10% baryon term (the
table for the paper's Dark matter density section), the baryon crossovers, ensemble coverage,
the LOO reproduction count and NFW alone. Writes results/summary.md and prints it (finish.sbatch
posts it to Discord). --results DIR / --out FILE (or env RN_RESULTS) for tests, e.g.
summarize.py --results smoke/fake --out smoke/fake_figs/summary.md."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

PAPER_N = (50, 100, 200, 500, 1000, 2000)
RUN_TAG = {"noisy_chi": "noisy chi", "noisy_end": "noisy @2500", "clean": "clean"}


def _r(x, nd):
    return round(float(x), nd) + 0.0                                         # + 0.0: no "-0.0"


def _mq(v, nd=1, signed=True, scale=100):
    """'median [5th, 95th]' of v * scale ('-' if empty)."""
    v = np.asarray(v, dtype=np.float64) * scale
    v = v[np.isfinite(v)]
    if not v.size:
        return "-"
    m, lo, hi = (_r(x, nd) for x in (np.median(v), np.percentile(v, 5), np.percentile(v, 95)))
    f = f"{{:{'+' if signed else ''}.{nd}f}}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def _ci(x, lo, hi, nd=1, signed=True, scale=100):
    """'x [lo, hi]' (a point estimate with its interval)."""
    if not np.isfinite(x):
        return "-"
    f = f"{{:{'+' if signed else ''}.{nd}f}}"
    return f"{f.format(_r(scale * x, nd))} [{f.format(_r(scale * lo, nd))}, {f.format(_r(scale * hi, nd))}]"


def _pct(x, nd=0):
    return "-" if not np.isfinite(x) else f"{_r(100 * x, nd):.{nd}f}"


def section_errors(noisy, clean):
    out = []
    for tag, res in ((r"Noisy, chi-stop models (the paper's number)", noisy["chi"]),
                     ("Noisy, epoch-2500 models", noisy["end"]),
                     ("Clean run (noise-free, all catalogs; = clean_data/results/summary.md)", clean)):
        ks = set(res["ensembles"].K) if len(res["ensembles"]) else {C.MEMBERS}
        tab = C.summary_table(res, K=C.MEMBERS if C.MEMBERS in ks else max(ks))  # smoke: fewer members
        if len(tab):
            out += [f"### {tag}", "", C.md_table(tab), ""]
    return out


def section_paired(noisy, clean):
    """Per n and level: median [5, 95] of the twin-paired differences (pp)."""
    rows = []
    for level in ("ind", "ens10"):
        pr = C.paired(noisy, clean, cols=["gacc", "rhodm2"], level=level)
        if not len(pr):
            continue
        for n, d in pr.groupby("n"):
            r = dict(n=n, level=level, pairs=len(d))
            for k in ("noise", "stop", "total"):
                r[f"D_{k} gacc"] = _mq(d[f"d_{k}_gacc"], nd=2)
            if level == "ind":
                r["D_stop gacc (crossed)"] = _mq(d.d_stop_gacc[d.crossed], nd=2)
            for k in ("noise", "total"):
                r[f"D_{k} abs(rhodm2)"] = _mq(d[f"dabs_{k}_rhodm2"], nd=1)
            rows.append(r)
    if not rows:
        return ["## Twin-paired differences", "", "No noisy shard with a clean twin on disk.", ""]
    return ["## Twin-paired differences [percentage points]", "",
            "D_noise = noisy@2500 - clean (cost of realistic noise, with sigma-weighting); D_stop = noisy@chi - "
            "noisy@2500 (0 by construction for models that never crossed; '(crossed)' = crossers only); "
            "D_total = noisy@chi - clean (end to end). abs(rhodm2): differences of |rho_DM error|. "
            "Median [5th, 95th] over the pairs (same catalog, member, positions, init, collocation).", "",
            C.md_table(pd.DataFrame(rows).set_index("n").fillna("-")), ""]


def section_n_equiv(noisy, clean):
    parts = []
    for level in ("ind", "ens10"):
        if not len(C.level_df(noisy["chi"], level)) or not len(C.level_df(clean, level)):
            continue
        e = C.n_equiv(noisy, clean, col="gacc", level=level)
        if not len(e):
            continue
        parts.append(pd.DataFrame(dict(level=level, noisy_gacc_median=(100 * e.noisy_median).round(2),
                                       n_equiv=[f"{v:.0f}" if np.isfinite(v) else "-" for v in e.n_equiv],
                                       status=e.status)))
    if not parts:
        return []
    tab = pd.concat(parts)
    mono = "" if C.n_equiv(noisy, clean).clean_monotonic.all() else " (clean median curve NOT monotonic)"
    return ["## n_equiv", "", "The clean n whose median gacc equals the noisy chi-stop median (log-n interpolation "
            f"on the clean median curve){mono}.", "", C.md_table(tab), ""]


def section_stop(noisy):
    st = C.stop_stats(noisy)
    if not len(st):
        return []
    s, c = noisy["stop"], noisy["cat"]
    rows1, rows2 = [], []
    for n, r in st.iterrows():
        d, dc = s[s.n == n], c[c.n == n]
        e = d.e_chi[d.crossed] + 1
        rows1.append({"n": n, "models": int(r.models), "crossed %": _pct(r.crossed),
                      "catalogs all / any / none %": f"{_pct(r.cat_all)} / {_pct(r.cat_any)} / {_pct(r.cat_none)}",
                      "chi-stop epoch (crossers)": _mq(e, nd=0, signed=False, scale=1),
                      "ens10 crossed %": _pct(r.crossed_ens),
                      "ens10 epoch (median)": "-" if not np.isfinite(r.e_chi_ens_q50) else f"{r.e_chi_ens_q50 + 1:.0f}",
                      "Spearman e_chi vs chi_noise (catalogs)":
                          "-" if not np.isfinite(r.rho_echi_noise_cat)
                          else f"{r.rho_echi_noise_cat:+.2f} (p = {r.p_echi_noise_cat:.2g})",
                      "Spearman gacc vs chi_noise (catalogs)":
                          "-" if not np.isfinite(r.rho_err_noise_cat)
                          else f"{r.rho_err_noise_cat:+.2f} (p = {r.p_err_noise_cat:.2g})",
                      "latch / Jensen bad": f"{int(r.latch_bad)} / {int(r.jensen_bad)}"})
        rows2.append({"n": n, "chi @2500": _mq(d.chi_end, nd=3, signed=False, scale=1),
                      "min chi": _mq(d.chi_min, nd=3, signed=False, scale=1),
                      "chi_noise": _mq(dc.chi_noise, nd=3, signed=False, scale=1),
                      "non-crossers above chi_noise %": _pct(r.noncross_above_noise),
                      "chi_twin": _mq(d.chi_twin, nd=3, signed=False, scale=1),
                      "twins <= chi* %": _pct(r.twin_below),
                      "ens10 chi (chi-stop)": _mq(dc.ens_chi_post_chi, nd=3, signed=False, scale=1),
                      "beta chi / @2500 / twin": " / ".join("-" if not d[k].notna().any() else f"{d[k].median():.3f}"
                                                            for k in ("beta_chi", "beta_end", "beta_twin"))})
    return ["## chi-stop statistics", "",
            f"chi* = sqrt(2/pi) = {noisy['chi_star']:.4f}; epochs counted from 1 (epoch = e_chi + 1 updates); "
            "models that never cross keep the epoch-2500 model. Median [5th, 95th].", "",
            C.md_table(pd.DataFrame(rows1).set_index("n")), "",
            "chi_noise = mean|eps| of the catalog (a perfect model's chi); chi_twin = the noise-free twin scored on "
            "the noisy labels (if it stays > chi*, even the noise-free fit cannot cross: the plateau is then FIRE "
            "texture / under-training, not noise); "
            "beta = noise-absorption slope (0: ignores the noise, 1: reproduces it).", "",
            C.md_table(pd.DataFrame(rows2).set_index("n")), ""]


def section_budget(budget):
    if not len(budget):
        return []
    out = ["## rho_DM error budget (paper table, Dark matter density)", "",
           "Signed rho_DM error [%] in the R kpc Sun sphere. bias = median with its 68% catalog-bootstrap CI; "
           "sigma_PINN = (q84 - q16)/2 across all models with its 68% CI (catalogs resampled as clusters, "
           f"{budget.attrs.get('n_boot', C.N_BOOT)} draws); sigma_b = 0.1 rho_b / rho_DM (one fully correlated "
           "factor: never divided by sqrt(K)); total = sqrt(sigma_PINN^2 + sigma_b^2); rms = sqrt(bias^2 + total^2) "
           "(table only); conv. 90% = 5th-95th percentile of the error distribution convolved with N(0, sigma_b) "
           "(exact mixture quantiles); crossed = member crossed fraction (noisy).", ""]
    for R in sorted(budget.R.unique()):
        rows = []
        for n in PAPER_N:
            for run in ("clean", "noisy_chi"):
                for level in ("ind", "ens10"):
                    d = budget[(budget.R == R) & (budget.n == n) & (budget.run == run) & (budget.level == level)]
                    if not len(d):
                        continue
                    r = d.iloc[0]
                    rows.append({"n": n, "run": RUN_TAG[run], "level": level, "models": int(r.models),
                                 "bias [68%]": _ci(r.bias, r.bias_lo, r.bias_hi),
                                 "sigma_PINN [68%]": _ci(r.sigma_pinn, r.sigma_lo, r.sigma_hi, signed=False),
                                 "sigma_b": f"{100 * r.sigma_b:.1f}", "total": f"{100 * r.total:.1f}",
                                 "rms": f"{100 * r.rms_incl_bias:.1f}",
                                 "conv. 90%": f"[{_r(100 * r.cq5, 0):+.0f}, {_r(100 * r.cq95, 0):+.0f}]",
                                 "crossed %": _pct(r.crossed)})
        if rows:
            out += [f"### R = {R:g} kpc", "", C.md_table(pd.DataFrame(rows).set_index("n")), ""]
    return out


def section_crossover(budget):
    if not len(budget):
        return []
    xo = C.crossover(budget)
    rows = []
    for _, r in xo.iterrows():
        nx = {"none": "none in range", "below_range": f"<= {budget.n.min()}"}.get(r.status, f"{r.n_cross:.0f}")
        lo, hi = r.get("n_cross_lo", np.nan), r.get("n_cross_hi", np.nan)
        rows.append({"run": RUN_TAG[r.run], "level": r.level, "R": f"{r.R:g}", "n_cross": nx,
                     "68% CI": "-" if not (np.isfinite(lo) or np.isfinite(hi))
                     else f"[{'-' if not np.isfinite(lo) else f'{lo:.0f}'}, {'-' if not np.isfinite(hi) else f'{hi:.0f}'}]",
                     "non-monotonic": "yes" if r.nonmonotonic else "no",
                     "draws below / none %": f"{_pct(r.get('boot_below', np.nan))} / {_pct(r.get('boot_none', np.nan))}"})
    return ["## Baryon crossover (first n with sigma_PINN <= sigma_b)", "",
            "log-n interpolation; CI from the same paired catalog-bootstrap draws as the budget ('-' = the draw "
            "never crosses in range).", "", C.md_table(pd.DataFrame(rows).set_index("run")), ""]


def section_coverage_check(noisy):
    cov = C.coverage_check(noisy["chi"])
    if not len(cov):
        return []
    tab = cov.copy()
    for col in [c for c in tab.columns if c.startswith("cover_")]:
        tab[col] = (100 * tab[col]).round(0)
    return ["## Ensemble coverage (chi-stop, K = 10) [%]", "",
            "Fraction of catalogs whose ensemble error is within the member spread (signed: |e_ens| <= std of the "
            "members; gacc: gacc_ens <= RMS member deviation of the field). All members see one noisy catalog, so "
            "the spread averages init noise only and under-covers; the honest error bar is the across-catalog "
            "scatter (sigma_PINN).", "", C.md_table(tab), ""]


def section_loo(noisy):
    lr = C.loo_reproduction(noisy)
    a = lr.attrs
    ok = lr[lr.status == "ok"] if len(lr) else lr
    same = int(ok.same_data.sum()) if len(ok) else 0
    caps = "/".join(str(int(v)) for v in sorted(ok.loo_epochs.unique())) if len(ok) else "-"
    nocross = int((~ok.loo_crossed.astype(bool)).sum()) if len(ok) else 0
    return ["## LOO reproduction", "",
            f"LOO chi-stop model (loo_vs_chi seeds) inside the 10-member min-max of this run's chi-stop gacc: "
            f"{a.get('inside', 0)}/{a.get('compared', 0)} (expect {a.get('expect', '~33/40')})"
            f"{'  **FLAG**' if a.get('flag') else ''}; same noisy data as the LOO shard for {same}/{len(ok)} "
            f"(catalogs 0-9, n = 50 / 100 / 150 / 200; LOO epoch cap {caps} vs 2500 here; {nocross} LOO "
            "model(s) never crossed and are their cap model).", ""]


def build(noisy, clean, results) -> str:
    fake = bool(noisy.get("conv", {}).get("fake"))         # config of make_fake_noisy.py's shards
    lines = ["# Realistic-noise recovery: summary", "",
             "Convention: [5,95] for summaries, 16-84 for the budget.", ""]
    if fake:
        lines += ["**FAKE SHARDS (smoke/make_fake_noisy.py): a software test, NOT results.**", ""]
    lines += ["gacc = Sun-relative acceleration error in the 2-kpc bubble [%]; rho2 / rhodm2 = signed error of "
              "<rho_tot> / <rho_DM> (true baryons) in the 2-kpc Sun sphere [%]. het noise (sigma resampled from the "
              "47 real pulsars), sigma-weighted (W) loss; chi-stop = the first epoch with chi <= sqrt(2/pi) after an "
              "update, max 2500 epochs (else the epoch-2500 model); every member also trains on to 2500 ('@2500'). "
              "Clean = the noise-free twin run (same positions, inits and collocation points). Ensembles: K = 10 "
              "(one per catalog; all members share the catalog's noise draw).", "",
              "## Coverage", "", C.md_table(C.coverage(noisy)), ""]
    inv = C.invariants(noisy)
    lines += [f"Invariants (all 0 for paper use): {inv}", ""]
    pc = C.pairing_check(results=results)
    if len(pc):
        eq = [c for c in pc.columns if c.endswith("_eq")]
        good = int(pc[eq].all(axis=1).sum()) if eq else 0
        lines += [f"Twin pairing: {int(pc.has_twin.sum())}/{len(pc)} shards have a clean twin; seeds / catalogs / "
                  f"x_cat / pool_idx identical for {good}/{int(pc.twin_file.sum())} with a twin file.", ""]
    ok = C.clean_summary_check(clean, strict=False)
    lines += ["Clean reference reproduced from clean_data/results/summary.md: "
              + ("yes" if all(ok.values()) else f"NO {ok}"), ""]
    if "nfw" in noisy:
        f = noisy["nfw"]
        lines += [f"NFW alone: gacc {100 * f['gacc']:.1f}%, rho2 {100 * f['rho2']:+.0f}%, "
                  f"rhodm2 {100 * f['rhodm2']:+.0f}%", ""]
    hours = sum(noisy["seconds"].values()) / 3600 if noisy.get("seconds") else 0.0
    lines += [f"GPU time (train + eval): {hours:.2f} h", ""]
    lines += ["## Errors vs n", ""] + section_errors(noisy, clean)
    lines += section_paired(noisy, clean)
    lines += section_n_equiv(noisy, clean)
    lines += section_stop(noisy)
    budget = C.budget_table(noisy, clean)
    lines += section_budget(budget)
    lines += section_crossover(budget)
    lines += section_coverage_check(noisy)
    lines += section_loo(noisy)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=Path(os.environ.get("RN_RESULTS", C.RESULTS)),
                    help="noisy results dir (shards/, cache/)")
    ap.add_argument("--out", type=Path, default=None, help="default <results>/summary.md")
    ap.add_argument("--cache", type=Path, default=None, help="noisy cache dir (default <results>/cache)")
    args = ap.parse_args()
    noisy = C.load_noisy(results=args.results, cache_dir=args.cache, verbose=False)
    clean = C.load_clean(verbose=False)
    text = build(noisy, clean, args.results)
    out = args.out if args.out is not None else args.results / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

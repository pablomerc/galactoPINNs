"""Paired chi-stop vs LOO comparison across the sigma scenarios (correct, +-20% misreport),
per n and metric: mean chi, mean LOO, paired diff (chi - LOO) mean +- SE, per-trial wins,
and a verdict that only calls a winner when |t| = |mean diff / SE| > 2.
writes results/loo_vs_chi/sigma_misreport/SUMMARY_paired.md
usage (from fire_sims_v2/): ../../.venv/bin/python engaging_run/misreport_summary.py"""
import csv
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1] / "results/loo_vs_chi"
SETS = [("σ over-reported (true = 0.8 × catalog)", R / "sigma_misreport/overreported_true0.8x"),
        ("σ correct", R / "results_loo_vs_chi"),
        ("σ under-reported (true = 1.2 × catalog)", R / "sigma_misreport/underreported_true1.2x")]
METRICS = (("acc", "acceleration error [%]", "{:.2f}"), ("rho_abs", "|Δρ_tot| [%]", "{:.1f}"),
           ("dex", "midplane dex", "{:.3f}"))

out = ["# χ-stop vs LOO under misreported catalog σ (m12i, 10 trials per n)", "",
       "Paired per trial (same trajectory). diff = χ − LOO (negative = χ-stop better). "
       "Verdict only when |t| = |mean diff / SE| > 2; otherwise 'tie'. LOO rows are identical "
       "in all three scenarios (a uniform σ factor cannot move LOO's epoch).", ""]
for key, name, fmt in METRICS:
    out += [f"## {name}", "", "| scenario | n | χ-stop | LOO | χ − LOO (± SE) | wins χ/LOO | χ crossed | verdict |",
            "|---|---|---|---|---|---|---|---|"]
    for label, d in SETS:
        rows = list(csv.DictReader(open(d / "analysis/rows.csv")))
        for n in sorted({int(r["n"]) for r in rows}):
            get = lambda rule: {int(r["trial"]): float(r[key]) for r in rows
                                if int(r["n"]) == n and r["rule"] == rule}
            c, l = get("chi"), get("loo")
            t = sorted(c)
            diff = np.array([c[i] - l[i] for i in t])
            se = diff.std(ddof=1) / np.sqrt(diff.size)
            tt = diff.mean() / se if se > 0 else 0.0
            crossed = sum(r["chi_crossed"] == "True" for r in rows if int(r["n"]) == n and r["rule"] == "chi")
            verdict = "**χ-stop better**" if tt < -2 else ("**LOO better**" if tt > 2 else "tie")
            out.append(f"| {label} | {n} | {fmt.format(np.mean(list(c.values())))} | "
                       f"{fmt.format(np.mean(list(l.values())))} | {fmt.format(diff.mean())} ± {fmt.format(se)} | "
                       f"{int((diff < 0).sum())}/{int((diff > 0).sum())} | {crossed}/10 | {verdict} |")
    out.append("")
p = R / "sigma_misreport/SUMMARY_paired.md"
p.write_text("\n".join(out) + "\n")
print("\n".join(out[:4 + 2 + 21 + 1]))
print(f"... wrote {p}")

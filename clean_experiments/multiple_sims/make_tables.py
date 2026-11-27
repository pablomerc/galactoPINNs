#!/usr/bin/env python
"""Aggregate multiple_sims results into the two requested tables.

  Table 1 — acceleration error in the sun sphere (sun4 region, r < 4 kpc of
            the Sun): mean over the 4096 val points of |a_pred - a_true| /
            |a_true|, then mean +- std over trials.
  Table 2 — total-density error in the R = 3 kpc sphere around the Sun:
            (M_pred - M_true) / M_true from the Gauss-flux enclosed mass
            (signed — the sign says over/under-dense), mean +- std over
            trials. The "base" column is the analytic baseline alone (no
            NN), one number per (sim, baseline).

Rows: sim x mode (LOS, LOS+rho). Columns: baseline (NFW / BFE) x n.
Writes tables.md + tidy CSVs into results/, prints the markdown, and (with
--notify) posts a compact version to Discord with tables.md attached.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from simconfig import RESULTS_DIR, SIMS

BASELINES = ("nfw", "bfe")
MODES = ("LOS", "LOS+rho")
NS = (50, 200, 500)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def collect(tag=""):
    """-> accel[(sim, baseline, mode, n)] = [rel_err per trial], same for
    density (signed dM/M), base_density[(sim, baseline)] = float, missing.
    tag: read results/<sim>/<baseline>-<tag>/ (e.g. 'chistop') instead of
    results/<sim>/<baseline>/."""
    accel, dens, base = defaultdict(list), defaultdict(list), {}
    missing = []
    for sim in SIMS:
        for bl in BASELINES:
            d = RESULTS_DIR / sim / (bl + (f"-{tag}" if tag else ""))
            if not (d / "results.csv").exists():
                missing.append(f"{sim}/{bl}")
                continue
            for row in read_csv(d / "results.csv"):
                if row["region"] == "sun4":
                    accel[(sim, bl, row["mode"], int(row["n_samples"]))
                          ].append(float(row["rel_err"]))
            for row in read_csv(d / "density.csv"):
                if row["mode"] == "baseline-only":
                    base[(sim, bl)] = float(row["rel_err"])
                else:
                    dens[(sim, bl, row["mode"], int(row["n_samples"]))
                         ].append(float(row["rel_err"]))
    return accel, dens, base, missing


def cell(vals, signed=False):
    if not vals:
        return "—"
    m, s = np.mean(vals), np.std(vals)
    return (f"{m:+.3f} ± {s:.3f}" if signed else f"{m:.3f} ± {s:.3f}")


def build_table(data, base=None, signed=False):
    """markdown lines; rows sim x mode, cols baseline x n (+ base col)."""
    head = ["sim", "mode"]
    for bl in BASELINES:
        if base is not None:
            head.append(f"{bl.upper()} base")
        head += [f"{bl.upper()} n={n}" for n in NS]
    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join(["---"] * len(head)) + "|"]
    for sim in SIMS:
        for mode in MODES:
            row = [sim if mode == MODES[0] else "", mode]
            for bl in BASELINES:
                if base is not None:
                    b = base.get((sim, bl))
                    row.append("—" if b is None else f"{b:+.3f}")
                row += [cell(data.get((sim, bl, mode, n)), signed)
                        for n in NS]
            lines.append("| " + " | ".join(row) + " |")
    return lines


def tidy_csv(path, data, signed=False):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sim", "baseline", "mode", "n", "mean", "std", "n_trials"])
        for (sim, bl, mode, n), vals in sorted(data.items()):
            w.writerow([sim, bl, mode, n, f"{np.mean(vals):.6f}",
                        f"{np.std(vals):.6f}", len(vals)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--tag", default="",
                    help="results variant, e.g. 'chistop' — reads "
                         "results/<sim>/<baseline>-<tag>/ and writes "
                         "tables_<tag>.md etc. (legacy files untouched)")
    args = ap.parse_args()

    accel, dens, base, missing = collect(args.tag)
    title_tag = f" — {args.tag}" if args.tag else ""
    proto = ("chi-matched stopping (discrepancy principle)"
             if args.tag == "chistop" else "fixed 1500-epoch budget")
    md = [f"# multiple_sims — PINN IV (BFE / NFW baselines), FIRE-2 m12 "
          f"suite{title_tag}",
          "",
          "Noisy-LOS recovery (hetW catalog noise), n = pulsar-like "
          f"sightlines, 3 trials, {proto}. Cells: mean ± std over trials.",
          ""]
    if missing:
        md += [f"**Missing runs:** {', '.join(missing)}", ""]
    md += ["## Table 1 — acceleration error in the sun sphere (r < 4 kpc)",
           "", "mean over val points of |a_pred − a_true| / |a_true|:", ""]
    md += build_table(accel)
    md += ["", "## Table 2 — total-density error, R = 3 kpc sphere at the Sun",
           "", "signed (M_pred − M_true)/M_true via Gauss flux; 'base' = "
           "analytic baseline alone:", ""]
    md += build_table(dens, base=base, signed=True)

    sfx = f"_{args.tag}" if args.tag else ""
    out = RESULTS_DIR / f"tables{sfx}.md"
    RESULTS_DIR.mkdir(exist_ok=True)
    out.write_text("\n".join(md) + "\n")
    tidy_csv(RESULTS_DIR / f"table_accel_sun4{sfx}.csv", accel)
    tidy_csv(RESULTS_DIR / f"table_density_r3{sfx}.csv", dens, signed=True)
    print("\n".join(md))
    print(f"\nwrote {out}")

    if args.notify:
        from notify import notify
        done = 14 - len(missing)
        msg = (f"**multiple_sims tables{sfx or ''} ready** — {done}/14 "
               f"(sim, baseline) runs aggregated." +
               (f" Missing: {', '.join(missing)}." if missing else "") +
               " Full tables attached.")
        notify(msg, file=str(out))


if __name__ == "__main__":
    main()

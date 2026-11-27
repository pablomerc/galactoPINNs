#!/usr/bin/env python
"""Text summary of whatever shards exist: coverage plus, per n, the median [5th, 95th
percentile] of the 2-kpc errors for individual models and 10-member ensembles.
Writes results/summary.md and prints it (finish.sbatch posts it to Discord)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

res = common.load_results(verbose=False)
lines = ["# Clean-data recovery: summary", "",
         "gacc = Sun-relative acceleration error in the 2-kpc bubble [%]; rho2 / rhodm2 = signed "
         "error of <rho_tot> / <rho_DM> (true baryons) in the 2-kpc Sun sphere [%]. "
         "Median [5th, 95th percentile]. With the true baryons subtracted, rhodm2 = (rho_tot/rho_DM)_true x rho2 "
         "= 3.105 x rho2 exactly (a rescaling, not an independent measurement). Ensembles: K = 10 (one per catalog). "
         "Fixed 2500-epoch budget: see report/clean_data_report.pdf for its effect on the n-dependence.", "",
         "## Coverage", "", common.md_table(common.coverage(res)), ""]
if "nfw" in res:
    f = res["nfw"]
    lines += [f"NFW alone: gacc {100 * f['gacc']:.1f}%, rho2 {100 * f['rho2']:+.0f}%, "
              f"rhodm2 {100 * f['rhodm2']:+.0f}%", ""]
tab = common.summary_table(res)
if len(tab):
    lines += ["## Errors vs n", "", common.md_table(tab), ""]
text = "\n".join(lines)
(common.RESULTS / "summary.md").write_text(text)
print(text)

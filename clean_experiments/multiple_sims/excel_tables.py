#!/usr/bin/env python
"""Export the two headline metrics to results/tables.xlsx, four sheets:

  accel LOS / accel LOS+rho / density LOS / density LOS+rho

Layout per sheet (requested 2026-08-12): one row-pair per sim — sub-rows
NFW and BFE — columns n=50/200/500 as numeric means with a std column next
to each. Density sheets get an extra "base (no NN)" column: the analytic
baseline alone. Reads the per-run CSVs via make_tables.collect().
"""

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter
import numpy as np

from make_tables import BASELINES, MODES, NS, collect
from simconfig import RESULTS_DIR, SIMS

accel, dens, base, missing = collect()
if missing:
    print(f"WARNING: missing runs: {missing}")

BOLD = Font(bold=True)
CENTER = Alignment(horizontal="center")
THIN_TOP = Border(top=Side(style="thin", color="BBBBBB"))

SHEETS = [
    ("accel LOS", accel, "LOS", False),
    ("accel LOS+rho", accel, "LOS+rho", False),
    ("density LOS", dens, "LOS", True),
    ("density LOS+rho", dens, "LOS+rho", True),
]
TITLES = {
    "accel": "Acceleration error in the sun sphere (r < 4 kpc): "
             "mean |a_pred - a_true|/|a_true|, mean over 3 trials",
    "density": "Total-density error, R = 3 kpc sphere at the Sun: signed "
               "(M_pred - M_true)/M_true via Gauss flux, mean over 3 trials",
}

wb = Workbook()
wb.remove(wb.active)
for name, data, mode, with_base in SHEETS:
    ws = wb.create_sheet(name)
    ws["A1"] = TITLES[name.split()[0]] + f"  —  mode: {mode}"
    ws["A1"].font = BOLD
    hdr = ["sim", "baseline"] + (["base (no NN)"] if with_base else [])
    for n in NS:
        hdr += [f"n={n}", "std"]
    for c, h in enumerate(hdr, start=1):
        cell = ws.cell(row=3, column=c, value=h)
        cell.font = BOLD
        cell.alignment = CENTER
    r = 4
    for sim in SIMS:
        for bl in BASELINES:
            row = [sim if bl == BASELINES[0] else "", bl.upper()]
            if with_base:
                row.append(base.get((sim, bl)))
            for n in NS:
                vals = data.get((sim, bl, mode, n))
                row += ([float(np.mean(vals)), float(np.std(vals))]
                        if vals else [None, None])
            for c, v in enumerate(row, start=1):
                cell = ws.cell(row=r, column=c, value=v)
                if isinstance(v, float):
                    cell.number_format = "0.000"
                if bl == BASELINES[0]:
                    cell.border = THIN_TOP
            r += 1
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 10
    for c in range(3, len(hdr) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 12
    ws.freeze_panes = "A4"

out = RESULTS_DIR / "tables.xlsx"
wb.save(out)
print(f"wrote {out}")

"""Run analyze_loo_vs_chi.py unchanged on a sigma-misreport shard set, stamping the
scenario into every figure's title. usage (from fire_sims_v2/):
  ../../.venv/bin/python engaging_run/analyze_misreport.py --label "..." --results <dir>"""
import sys
from pathlib import Path

import matplotlib.figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # fire_sims_v2/
import analyze_loo_vs_chi as A                                         # noqa: E402

i = sys.argv.index("--label")
label = sys.argv[i + 1]
del sys.argv[i:i + 2]
_save = matplotlib.figure.Figure.savefig


def savefig(fig, *a, **k):
    old = fig._suptitle.get_text() if fig._suptitle is not None else ""
    lab = label.replace(": ", ":\n", 1) if fig.get_figwidth() < 8 else label   # narrow figs: wrap
    fig.suptitle(lab + ("\n" + old if old else ""), fontsize=11 if fig.get_figwidth() >= 8 else 9)
    return _save(fig, *a, **k)


matplotlib.figure.Figure.savefig = savefig
A.main()

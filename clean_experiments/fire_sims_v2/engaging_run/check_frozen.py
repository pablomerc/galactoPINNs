"""chi-stop reproduction vs the frozen results_nfw_LOSSunrho rows (AGENT_loo_vs_chi.md
step 2 table). Early crossings must match e_chi within +-1 and rec4 to <~1e-3.
usage: python check_frozen.py <shards dir>"""
import sys
from pathlib import Path
import numpy as np

FROZEN = {  # (n, trial): (e_chi or None = never crossed, rec4 at e_chi)
    (50, 0): (94, .1623), (50, 1): (16, .4792), (50, 2): (96, .3060),
    (50, 3): (21, .1978), (50, 4): (28, .2110), (50, 5): (23, .1846),
    (200, 0): (1339, .1184), (200, 1): (205, .1510), (200, 2): (189, .1389),
    (200, 3): (91, .1142), (200, 4): (260, .1381), (200, 5): (345, .1407),
    (500, 0): (None, .1690), (500, 1): (None, .1654), (500, 2): (66, .1227),
    (500, 3): (None, .1563), (500, 4): (None, .1165), (500, 5): (669, .1230)}
LATE = {(200, 0), (500, 0), (500, 1), (500, 3), (500, 4), (500, 5)}  # may differ (rounding)

if __name__ == "__main__":
    d = Path(sys.argv[1])
    for (n, t), (e0, r0) in FROZEN.items():
        f = d / f"n{n:04d}_t{t:02d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        cols = list(z["full_cols"])
        e, crossed = int(z["e_chi"]), bool(z["chi_crossed"])
        rec4 = float(z["full"][e, cols.index("rec4")])
        e_txt = str(e) if crossed else f"never({e})"
        e0_txt = str(e0) if e0 is not None else "never"
        ok_e = (e0 is None and not crossed) or (e0 is not None and crossed and abs(e - e0) <= 1)
        ok_r = abs(rec4 - r0) <= 1e-3          # absolute; frozen rec4 is rounded to 4 dp
        tag = "late-row (info)" if (n, t) in LATE else ("OK" if ok_e and ok_r else "MISMATCH")
        print(f"n={n:3d} t{t}: e_chi {e_txt:>11s} vs {e0_txt:>5s}   rec4 {rec4:.4f} vs {r0:.4f} (d {rec4 - r0:+.1e})  {tag}")

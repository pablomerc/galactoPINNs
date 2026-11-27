"""Where our observer (-8.1, 0, 0) sits relative to the Ananke m12i LSR viewpoints, plus the
rotation-curve version of the Folsom+2025 radius. Rotation vectors: Ananke's from
ananke_m12i_res7100_center.txt (yt Hub), ours from the truth-cache meta (gizmo_analysis host_rotation).
Ananke's matrix has det = -1 (mirror of ours), so compare through box coordinates, not azimuths."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
G = 4.30091e-6  # kpc (km/s)^2 / Msun
A = np.loadtxt(HERE / "ananke_m12i_res7100_center.txt", delimiter=",", comments="#")[2:5]
meta = json.loads(str(np.load(HERE.parents[1] / "loo_inputs/truth_old1gyr.npz")["meta"]))
O = np.array(meta["particles_meta"]["host_rotation"])[0]
print("det Ananke %.3f  det ours %.3f" % (np.linalg.det(A), np.linalg.det(O)))
oa = A @ (O.T @ np.array([-8.1, 0.0, 0.0]))
print("our observer in Ananke frame:", np.round(oa, 3), "azimuth %.1f deg" % (np.degrees(np.arctan2(oa[1], oa[0])) % 360))
for n in ("LSR0", "LSR1", "LSR2"):
    p = np.loadtxt(HERE / f"ananke_m12i_res7100_{n}.txt", delimiter=",", comments="#")[:3]
    print("%s az %3.0f  |v_LSR| %.1f  dist to our observer %.2f kpc" % (
        n, np.degrees(np.arctan2(p[1], p[0])) % 360,
        np.linalg.norm(np.loadtxt(HERE / f"ananke_m12i_res7100_{n}.txt", delimiter=",", comments="#")[3:5]),
        np.linalg.norm(p - oa)))
e = np.load(HERE.parent / "inputs/truth_extra.npz")
R, vc = e["ring_R"], e["ring_vc_kms"]
print("v_c(8.1) = %.1f km/s;  v_c^2 R/G = M_LSR(238, 8.3) at R = %.2f kpc" % (
    np.interp(8.1, R, vc), np.interp(238**2 * 8.3 / G, vc**2 * R / G, R)))

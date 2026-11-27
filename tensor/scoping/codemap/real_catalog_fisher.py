"""Linear tidal model on the real Donlon+2025 47-pulsar sample: a_los = d n^T T n (6 params).
Weighted LSQ on the real data + Fisher errors; and the m12i truth T as a reference signal.
Real frame: x toward GC (l=0), y toward l=90 (MW rotation), z to NGP."""
import sys
import numpy as np

sys.path.insert(0, "/home/pablomer/orcd/pool/galactoPINNs/clean_experiments")
from mock_catalog.catalog import load_catalog  # noqa: E402

KMSKPC2 = 1.045937e-6
MMSYR = 1 / 977.79222                       # kpc/Myr^2 per mm/s/yr
G = 4.498502151469554e-12
cat = load_catalog()
l, b = np.radians(cat["l_deg"]), np.radians(cat["b_deg"])
d, y, s = cat["d_kpc"], cat["a_los_mmsyr"] * MMSYR, cat["sigma_mmsyr"] * MMSYR
n = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], 1)
print(f"N={len(d)}  d median {np.median(d):.2f} kpc, sigma median {np.median(cat['sigma_mmsyr']):.2f} mm/s/yr")
# design: T = [xx, yy, zz, xy, xz, yz]
X = d[:, None] * np.stack([n[:, 0]**2, n[:, 1]**2, n[:, 2]**2, 2*n[:, 0]*n[:, 1], 2*n[:, 0]*n[:, 2],
                           2*n[:, 1]*n[:, 2]], 1)
W = 1 / s**2
F = X.T @ (W[:, None] * X)
cov = np.linalg.inv(F)
th = cov @ (X.T @ (W * y))
names = ["xx", "yy", "zz", "xy", "xz", "yz"]
print("real-data WLS T [(km/s/kpc)^2] +- Fisher 1sigma:")
for k, v, e in zip(names, th / KMSKPC2, np.sqrt(np.diag(cov)) / KMSKPC2):
    print(f"   T{k} = {v:8.0f} +- {e:6.0f}")
tr = th[:3].sum(); etr = np.sqrt(np.ones(3) @ cov[:3, :3] @ np.ones(3))
print(f"   rho = -trT/4piG = {-tr/(4*np.pi*G)*1e-9:.3f} +- {etr/(4*np.pi*G)*1e-9:.3f} Msun/pc^3")
chi2 = np.sum(W * (y - X @ th) ** 2)
print(f"   chi2/dof = {chi2:.1f}/{len(d)-6}")
lever = W * np.einsum("ij,jk,ik->i", X, cov, X)
top = np.argsort(-lever)[:5]
print("   highest leverage:", [(cat['name'][i], round(float(lever[i]), 2)) for i in top])
# reference: m12i truth LSQ(R=2), mirrored y -> -y to put m12i rotation along +y (MW-like)
Tm = np.array([[909, 57, 75], [57, -934, 10], [75, 10, -1929]], float)
M = np.diag([1, -1, 1]); Tm = M @ Tm @ M
thm = np.array([Tm[0, 0], Tm[1, 1], Tm[2, 2], Tm[0, 1], Tm[0, 2], Tm[1, 2]]) * KMSKPC2
print("m12i truth LSQ T (y mirrored), and its S/N with the real catalog geometry/noise:")
for k, v, e in zip(names, thm / KMSKPC2, np.sqrt(np.diag(cov)) / KMSKPC2):
    print(f"   T{k} = {v:8.0f}   S/N = {v/e:5.1f}")
print(f"   trace S/N = {abs(thm[:3].sum())/etr:.1f}")

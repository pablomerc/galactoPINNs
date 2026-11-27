"""Misc: MN3 b, vertical asymmetry at z_sun, Fisher with D25-like intrinsic scatter."""
import numpy as np, astropy.units as u, gala.potential as gp, csv
pot = gp.MilkyWayPotential2022()
disk = pot['disk']
try:
    sub = disk.get_three_potentials()
    for k, p in sub.items():
        print('MN3 component', k, {kk: float(v.value) for kk, v in p.parameters.items()})
except Exception as e:
    print('MN3 internals:', [a for a in dir(disk) if not a.startswith('__')][:40], e)
def acc(x):
    return pot.acceleration(np.atleast_2d(x).T * u.kpc).to(u.mm / u.s / u.yr).value.T
xs = np.array([-8.122, 0, 0.0208])
for b in [90, -90]:
    n = np.array([0, 0, np.sign(b)])
    print(f'b={b} d=0.2: exact a_los={((acc(xs+0.2*n)-acc(xs))*n).sum():.3f} mm/s/yr')
# Fisher with intrinsic scatter
CSV = '/orcd/pool/007/pablomer/galactoPINNs/data/pulsars/data.csv'
rows = list(csv.DictReader(open(CSV)))[1:]
def f(r, k):
    try: return float(r[k])
    except (ValueError, TypeError): return np.nan
S = []
for r in rows:
    if r['NAME'].strip() == 'J0737-3039B': continue
    pb, pbe, ps, pse = f(r, 'ALOS_PB'), f(r, 'ALOS_PB_ERR'), f(r, 'ALOS_PS'), f(r, 'ALOS_PS_ERR')
    a, s = (pb, pbe) if np.isfinite(pb) else (ps, pse)
    d, de = f(r, 'DIST'), f(r, 'DIST_ERR')
    if de / d <= 1: S.append((f(r, 'GL'), f(r, 'GB'), d, s))
S = np.array(S); l, b = np.radians(S[:, 0]), np.radians(S[:, 1]); d = S[:, 2]; s = S[:, 3]
n = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], 1)
K = 1.022712e-3; FOURPIG = 4 * np.pi * 4.300917270e-6 * 1e9
X = K * d[:, None] * np.stack([n[:, 0]**2, n[:, 1]**2, n[:, 2]**2, 2*n[:, 0]*n[:, 1], 2*n[:, 0]*n[:, 2], 2*n[:, 1]*n[:, 2]], 1)
for sint in [0, 0.3, 1.0, 1.6, 2.4]:
    st = np.sqrt(s**2 + sint**2); W = 1 / st**2
    C = np.linalg.inv(X.T @ (W[:, None] * X)); sig = np.sqrt(np.diag(C)); tr = np.r_[1, 1, 1, 0, 0, 0]
    C3 = np.linalg.inv(X[:, :3].T @ (W[:, None] * X[:, :3]))
    # Oort errors from 3-par fit around MW2022 truth
    Txx, Tyy = 866.2, -797.7; Om = np.sqrt(-Tyy); A = (Txx - Tyy) / (4 * Om)
    J = np.array([[0, -0.5 / Om, 0], [1 / (4 * Om), -1 / (4 * Om) + (Txx - Tyy) / (8 * Om**3), 0]])
    J = np.vstack([J, J[1] - J[0]])
    so = np.sqrt(np.diag(J @ C3 @ J.T))
    print(f'sigma_int={sint}: sigma6={np.round(sig).astype(int).tolist()} sigma(rho)={np.sqrt(tr@C@tr)/FOURPIG:.4f} | 3-par sigma(Om,A,B)={so.round(1).tolist()}')

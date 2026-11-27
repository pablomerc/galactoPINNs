"""(a) NFW-baseline tidal tensor at the m12i Sun (is the n=50 PINN shrinking toward it?)
(b) real-catalog linear fit with a 3-vector dipole nuisance: do the large Txz/Tyz survive?
(c) D24 sinusoidal model T_xz at the Sun over the phase uncertainty."""
import numpy as np, astropy.units as u, gala.potential as gp
from gala.units import galactic
import importlib.util, sys
MYR2 = (1 / u.Myr**2).to((u.km / u.s / u.kpc)**2).value
FOURPIG = 4 * np.pi * 4.300917270e-6 * 1e9
nfw = gp.NFWPotential(m=5.4e11, r_s=15.62, units=galactic)
H = nfw.hessian(np.array([[-8.1], [0.], [0.]]) * u.kpc).to(1 / u.Myr**2).value[..., 0] * MYR2
T = -H
print('NFW prior T at m12i Sun: diag', np.diag(T).round(0), ' rho_NFW', round(-np.trace(T) / FOURPIG, 4))
vc = nfw.circular_velocity(np.array([[8.1], [0.], [0.]]) * u.kpc).to(u.km / u.s).value
print('NFW vc(8.1)', vc)
print('truth R=2 (909,-934,-1929); PINN n=50 chi median R=2 (648,-1042,-1536)')
# fraction of the way toward the NFW traceless part
truth = np.array([909, -934, -1929.]); pinn = np.array([648, -1042, -1536.]); pri = np.diag(T)
tl = lambda v: v - v.sum() / 3
print('traceless truth', tl(truth).round(0), ' pinn', tl(pinn).round(0), ' NFW', tl(pri).round(0))

# (b) dipole nuisance on real data
spec = importlib.util.spec_from_file_location('v2', __file__.replace('v4_prior_dipole.py', 'v2_catalog.py'))
import csv
CSV = '/orcd/pool/007/pablomer/galactoPINNs/data/pulsars/data.csv'
rows = list(csv.DictReader(open(CSV)))[1:]
def f(r, k):
    try: return float(r[k])
    except (ValueError, TypeError): return np.nan
S = []
for r in rows:
    if r['NAME'].strip() == 'J0737-3039B': continue
    pb, pbe, ps, pse = f(r, 'ALOS_PB'), f(r, 'ALOS_PB_ERR'), f(r, 'ALOS_PS'), f(r, 'ALOS_PS_ERR')
    a, s, ch = (pb, pbe, 'PB') if np.isfinite(pb) else (ps, pse, 'PS')
    d, de = f(r, 'DIST'), f(r, 'DIST_ERR')
    if de / d <= 1: S.append((r['NAME'].strip(), f(r, 'GL'), f(r, 'GB'), d, a, s, ch))
K = (u.km**2 / u.s**2 / u.kpc).to(u.mm / u.s / u.yr)
l = np.radians([x[1] for x in S]); b = np.radians([x[2] for x in S]); d = np.array([x[3] for x in S])
y = np.array([x[4] for x in S]); s = np.array([x[5] for x in S]); pbm = np.array([x[6] == 'PB' for x in S])
n = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], 1)
X6 = K * d[:, None] * np.stack([n[:, 0]**2, n[:, 1]**2, n[:, 2]**2, 2 * n[:, 0] * n[:, 1], 2 * n[:, 0] * n[:, 2], 2 * n[:, 1] * n[:, 2]], 1)
X9 = np.hstack([X6, n])
def fit(X, m):
    W = 1 / s[m]**2; F = X[m].T @ (W[:, None] * X[m]); C = np.linalg.inv(F); p = C @ (X[m].T @ (W * y[m]))
    chi = np.sum(((y[m] - X[m] @ p) / s[m])**2); return p, np.sqrt(np.diag(C)), chi, m.sum() - X.shape[1]
for lab, m in [('S47 all', np.ones(len(S), bool)), ('S47 PB-only', pbm), ('S47 d<3 kpc', d < 3)]:
    for nm, X in [('6-par', X6), ('6-par + dipole', X9)]:
        p, e, chi, dof = fit(X, m)
        print(f'{lab:12s} {nm:15s}: T=({", ".join(f"{v:.0f}+-{w:.0f}" for v, w in zip(p[:6], e[:6]))})'
              + (f' dipole=({", ".join(f"{v:.2f}+-{w:.2f}" for v, w in zip(p[6:], e[6:]))}) mm/s/yr' if len(p) > 6 else '')
              + f'  chi2/dof={chi:.0f}/{dof}  rho={-p[:3].sum()/FOURPIG:.3f}')

# (c) D24 sinusoidal: Phi = V^2 ln(R/Rs) + 1/2 alpha (z + A sin(2 pi R/lam + phi))^2 ; T_xz = +d_R d_z Phi (x=-R)
alpha = 10**3.37; A = 0.52; lam = 2.46; Rs = 8.178
for phi in [3.5 - 1.2, 3.5, 3.5 + 1.2]:
    ph = 2 * np.pi * Rs / lam + phi
    Txz = alpha * A * (2 * np.pi / lam) * np.cos(ph)  # Gyr^-2 ; sign per x = -R convention
    print(f'D24 sinusoidal phi={phi:.1f}: T_xz(Sun) = {Txz:.0f} Gyr^-2 = {Txz/1.04594:.0f} (km/s/kpc)^2 ; midplane offset z0={-A*np.sin(ph):.3f} kpc')

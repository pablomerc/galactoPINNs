"""Independent re-check of MW2022 tidal-tensor claims (gala, numpy only).
Local frame: x toward GC, y toward l=90, z toward NGP. Sun at galactocentric (-R0, 0, zs).
Units printed: T in (km/s/kpc)^2, rho in Msun/pc^3, a in mm/s/yr.
"""
import numpy as np, astropy.units as u, json, sys
import gala.potential as gp
from gala.units import galactic

pot = gp.MilkyWayPotential2022()
# print disk parameters
for k, c in pot.items():
    print(k, type(c).__name__, {kk: (float(v.value) if hasattr(v, 'value') else v) for kk, v in c.parameters.items()})

MYR2_TO_KMSKPC2 = (1 / u.Myr**2).to((u.km / u.s / u.kpc)**2).value  # 1 Myr^-2 in (km/s/kpc)^2
KPCMYR2_TO_MMSYR = (u.kpc / u.Myr**2).to(u.mm / u.s / u.yr)
G = 4.300917270e-6  # kpc (km/s)^2 / Msun
FOURPIG_PC3 = 4 * np.pi * G * 1e9  # (km/s/kpc)^2 per Msun/pc^3
print('Myr^-2 -> (km/s/kpc)^2', MYR2_TO_KMSKPC2, ' kpc/Myr^2 -> mm/s/yr', KPCMYR2_TO_MMSYR, ' 4piG per Msun/pc3', FOURPIG_PC3)

def acc(x):  # x (N,3) kpc galactocentric -> a in (km/s)^2/kpc
    x = np.atleast_2d(x)
    a = pot.acceleration(x.T * u.kpc).to(u.km**2 / u.s**2 / u.kpc).value.T
    return a

def hess(x):
    H = pot.hessian(np.atleast_2d(x).T * u.kpc).value  # Myr^-2, shape (3,3,N)
    return H[..., 0] * MYR2_TO_KMSKPC2

def rho(x):
    return pot.density(np.atleast_2d(x).T * u.kpc).to(u.Msun / u.pc**3).value

out = {}
for R0, zs in [(8.122, 0.0), (8.122, 0.0208)]:
    xs = np.array([-R0, 0.0, zs])
    T = -hess(xs)
    # finite-difference cross-check of hessian from accelerations
    h = 1e-4
    Tfd = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h
        Tfd[:, j] = (acc(xs + e)[0] - acc(xs - e)[0]) / (2 * h)
    # gala frame x axis = galactocentric X; local x toward GC = +X. same axes.
    # rotation curve: vc^2 = R dPhi/dR = -R a_R ; use midplane at height zs
    def vc(R):
        a = acc(np.array([-R, 0.0, zs]))[0]
        return np.sqrt(R * a[0])  # a_x>0 points to GC at X=-R
    dR = 1e-3
    v = vc(R0); dv = (vc(R0 + dR) - vc(R0 - dR)) / (2 * dR)
    A = 0.5 * (v / R0 - dv); B = -0.5 * (v / R0 + dv); Om = A - B
    rh = rho(xs)[0]
    HT = np.array([(A - B) * (3 * A + B), -(A - B)**2, -(FOURPIG_PC3 * rh + 2 * (A**2 - B**2))])
    Om_c = np.sqrt(-T[1, 1]); A_inv = (T[0, 0] - T[1, 1]) / (4 * Om_c); B_inv = A_inv - Om_c
    res = dict(R0=R0, zs=zs, T=T.round(3).tolist(), maxdiff_fd=float(np.abs(T - Tfd).max()),
               asym=float(np.abs(T - T.T).max()), vc=v, dvdR=dv, A=A, B=B, Omega=Om,
               HT_pred=HT.round(3).tolist(), rho=rh, rho_from_trace=-np.trace(T) / FOURPIG_PC3,
               inverse_map=(Om_c, A_inv, B_inv), hill_xx=T[0, 0] + Om**2, fourAOm=4 * A * Om,
               inplane_const=A**2 - B**2, inplane_cos2l=2 * A * (A - B),
               sun_centripetal_mmsyr=acc(xs)[0][0] * 1.022712e-3)
    print(json.dumps(res, indent=1, default=float))
    out[f'z{zs}'] = res

# ---- vertical truncation: a_z(z) linear vs exact at R0, z_sun=0
R0 = 8.122
xs = np.array([-R0, 0, 0.0]); T0 = -hess(xs)
print('\nlinear/exact a_z ratio at Sun column:')
for z in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]:
    az = acc(np.array([-R0, 0, z]))[0][2] - acc(xs)[0][2]
    print(f'  z={z:4.2f}  lin/exact = {T0[2,2]*z/az:6.3f}')

# ---- ball averages on Fibonacci spheres
def fib(N):
    i = np.arange(N) + 0.5
    phi = np.arccos(1 - 2 * i / N); th = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)

for zs in [0.0, 0.0208]:
    xs = np.array([-R0, 0, zs])
    print(f'\nBall averages, z_sun={zs}')
    for R in [0.25, 0.5, 1.0, 2.0]:
        rows = []
        for N in [20000, 80000]:
            n = fib(N)
            a = acc(xs + R * n) - acc(xs)[0]
            M = (3 / R) * (a[:, :, None] * n[:, None, :]).mean(0)  # <T_ij> = 3/R <a_i n_j>
            rows.append(M)
        M = rows[-1]; conv = np.abs(rows[0] - rows[1]).max()
        rho_ball = -np.trace(M) / FOURPIG_PC3
        Om_c = np.sqrt(-M[1, 1]); Ab = (M[0, 0] - M[1, 1]) / (4 * Om_c); Bb = Ab - Om_c
        # LOS-only quadratic-form fit on the sphere: f/R = n^T Mlos n
        f = (a * n).sum(1) / R
        Mlos = f.mean() * np.eye(3) + 7.5 * (f[:, None, None] * (n[:, :, None] * n[:, None, :] - np.eye(3) / 3)).mean(0)
        Oml = np.sqrt(-Mlos[1, 1]); Al = (Mlos[0, 0] - Mlos[1, 1]) / (4 * Oml); Bl = Al - Oml
        print(f'  R={R}: <T> diag=({M[0,0]:.1f},{M[1,1]:.1f},{M[2,2]:.1f}) Txz={M[0,2]:.1f} conv={conv:.2e} rho_ball={rho_ball:.4f} '
              f'A,B=({Ab:.2f},{Bb:.2f}) | LOS-fit diag=({Mlos[0,0]:.0f},{Mlos[1,1]:.0f},{Mlos[2,2]:.0f}) A,B=({Al:.2f},{Bl:.2f}) '
              f'| skymean f/R*3 vs tr<T>: {3*f.mean():.2f} {np.trace(M):.2f}')

# uniform-ball mean density by direct quadrature, and (R^2-r^2)-weighted mean, z_sun=0
xs = np.array([-R0, 0, 0.0])
rng = np.random.default_rng(1)
print('\nDirect density quadrature (MC 400k pts, z_sun=0):')
for R in [0.25, 0.5, 1.0, 2.0]:
    m = 400000
    p = rng.normal(size=(m, 3)); p /= np.linalg.norm(p, axis=1)[:, None]
    r = R * rng.random(m)**(1 / 3)
    x = xs + p * r[:, None]
    rr = rho(x)
    w = R**2 - r**2
    print(f'  R={R}: <rho>_uniform={rr.mean():.4f} +- {rr.std()/np.sqrt(m):.4f}  <rho>_(R2-r2)={np.sum(w*rr)/np.sum(w):.4f}')

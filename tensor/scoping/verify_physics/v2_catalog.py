"""Independent re-check of catalog Fisher forecast + truncation bias + sign convention.
Reads data/pulsars/data.csv read-only. Local frame x->GC, y->l=90, z->NGP.
"""
import numpy as np, csv, astropy.units as u
import gala.potential as gp

CSV = '/orcd/pool/007/pablomer/galactoPINNs/data/pulsars/data.csv'
rows = list(csv.DictReader(open(CSV)))[1:]  # skip units row
def f(r, k):
    try:
        return float(r[k])
    except (ValueError, TypeError):
        return np.nan
recs = []
for r in rows:
    if r['NAME'].strip() == 'J0737-3039B':
        continue
    pb, pbe, ps, pse = f(r, 'ALOS_PB'), f(r, 'ALOS_PB_ERR'), f(r, 'ALOS_PS'), f(r, 'ALOS_PS_ERR')
    if np.isfinite(pb):
        a, s, ch = pb, pbe, 'PB'
    else:
        a, s, ch = ps, pse, 'PS'
    recs.append(dict(name=r['NAME'].strip(), l=f(r, 'GL'), b=f(r, 'GB'), d=f(r, 'DIST'), de=f(r, 'DIST_ERR'),
                     a=a, s=s, ch=ch, pb=pb, pbe=pbe, ps=ps, pse=pse))
print('N rows after dropping J0737-3039B:', len(recs), ' PB:', sum(r['ch'] == 'PB' for r in recs))
S52 = [r for r in recs if np.isfinite(r['a']) and np.isfinite(r['s'])]
S47 = [r for r in S52 if r['de'] / r['d'] <= 1]
print('S52', len(S52), 'S47', len(S47), 'S47 PB', sum(r['ch'] == 'PB' for r in S47),
      ' dropped:', [r['name'] for r in S52 if r['de'] / r['d'] > 1])

K = (u.km**2 / u.s**2 / u.kpc).to(u.mm / u.s / u.yr)  # (km/s)^2/kpc -> mm/s/yr
FOURPIG = 4 * np.pi * 4.300917270e-6 * 1e9
pot = gp.MilkyWayPotential2022()
def acc(x):
    return pot.acceleration(np.atleast_2d(x).T * u.kpc).to(u.mm / u.s / u.yr).value.T

def design(S):
    l = np.radians([r['l'] for r in S]); b = np.radians([r['b'] for r in S]); d = np.array([r['d'] for r in S])
    n = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], 1)
    X = K * d[:, None] * np.stack([n[:, 0]**2, n[:, 1]**2, n[:, 2]**2, 2 * n[:, 0] * n[:, 1], 2 * n[:, 0] * n[:, 2], 2 * n[:, 1] * n[:, 2]], 1)
    return n, d, X

names = ['Txx', 'Tyy', 'Tzz', 'Txy', 'Txz', 'Tyz']
for lab, S in [('S47', S47), ('S52', S52)]:
    n, d, X = design(S)
    s = np.array([r['s'] for r in S]); a_obs = np.array([r['a'] for r in S])
    W = 1 / s**2
    F = X.T @ (W[:, None] * X)
    C = np.linalg.inv(F)
    sig = np.sqrt(np.diag(C))
    tr = np.array([1, 1, 1, 0, 0, 0.])
    sig_tr = np.sqrt(tr @ C @ tr)
    w = (d / s)**2; w /= w.sum(); idx = np.argsort(-w)
    print(f'\n[{lab}] sigma(T) = {np.round(sig).astype(int).tolist()}  sigma(trT)={sig_tr:.0f} sigma(rho)={sig_tr/FOURPIG:.4f}  cond(F)={np.linalg.cond(F):.0f}')
    print('  (d/sigma)^2 weight top5:', [(S[i]['name'], round(S[i]['d'], 2), round(S[i]['s'], 3), round(w[i], 3)) for i in idx[:5]], ' top5 sum', round(w[idx[:5]].sum(), 3))
    # noise-free MW2022 exact a_los at real positions, linear-fit bias
    for zs in [0.0, 0.0208]:
        xs = np.array([-8.122, 0, zs])
        xp = xs + d[:, None] * n
        alos = ((acc(xp) - acc(xs)) * n).sum(1)
        That = C @ (X.T @ (W * alos))
        # truth point T
        H = pot.hessian(xs[:, None] * u.kpc).to(1 / u.Myr**2).value[..., 0] * (1 / u.Myr**2).to((u.km / u.s / u.kpc)**2).value
        Tt = -H; tt = np.array([Tt[0, 0], Tt[1, 1], Tt[2, 2], Tt[0, 1], Tt[0, 2], Tt[1, 2]])
        lin = X @ tt
        print(f'  zs={zs}: linear 6-par fit to exact MW2022 = {np.round(That).astype(int).tolist()} truth={np.round(tt).astype(int).tolist()}'
              f' bias/sig={np.round((That-tt)/sig,1).tolist()} rho_fit={-That[:3].sum()/FOURPIG:.4f} (true {-tt[:3].sum()/FOURPIG:.4f})')
        print(f'      sum((lin-exact)/s)^2={np.sum(((lin-alos)/s)**2):.0f}  sum(exact/s)^2={np.sum((alos/s)**2):.0f}  median|lin-exact|={np.median(np.abs(lin-alos)):.2f}')
        # 3-param axisymmetric fit
        X3 = X[:, :3]; C3 = np.linalg.inv(X3.T @ (W[:, None] * X3)); T3 = C3 @ (X3.T @ (W * alos))
        Om = np.sqrt(-T3[1]); A = (T3[0] - T3[1]) / (4 * Om); B = A - Om
        print(f'      3-par diag fit = {np.round(T3).astype(int).tolist()} sig={np.round(np.sqrt(np.diag(C3))).astype(int).tolist()}  -> Om,A,B=({Om:.1f},{A:.1f},{B:.1f}) rho={-T3.sum()/FOURPIG:.4f}')
        if zs == 0.0208:
            chi_p = np.sum(((a_obs - alos) / s)**2); chi_m = np.sum(((a_obs + alos) / s)**2); chi_0 = np.sum((a_obs / s)**2)
            print(f'  SIGN CHECK: chi2(data vs +model)={chi_p:.0f}  chi2(data vs -model)={chi_m:.0f}  chi2(data vs 0)={chi_0:.0f}  N={len(S)}')
            # PB only
            pbm = np.array([r['ch'] == 'PB' for r in S])
            print(f'     PB-only: +model {np.sum(((a_obs-alos)/s)[pbm]**2):.0f}  -model {np.sum(((a_obs+alos)/s)[pbm]**2):.0f}  zero {np.sum((a_obs/s)[pbm]**2):.0f}  N={pbm.sum()}')
            hi = np.argsort(-1 / s)[:3]
            for i in hi:
                print(f'     {S[i]["name"]}: a_obs={a_obs[i]:.3f}+-{s[i]:.3f}  MW2022 exact={alos[i]:.3f}  ch={S[i]["ch"]}')
            res = (a_obs - alos) / s
            top = np.argsort(-res**2)[:5]
            print('     top chi2 contributors:', [(S[i]['name'], S[i]['ch'], round(res[i]**2)) for i in top])
            # real-data naive linear fit
            Treal = C @ (X.T @ (W * a_obs)); chi = np.sum(((a_obs - X @ Treal) / s)**2)
            print(f'  REAL naive 6-par fit = {np.round(Treal).astype(int).tolist()} +- {np.round(sig).astype(int).tolist()} chi2/dof={chi:.0f}/{len(S)-6}={chi/(len(S)-6):.1f} rho={-Treal[:3].sum()/FOURPIG:.4f}')
    dd = np.array(d); z = np.abs(dd * n[:, 2])
    print(f'  d pct(10,50,90)={np.percentile(dd,[10,50,90]).round(2)} |z| p50={np.median(z):.2f}  sigma p50={np.median(s):.2f}  frac|z|<0.2={np.mean(z<0.2):.2f} N(|z|<0.2)={np.sum(z<0.2)}')

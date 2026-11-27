import numpy as np
R='/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/fire_sims_v2/loo_inputs'
K=977.79222; KMS=1.045937e-6
t=np.load(f'{R}/truth_old1gyr.npz', allow_pickle=True)
x, a, asm = t['x_pool'], t['a_pool'], t['a_pool_smooth']
xo, ao = t['x_obs'][0], t['a_obs'][0]
print('a_obs mm/s/yr', np.round(ao*K,3), ' a_obs_smooth', np.round(t['a_obs_smooth'][0]*K,3))
d = x - xo
for w in (0.5, 1.0):
    m = (np.abs(d[:,0])<w) & (np.abs(d[:,1])<w)
    z = d[m,2]
    print(f'old-star column |dx|,|dy|<{w}: N={m.sum()}  median z={np.median(z):.3f}  mean z (|z|<1)={z[np.abs(z)<1].mean():.3f} kpc')
    for lab, A in (('true', a), ('smooth', asm)):
        az = A[m,2]*K
        sel = np.abs(z) < 0.6
        c = np.polyfit(z[sel], az[sel], 3)
        zz = np.linspace(-0.6, 0.6, 2401); f = np.polyval(c, zz)
        i = np.argmin(np.abs(f))
        print(f'   {lab:6s}: a_z(z) cubic fit |z|<0.6 -> a_z=0 at z={zz[i]:+.3f} kpc; a_z(0)={np.polyval(c,0):+.3f} mm/s/yr; slope at 0 = {np.polyval(np.polyder(c),0)/K/KMS:.0f} (km/s/kpc)^2')
# uniform bubble
b=np.load(f'{R}/bubbles_r2.npz'); xb=b['x_bubble|2.0']-xo; ab=b['a_bubble|2.0']*K
m=(np.abs(xb[:,0])<0.7)&(np.abs(xb[:,1])<0.7)&(np.abs(xb[:,2])<0.8)
c=np.polyfit(xb[m,2], ab[m,2], 3); zz=np.linspace(-0.8,0.8,3201); f=np.polyval(c,zz)
print(f'bubble column N={m.sum()}: a_z=0 at z={zz[np.argmin(np.abs(f))]:+.3f} kpc, a_z(0)={np.polyval(c,0):+.3f}')

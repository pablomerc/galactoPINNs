import json, sys, numpy as np
R='/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/fire_sims_v2'
K = 977.79222            # mm/s/yr per kpc/Myr^2
KMS2 = 1.045937e-6       # Myr^-2 per (km/s/kpc)^2
b = np.load(f'{R}/loo_inputs/bubbles_r2.npz')
xb, ab = b['x_bubble|2.0'], b['a_bubble|2.0']
t = np.load(f'{R}/loo_inputs/truth_old1gyr.npz', allow_pickle=True)
xo, ao = t['x_obs'][0], t['a_obs'][0]
r = xb - xo
D = np.hstack([np.ones((len(r),1)), r])
P = np.linalg.pinv(D)
def T_of(a):  # a: (...,2048,3) absolute, kpc/Myr^2 -> T in (km/s/kpc)^2
    G = np.einsum('kn,...nj->...kj', P, a)[...,1:,:]   # rows: d/dx_k, cols: a_j
    G = np.swapaxes(G,-1,-2)                            # G[i,k] = d a_i/d x_k
    return 0.5*(G+np.swapaxes(G,-1,-2))/KMS2
def summ(T):
    T=np.asarray(T); return dict(Txx=T[...,0,0],Tyy=T[...,1,1],Tzz=T[...,2,2],Txy=T[...,0,1],Txz=T[...,0,2],Tyz=T[...,1,2])
Tt = T_of(ab)
R0 = np.linalg.norm(xo[:2])
print('truth T_R2 diag', np.round(np.diag(Tt)), 'off', np.round([Tt[0,1],Tt[0,2],Tt[1,2]]))
print('truth a_obs mm/s/yr', np.round(ao*K,3), ' Om^2 from a_obs_x/R0 =', round(ao[0]/R0/KMS2,1), ' -Tyy =', round(-Tt[1,1],1))
# NFW-alone baseline
z = np.load(f'{R}/clean_data/results/nfw_alone.npz', allow_pickle=True)
cfg = json.loads(str(z['config'])) if z['config'].dtype.kind in 'US' else json.loads(str(z['config'].item()))
print('nfw cfg keys', [k for k in cfg if 'fac' in k], {k:cfg[k] for k in cfg if 'fac' in k})
afac = cfg.get('a_fac')
Tn = T_of(z['bub_a'][0]/afac)
print('NFW-alone T_R2 diag', np.round(np.diag(Tn)), ' a_sun mm/s/yr', np.round(z['a_sun'][0]/afac*K,3))
for name, path, key in [('clean n50', f'{R}/clean_data/results/shards/n0050_c000-009.npz', ''),
                        ('clean n2000', f'{R}/clean_data/results/shards/n2000_c000-009.npz', ''),
                        ('noisy chi n50', f'{R}/aa_realistic_noise/results/shards/n0050_c000-009.npz', '_chi'),
                        ('noisy chi n2000', f'{R}/aa_realistic_noise/results/shards/n2000_c000-009.npz', '_chi')]:
    s = np.load(path, allow_pickle=True)
    c = json.loads(str(s['config']))
    af = c['a_fac']
    A = s['bub_a'+key]/af; asun = s['a_sun'+key]/af
    T = T_of(A)
    om2_T = -T[:,1,1]; om2_a = asun[:,0]/R0/KMS2
    da = (asun-ao)*K
    print(f'{name:16s} a_sun err mm/s/yr median|.| per comp', np.round(np.median(np.abs(da),0),3),
          ' -Tyy med [5,95]', np.round(np.percentile(om2_T,[50,5,95])),
          ' a_x/R0 med', np.round(np.median(om2_a)),
          ' corr', np.round(np.corrcoef(om2_T, om2_a)[0,1],2),
          ' Txx med', np.round(np.median(T[:,0,0])), ' Tzz med', np.round(np.median(T[:,2,2])))

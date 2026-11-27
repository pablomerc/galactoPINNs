"""Independent re-check of m12i bubble truth tensor and PINN shard tensor (numpy only, read-only)."""
import numpy as np, json
ROOT = '/orcd/pool/007/pablomer/galactoPINNs/clean_experiments/fire_sims_v2/'
MYR2 = 956077.6287794535          # Myr^-2 -> (km/s/kpc)^2
G = 4.300917270e-6; FOURPIG = 4 * np.pi * G * 1e9
zb = np.load(ROOT + 'loo_inputs/bubbles_r2.npz')
print(zb.files)
xb = zb['x_bubble|2.0'].astype(float); ab = zb['a_bubble|2.0'].astype(float)
P = np.load(ROOT + 'clean_data/inputs/pool_count_t100.npz', allow_pickle=True)
xo = P['x_obs'].reshape(3); ao = P['a_obs'].reshape(3)
print('x_obs', xo, 'a_obs (mm/s/yr)', ao * 977.79222)
r = xb - xo; rn = np.linalg.norm(r, axis=1)
print('bubble: N', len(r), 'max r', rn.max().round(3), 'centroid/R', (r.mean(0) / 2).round(3), '<x^2>/R^2', ((r**2).mean(0) / 4).round(3),
      'N(<1)', (rn < 1).sum(), 'N(<0.5)', (rn < 0.5).sum())

def lsq_T(acc, R, boot=0, rng=None):
    m = rn < R
    B = np.column_stack([np.ones(m.sum()), r[m]])
    coef = np.linalg.lstsq(B, acc[m], rcond=None)[0]  # (4,3) coef[k,i]
    Gm = coef[1:].T * MYR2                             # G[i,j] = da_i/dx_j
    T = 0.5 * (Gm + Gm.T)
    asym = np.abs(Gm - Gm.T).max() / np.abs(T).max()
    return T, asym

def show(T, lab):
    Om = np.sqrt(-T[1, 1]); A = (T[0, 0] - T[1, 1]) / (4 * Om)
    print(f'{lab}: Txx={T[0,0]:.0f} Tyy={T[1,1]:.0f} Tzz={T[2,2]:.0f} Txy={T[0,1]:.0f} Txz={T[0,2]:.0f} Tyz={T[1,2]:.0f} '
          f'rho={-np.trace(T)/FOURPIG:.4f} Om,A,B=({Om:.1f},{A:.1f},{A-Om:.1f})')

for R in [0.5, 0.75, 1.0, 1.5, 2.0]:
    T, asym = lsq_T(ab, R)
    show(T, f'truth LSQ R={R} (asym {asym:.3f})')
# Gauss uniform-ball density from bubble via divergence (3/R <a.n>) is not available (no sphere); compare json
print('density_truth_bubbles.json:', open(ROOT + 'loo_inputs/density_truth_bubbles.json').read()[:400])

# PINN clean n=2000 and noisy n=2000/50 chunk 0
for path, keys in [('clean_data/results/shards/n2000_c000-009.npz', ['bub_a']),
                   ('aa_realistic_noise/results/shards/n2000_c000-009.npz', ['bub_a_chi']),
                   ('aa_realistic_noise/results/shards/n0050_c000-009.npz', ['bub_a_chi'])]:
    z = np.load(ROOT + path, allow_pickle=True)
    a_fac = json.loads(str(z['config']))['a_fac']
    for k in keys:
        acc = z[k].astype(float) / a_fac  # kpc/Myr^2, (M,2048,3)
        for R in [1.0, 2.0]:
            Tt, _ = lsq_T(ab, R)
            Ts = np.stack([lsq_T(acc[i], R)[0] for i in range(acc.shape[0])])
            med = np.median(Ts, 0); err = np.median(np.abs(Ts - Tt), 0)
            rho = -np.trace(Ts, axis1=1, axis2=2) / FOURPIG
            print(f'{path.split("/")[0]} {path[-18:-4]} {k} R={R}: median T diag=({med[0,0]:.0f},{med[1,1]:.0f},{med[2,2]:.0f}) off=({med[0,1]:.0f},{med[0,2]:.0f},{med[1,2]:.0f}) '
                  f'| MAE diag=({err[0,0]:.0f},{err[1,1]:.0f},{err[2,2]:.0f}) off=({err[0,1]:.0f},{err[0,2]:.0f},{err[1,2]:.0f}) | rho med {np.median(rho):.4f} [{np.percentile(rho,5):.4f},{np.percentile(rho,95):.4f}] truth {-np.trace(Tt)/FOURPIG:.4f}')
    # flux trace check against stored flux_sun if present
    if 'flux_sun' in z.files or 'flux_sun_chi' in z.files:
        fk = 'flux_sun' if 'flux_sun' in z.files else 'flux_sun_chi'
        print('   ', fk, z[fk].shape, 'median per R', np.median(z[fk], 0))

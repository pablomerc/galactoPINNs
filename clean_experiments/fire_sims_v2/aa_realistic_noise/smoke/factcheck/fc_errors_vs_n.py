import numpy as np, json, glob, os, re, sys
ROOT = '/orcd/pool/007/pablomer/galactoPINNs/clean_experiments/fire_sims_v2'
NOISY = ROOT + '/aa_realistic_noise/results/shards'
CLEAN = ROOT + '/clean_data/results/shards'
b = np.load(ROOT + '/loo_inputs/bubbles_r2.npz')
a_true = b['a_bubble|2.0'].astype(np.float64)            # (2048,3)
a_obs = np.load(ROOT + '/loo_inputs/truth_old1gyr.npz')['a_obs'][0].astype(np.float64)
dens = json.load(open(ROOT + '/loo_inputs/density_truth_bubbles.json'))['R_grid']['2.0']
TOT, BAR, DM = dens['total'][0], dens['baryons'][0], dens['dark'][0]
d_true = a_true - a_obs
na = np.linalg.norm(a_true, axis=-1)

def metrics(bub, sun, flux, a_fac, f2r):
    # bub (M,2048,3), sun (M,3), flux (M,3) raw
    ap = bub.astype(np.float64) / a_fac
    sp = sun.astype(np.float64) / a_fac
    err = np.linalg.norm((ap - sp[:, None, :]) - d_true[None], axis=-1) / na[None]
    gacc = 100 * err.mean(axis=1)
    rh = flux[:, 1].astype(np.float64) * f2r[1]
    rho2 = 100 * (rh - TOT) / TOT
    rhodm2 = 100 * (rh - BAR - DM) / DM
    return gacc, rho2, rhodm2

def ens(seeds, arr):
    cats = seeds[:, 0]
    uc = np.unique(cats)
    out = np.stack([arr[cats == c].astype(np.float64).mean(axis=0) for c in uc])
    return out, np.array([(cats == c).sum() for c in uc])

N_ALL = [50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]
N_MET = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [50, 200, 1000, 2000]
res = {}
for n in N_ALL:
    files = sorted(glob.glob(f'{NOISY}/n{n:04d}_c*.npz'))
    cr = []
    acc = {}
    for f in files:
        z = np.load(f)
        cr.append(z['crossed'])
        if n in N_MET:
            cfg = json.loads(str(z['config'])); a_fac = cfg['a_fac']; f2r = cfg['flux_to_rho_sun']
            seeds = z['seeds']
            for v in ('chi', 'end'):
                bub, sun, flux = z['bub_a_' + v], z['a_sun_' + v], z['flux_sun_' + v]
                m = metrics(bub, sun, flux, a_fac, f2r)
                eb, cnt = ens(seeds, bub); es, _ = ens(seeds, sun); ef, _ = ens(seeds, flux)
                assert (cnt == 10).all()
                me = metrics(eb, es, ef, a_fac, f2r)
                for i, k in enumerate(('gacc', 'rho2', 'rhodm2')):
                    acc.setdefault((v, 'ind', k), []).append(m[i]); acc.setdefault((v, 'ens', k), []).append(me[i])
                del bub
            zc = np.load(os.path.join(CLEAN, os.path.basename(f)))
            cfgc = json.loads(str(zc['config']))
            sc = zc['seeds']; assert (sc == seeds).all()
            bub, sun, flux = zc['bub_a'], zc['a_sun'], zc['flux_sun']
            m = metrics(bub, sun, flux, cfgc['a_fac'], cfgc['flux_to_rho_sun'])
            eb, cnt = ens(sc, bub); es, _ = ens(sc, sun); ef, _ = ens(sc, flux)
            me = metrics(eb, es, ef, cfgc['a_fac'], cfgc['flux_to_rho_sun'])
            for i, k in enumerate(('gacc', 'rho2', 'rhodm2')):
                acc.setdefault(('clean', 'ind', k), []).append(m[i]); acc.setdefault(('clean', 'ens', k), []).append(me[i])
            del bub, zc
        del z
    cr = np.concatenate(cr)
    res[f'crossed|{n}'] = [float(cr.mean()), int(cr.size)]
    for key, lst in acc.items():
        x = np.concatenate(lst)
        q = np.percentile(x, [50, 5, 95])
        res['|'.join(key) + f'|{n}'] = [float(q[0]), float(q[1]), float(q[2]), int(x.size)]
    print(n, len(files), res[f'crossed|{n}'], flush=True)
json.dump(res, open(os.path.dirname(os.path.abspath(__file__)) + '/fc_errors_vs_n.json', 'w'), indent=1)

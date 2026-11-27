"""Independent fact-check: 'Twin-paired differences' (ind, gacc) and 'chi-stop statistics'.
Written from the task definitions only; does not import project code."""
import json, sys
import numpy as np

ROOT = '/orcd/pool/007/pablomer/galactoPINNs/clean_experiments/fire_sims_v2'
NOISY = ROOT + '/aa_realistic_noise/results/shards'
CLEAN = ROOT + '/clean_data/results/shards'
NS = [int(a) for a in sys.argv[1:]] or [50, 200, 2000]
CHUNKS = [(c, c + 9) for c in range(0, 100, 10)]
CHI_STAR = np.sqrt(2 / np.pi)

b = np.load(ROOT + '/loo_inputs/bubbles_r2.npz')
a_true = b['a_bubble|2.0'].astype(np.float64)            # (2048,3)
a_obs = np.load(ROOT + '/loo_inputs/truth_old1gyr.npz')['a_obs'][0].astype(np.float64)
a_true_norm = np.linalg.norm(a_true, axis=-1)
d_true = a_true - a_obs


def gacc(bub_a, a_sun, a_fac):
    ap = bub_a.astype(np.float64) / a_fac
    aps = a_sun.astype(np.float64) / a_fac
    err = np.linalg.norm((ap - aps[:, None, :]) - d_true[None], axis=-1) / a_true_norm[None]
    return 100.0 * err.mean(axis=1)


def q(x):
    return np.median(x), np.percentile(x, 5), np.percentile(x, 95)


out = {}
for n in NS:
    keys, g_chi, g_end, g_cl = [], [], [], []
    crossed, e_chi, chi_end, chi_noise_cat, chi_noise_stored = [], [], [], [], []
    chi_twin, beta_chi, beta_end, beta_twin = [], [], [], []
    for c0, c1 in CHUNKS:
        name = f'n{n:04d}_c{c0:03d}-{c1:03d}.npz'
        z = np.load(f'{NOISY}/{name}')
        zc = np.load(f'{CLEAN}/{name}')
        cfg = json.loads(str(z['config']))
        cfgc = json.loads(str(zc['config']))
        seeds = z['seeds']; seeds_c = zc['seeds']
        assert np.array_equal(seeds, seeds_c), name
        assert cfg['a_fac'] == cfgc['a_fac'], name
        B = seeds.shape[0]
        cats = z['catalogs']
        ci = np.searchsorted(cats, seeds[:, 0])
        assert np.array_equal(cats[ci], seeds[:, 0])
        assert np.array_equal(ci, np.repeat(np.arange(len(cats)), B // len(cats)))
        keys.append(seeds[:, :2])
        g_chi.append(gacc(z['bub_a_chi'], z['a_sun_chi'], cfg['a_fac']))
        g_end.append(gacc(z['bub_a_end'], z['a_sun_end'], cfg['a_fac']))
        g_cl.append(gacc(zc['bub_a'], zc['a_sun'], cfgc['a_fac']))
        crossed.append(z['crossed'].astype(bool))
        e_chi.append(z['e_chi'].astype(np.int64))
        chi_end.append(z['chi_end'].astype(np.float64))
        eps = z['eps_std'].astype(np.float64)
        chi_noise_cat.append(np.abs(eps).mean(axis=1))
        chi_noise_stored.append(z['chi_noise'].astype(np.float64))
        yn = z['y_noisy'].astype(np.float64)[ci]; yt = z['y_true'].astype(np.float64)[ci]
        iv = z['invsig'].astype(np.float64)[ci]
        pc = z['pred_clean'].astype(np.float64)
        chi_twin.append((np.abs(pc - yn) * iv).mean(axis=1))
        den = ((yn - yt) ** 2 * iv ** 2).sum(axis=1)
        for arr, key in ((beta_chi, 'pred_chi'), (beta_end, 'pred_end'), (beta_twin, 'pred_clean')):
            p = z[key].astype(np.float64)
            arr.append(((p - yt) * (yn - yt) * iv ** 2).sum(axis=1) / den)
        # sanity: chi_end equals chi[-1]; chi row e_chi <= chi* for crossers
        chi = z['chi']
        assert np.allclose(chi[-1], z['chi_end']), name
        cr = z['crossed']
        assert np.all(chi[z['e_chi'][cr], np.where(cr)[0]] <= CHI_STAR + 1e-6), name
        z.close(); zc.close()
    cat = lambda L: np.concatenate(L)
    keys = cat(keys)
    assert len(np.unique(keys[:, 0] * 1000 + keys[:, 1])) == len(keys) == 1000
    g_chi, g_end, g_cl = cat(g_chi), cat(g_end), cat(g_cl)
    crossed, e_chi, chi_end = cat(crossed), cat(e_chi), cat(chi_end)
    cnc, cns = cat(chi_noise_cat), cat(chi_noise_stored)
    chi_twin, beta_chi, beta_end, beta_twin = cat(chi_twin), cat(beta_chi), cat(beta_end), cat(beta_twin)
    r = {}
    r['D_noise gacc'] = q(g_end - g_cl)
    r['D_stop gacc'] = q(g_chi - g_end)
    r['D_total gacc'] = q(g_chi - g_cl)
    r['D_stop gacc (crossed)'] = q((g_chi - g_end)[crossed])
    r['crossed %'] = (100 * crossed.mean(),)
    r['chi-stop epoch (crossers)'] = q(e_chi[crossed] + 1)
    r['chi @2500'] = q(chi_end)
    r['chi_noise'] = q(cnc)
    r['chi_noise stored-key max|diff|'] = (np.abs(cnc - cns).max(),)
    r['chi_twin'] = q(chi_twin)
    r['twins <= chi* %'] = (100 * (chi_twin <= CHI_STAR).mean(),)
    r['beta chi (median)'] = (np.median(beta_chi),)
    r['beta @2500 (median)'] = (np.median(beta_end),)
    r['beta twin (median)'] = (np.median(beta_twin),)
    r['n_catalogs'] = (len(cnc),)
    r['n_models'] = (len(g_chi),)
    out[n] = {k: [float(x) for x in v] for k, v in r.items()}
    for k, v in r.items():
        print(n, k, ' '.join(f'{x:.5f}' for x in v), flush=True)

json.dump(out, open(ROOT + '/aa_realistic_noise/smoke/factcheck/fc_twin_chistats.json', 'w'), indent=1)

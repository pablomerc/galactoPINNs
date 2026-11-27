import json, re
res = json.load(open('fc_errors_vs_n.json'))
lines = open('/orcd/pool/007/pablomer/galactoPINNs/clean_experiments/fire_sims_v2/aa_realistic_noise/results/summary.md').read().split('\n')
sec = {'### Noisy, chi-stop models': 'chi', '### Noisy, epoch-2500 models': 'end', '### Clean run': 'clean'}
cur = None; rows = []; nmis = 0
num = r'([+-]?\d+\.\d+)'
cell = re.compile(num + r' \[' + num + r', ' + num + r'\]')
for L in lines:
    if L.startswith('## ') : cur = None
    for k, v in sec.items():
        if L.startswith(k): cur = v
    if cur and L.startswith('| ') and L.split('|')[1].strip().isdigit():
        parts = [p.strip() for p in L.strip('|').split('|')]
        n = int(parts[0])
        if n not in (50, 200, 1000, 2000): continue
        for (lev, q), c in zip([('ind','gacc'),('ind','rho2'),('ind','rhodm2'),('ens','gacc'),('ens','rho2'),('ens','rhodm2')], parts[1:]):
            m = cell.match(c); pv = [float(x) for x in m.groups()]
            dec = len(m.group(1).split('.')[1]); unit = 10**-dec
            mine = res[f'{cur}|{lev}|{q}|{n}'][:3]
            for lab, a, b in zip(('med','p5','p95'), mine, pv):
                d = abs(a - b); bad = d > 0.5*unit + 0.02*unit
                nmis += bad
                rows.append(f'{cur:5s} {lev:3s} {q:6s} n={n:4d} {lab:3s} mine={a:+.4f} md={b:+.{dec}f} diff={d:.4f}' + ('  MISMATCH' if bad else ''))
for r in rows: print(r)
# crossed
md_cross = {}
for L in lines:
    p = [x.strip() for x in L.strip('|').split('|')]
    if len(p) == 6 and p[0].isdigit() and p[1] == '1000' and p[3] == '100':
        md_cross[int(p[0])] = float(p[4])
for n, v in md_cross.items():
    a = res[f'crossed|{n}'][0]; d = abs(a - v); bad = d > 0.0005 + 1e-12
    nmis += bad
    print(f'crossed n={n:4d} mine={a:.4f} md={v} diff={d:.4f}' + ('  MISMATCH' if bad else ''))
print('n_rows', len(rows) + len(md_cross), 'mismatches', nmis)

import sys, numpy as np
sys.path.insert(0, '/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/mock_catalog')
import catalog as C
cat = C.load_catalog()
print(type(cat))
def g(k):
    try: return np.asarray(cat[k])
    except Exception: return np.asarray(getattr(cat, k))
keys = list(cat.keys()) if hasattr(cat, 'keys') else [k for k in dir(cat) if not k.startswith('_')]
print(keys)
nm = np.asarray(cat['name']); d = np.asarray(cat['d_kpc'], float); s = np.asarray(cat['sigma_mmsyr'], float)
l = np.radians(np.asarray(cat['l_deg'], float)); b = np.radians(np.asarray(cat['b_deg'], float))
n = np.stack([np.cos(b)*np.cos(l), np.cos(b)*np.sin(l), np.sin(b)], 1)
K = 1.0227e-3
def design(n, d):
    return K*d[:,None]*np.stack([n[:,0]**2, n[:,1]**2, n[:,2]**2, 2*n[:,0]*n[:,1], 2*n[:,0]*n[:,2], 2*n[:,1]*n[:,2]], 1)
for lab, m in (('S47 all', np.ones(len(d), bool)), ('S47 d<3', d < 3.0)):
    X = design(n[m], d[m]) / s[m][:, None]
    F = X.T @ X; C_ = np.linalg.inv(F); sig = np.sqrt(np.diag(C_))
    # trace sigma
    v = np.array([1,1,1,0,0,0.]); st = np.sqrt(v @ C_ @ v)
    w = (d[m]/s[m])**2; w = w/w.sum(); o = np.argsort(-w)[:3]
    print(f'{lab}: N={m.sum()} sigma(T)={np.round(sig)} sigma(rho)={st/54047:.4f}  top weights', [(nm[m][i], round(float(w[i]),2)) for i in o])
print('dropped by d<3:', list(nm[d >= 3]), np.round(d[d>=3],2))

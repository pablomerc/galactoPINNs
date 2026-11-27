"""Analytic-baseline-alone metrics on m12i (no NN): NFW (current AB), MW2022, MW2022 refits.

Same metrics as clean_data Fig. 1 (gacc_b2, 2-kpc Gauss-law rho) + ring v_c, NN output = 0.
Fits: (i) MW2022 family to m12i ring v_c (external-RC analog), (ii) one mass factor from a_sun,
(iii) NFW / MW2022 family fit directly to clean pulsar catalogs (Sun-relative LOS + Sun anchor).
"""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

jax.config.update("jax_enable_x64", True)
import galax.potential as gp  # noqa: E402

V2 = Path("/orcd/pool/007/pablomer/galactoPINNs/clean_experiments/fire_sims_v2")
sys.path.insert(0, str(V2.parent))
from mock_catalog.draw import draw_trial, load_pool  # noqa: E402

G = 4.498502151469554e-12            # kpc^3 / (Msun Myr^2)
KMS_PER_KPCMYR = 977.792221          # km/s per kpc/Myr
OBS = np.array([-8.1, 0.0, 0.0])

zb = np.load(V2 / "loo_inputs/bubbles_r2.npz")
XB, AB = zb["x_bubble|2.0"], zb["a_bubble|2.0"]
zt = np.load(V2 / "clean_data/inputs/truth_extra.npz")
RING_R, RING_X, RING_VC = zt["ring_R"], zt["ring_x"], zt["ring_vc_kms"]
dj = json.load(open(V2 / "loo_inputs/density_truth_bubbles.json"))["R_grid"]["2.0"]
RHO_TOT, RHO_DM = dj["total"][0], dj["dark"][0]
pool = load_pool(V2 / "clean_data/inputs/pool_count_t100.npz")
X_OBS, A_OBS = pool["x_obs"], pool["a_obs"]


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], -1)


NH = fib(2048)
SURF = OBS + 2.0 * NH
RSEL = [4.0, 6.0, 8.0, 10.0, 12.0, 15.5]


@jax.jit
def _nfw_acc(prm, x):
    return gp.NFWPotential(m=prm[0], r_s=prm[1], units="galactic").acceleration(x, t=0.0)


@jax.jit
def _mw_acc(prm, x):
    md, hR, hz, mh, rs, mb, mn = (prm[i] for i in range(7))
    return gp.CompositePotential(
        disk=gp.MN3Sech2Potential(m_tot=md, h_R=hR, h_z=hz, units="galactic"),
        halo=gp.NFWPotential(m=mh, r_s=rs, units="galactic"),
        bulge=gp.HernquistPotential(m_tot=mb, r_s=1.0, units="galactic"),
        nucleus=gp.HernquistPotential(m_tot=mn, r_s=0.0688, units="galactic")).acceleration(x, t=0.0)


def nfw(m, rs):
    return (_nfw_acc, jnp.array([m, rs]))


def mw(md=4.7717e10, hR=2.6, hz=0.3, mh=5.5427e11, rs=15.626, mb=5e9, mn=1.8142e9, f=1.0):
    return (_mw_acc, jnp.array([f * md, hR, hz, f * mh, rs, f * mb, f * mn]))


def acc(pot, x):
    fn, prm = pot
    return np.asarray(fn(prm, jnp.asarray(x, dtype=jnp.float64)))


def metrics(pot):
    a_b, a_s = acc(pot, XB), acc(pot, X_OBS[None])[0]
    gacc = np.mean(np.linalg.norm((a_b - a_s) - (AB - A_OBS), axis=1) / np.linalg.norm(AB, axis=1))
    rho = -3 * np.mean(np.sum(acc(pot, SURF) * NH, 1)) / (4 * np.pi * G * 2.0) * 1e-9
    a_r = acc(pot, RING_X.reshape(-1, 3)).reshape(RING_X.shape)
    rhat = RING_X / np.linalg.norm(RING_X, axis=-1, keepdims=True)
    vc2 = RING_R * np.mean(-np.sum(a_r * rhat, -1), 1)
    vc = np.where(vc2 > 0, np.sqrt(np.abs(vc2)), np.nan) * KMS_PER_KPCMYR
    rc = {R: 100 * (vc[np.argmin(abs(RING_R - R))] / RING_VC[np.argmin(abs(RING_R - R))] - 1)
          for R in RSEL}
    return dict(gacc=100 * gacc, rho_tot=100 * (rho / RHO_TOT - 1),
                rho_dm=100 * (rho - RHO_TOT) / RHO_DM, sun_off=np.linalg.norm(a_s - A_OBS)
                / np.linalg.norm(A_OBS) * 100, rc=rc)


def show(name, m):
    rc = " ".join(f"{m['rc'][R]:+5.1f}" for R in RSEL)
    print(f"{name:44s} gacc {m['gacc']:5.2f}%  rho_tot {m['rho_tot']:+6.1f}%  "
          f"rho_DM {m['rho_dm']:+7.1f}%  |a_sun| off {m['sun_off']:5.1f}%  vc@{RSEL}: {rc}",
          flush=True)


t0 = time.time()
print(f"truth: rho_tot {RHO_TOT:.5f} rho_DM {RHO_DM:.5f}; vc(8.0) = "
      f"{RING_VC[np.argmin(abs(RING_R - 8.0))]:.1f} km/s; |a_sun| = {np.linalg.norm(A_OBS):.4e}")
show("NFW (current AB, m=5.4e11 rs=15.62)", metrics(nfw(5.4e11, 15.62)))
show("MW2022 as published", metrics(mw()))

# (ii) one global mass factor fixed by |a_sun| (already in the loss as the anchor)
def res_f(p):
    return [np.linalg.norm(acc(mw(f=p[0]), X_OBS[None])[0]) / np.linalg.norm(A_OBS) - 1]
f_sun = least_squares(res_f, [1.0]).x[0]
show(f"MW2022 x {f_sun:.3f} (mass factor from |a_sun|)", metrics(mw(f=f_sun)))

# (i) MW2022 family refit to m12i's ring rotation curve, R = 4..20 kpc (external-RC analog)
sel = (RING_R >= 4.0) & (RING_R <= 20.0)
rh = RING_X[sel] / np.linalg.norm(RING_X[sel], axis=-1, keepdims=True)


def vc_model(pot):
    a_r = acc(pot, RING_X[sel].reshape(-1, 3)).reshape(RING_X[sel].shape)
    return np.sqrt(np.clip(RING_R[sel] * np.mean(-np.sum(a_r * rh, -1), 1), 0, None)) * KMS_PER_KPCMYR


def fit_rc(free_hR):
    def unpack(p):
        md, mh, rs, mb = 10 ** p[0], 10 ** p[1], p[2], 10 ** p[3]
        return dict(md=md, mh=mh, rs=rs, mb=mb, hR=p[4] if free_hR else 2.6)
    p0 = [np.log10(4.7717e10), np.log10(5.5427e11), 15.626, np.log10(5e9)] + ([2.6] if free_hR else [])
    lo = [9, 10, 2, 7] + ([1.0] if free_hR else [])
    hi = [12, 13, 60, 11] + ([6.0] if free_hR else [])
    r = least_squares(lambda p: vc_model(mw(**unpack(p))) / RING_VC[sel] - 1, p0, bounds=(lo, hi),
                      diff_step=1e-4)
    return unpack(r.x)


for free in (False, True):
    kw = fit_rc(free)
    tag = ", ".join(f"{k}={v:.3g}" for k, v in kw.items())
    show(f"MW2022 family fit to m12i RC ({'hR free' if free else 'hR=2.6'})", metrics(mw(**kw)))
    print(f"    params: {tag}", flush=True)
print(f"[{time.time() - t0:.0f}s]", flush=True)

# (iii) parametric fit to the clean pulsar catalog itself (step 1 of the proposed loop)


def fit_data(cat, kind):
    x, nh, y = cat["x"], cat["n_hat"], cat["y_los_true"]
    if kind == "nfw":
        p0, lo, hi = [np.log10(5.4e11), 15.62], [10, 0.5], [13.5, 200]
        mk = lambda p: nfw(10 ** p[0], p[1])  # noqa: E731
    else:
        p0 = [np.log10(4.7717e10), 2.6, 0.3, np.log10(5.5427e11), 15.626, np.log10(5e9)]
        lo, hi = [9, 0.5, 0.05, 10, 2, 7], [12, 8, 2.0, 13, 60, 11]
        mk = lambda p: mw(md=10 ** p[0], hR=p[1], hz=p[2], mh=10 ** p[3], rs=p[4], mb=10 ** p[5])  # noqa: E731

    def res(p):
        pot = mk(p)
        a_s = acc(pot, X_OBS[None])[0]
        los = np.sum((acc(pot, x) - a_s) * nh, 1) - y
        return np.concatenate([los, a_s - A_OBS])   # trainer's weighting: n LOS + 3 anchor terms
    r = least_squares(res, p0, bounds=(lo, hi), diff_step=1e-4, loss="soft_l1",
                      f_scale=1e-3 * np.linalg.norm(A_OBS))
    return mk(r.x), r.x


CATS = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
for n in (50, 200, 2000):
    for kind in ("nfw", "mw"):
        ms, ps = [], []
        for c in CATS:
            pot, p = fit_data(draw_trial(pool, c, n, "s0"), kind)
            ms.append(metrics(pot))
            ps.append(p)
        med = {k: float(np.median([m[k] for m in ms])) for k in ("gacc", "rho_tot", "rho_dm", "sun_off")}
        med["rc"] = {R: float(np.nanmedian([m["rc"][R] for m in ms])) for R in RSEL}
        q = lambda k: np.percentile([m[k] for m in ms], [10, 90])  # noqa: E731
        show(f"fit to pulsars n={n} {kind} (median of {len(ms)})", med)
        print(f"    10-90%: gacc {q('gacc').round(2)}  rho_tot {q('rho_tot').round(1)}  "
              f"median params {np.round(np.median(ps, 0), 3)}  [{time.time() - t0:.0f}s]", flush=True)

#!/usr/bin/env python
"""Fit the MW2022-family analytic baselines of the clean_ab arms (CPU, float64).

  --global   inputs/ab_global.json:
             * check: ab_family.make_pot(MW22) == galax MilkyWayPotential2022 (accelerations)
             * mw22m12i = the MW2022 recipe applied to m12i (how MW2022 was built for the MW:
               disk radial profile from a rotation curve, vertical structure from the solar-
               neighbourhood vertical force, masses from the enclosed-mass curve). Fit
               (m_disk, h_R, h_z, m_halo, r_s, m_bulge) to
                 (a) m12i's ring rotation curve, R = 2-20 kpc (truth_extra ring_vc_kms; 37 points,
                     fractional residuals) - Eilers+19 RC + inner enclosed-mass analog;
                 (b) the local vertical force K_z(|z|) at the Sun: smoothed-truth a_z * sign(z) of the
                     sun4 val points within 1 kpc (cylindrical) of the Sun, 6 |z| bins to 1.2 kpc,
                     residuals / |K_z| of the top bin, total weight = the RC's - Darragh-Ford+23
                     phase-spiral analog. Idealized: truth-precision, no measurement error.
               r_s is fixed at MW2022's 15.626 kpc (no m12i analog of the outer mass curve).
             * baseline-alone metrics (2-kpc gacc, 2-kpc rho_tot, v_c) for nfw / mw22 / mw22m12i
  --n N      inputs/ab_fit/nNNNN.npz (--family het: inputs/ab_fit_noisy/, noisy labels, W weights): mw22fit, one fit per catalog c = 0..99 to its own clean
             pulsars draw_trial(pool, c, N, 's0') (the PINN's exact training data): Sun-relative
             LOS residuals + the 3 Sun-anchor components (the trainer's term weights), soft-L1
             (f_scale 1e-3 |a_sun|), start at MW2022, bounds below. Plus baseline-alone metrics.
"""
import argparse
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

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path.insert(0, str(V2.parent))
sys.path.insert(0, str(V2))
sys.path.insert(0, str(HERE))
from ab_family import MW22, NAMES, make_pot  # noqa: E402
from mock_catalog.draw import draw_trial, load_pool  # noqa: E402
from noise import arm_weights  # noqa: E402

G = 4.498502151469554e-12            # kpc^3 / (Msun Myr^2)
KMS = 977.79222                      # km/s per kpc/Myr
OBS = np.array([-8.1, 0.0, 0.0])
# fitted vector q = [log10 m_disk, h_R, h_z, log10 m_halo, r_s, log10 m_bulge]; nucleus fixed
Q_LO = np.array([9.0, 1.0, 0.05, 10.0, 2.0, 7.0])
Q_HI = np.array([12.0, 10.0, 3.0, 13.0, 80.0, 11.0])


def q_to_p(q):
    return jnp.stack([10 ** q[0], q[1], q[2], 10 ** q[3], q[4], 10 ** q[5], MW22[6]])


Q0 = np.array([np.log10(MW22[0]), MW22[1], MW22[2], np.log10(MW22[3]), MW22[4], np.log10(MW22[5])])


@jax.jit
def acc_p(p, x):
    return make_pot(p).acceleration(x, t=0.0)


@jax.jit
def acc_nfw(x):
    return gp.NFWPotential(m=5.4e11, r_s=15.62, units="galactic").acceleration(x, t=0.0)


def fib(n):
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], -1)


def load_eval():
    zb = np.load(V2 / "loo_inputs/bubbles_r2.npz")
    zt = np.load(HERE / "inputs/truth_extra.npz")
    dj = json.load(open(V2 / "loo_inputs/density_truth_bubbles.json"))["R_grid"]["2.0"]
    nh = fib(2048)
    return dict(xb=zb["x_bubble|2.0"], ab=zb["a_bubble|2.0"], ring_R=zt["ring_R"], ring_x=zt["ring_x"],
                ring_vc=zt["ring_vc_kms"], rho_tot=dj["total"][0], rho_dm=dj["dark"][0], nh=nh,
                surf=OBS + 2.0 * nh)


def ab_metrics(accf, E, a_obs):
    """Baseline alone vs truth: Fig. 1 recipes (gacc_b2, 2-kpc Gauss rho) + ring v_c."""
    a_b, a_s = accf(E["xb"]), accf(OBS[None])[0]
    gacc = np.mean(np.linalg.norm((a_b - a_s) - (E["ab"] - a_obs), axis=1) / np.linalg.norm(E["ab"], axis=1))
    rho = -3 * np.mean(np.sum(accf(E["surf"]) * E["nh"], 1)) / (4 * np.pi * G * 2.0) * 1e-9
    rx = E["ring_x"]
    a_r = accf(rx.reshape(-1, 3)).reshape(rx.shape)
    vc2 = E["ring_R"] * np.mean(-np.sum(a_r * rx / np.linalg.norm(rx, axis=-1, keepdims=True), -1), 1)
    vc = np.where(vc2 > 0, np.sqrt(np.abs(vc2)), np.nan) * KMS
    return dict(gacc=float(gacc), rho_tot=float(rho / E["rho_tot"] - 1),
                rho_dm=float((rho - E["rho_tot"]) / E["rho_dm"]), vc_frac=(vc / E["ring_vc"] - 1).tolist())


def fmt(m, R=(4.0, 8.0, 12.0), ring_R=None):
    vc = " ".join(f"{100 * m['vc_frac'][int(np.argmin(abs(ring_R - r)))]:+.1f}" for r in R)
    return (f"gacc {100 * m['gacc']:.2f}%  rho_tot {100 * m['rho_tot']:+.1f}%  "
            f"rho_DM {100 * m['rho_dm']:+.1f}%  v_c(4/8/12) {vc}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--global", dest="glob", action="store_true")
    ap.add_argument("--n", type=int)
    ap.add_argument("--family", default="s0", choices=["s0", "het"],
                    help="s0: clean labels -> inputs/ab_fit/; het: aa_realistic_noise's noisy labels with "
                         "its W = (1/sigma)/mean(1/sigma) term weights -> inputs/ab_fit_noisy/")
    args = ap.parse_args()
    pool = load_pool(HERE / "inputs/pool_count_t100.npz")
    zt = np.load(V2 / "loo_inputs/truth_old1gyr.npz")
    a_obs = np.asarray(zt["a_obs"][0], dtype=np.float64)
    assert np.allclose(pool["a_obs"].ravel(), a_obs, rtol=1e-6) and np.allclose(pool["x_obs"].ravel(), OBS)
    E = load_eval()
    t0 = time.time()

    if args.glob:
        # (0) the family reproduces galax's MilkyWayPotential2022
        mw = gp.MilkyWayPotential2022(units="galactic")
        ref = np.asarray(jax.jit(lambda x: mw.acceleration(x, t=0.0))(jnp.asarray(E["xb"])))
        got = np.asarray(acc_p(jnp.asarray(MW22), jnp.asarray(E["xb"])))
        dev = float(np.max(np.linalg.norm(got - ref, axis=1) / np.linalg.norm(ref, axis=1)))
        print(f"make_pot(MW22) vs galax MilkyWayPotential2022: max rel diff {dev:.2e}", flush=True)
        assert dev < 1e-10

        # (1) mw22m12i: RC + local vertical force
        sel = (E["ring_R"] >= 2.0) & (E["ring_R"] <= 20.0)
        x_rc = np.stack([-E["ring_R"][sel], 0 * E["ring_R"][sel], 0 * E["ring_R"][sel]], -1)  # axisymmetric model
        vc_t = E["ring_vc"][sel]
        xs, asm = zt["x_val|sun4"], zt["a_val_smooth|sun4"]
        cyl = (np.hypot(xs[:, 0] - OBS[0], xs[:, 1] - OBS[1]) < 1.0) & (np.abs(xs[:, 2]) < 1.2)
        xz, sz = xs[cyl], np.sign(xs[cyl, 2])
        zbin = np.minimum((np.abs(xz[:, 2]) / 0.2).astype(int), 5)
        kz_t = np.array([np.mean(asm[cyl][zbin == b, 2] * sz[zbin == b]) for b in range(6)])
        nb = np.bincount(zbin, minlength=6)
        w_v = np.sqrt(sel.sum() / 6.0)
        print(f"vertical constraint: {cyl.sum()} sun4 points, per bin {nb.tolist()}, "
              f"K_z(|z|) truth [kpc/Myr^2] {np.round(kz_t, 6).tolist()}", flush=True)
        xz_j, x_rc_j = jnp.asarray(xz), jnp.asarray(x_rc)

        def res_m12i(q):
            p = q_to_p(jnp.asarray(q))
            a_rc = np.asarray(acc_p(p, x_rc_j))
            vc = np.sqrt(np.clip(E["ring_R"][sel] * a_rc[:, 0], 0, None)) * KMS    # a_R = +a_x at x < 0
            kz = np.asarray(acc_p(p, xz_j))[:, 2] * sz
            kz_b = np.array([kz[zbin == b].mean() for b in range(6)])
            return np.concatenate([vc / vc_t - 1, w_v * (kz_b - kz_t) / abs(kz_t[-1])])

        # r_s fixed at MW2022's: within 20 kpc the RC cannot bound it (a free fit runs to r_s = 80 kpc,
        # m_halo = 3.3e12); MW2022 pinned its halo with enclosed masses to 150 kpc, which m12i lacks here
        free = np.array([0, 1, 2, 3, 5])
        full = lambda q5: np.insert(np.asarray(q5), 4, MW22[4])            # noqa: E731
        r = least_squares(lambda q5: res_m12i(full(q5)), Q0[free], bounds=(Q_LO[free], Q_HI[free]),
                          diff_step=1e-5, x_scale="jac")
        r.x = full(r.x)
        p_m = np.asarray(q_to_p(jnp.asarray(r.x)))
        rr = res_m12i(r.x)
        print(f"mw22m12i fit: cost {r.cost:.3e}  RC rms {100 * np.sqrt(np.mean(rr[:sel.sum()] ** 2)):.2f}%  "
              f"K_z rms {100 * np.sqrt(np.mean((rr[sel.sum():] / w_v) ** 2)):.2f}% of |K_z(top bin)|  "
              f"at bound: {[NAMES[i] for i in free if np.isclose(r.x[i], Q_LO[i]) or np.isclose(r.x[i], Q_HI[i])]} (r_s fixed)",
              flush=True)
        print("  p = " + ", ".join(f"{k}={v:.4g}" for k, v in zip(NAMES, p_m)), flush=True)

        out = dict(mw22=dict(p=MW22.tolist()), mw22m12i=dict(p=p_m.tolist(), cost=float(r.cost),
                   rc_resid=rr[:sel.sum()].tolist(), kz_resid=(rr[sel.sum():] / w_v).tolist(),
                   kz_truth=kz_t.tolist(), kz_bin_counts=nb.tolist()), ab_alone={})
        for name, accf in (("nfw", lambda x: np.asarray(acc_nfw(jnp.asarray(x)))),
                           ("mw22", lambda x: np.asarray(acc_p(jnp.asarray(MW22), jnp.asarray(x)))),
                           ("mw22m12i", lambda x: np.asarray(acc_p(jnp.asarray(p_m), jnp.asarray(x))))):
            m = ab_metrics(accf, E, a_obs)
            out["ab_alone"][name] = m
            print(f"{name:9s} alone: {fmt(m, ring_R=E['ring_R'])}", flush=True)
        (HERE / "inputs/ab_global.json").write_text(json.dumps(out, indent=1))
        print(f"wrote inputs/ab_global.json [{time.time() - t0:.0f}s]", flush=True)

    if args.n:
        n = args.n
        f_scale = 1e-3 * np.linalg.norm(a_obs)

        @jax.jit
        def res_j(q, x, nh, y, w):
            p = q_to_p(q)
            a_s = acc_p(p, jnp.asarray(OBS)[None])[0]
            los = w * (jnp.sum((acc_p(p, x) - a_s) * nh, 1) - y)
            return jnp.concatenate([los, a_s - a_obs])

        jac_j = jax.jit(jax.jacfwd(res_j))
        P, Q, cost, nfev, status, mets = [], [], [], [], [], []
        for c in range(100):
            d = draw_trial(pool, c, n, args.family)
            if args.family == "s0":
                y, w = d["y_los_true"], np.ones(n)
            else:                       # train_noisy's labels and W weights (noise.arm_weights 'W')
                y, w = d["y_los"], np.asarray(arm_weights(d["sigma_mmsyr"], "W"))
            args_j = (jnp.asarray(d["x"]), jnp.asarray(d["n_hat"]), jnp.asarray(y), jnp.asarray(w))
            r = least_squares(lambda q: np.asarray(res_j(jnp.asarray(q), *args_j)), Q0,
                              jac=lambda q: np.asarray(jac_j(jnp.asarray(q), *args_j)),
                              bounds=(Q_LO, Q_HI), loss="soft_l1", f_scale=f_scale, x_scale="jac",
                              max_nfev=2000)
            p = np.asarray(q_to_p(jnp.asarray(r.x)))
            P.append(p), Q.append(r.x), cost.append(r.cost), nfev.append(r.nfev), status.append(r.status)
            m = ab_metrics(lambda x: np.asarray(acc_p(jnp.asarray(p), jnp.asarray(x))), E, a_obs)
            mets.append([m["gacc"], m["rho_tot"], m["rho_dm"]])
            if c % 20 == 0:
                print(f"n={n} c={c}: status {r.status} nfev {r.nfev}  {fmt(m, ring_R=E['ring_R'])}  "
                      f"[{time.time() - t0:.0f}s]", flush=True)
        Q, mets = np.array(Q), np.array(mets)
        at_bound = np.isclose(Q, Q_LO) | np.isclose(Q, Q_HI)
        dest = HERE / ("inputs/ab_fit" if args.family == "s0" else "inputs/ab_fit_noisy") / f"n{n:04d}.npz"
        np.savez(dest.with_suffix(".tmp.npz"), n=n, p=np.array(P), q=Q, cost=np.array(cost),
                 nfev=np.array(nfev), status=np.array(status), at_bound=at_bound,
                 ab_gacc=mets[:, 0], ab_rho_tot=mets[:, 1], ab_rho_dm=mets[:, 2], names=np.array(NAMES),
                 q_lo=Q_LO, q_hi=Q_HI, f_scale=f_scale)
        dest.with_suffix(".tmp.npz").rename(dest)
        med = np.median(mets, 0)
        print(f"n={n}: wrote {dest.name}; baseline alone median gacc {100 * med[0]:.2f}% "
              f"rho_tot {100 * med[1]:+.1f}%; fraction at a bound per param "
              f"{dict(zip(NAMES[:6], at_bound.mean(0).round(2).tolist()))}; status {np.bincount(status).tolist()} "
              f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()

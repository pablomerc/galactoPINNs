"""PINN IV driver for the multiple_sims experiment.

One (sim, baseline) pair per invocation. This is run_arch_bfe_vmap.py cut
down to the IV rung — NN + FIXED analytic baseline, residual u* scaling —
with the baseline selectable:

  --baseline nfw : the deliberately misspecified MW-tuned NFW
                   (m=5.4e11, r_s=15.62), identical to run_arch_vmap's IV
  --baseline bfe : the per-sim Hernquist-Ostriker expansion (n,l <= 4) fit
                   to that sim's own particle table, identical to
                   run_arch_bfe_vmap's IV

Everything experimental is inherited verbatim: catalog noise family "het"
with the whitened-L1 arm (hetW), modes LOS / LOS+rho, seeds, 30k pool,
sun4/sun15/gc15 eval regions, vmap-stacked trials.

New here: a total-density evaluation in a sphere of radius R (default 3
kpc) around the Sun. Enclosed mass via the divergence theorem on a
Fibonacci sphere (the 04_density_rho_dm.ipynb "Gauss" estimator):

    M_pred = -R^2/G * <a_pred . rhat>            (a in kpc/Myr^2)

against M_true = sum of ALL particle masses in the sphere (truth_multi.py's
sphere_mass.json). The frame correction a_frame baked into the labels is a
constant vector, whose net flux through any closed surface is zero, so it
cancels here by construction.

Outputs: results/<sim>/<baseline>/{results.csv, density.csv,
per_point_errors.npz}.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
from flax import nnx
import galax.potential as gp

from simconfig import (
    DENSITY_R_KPC,
    RESULTS_DIR,
    SIMS,
    bfe_path,
    sphere_mass_path,
    truth_path,
)

from galactoPINNs.evaluate import (
    cylindrical_error_decomposition,
    error_decomposition,
)
from galactoPINNs.models.static_model import StaticModel

from datasets import OBSERVER, HALO_RS, build_data, sample_colloc_scaled
from noise import (
    NOISE_FAMILY_SEED,
    apply_los_noise,
    arm_weights,
    draw_sigmas_mmsyr,
    sigma_scale_factor,
)
from run_noise_vmap import make_ensemble_fns, stack_states
from chistop import CHI_TARGET, make_chistop_fns
from bfe_baseline import BFEPotential, load_bfe
from fire_truth import G  # kpc^3 / (Msun Myr^2)

MODES = ("LOS", "LOS+rho")
REGIONS = ("sun4", "sun15", "gc15")
FAMILY, ARM = "het", "W"          # catalog noise, whitened L1 (hetW)
BASE_M = 5.4e11                   # MW-tuned NFW mass, Msun
N_SPHERE = 2048                   # Fibonacci points for the Gauss flux


def switch_row(mode, lambda_rho):
    """(w3d, wlos, anch_on, lam_anchor, lam_rho, sq_on) — run_arch_vmap's
    switch_row_arch: no Sun anchor, l1 LOS loss."""
    return {
        "LOS":     (0.0, 1.0, 0.0, 0.0, 0.0,        0.0),
        "LOS+rho": (0.0, 1.0, 0.0, 0.0, lambda_rho, 0.0),
    }[mode]


def fibonacci_sphere(k: int) -> np.ndarray:
    """(k, 3) unit vectors, near-uniform; sum of n-hats ~ 0 so any constant
    field integrates away."""
    i = np.arange(k, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / k)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta),
                     np.cos(phi)], axis=1)


def a_star_phys(cfg) -> float:
    """kpc/Myr^2 per scaled acceleration unit (the a-transform is a pure
    constant factor — the noise machinery already relies on that)."""
    eps = 1e-3
    fac = float(jnp.linalg.norm(
        cfg["a_transformer"].transform(jnp.array([[eps, 0.0, 0.0]])))) / eps
    return 1.0 / fac


def nfw_accel_phys(x, m=BASE_M, rs=HALO_RS):
    """Analytic NFW acceleration, kpc/Myr^2 (fit_bfe.py's context helper)."""
    r = np.linalg.norm(x, axis=1)
    A = G * m
    dphidr = A * (np.log(1.0 + r / rs) / r**2
                  - 1.0 / (r * rs * (1.0 + r / rs)))
    return -dphidr[:, None] * (x / r[:, None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=SIMS)
    ap.add_argument("--baseline", required=True, choices=("nfw", "bfe"))
    ap.add_argument("--n-grid", default="50,200,500")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--n-val", type=int, default=4096)
    ap.add_argument("--lambda-rho", type=float, default=1.0)
    ap.add_argument("--n-colloc", type=int, default=512)
    ap.add_argument("--r-density", type=float, default=DENSITY_R_KPC)
    ap.add_argument("--stop", default="fixed", choices=("fixed", "chi"),
                    help="'fixed': train the full --epochs budget (legacy "
                         "protocol); 'chi': per-trial chi-matched stopping "
                         "(discrepancy principle) — results go to "
                         "<baseline>-chistop/, legacy CSVs untouched")
    ap.add_argument("--chi-target", type=float, default=CHI_TARGET)
    ap.add_argument("--force", action="store_true",
                    help="rerun even if results.csv already exists")
    ap.add_argument("--matmul-precision", default="highest",
                    choices=["highest", "high", "default"])
    args = ap.parse_args()

    variant = args.baseline + ("-chistop" if args.stop == "chi" else "")
    outdir = RESULTS_DIR / args.sim / variant
    csv_path = outdir / "results.csv"
    if csv_path.exists() and not args.force:
        print(f"[{args.sim}/{variant}] results.csv exists — skipping "
              f"(--force to rerun)", flush=True)
        return
    if args.stop == "chi":
        print(f"chi-matched stopping ON: target {args.chi_target:.4f}, "
              f"epoch cap {args.epochs}", flush=True)

    jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    print(f"jax backend: {jax.default_backend()}  devices: {jax.devices()}",
          flush=True)

    # ---- baseline potential ------------------------------------------------
    if args.baseline == "bfe":
        bfe_pot, _BFECls, bfe_meta = load_bfe(bfe_path(args.sim))
        ab_pot = bfe_pot
        print(f"BFE baseline: nmax={bfe_meta['nmax']} lmax={bfe_meta['lmax']}"
              f" r_s={bfe_meta['r_s_kpc']} m={float(np.asarray(bfe_pot.m)):.4e}",
              flush=True)
    else:
        ab_pot = gp.NFWPotential(m=BASE_M, r_s=HALO_RS, units="galactic")
        print(f"NFW baseline: m={BASE_M:.2e} r_s={HALO_RS} (MW-tuned, "
              f"misspecified on purpose)", flush=True)

    # ---- data context (residual scaling vs THIS baseline) ------------------
    truth = truth_path(args.sim)
    (x_pool, a_pool, x_pool_phys, cfg, val_scaled, dist_sun,
     x_obs, a_obs, val_sm, meta) = build_data(
        truth, n_val=args.n_val, include_analytic=True, ab_potential=ab_pot)
    z = np.load(truth)
    a_pool_sm = cfg["a_transformer"].transform(jnp.asarray(z["a_pool_smooth"]))
    fac = sigma_scale_factor(cfg)
    a_star = a_star_phys(cfg)
    print(f"truth: {truth}\n1 mm/s/yr = {fac:.5f} scaled units; "
          f"a* = {a_star:.3e} kpc/Myr^2 per scaled unit", flush=True)

    # PINN IV config: fixed baseline inside the forward pass
    cfg = dict(cfg)
    cfg["ab_potential"] = ab_pot
    cfg["trainable"] = False

    # ---- vmap ensemble -----------------------------------------------------
    tx = optax.adam(1e-3)
    template = StaticModel(cfg, rngs=nnx.Rngs(0))
    graphdef, _, rest = nnx.split(template, nnx.Param, ...)
    params_by_trial = [
        nnx.split(StaticModel(cfg, rngs=nnx.Rngs(t)), nnx.Param, ...)[1]
        for t in range(args.trials)]
    if args.stop == "chi":
        train_norho, train_rho, eval_shared, eval_permodel = make_chistop_fns(
            graphdef, rest, x_obs, a_obs, tx, args.epochs, args.chi_target)
    else:
        train_norho, train_rho, eval_shared, eval_permodel = make_ensemble_fns(
            graphdef, rest, x_obs, a_obs, tx, args.epochs)
    colloc_by_trial = [
        sample_colloc_scaled(jr.PRNGKey(1000 + t), args.n_colloc,
                             0.5, 25.0, cfg["x_transformer"])
        for t in range(args.trials)]

    # ---- eval geometry -----------------------------------------------------
    x_tf = cfg["x_transformer"]
    val_geom = {}
    for name in REGIONS:
        x_val, _ = val_scaled[name]
        xv_phys = np.asarray(x_tf.inverse_transform(x_val))
        dxv = xv_phys - OBSERVER
        val_geom[name] = (xv_phys, jnp.asarray(
            dxv / np.linalg.norm(dxv, axis=1, keepdims=True)))

    # density sphere: truth mass + scaled surface points
    R = args.r_density
    smass = json.loads(sphere_mass_path(args.sim).read_text())
    M_true = smass["spheres"][str(R)]["M_msun"]
    vol = 4.0 / 3.0 * np.pi * R ** 3
    nhat_sph = fibonacci_sphere(N_SPHERE)
    x_sph_phys = OBSERVER[None, :] + R * nhat_sph
    x_sph_scaled = x_tf.transform(jnp.asarray(x_sph_phys))
    nhat_sph_j = jnp.asarray(nhat_sph)

    def enclosed_mass_from_scaled(a_scaled):
        flux = float(jnp.mean(jnp.sum(a_scaled * nhat_sph_j, axis=1)))
        return -(R ** 2) / G * flux * a_star

    # baseline-alone context numbers (same estimator, physical units)
    if args.baseline == "bfe":
        a_base_sph = np.asarray(ab_pot.acceleration(x_sph_phys))
    else:
        a_base_sph = nfw_accel_phys(x_sph_phys)
    M_base = -(R ** 2) / G * float(np.mean((a_base_sph * nhat_sph).sum(1)))

    os.makedirs(outdir, exist_ok=True)
    npz_path = outdir / "per_point_errors.npz"
    den_path = outdir / "density.csv"
    perpoint = {f"dist|{name}": dist_sun[name] for name in REGIONS}
    n_grid = [int(s) for s in args.n_grid.split(",")]
    t_start = time.time()

    with open(csv_path, "w", newline="") as f, \
         open(den_path, "w", newline="") as fd:
        w = csv.writer(f)
        w.writerow(["sim", "baseline", "n_samples", "trial", "mode", "region",
                    "sigma_mmsyr", "rel_err", "rel_los", "rel_trv",
                    "rel_R", "rel_z", "rel_phi",
                    "rel_err_sm", "rel_los_sm", "rel_trv_sm",
                    "train_chi", "train_err_true_mmsyr",
                    "train_err_smooth_mmsyr"])
        wd = csv.writer(fd)
        wd.writerow(["sim", "baseline", "n_samples", "trial", "mode",
                     "R_kpc", "M_true_msun", "M_pred_msun", "rel_err",
                     "rho_true_msun_kpc3", "rho_pred_msun_kpc3"])
        wd.writerow([args.sim, args.baseline, 0, -1, "baseline-only",
                     R, f"{M_true:.6e}", f"{M_base:.6e}",
                     f"{(M_base - M_true) / M_true:.6f}",
                     f"{M_true / vol:.6e}", f"{M_base / vol:.6e}"])
        fd.flush()

        for n in n_grid:
            # ---- shared draws (seeds identical to the arch drivers) --------
            geom = {}
            for trial in range(args.trials):
                rng = np.random.default_rng(trial)
                idx = rng.choice(x_pool.shape[0], size=n, replace=False)
                x_n, a_n = x_pool[idx], a_pool[idx]
                dx = x_pool_phys[idx] - OBSERVER
                nv = jnp.asarray(dx / np.linalg.norm(dx, axis=1,
                                                     keepdims=True))
                sig = draw_sigmas_mmsyr(
                    np.random.default_rng(9000 + 137 * trial + n), n, FAMILY)
                eps_rng = np.random.default_rng(
                    7000 + 1009 * trial + 31 * n + NOISE_FAMILY_SEED[FAMILY])
                a_noisy = apply_los_noise(eps_rng, a_n, nv, sig * fac)
                geom[trial] = dict(
                    x_n=x_n, nv=nv, a_noisy=a_noisy, sig=sig,
                    w_ip=arm_weights(sig, ARM),
                    a_los_true=jnp.sum(a_n * nv, axis=1),
                    a_los_sm=jnp.sum(a_pool_sm[idx] * nv, axis=1))

            for mode in MODES:
                needs_rho = mode == "LOS+rho"
                trainer = train_rho if needs_rho else train_norho
                X = jnp.stack([geom[t]["x_n"] for t in range(args.trials)])
                A = jnp.stack([geom[t]["a_noisy"] for t in range(args.trials)])
                NV = jnp.stack([geom[t]["nv"] for t in range(args.trials)])
                WIP = jnp.stack([geom[t]["w_ip"] for t in range(args.trials)])
                SW = jnp.asarray([switch_row(mode, args.lambda_rho)]
                                 * args.trials, dtype=jnp.float32)
                params = stack_states(params_by_trial)
                opt = tx.init(params)
                base_arrays = (X, A, NV, WIP, SW)
                if args.stop == "chi":
                    SIG = jnp.stack(
                        [jnp.asarray(geom[t]["sig"], dtype=jnp.float32)
                         for t in range(args.trials)]) * fac
                    base_arrays = base_arrays + (SIG,)
                arrays = base_arrays if not needs_rho else (
                    base_arrays + (jnp.stack(colloc_by_trial),))
                t0 = time.time()
                trained, train_aux = trainer(params, opt, *arrays)
                jax.block_until_ready(trained)
                a_tr = eval_permodel(trained, X)
                a_sphere = eval_shared(trained, x_sph_scaled)  # (trials,K,3)
                print(f"n={n:5d} IV-{args.baseline} {mode:8s}: "
                      f"{args.trials} trials in {time.time() - t0:.1f}s",
                      flush=True)
                if args.stop == "chi":
                    stop_ep, chi_last = train_aux[0], train_aux[1]
                    print(f"n={n:5d} IV-{args.baseline} {mode:8s}: "
                          f"stop epochs {np.asarray(stop_ep).tolist()} "
                          f"(cap {args.epochs}), train-chi at stop "
                          f"{np.round(np.asarray(chi_last), 3).tolist()}",
                          flush=True)

                region_pred = {name: eval_shared(trained, val_scaled[name][0])
                               for name in REGIONS}

                for trial in range(args.trials):
                    g = geom[trial]
                    sig_scaled = jnp.asarray(g["sig"]) * fac
                    los_pred = jnp.sum(a_tr[trial] * g["nv"], axis=1)
                    los_obs = jnp.sum(g["a_noisy"] * g["nv"], axis=1)
                    chi = float(jnp.mean(jnp.abs(los_pred - los_obs)
                                         / sig_scaled))
                    err_true = float(jnp.mean(jnp.abs(
                        los_pred - g["a_los_true"]))) / fac
                    err_sm = float(jnp.mean(jnp.abs(
                        los_pred - g["a_los_sm"]))) / fac

                    for region in REGIONS:
                        x_val, a_val = val_scaled[region]
                        a_val_sm = val_sm[region]
                        xv_phys, nhat = val_geom[region]
                        a_pred = region_pred[region][trial]
                        d = error_decomposition(a_val, a_pred, nhat)
                        dsm = error_decomposition(a_val_sm, a_pred, nhat)
                        cyl = cylindrical_error_decomposition(
                            a_val, a_pred, jnp.asarray(xv_phys))
                        kk = f"{region}|{n}|{trial}|IV-{args.baseline}|{mode}"
                        perpoint[f"err|{kk}"] = np.asarray(
                            d["rel_error_magnitude"], np.float32)
                        perpoint[f"err_smooth|{kk}"] = np.asarray(
                            dsm["rel_error_magnitude"], np.float32)
                        w.writerow([args.sim, args.baseline, n, trial, mode,
                                    region, f"{np.median(g['sig']):.2f}",
                                    float(jnp.mean(d["rel_error_magnitude"])),
                                    float(jnp.mean(d["rel_los_error"])),
                                    float(jnp.mean(d["rel_transverse_error"])),
                                    float(jnp.mean(cyl["rel_R_error"])),
                                    float(jnp.mean(cyl["rel_z_error"])),
                                    float(jnp.mean(cyl["rel_phi_error"])),
                                    float(jnp.mean(dsm["rel_error_magnitude"])),
                                    float(jnp.mean(dsm["rel_los_error"])),
                                    float(jnp.mean(dsm["rel_transverse_error"])),
                                    f"{chi:.3f}", f"{err_true:.3f}",
                                    f"{err_sm:.3f}"])
                    f.flush()

                    M_pred = enclosed_mass_from_scaled(a_sphere[trial])
                    wd.writerow([args.sim, args.baseline, n, trial, mode,
                                 R, f"{M_true:.6e}", f"{M_pred:.6e}",
                                 f"{(M_pred - M_true) / M_true:.6f}",
                                 f"{M_true / vol:.6e}",
                                 f"{M_pred / vol:.6e}"])
                    fd.flush()
                    print(f"n={n:5d} t={trial} {mode:8s} chi={chi:5.2f} "
                          f"errTrue={err_true:5.2f} mm/s/yr  "
                          f"dM/M={(M_pred - M_true) / M_true:+.3f}",
                          flush=True)

    np.savez_compressed(npz_path, **perpoint)
    print(f"total wall time: {time.time() - t_start:.1f}s")
    print(f"wrote {csv_path}\nwrote {den_path}\nwrote {npz_path}")


if __name__ == "__main__":
    main()

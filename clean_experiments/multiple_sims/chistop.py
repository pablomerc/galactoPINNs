"""χ-matched-stopping trainer for the multiple_sims rerun.

The fixed-1500-epoch budget of run_noise_vmap.make_ensemble_fns is an
implicit early-stopping rule calibrated for the plain scaling only — in the
residual (IV) scalings it overtrains, and worst for a well-specified BFE
baseline whose residual u* is smallest (see the 2026-08-09/11 addendum in
fire_sims/03_noise_arm.ipynb). The validated fix is Morozov's discrepancy
principle, L1 flavor: per trial, stop at the FIRST epoch where the whitened
train misfit

    chi = mean(|a_los_pred - a_los_obs| / sigma_scaled)

reaches sqrt(2/pi) ~= 0.798 (the expectation of |N(0,1)|). Sigmas are the
known catalog values, so no validation holdout is needed.

Implementation: same loss/optimizer/update sequence as make_ensemble_fns
(data_terms copied verbatim, chi added as a has_aux side-channel — it does
not touch the gradients), with a per-trial freeze inside the scan: once a
trial's chi crosses the target, its params stop updating (the crossing
epoch's update is NOT applied, so the returned params are the ones that
first satisfied the criterion). Trials that never cross train the full
epoch budget, exactly as before. With chi_target < 0 the trainer is
step-for-step identical to make_ensemble_fns (the smoke test asserts this).

chi uses the data term only — the LOS+rho positivity penalty is a prior,
not a misfit, so it must not enter the discrepancy criterion.

Trainers take one extra array after SW: sig_scaled, shape (trials, n), the
per-point noise sigmas in scaled acceleration units. Returns
(params, (stop_epoch, chi_final, loss_final)) — stop_epoch == epochs means
the trial never crossed.
"""

from __future__ import annotations

import numpy as np

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from run_noise_vmap import EPS, LAMBDA_REL, make_ensemble_fns

CHI_TARGET = float(np.sqrt(2.0 / np.pi))


def make_chistop_fns(graphdef, rest, x_obs, a_obs, tx, epochs,
                     chi_target=CHI_TARGET):
    """Drop-in for make_ensemble_fns with per-trial chi-matched stopping."""

    def data_terms_chi(m, x, a, nv, w_ip, sw, sig_scaled):
        # verbatim run_noise_vmap.data_terms + the whitened data-chi aux
        w3d, wlos, anch_on, lam_anchor, _, sq_on = sw
        a_pred = m(x)["acceleration"]                       # (n, 3)

        dn = jnp.linalg.norm(a_pred - a, axis=1)
        tn = jnp.linalg.norm(a, axis=1)
        per3d = w_ip * (dn + LAMBDA_REL * dn / (tn + EPS))
        loss3d = jnp.mean(per3d)

        r = jnp.sum(a_pred * nv, axis=1) - jnp.sum(a * nv, axis=1)
        perlos = w_ip * ((1.0 - sq_on) * jnp.abs(r) + sq_on * r ** 2)
        ar = (m(x_obs)["acceleration"] - a_obs).reshape(-1)
        anch = (1.0 - sq_on) * jnp.abs(ar) + sq_on * ar ** 2
        denom = x.shape[0] + anch_on * anch.size
        loss_los = (jnp.sum(perlos)
                    + anch_on * lam_anchor * jnp.sum(anch)) / denom

        chi = jnp.mean(jnp.abs(r) / sig_scaled)
        return w3d * loss3d + wlos * loss_los, chi

    def loss_norho(params, x, a, nv, w_ip, sw, sig_scaled):
        m = nnx.merge(graphdef, params, rest)
        return data_terms_chi(m, x, a, nv, w_ip, sw, sig_scaled)

    def loss_rho(params, x, a, nv, w_ip, sw, sig_scaled, colloc):
        # trace order mirrors run_noise_vmap.loss_rho exactly (laplacian
        # before data terms) so the compiled update is bit-identical
        m = nnx.merge(graphdef, params, rest)
        lap = m.compute_laplacian(colloc)
        rho_pen = jnp.mean(jax.nn.relu(-lap))
        total, chi = data_terms_chi(m, x, a, nv, w_ip, sw, sig_scaled)
        return total + sw[4] * rho_pen, chi

    def make_trainer(loss_fn):
        @jax.jit
        def train_group(params, opt, *arrays):
            n_trials = arrays[0].shape[0]

            def stepf(carry, k):
                p, o, stopped, stop_ep = carry
                (losses, chis), grads = jax.vmap(
                    jax.value_and_grad(loss_fn, has_aux=True))(p, *arrays)
                hit = chis <= chi_target
                stop_ep = jnp.where(hit & ~stopped, k, stop_ep)
                stopped = stopped | hit
                updates, o = tx.update(grads, o, p)
                p_new = optax.apply_updates(p, updates)

                def keep_frozen(new, old):
                    mask = stopped.reshape((-1,) + (1,) * (new.ndim - 1))
                    return jnp.where(mask, old, new)

                p = jax.tree.map(keep_frozen, p_new, p)
                return (p, o, stopped, stop_ep), (losses, chis)

            stopped0 = jnp.zeros(n_trials, dtype=bool)
            stop_ep0 = jnp.full(n_trials, epochs, dtype=jnp.int32)
            (p, _, _, stop_ep), (loss_hist, chi_hist) = jax.lax.scan(
                stepf, (params, opt, stopped0, stop_ep0),
                jnp.arange(epochs))
            return p, (stop_ep, chi_hist[-1], loss_hist[-1])

        return train_group

    # eval fns are unchanged — reuse make_ensemble_fns' verbatim
    _, _, eval_shared, eval_permodel = make_ensemble_fns(
        graphdef, rest, x_obs, a_obs, tx, epochs)
    return (make_trainer(loss_norho), make_trainer(loss_rho),
            eval_shared, eval_permodel)

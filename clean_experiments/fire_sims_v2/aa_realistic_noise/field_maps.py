#!/usr/bin/env python
"""Density field maps for the paper (results.tex, Field maps): FIRE m12i truth vs one realistic-noise
n = 2000 chi-stop model, post hoc (no retraining).

1. truth (CPU): particle mass in +-SLAB slabs around three Sun-centred planes (xy disk, xz meridional,
   yz transverse), NG^2 pixels over +-LIM kpc: fire_sims/05_field_visualizations.ipynb's recipe.
   Gate: the xy plane reproduces loo_inputs/midplane_rho_xy.npz (the truth of the shards' lap_pix).
   -> results/fields/truth_planes.npz  (skipped if present)
2. models (GPU): the representative network = the n = 2000 chi-stop model whose 2-kpc Sun-sphere density
   is the median of all 1000 (signed), plus the other 9 members of its catalog (for the ensemble mean).
   rho = lap Phi / 4 pi G on the same planes, averaged over NZ sub-planes across the slab so it is the
   same slab mean as the truth (the centre sub-plane is the exact plane). Gate: each model reproduces its
   shard's lap_pix_chi (the 1240 midplane pixels) and flux_sun_chi (2-kpc sphere).
   -> results/fields/model_planes{sfx}.npz
   --n picks the n (default 2000); outputs for any other n carry sfx = _n{n:04d} (model file and figures).
3. plots (CPU): figs/field_density_slices.{pdf,png} (2-D, paper candidate) and
   figs/field_density_3d.{pdf,png} (the same slices on the faces of a box).
Run stages 1-2 by slurm/fields.sbatch from the galactoPINNs repo root (GPU, or CPU with JAX_PLATFORMS=cpu: it is
~1 min of Laplacians); `--stage plots` runs anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
CLEAN = V2 / "clean_data"
OUT = HERE / "results" / "fields"
FIGS = HERE / "figs"
PARAMS_DIR = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_realistic_noise/params")
OBSERVER = np.array([-8.1, 0.0, 0.0])
LIM, NG, SLAB = 6.0, 120, 0.4       # = notebook 05 and loo_inputs/midplane_rho_xy.npz
NZ = 17                             # sub-planes across the slab (odd: the centre one is the exact plane)
N_DEFAULT = 2000
R_PAPER = 2.0                       # the paper's Sun sphere
TO_MSUN_PC3 = 1e-9
TOL_RHO = 1e-5                      # Msun/pc^3, as clean_data/eval_lines.py
PLANES = ("xy", "xz", "yz")
# plane -> (in-plane axes a, b; perpendicular axis) as indices into (x, y, z), Sun-centred
AXES = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}


def plane_points(name, offsets=(0.0,)):
    """(len(offsets), NG, NG, 3) physical points of a Sun-centred plane shifted along its normal."""
    g = np.linspace(-LIM, LIM, NG)
    A, B = np.meshgrid(g, g, indexing="xy")
    ia, ib, ip = AXES[name]
    pts = np.zeros((len(offsets), NG, NG, 3))
    for j, o in enumerate(offsets):
        pts[j, ..., ia], pts[j, ..., ib], pts[j, ..., ip] = A, B, o
    return pts + OBSERVER


# ---------------------------------------------------------------------------
# 1. truth
# ---------------------------------------------------------------------------

def truth_stage(particles: Path, out: Path):
    if out.exists():
        print(f"[truth] {out.name} exists, skipping", flush=True)
        return
    t0 = time.time()
    sys.path.insert(0, str(CLEAN))
    import build_inputs as BI                                # noqa: E402
    tab = np.load(particles)
    pmeta = json.loads(str(tab["meta"]))
    offsets, i0 = {}, 0
    for c in BI.COMPONENTS:
        offsets[c] = (i0, i0 + int(pmeta["counts"][c]))
        i0 += int(pmeta["counts"][c])
    assert tuple(tab["star_offset"]) == offsets["star"], "unexpected particle block order"
    pos, mass = tab["pos"], tab["mass"]
    print(f"[truth] {pos.shape[0]:,} particles loaded ({time.time() - t0:.0f} s)", flush=True)
    edges = np.linspace(-LIM, LIM, NG + 1)
    cell_vol = (2 * LIM / NG) ** 2 * 2 * SLAB                     # kpc^3
    payload = {}
    for s in ("gas", "dark", "star"):        # dark2 (low-res) has no particle within 500 kpc
        i, j = offsets[s]
        q = pos[i:j] - OBSERVER.astype(np.float32)
        for name in PLANES:
            ia, ib, ip = AXES[name]
            m = np.abs(q[:, ip]) < SLAB
            H, _, _ = np.histogram2d(q[m, ia], q[m, ib], bins=[edges, edges], weights=mass[i:j][m])
            payload[f"rho2d|{s}|{name}"] = H.T / cell_vol * TO_MSUN_PC3          # (b, a) order
        del q
        print(f"[truth] {s} done ({time.time() - t0:.0f} s)", flush=True)
    ref = np.load(V2 / "loo_inputs" / "midplane_rho_xy.npz")
    worst = max(float(np.max(np.abs(payload[f"rho2d|{s}|xy"] - ref[f"rho2d|{s}|xy"]))) for s in ("gas", "dark", "star"))
    print(f"[gate] truth: xy plane vs loo_inputs/midplane_rho_xy.npz max |drho| {worst:.1e} Msun/pc^3", flush=True)
    if worst > 1e-9:
        raise SystemExit("[gate] FAILED: the xy plane does not reproduce midplane_rho_xy.npz")
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M"), particles=str(particles), LIM=LIM, NG=NG, SLAB=SLAB,
                gate_max_drho=worst, units="Msun/pc^3, slab mean, (b, a) pixel order, Sun-centred")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload, meta=np.asarray(json.dumps(meta)))
    tmp.rename(out)
    print(f"[truth] wrote {out} ({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------------------
# 2. models
# ---------------------------------------------------------------------------

def pick_model(shards_dir: Path, flux_to_rho2: float, n: int):
    """The n-tracer chi-stop network with the median 2-kpc density (signed) over all its models."""
    rows = []
    for f in sorted(shards_dir.glob(f"n{n:04d}_c*.npz")):
        z = np.load(f)
        for i, rho in enumerate(z["flux_sun_chi"][:, 1].astype(np.float64) * flux_to_rho2):
            rows.append((rho, f.stem, i))
    rows.sort()
    rho, stem, i = rows[len(rows) // 2]
    return stem, i, len(rows), np.array([r[0] for r in rows])


def model_stage(out: Path, n_pick: int):
    import jax
    import jax.numpy as jnp
    from flax import nnx

    sys.path.insert(0, str(CLEAN))
    import train_clean as TC                                 # noqa: E402  (model context)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()   # noqa: E731
    assert sha(CLEAN / "train_clean.py") == sha(HERE / "train_clean_645d0c99.py"), \
        "clean_data/train_clean.py differs from the vendored copy this run was trained with"
    jax.config.update("jax_default_matmul_precision", "highest")            # = training
    dev = jax.devices()[0]
    kind = str(getattr(dev, "device_kind", dev))
    print(f"jax {jax.__version__} backend {jax.default_backend()} device {kind}", flush=True)
    paths = {k: v for k, v in TC.DEFAULTS.items() if k != "pool"}
    cfg, _, _, graphdef, rest, geo = TC.setup(paths)
    x_tf = cfg["x_transformer"]
    lap_to_rho = float(geo["lap_to_rho"])
    f2r = [float(v) for v in geo["flux_to_rho_sun"]]
    j2 = list(TC.SUN_R).index(R_PAPER)

    stem, i_pick, n_models, rho_all = pick_model(HERE / "results" / "shards", f2r[j2], n_pick)
    shard = np.load(HERE / "results" / "shards" / f"{stem}.npz")
    seeds = shard["seeds"]
    cat = int(seeds[i_pick, 0])
    members = np.flatnonzero(seeds[:, 0] == cat)
    print(f"[pick] {stem} model {i_pick} (catalog {cat}, member {seeds[i_pick, 1]}): rho(2 kpc) "
          f"{rho_all[n_models // 2]:.5f} = median of {n_models}; crossed={bool(shard['crossed'][i_pick])}, "
          f"e_chi={int(shard['e_chi'][i_pick])}", flush=True)
    with open(PARAMS_DIR / f"{stem}.pkl", "rb") as fh:
        d = pickle.load(fh)
    assert np.array_equal(d["seeds"], seeds) and int(d["n"]) == n_pick, stem
    P = jax.tree.map(lambda v: jnp.asarray(np.asarray(v)[members]), d["state_chi"])

    def lap_one(p, xs):
        return nnx.merge(graphdef, p, rest).compute_laplacian(xs)

    def flux2_one(p):
        m = nnx.merge(graphdef, p, rest)
        a = m(geo["sun_surf_x"])["acceleration"].reshape(len(TC.SUN_R), -1, 3)
        return jnp.mean(jnp.sum(a * geo["sun_n"][None], -1), -1)

    lap_b = jax.jit(jax.vmap(lap_one, in_axes=(0, None)))                    # (B, N) for one chunk
    flux_b = jax.jit(jax.vmap(flux2_one))

    # gate: each member reproduces its shard's midplane pixels and Sun-sphere fluxes
    lp = np.asarray(lap_b(P, geo["pix_x"]), dtype=np.float64) * lap_to_rho
    d_pix = float(np.max(np.abs(lp - shard["lap_pix_chi"][members] * lap_to_rho)))
    fl = np.asarray(flux_b(P), dtype=np.float64)
    d_flux = float(np.max(np.abs(fl - shard["flux_sun_chi"][members]) * np.abs(f2r)[None]))
    print(f"[gate] models: lap_pix max |drho| {d_pix:.1e}, flux_sun max |drho| {d_flux:.1e} Msun/pc^3 "
          f"(tol {TOL_RHO:g})", flush=True)
    if max(d_pix, d_flux) > TOL_RHO:
        raise SystemExit("[gate] FAILED: the rebuilt models do not reproduce their shard")

    offs = -SLAB + 2 * SLAB * (np.arange(NZ) + 0.5) / NZ
    assert abs(offs[NZ // 2]) < 1e-12
    chunk, t0, res = 16384, time.time(), {}
    for name in PLANES:
        pts = x_tf.transform(jnp.asarray(plane_points(name, offs).reshape(-1, 3)))
        n = pts.shape[0]
        outs = []
        for s in range(0, n, chunk):
            blk = pts[s:s + chunk]
            pad = chunk - blk.shape[0]
            if pad:
                blk = jnp.concatenate([blk, jnp.repeat(blk[-1:], pad, axis=0)])
            outs.append(np.asarray(lap_b(P, blk))[:, :chunk - pad])
        rho = np.concatenate(outs, 1).astype(np.float64).reshape(len(members), NZ, NG, NG) * lap_to_rho
        res[f"rho_slab|{name}"] = rho.mean(1)
        res[f"rho_plane|{name}"] = rho[:, NZ // 2]
        print(f"[models] {name}: {n:,} points x {len(members)} models ({time.time() - t0:.0f} s)", flush=True)
    k_pick = int(np.flatnonzero(members == i_pick)[0])
    j_cat = int(np.flatnonzero(shard["catalogs"] == cat)[0])
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M"), device=kind, shard=stem, model=int(i_pick), catalog=cat,
                members=members.tolist(), k_pick=k_pick, n=n_pick, variant="chi", NZ=NZ, SLAB=SLAB,
                rule=f"median 2-kpc density over {n_models} chi-stop models",
                gate_pix=d_pix, gate_flux=d_flux, rho2_pick=float(fl[k_pick, j2] * f2r[j2]))
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **res, k_pick=k_pick, x_cat=shard["x_cat"][j_cat], rho2_all=rho_all,
                        crossed=shard["crossed"][members], e_chi=shard["e_chi"][members],
                        meta=np.asarray(json.dumps(meta)))
    tmp.rename(out)
    print(f"[models] wrote {out}", flush=True)


# ---------------------------------------------------------------------------
# 3. plots
# ---------------------------------------------------------------------------

def load_fields(truth_path: Path, model_path: Path, which="pick"):
    from scipy.ndimage import gaussian_filter
    zt, zm = np.load(truth_path), np.load(model_path)
    meta = json.loads(str(zm["meta"]))
    F = {}
    for name in PLANES:
        rt = sum(zt[f"rho2d|{s}|{name}"] for s in ("gas", "dark", "star"))
        rm = zm[f"rho_slab|{name}"]
        rm = rm[int(zm["k_pick"])] if which == "pick" else rm.mean(0)
        F[name] = dict(true=gaussian_filter(rt, sigma=1.2), pred=rm)   # notebook 05's display smoothing
    return F, meta, zm


def _decorate(ax, name, view=LIM, R=R_PAPER, color="k"):
    import matplotlib.pyplot as plt
    ax.add_patch(plt.Circle((0, 0), R, fill=False, ls="--", ec=color, lw=0.8))
    ax.plot(0, 0, "*", color="gold", mec="k", mew=0.5, ms=7, zorder=8)
    if name in ("xy", "xz"):
        ax.annotate("", xy=(view * 0.95, 0), xytext=(view * 0.6, 0),
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.9))
        ax.text(view * 0.77, view * 0.07, "GC", fontsize=6.5, ha="center", va="bottom", color=color)
    ax.set_xlim(-view, view)
    ax.set_ylim(-view, view)
    ax.set_aspect("equal")


def plot_slices(F, meta, figs: Path, planes=("xy", "xz"), view=LIM, stem="field_density_slices"):
    """2-D slices, truth | recovered | log ratio, shown over +-view kpc (<= LIM); grey = recovered rho <= 0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    lab = {"xy": (r"$x - x_\odot$ [kpc]", r"$y$ [kpc]"), "xz": (r"$x - x_\odot$ [kpc]", r"$z$ [kpc]"),
           "yz": (r"$y$ [kpc]", r"$z$ [kpc]")}
    rnorm, dnorm = LogNorm(3e-3, 1.0), Normalize(-1.0, 1.0)
    dcmap, vcmap = plt.cm.RdBu_r.copy(), plt.cm.viridis.copy()
    dcmap.set_bad("0.6")
    vcmap.set_bad("0.6")
    ext = (-LIM, LIM, -LIM, LIM)
    fig, axs = plt.subplots(len(planes), 3, figsize=(7.2, 2.45 * len(planes)), constrained_layout=True,
                            sharex="row", sharey="row")
    axs = np.atleast_2d(axs)
    g = np.linspace(-LIM, LIM, NG)
    GA, GB = np.meshgrid(g, g, indexing="xy")
    inb = np.hypot(GA, GB) <= R_PAPER
    inv = (np.abs(GA) <= view) & (np.abs(GB) <= view)
    for r, name in enumerate(planes):
        t, p = F[name]["true"], F[name]["pred"]
        ratio = np.ma.masked_invalid(np.log10(np.ma.masked_less_equal(p, 0) / np.maximum(t, 1e-6)))
        im0 = axs[r, 0].imshow(t, origin="lower", extent=ext, norm=rnorm, cmap=vcmap, interpolation="nearest")
        axs[r, 1].imshow(np.ma.masked_less_equal(p, 0), origin="lower", extent=ext, norm=rnorm, cmap=vcmap,
                         interpolation="nearest")
        axs[r, 1].text(0.03, 0.03, rf"grey: $\hat\rho \leq 0$ ({100 * np.mean(p[inv] <= 0):.0f}% of map)",
                       transform=axs[r, 1].transAxes, fontsize=6, va="bottom", ha="left",
                       bbox=dict(fc="w", ec="none", alpha=0.8, pad=1.5))
        im2 = axs[r, 2].imshow(ratio, origin="lower", extent=ext, norm=dnorm, cmap=dcmap, interpolation="nearest")
        med = float(np.ma.median(np.abs(ratio[inb])))
        axs[r, 2].text(0.03, 0.03, rf"median $|\Delta| = {med:.2f}$ dex within {R_PAPER:g} kpc",
                       transform=axs[r, 2].transAxes, fontsize=6, va="bottom", ha="left",
                       bbox=dict(fc="w", ec="none", alpha=0.8, pad=1.5))
        for c in range(3):
            _decorate(axs[r, c], name, view=view, color="w" if c < 2 else "k")
            axs[r, c].set_xlabel(lab[name][0], fontsize=7.5)
            axs[r, c].tick_params(labelsize=6.5)
        axs[r, 0].set_ylabel(lab[name][1], fontsize=7.5)
        cb = fig.colorbar(im0, ax=axs[r, :2], shrink=0.9, pad=0.01, aspect=25)
        cb.set_label(r"$\rho$ [M$_\odot$ pc$^{-3}$]", fontsize=7)
        cb.ax.tick_params(labelsize=6)
        cb2 = fig.colorbar(im2, ax=axs[r, 2], shrink=0.9, pad=0.01, aspect=25)
        cb2.set_label(r"$\log_{10}(\hat\rho/\rho)$", fontsize=7)
        cb2.ax.tick_params(labelsize=6)
    for c, ttl in enumerate(("FIRE m12i", rf"Recovered, $n = {meta['n']}$", "Recovered / FIRE")):
        axs[0, c].set_title(ttl, fontsize=8.5, loc="left")
    figs.mkdir(exist_ok=True)
    fig.savefig(figs / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(figs / f"{stem}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return figs / f"{stem}.pdf"


def plot_box(F, meta, figs: Path, stem="field_density_3d"):
    """The three slabs drawn on the faces of a box (notebook 05's fig 8 layout): floor = xy, back = xz,
    side = yz. Truth | recovered | log ratio."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    rnorm, dnorm = LogNorm(3e-3, 1.0), Normalize(-1.0, 1.0)
    dcmap, vcmap = plt.cm.RdBu_r.copy(), plt.cm.viridis.copy()
    dcmap.set_bad("0.6")
    vcmap.set_bad("0.6")
    g = np.linspace(-LIM, LIM, NG)
    A, B = np.meshgrid(g, g, indexing="xy")
    st = 1
    fig = plt.figure(figsize=(10.5, 3.9))
    panels = (("true", "FIRE m12i", rnorm, vcmap),
              ("pred", rf"Recovered, $n = {meta['n']}$ (grey: $\hat\rho \leq 0$)", rnorm, vcmap),
              ("ratio", r"$\log_{10}(\hat\rho/\rho)$", dnorm, dcmap))
    axes = []
    for k, (key, ttl, nrm, cmap) in enumerate(panels):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.computed_zorder = False
        for name, sgn in (("xy", -1), ("xz", +1), ("yz", -1)):
            t, p = F[name]["true"], F[name]["pred"]
            if key == "true":
                C = cmap(nrm(t))
            elif key == "pred":
                C = cmap(nrm(np.ma.masked_less_equal(p, 0)))
            else:
                C = cmap(nrm(np.ma.masked_invalid(np.log10(np.ma.masked_less_equal(p, 0) / np.maximum(t, 1e-6)))))
            flat = np.full_like(A, sgn * LIM)
            X, Y, Z = {"xy": (A, B, flat), "xz": (A, flat, B), "yz": (flat, A, B)}[name]
            ax.plot_surface(X[::st, ::st], Y[::st, ::st], Z[::st, ::st], facecolors=C[::st, ::st], shade=False,
                            rstride=1, cstride=1, linewidth=0, antialiased=False, zorder=1)
        th = np.linspace(0, 2 * np.pi, 200)
        ring = R_PAPER * np.cos(th), R_PAPER * np.sin(th)
        ax.plot(ring[0], ring[1], -LIM + 0 * th, "w--" if key != "ratio" else "k--", lw=0.8, zorder=5)
        ax.plot(ring[0], LIM + 0 * th, ring[1], "w--" if key != "ratio" else "k--", lw=0.8, zorder=5)
        ax.plot(-LIM + 0 * th, ring[0], ring[1], "w--" if key != "ratio" else "k--", lw=0.8, zorder=5)
        ax.set_xlabel(r"$x - x_\odot$ [kpc]", fontsize=7, labelpad=-4)
        ax.set_ylabel(r"$y$ [kpc]", fontsize=7, labelpad=-4)
        ax.set_zlabel(r"$z$ [kpc]", fontsize=7, labelpad=-4)
        ax.tick_params(labelsize=5.5, pad=-2)
        ax.set_xlim(-LIM, LIM)
        ax.set_ylim(-LIM, LIM)
        ax.set_zlim(-LIM, LIM)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=22, azim=-58)
        ax.set_title(ttl, fontsize=9)
        axes.append(ax)
    sm = plt.cm.ScalarMappable(norm=rnorm, cmap="viridis")
    cb = fig.colorbar(sm, ax=axes[:2], shrink=0.6, pad=0.02, aspect=25, location="bottom")
    cb.set_label(r"$\rho$ [M$_\odot$ pc$^{-3}$]", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    cb2 = fig.colorbar(plt.cm.ScalarMappable(norm=dnorm, cmap=dcmap), ax=axes[2], shrink=0.6, pad=0.02,
                       aspect=12, location="bottom")
    cb2.set_label("dex", fontsize=7)
    cb2.ax.tick_params(labelsize=6)
    figs.mkdir(exist_ok=True)
    fig.savefig(figs / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(figs / f"{stem}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return figs / f"{stem}.pdf"


def plots_stage(truth_path: Path, model_path: Path, figs: Path, sfx: str = ""):
    F, meta, zm = load_fields(truth_path, model_path)
    print(f"[plots] model {meta['shard']}#{meta['model']} (catalog {meta['catalog']}), "
          f"rho(2 kpc) {meta['rho2_pick']:.5f}", flush=True)
    for f in (plot_slices(F, meta, figs, stem=f"field_density_slices{sfx}"),
              plot_slices(F, meta, figs, view=4.0, stem=f"field_density_slices_zoom4{sfx}"),
              plot_box(F, meta, figs, stem=f"field_density_3d{sfx}")):
        print(f"[plots] wrote {f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", default="all", choices=["truth", "models", "plots", "all"])
    ap.add_argument("--particles", type=Path,
                    default=Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_multisim/m12i/particles.npz"))
    ap.add_argument("--n", type=int, default=N_DEFAULT, help="number of tracers of the model shown")
    ap.add_argument("--figs", type=Path, default=FIGS)
    args = ap.parse_args()
    sfx = "" if args.n == N_DEFAULT else f"_n{args.n:04d}"
    truth, models = OUT / "truth_planes.npz", OUT / f"model_planes{sfx}.npz"
    if args.stage in ("truth", "all"):
        truth_stage(args.particles, truth)
    if args.stage in ("models", "all"):
        OUT.mkdir(parents=True, exist_ok=True)
        model_stage(models, args.n)
    if args.stage in ("plots", "all"):
        plots_stage(truth, models, args.figs, sfx)


if __name__ == "__main__":
    main()

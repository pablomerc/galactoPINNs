"""Numpy-only checks of the tidal-tensor idea on existing FIRE m12i truth caches (no tree code).

T_ij = d a_i / d x_j at the Sun, estimated by least squares  a(x) - a_sun = c + T (x - x_sun)
over truth points within a ball of radius R around the Sun. Units: Myr^-2 internally,
reported in (km/s/kpc)^2.
"""
import json
import numpy as np

V2 = "/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/fire_sims_v2"
G = 4.498502151469554e-12            # kpc^3 / (Msun Myr^2)
KMSKPC2 = 1.045937e-6                # (km/s/kpc)^2 in Myr^-2
X_OBS = np.array([-8.1, 0.0, 0.0])


def lsq_T(x, a, a_obs, R=None, quad=False):
    r = x - X_OBS
    if R is not None:
        m = np.linalg.norm(r, axis=1) < R
        r, a = r[m], a[m]
    cols = [np.ones(len(r)), r[:, 0], r[:, 1], r[:, 2]]
    if quad:
        for i in range(3):
            for j in range(i, 3):
                cols.append(r[:, i] * r[:, j])
    A = np.stack(cols, 1)
    coef, *_ = np.linalg.lstsq(A, a - a_obs, rcond=None)
    T = coef[1:4].T                    # T[i, j] = d a_i / d x_j
    return T, len(r)


def report(tag, T, n):
    Ts = 0.5 * (T + T.T)
    asym = np.linalg.norm(T - T.T) / np.linalg.norm(T)
    rho = -np.trace(T) / (4 * np.pi * G) * 1e-9
    Tk = Ts / KMSKPC2
    print(f"{tag:38s} N={n:6d} rho=-trT/4piG={rho:.4f} Msun/pc3 asym={asym:.3f} "
          f"Txx={Tk[0,0]:7.0f} Tyy={Tk[1,1]:7.0f} Tzz={Tk[2,2]:7.0f} "
          f"Txy={Tk[0,1]:6.0f} Txz={Tk[0,2]:6.0f} Tyz={Tk[1,2]:6.0f}  [(km/s/kpc)^2]")
    return Ts


zb = np.load(f"{V2}/loo_inputs/bubbles_r2.npz")
zt = np.load(f"{V2}/loo_inputs/truth_old1gyr.npz")
a_obs = zt["a_obs"][0]
a_obs_sm = zt["a_obs_smooth"][0]
xb, ab = zb["x_bubble|2.0"], zb["a_bubble|2.0"]
print("bubble r range", np.linalg.norm(xb - X_OBS, axis=1).max())
dens = json.load(open(f"{V2}/loo_inputs/density_truth_bubbles.json"))["R_grid"]
print("particle rho_tot: R=0.5", dens["0.5"]["total"][0], " R=2", dens["2.0"]["total"][0], " R=4", dens["4.0"]["total"][0])

print("\n-- truth T from LSQ (true field, per-type softening) --")
res = {}
for R in (0.5, 1.0, 1.5, 2.0):
    T, n = lsq_T(xb, ab, a_obs, R)
    res[("bub", R)] = report(f"bubble uniform ball R={R}", T, n)
T, n = lsq_T(xb, ab, a_obs, 2.0, quad=True)
report("bubble R=2 linear+quadratic", T, n)
xp, ap, aps = zt["x_pool"], zt["a_pool"], zt["a_pool_smooth"]
for R in (0.5, 1.0, 2.0, 4.0):
    T, n = lsq_T(xp, ap, a_obs, R)
    report(f"x_pool (old stars) true R={R}", T, n)
    T, n = lsq_T(xp, aps, a_obs_sm, R)
    report(f"x_pool SMOOTH(0.5kpc soft) R={R}", T, n)
xv, av, avs = zt["x_val|sun4"], zt["a_val|sun4"], zt["a_val_smooth|sun4"]
T, n = lsq_T(xv, av, a_obs, 2.0)
report("sun4 val true R=2", T, n)

# ---- how well does the linear model predict the Sun-relative LOS signal? ----
print("\n-- linear-tidal model vs exact Sun-relative LOS labels (pool_count_t100 union) --")
zp = np.load(f"{V2}/clean_data/inputs/pool_count_t100.npz")
xu, au, ru, bu = zp["x_union"], zp["a_union"], zp["r_union"], zp["b_union"]
d = xu - X_OBS
nh = d / np.linalg.norm(d, axis=1, keepdims=True)
y = np.sum((au - zp["a_obs"]) * nh, 1)
for tagT, TT in (("T_bub(R=2)", res[("bub", 2.0)]), ("T_bub(R=1)", res[("bub", 1.0)])):
    ylin = np.einsum("ni,ij,nj->n", d, TT, nh)
    print(f" using {tagT}:")
    for lo, hi in ((0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 5)):
        m = (ru >= lo) & (ru < hi)
        if m.sum() < 10:
            continue
        rms_y = np.sqrt(np.mean(y[m] ** 2)) * 977.79
        rms_res = np.sqrt(np.mean((y[m] - ylin[m]) ** 2)) * 977.79
        print(f"   d in [{lo},{hi}) kpc N={m.sum():6d}: rms y={rms_y:.3f} mm/s/yr  rms(y - d n.T.n)={rms_res:.3f}  "
              f"R2={1 - np.mean((y[m]-ylin[m])**2)/np.var(y[m]):.3f}")

# ---- mock distance / height distribution ----
print("\n-- mock pool distances (per trial pool rows, all 100 trials pooled) --")
allr = np.concatenate([ru[zp[f"idx|{t}"]] for t in range(100)])
allz = np.concatenate([np.abs(xu[zp[f"idx|{t}"], 2]) for t in range(100)])
print("  r_sun quantiles 5/25/50/75/95:", np.round(np.percentile(allr, [5, 25, 50, 75, 95]), 3))
print("  |z| quantiles 5/25/50/75/95:", np.round(np.percentile(allz, [5, 25, 50, 75, 95]), 3))
print("  frac d<0.5:", np.mean(allr < 0.5).round(3), " d<1:", np.mean(allr < 1).round(3), " d>2:", np.mean(allr > 2).round(3))

# ---- Oort constants: dynamical (circular orbits in the truth field) ----
print("\n-- truth rotation-curve Oort constants from truth_extra rings --")
ze = np.load(f"{V2}/clean_data/inputs/truth_extra.npz")
Rr, xr, ar = ze["ring_R"], ze["ring_x"], ze["ring_a"]
aR = np.sum(ar[..., :2] * xr[..., :2], -1) / Rr[:, None]
phi = ze["ring_phi"]
sun = (np.degrees(phi) >= 170) & (np.degrees(phi) < 190)
for tag, sel in (("full ring", slice(None)), ("Sun wedge 170-190", sun)):
    Om2 = -aR[:, sel].mean(1) / Rr
    Om = np.sqrt(np.maximum(Om2, 0))
    i8, i85, i75 = [int(np.argmin(abs(Rr - v))) for v in (8.0, 8.5, 7.5)]
    dOm = (Om[i85] - Om[i75]) / 1.0               # centred difference at R=8.0
    A = -0.5 * Rr[i8] * dOm
    B = A - Om[i8]
    k = 1 / 1.02271e-3                             # Myr^-1 -> km/s/kpc
    print(f"  {tag:18s}: R=8.0 Omega={Om[i8]*k:.2f} A={A*k:.2f} B={B*k:.2f} km/s/kpc  (vc={Om[i8]*8*977.79:.1f} km/s)")

# Omega^2 at the Sun from a_obs (absolute) vs -T_yy (gradient-only, axisymmetric identity)
Om2_obs = a_obs[0] / 8.1
print(f"\n  Omega^2 from a_obs: {Om2_obs/KMSKPC2:.0f} (km/s/kpc)^2 -> Omega={np.sqrt(Om2_obs)/1.02271e-3:.2f} km/s/kpc")
for R in (1.0, 2.0):
    Ts = res[("bub", R)]
    Om2T = -Ts[1, 1]
    print(f"  -T_yy (=Omega^2 if axisymmetric), bubble R={R}: {Om2T/KMSKPC2:.0f} (km/s/kpc)^2; "
          f"A,B from T (axisym): Om={np.sqrt(abs(Om2T))/1.02271e-3:.2f} "
          f"A={(np.sqrt(abs(Om2T)) + Ts[0,0]/np.sqrt(abs(Om2T)))/4/1.02271e-3:.2f} "
          f"B={(Ts[0,0]/np.sqrt(abs(Om2T)) - 3*np.sqrt(abs(Om2T)))/4/1.02271e-3:.2f}")
print(f"  a_obs = {a_obs*977.79} mm/s/yr  (x toward GC; z component = Sun off local midplane)")

"""Verify tidal-tensor <-> Oort-constant relations on MilkyWayPotential2022 (JAX autodiff),
and quantify Taylor truncation of a_los ~= d n^T T n.  Tiny CPU job."""
import json, sys
import numpy as np
import jax, jax.numpy as jnp
from mwpot import (phi, density, acc, acc_v, T_of, dT_of, rho_v, nhat, G, ACC_SI, ACC_MMSYR,
                   PARS, GALA_POT)

np.set_printoptions(precision=4, suppress=True, linewidth=140)
OUT = {}
R0 = 8.122
ZS = [0.0, 0.0208]
print("param source:", PARS["source"])
print(f"unit: 1 (km/s)^2/kpc = {ACC_SI:.5e} m/s^2 = {ACC_MMSYR:.5e} mm/s/yr ; 1 mm/s/yr = {1/ACC_MMSYR:.2f} (km/s)^2/kpc")
OUT["unit"] = dict(kms2_per_kpc_in_m_s2=ACC_SI, kms2_per_kpc_in_mm_s_yr=ACC_MMSYR)

# ---------------------------------------------------------------- 0. cross-check vs gala
if GALA_POT is not None:
    import astropy.units as u
    pts = np.array([[-R0, 0, 0.0], [-R0, 0, 0.0208], [-7.0, 1.0, 0.5], [-9.0, -0.5, -1.2]])
    gp_phi = GALA_POT.energy(pts.T * u.kpc).to_value((u.km / u.s) ** 2)
    gp_acc = GALA_POT.acceleration(pts.T * u.kpc).to_value(u.km ** 2 / u.s ** 2 / u.kpc).T
    gp_hes = GALA_POT.hessian(pts.T * u.kpc).to_value(1 / u.s ** 2) * (u.kpc.to(u.km)) ** 2  # (km/s/kpc)^2
    gp_rho = GALA_POT.density(pts.T * u.kpc).to_value(u.Msun / u.kpc ** 3)
    mx = dict(phi=0, acc=0, hess=0, rho=0)
    for i, p in enumerate(pts):
        mx["phi"] = max(mx["phi"], abs(float(phi(jnp.array(p))) / gp_phi[i] - 1))
        mx["acc"] = max(mx["acc"], float(np.max(np.abs(np.array(acc(jnp.array(p))) - gp_acc[i])) / np.max(np.abs(gp_acc[i]))))
        H = -np.array(T_of(jnp.array(p)))
        mx["hess"] = max(mx["hess"], float(np.max(np.abs(H - gp_hes[:, :, i])) / np.max(np.abs(gp_hes[:, :, i]))))
        mx["rho"] = max(mx["rho"], abs(float(density(jnp.array(p))) / gp_rho[i] - 1))
    print("max rel diff JAX vs gala:", mx)
    OUT["gala_crosscheck_maxreldiff"] = mx

# ---------------------------------------------------------------- A-C. T at the Sun vs Heisler-Tremaine


def vc_of_R(R, z):
    dphidR = jax.grad(lambda RR: phi(jnp.array([RR, 0.0, z])))(R)
    return jnp.sqrt(R * dphidR)


def oort_dyn(R, z):
    vc = vc_of_R(R, z)
    dvc = jax.grad(vc_of_R, argnums=0)(R, z)
    Om = vc / R
    A = 0.5 * (Om - dvc)
    B = -0.5 * (Om + dvc)
    return float(vc), float(dvc), float(A), float(B)


def oort_fd_gala(R, z, h=1e-3):
    """Independent path: gala's circular_velocity + numpy central differences (midplane only)."""
    import astropy.units as u
    def vc(RR):
        return GALA_POT.circular_velocity(np.array([[RR], [0.0], [z]]) * u.kpc).to_value(u.km / u.s)[0]
    v0 = vc(R); dv = (vc(R + h) - vc(R - h)) / (2 * h)
    return v0, dv, 0.5 * (v0 / R - dv), -0.5 * (v0 / R + dv)


for zs in ZS:
    xs = jnp.array([-R0, 0.0, zs])
    T = np.array(T_of(xs))
    rho = float(density(xs))
    tag = f"z{int(round(zs*1000))}pc"
    print(f"\n=== Sun at R0={R0}, z={zs*1000:.1f} pc ===")
    print("T (km/s/kpc)^2 [x->GC, y->rot, z->NGP]:\n", T)
    print("asymmetry max|T-T^T| =", np.max(np.abs(T - T.T)))
    ev, evec = np.linalg.eigh(T)
    print("eigenvalues:", ev)
    tr = np.trace(T)
    rho_T = -tr / (4 * np.pi * G)
    print(f"tr T = {tr:.3f}; -trT/4piG = {rho_T:.6e} Msun/kpc^3 = {rho_T/1e9:.5f} Msun/pc^3 ; analytic rho = {rho/1e9:.5f} Msun/pc^3 ; rel diff {rho_T/rho-1:.2e}")
    rho_parts = dict(disk=float(sum(0 for _ in [0])))
    vc, dvc, A, B = oort_dyn(R0, 0.0)          # A,B from the MIDPLANE rotation curve
    vcz, dvcz, Az, Bz = oort_dyn(R0, zs)        # A,B from Phi(R, z_sun)
    Om = A - B
    print(f"midplane: vc={vc:.3f} km/s dvc/dR={dvc:.4f} A={A:.4f} B={B:.4f} Omega=A-B={Om:.4f} kappa^2=-4B(A-B)={-4*B*Om:.3f}")
    if zs != 0:
        print(f"at z_sun: vc={vcz:.3f} A={Az:.4f} B={Bz:.4f}")
    if GALA_POT is not None and zs == 0:
        g = oort_fd_gala(R0, 0.0)
        print(f"gala+FD (independent): vc={g[0]:.4f} dvc={g[1]:.5f} A={g[2]:.4f} B={g[3]:.4f}")
        OUT["oort_gala_fd"] = dict(vc=g[0], dvc=g[1], A=g[2], B=g[3])
    four_pi_G_rho = 4 * np.pi * G * rho
    HT = dict(Txx=Om * (3 * A + B), Tyy=-Om ** 2, Tzz=-(four_pi_G_rho - 2 * (B ** 2 - A ** 2)))
    HTz = dict(Txx=(Az - Bz) * (3 * Az + Bz), Tyy=-(Az - Bz) ** 2, Tzz=-(four_pi_G_rho - 2 * (Bz ** 2 - Az ** 2)))
    print("Heisler-Tremaine (A,B midplane): ", {k: round(v, 4) for k, v in HT.items()})
    print("autodiff T diag:                 ", dict(Txx=T[0, 0], Tyy=T[1, 1], Tzz=T[2, 2]))
    if zs != 0:
        print("Heisler-Tremaine (A,B at z_sun): ", {k: round(v, 4) for k, v in HTz.items()})
    print(f"Hill check T_xx + Omega^2 = {T[0,0]+Om**2:.4f} vs 4 A Omega = {4*A*Om:.4f}")
    nu2 = -T[2, 2]
    print(f"nu^2 = -T_zz = {nu2:.2f}; 4piG rho = {four_pi_G_rho:.2f}; 2(A^2-B^2) = {2*(A*A-B*B):.3f}")
    # inverse map: A,B from T alone (axisymmetric + circular assumption)
    Om_T = np.sqrt(-T[1, 1]); A_T = (T[0, 0] - T[1, 1]) / (4 * Om_T); B_T = A_T - Om_T
    print(f"inverse map from T: Omega={Om_T:.4f} A={A_T:.4f} B={B_T:.4f}")
    # Paste-claim: a_los/d in plane = (A^2-B^2) + 2A(A-B) cos 2l, check against exact at tiny d
    ls = np.arange(0, 360, 15.0)
    d = 1e-3
    xs_np = np.array(xs)
    n = nhat(ls, 0 * ls)
    a0 = np.array(acc(xs))
    exact = np.array([np.dot(nn, np.array(acc(jnp.array(xs_np + d * nn))) - a0) / d for nn in n])
    quad = np.einsum("ni,ij,nj->n", n, T, n)
    formula = (A * A - B * B) + 2 * A * (A - B) * np.cos(2 * np.deg2rad(ls))
    print(f"in-plane: max|n^T T n - formula| = {np.max(np.abs(quad-formula)):.3e}; max|exact(d=1pc)/d - n^T T n| = {np.max(np.abs(exact-quad)):.3e}")
    # 3D (l,b) formula
    lg, bg = np.meshgrid(np.arange(0, 360, 30.0), np.arange(-90, 91, 15.0))
    n3 = nhat(lg.ravel(), bg.ravel())
    quad3 = np.einsum("ni,ij,nj->n", n3, T, n3)
    L = np.deg2rad(lg.ravel()); Bb = np.deg2rad(bg.ravel())
    f3 = (np.cos(Bb) ** 2 * ((A * A - B * B) + 2 * A * (A - B) * np.cos(2 * L))
          - (four_pi_G_rho + 2 * (A * A - B * B)) * np.sin(Bb) ** 2)
    f3_full = f3 + 2 * np.sin(Bb) * np.cos(Bb) * (T[0, 2] * np.cos(L) + T[1, 2] * np.sin(L))
    print(f"3D: max|n^T T n - axisym formula| = {np.max(np.abs(quad3-f3)):.3e} ; with T_xz,T_yz cross terms: {np.max(np.abs(quad3-f3_full)):.3e}")
    print(f"sky-average <n^T T n> = {quad3.mean():.2f} (grid, not equal-area) ; trT/3 = {tr/3:.2f}")
    OUT[tag] = dict(T=T.tolist(), eig=ev.tolist(), trT=tr, rho_T_Msun_pc3=rho_T / 1e9, rho_analytic_Msun_pc3=rho / 1e9,
                    vc=vc, dvc=dvc, A=A, B=B, Omega=Om, kappa2=-4 * B * Om, nu2=nu2, fourpiGrho=four_pi_G_rho,
                    HT_midplaneAB=HT, HT_zsunAB=HTz, A_zsun=Az, B_zsun=Bz,
                    inverse=dict(Omega=Om_T, A=A_T, B=B_T),
                    inplane_formula_maxerr=float(np.max(np.abs(quad - formula))),
                    exact_vs_linear_d1pc=float(np.max(np.abs(exact - quad))),
                    T_xz=T[0, 2], T_yz=T[1, 2], T_xy=T[0, 1])

# ---------------------------------------------------------------- E. Taylor truncation
print("\n=== Taylor truncation: exact Sun-relative a_los vs d n^T T n (and + 2nd order) ===")
dirs = [(0, 0), (30, 0), (90, 0), (180, 0), (0, 30), (90, 30), (0, 60), (90, 60), (0, 90), (0, -90)]
dists = [0.2, 0.5, 1.0, 2.0]
trunc = {}
for zs in ZS:
    xs = jnp.array([-R0, 0.0, zs]); xs_np = np.array(xs)
    T = np.array(T_of(xs)); dT = np.array(dT_of(xs)); a0 = np.array(acc(xs))
    Tnorm = np.max(np.abs(np.linalg.eigvalsh(T)))
    print(f"\n-- z_sun = {zs*1000:.1f} pc ; |T|_max-eig = {Tnorm:.1f}; columns: d, exact[mm/s/yr], lin, frac_err_lin, frac_err_2nd, |err_lin|[mm/s/yr]")
    rows = []
    for (l, b) in dirs:
        nn = nhat(l, b)
        for d in dists:
            ex = float(np.dot(nn, np.array(acc(jnp.array(xs_np + d * nn))) - a0))
            lin = d * float(nn @ T @ nn)
            sec = lin + 0.5 * d * d * float(np.einsum("ijk,i,j,k->", dT, nn, nn, nn))
            rows.append(dict(l=l, b=b, d=d, exact=ex * ACC_MMSYR, lin=lin * ACC_MMSYR,
                             frac_lin=(lin - ex) / ex, frac_2nd=(sec - ex) / ex,
                             abs_err_lin=abs(lin - ex) * ACC_MMSYR, norm_err_lin=abs(lin - ex) / (Tnorm * d)))
            r = rows[-1]
            print(f"l={l:4d} b={b:4d} d={d:3.1f}: exact={r['exact']:+8.4f} lin={r['lin']:+8.4f} "
                  f"frac_lin={r['frac_lin']:+8.3f} frac_2nd={r['frac_2nd']:+8.3f} |err|={r['abs_err_lin']:.4f}  err/(|T|d)={r['norm_err_lin']:.4f}")
    trunc[f"z{int(round(zs*1000))}pc"] = rows
    # third-derivative tensor summary
    print("largest |d T_ij/dx_k| components [(km/s/kpc)^2/kpc]:")
    idx = np.dstack(np.unravel_index(np.argsort(-np.abs(dT).ravel())[:6], dT.shape))[0]
    for (i, j, k) in idx:
        print(f"  dT[{i}{j},{k}] = {dT[i,j,k]:+.2f}")
    trunc[f"z{int(round(zs*1000))}pc_dT_top"] = [[int(i), int(j), int(k), float(dT[i, j, k])] for (i, j, k) in idx]
OUT["truncation"] = trunc

# vertical structure: a_z(z) - a_z(0) vs linear, show saturation at scale height
print("\n=== vertical profile (b=90 from z=0): exact a_z vs T_zz z ===")
xs = jnp.array([-R0, 0.0, 0.0]); T0 = np.array(T_of(xs))
vert = []
for z in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]:
    az = float(acc(jnp.array([-R0, 0.0, z]))[2])
    vert.append(dict(z=z, exact=az * ACC_MMSYR, lin=T0[2, 2] * z * ACC_MMSYR, ratio=T0[2, 2] * z / az))
    print(f"z={z:4.2f}: exact={az*ACC_MMSYR:+.3f} mm/s/yr  lin={T0[2,2]*z*ACC_MMSYR:+.3f}  lin/exact={T0[2,2]*z/az:.3f}")
OUT["vertical"] = vert
json.dump(OUT, open("check_tensor_out.json", "w"), indent=1, default=float)
print("\nwrote check_tensor_out.json")

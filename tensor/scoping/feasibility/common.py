"""Shared helpers for the tidal-tensor feasibility pilot (scratch, not repo code).

Local frame: x toward GC (l=0,b=0), y toward l=90 (rotation, MW convention), z toward NGP.
T_ij = d a_i / d x_j = -d2Phi/dx_i dx_j, stored as p = [Txx, Tyy, Tzz, Txy, Txz, Tyz] in (km/s/kpc)^2.
a_LOS in mm/s/yr (= km/s/Myr). 1 (km/s/kpc)^2 * kpc = K mm/s/yr.
"""
import numpy as np
import pandas as pd

CSV = "/home/pablomer/orcd/pool/galactoPINNs/data/pulsars/data.csv"
# 1 km/s/kpc in 1/Myr  (1 km/s * 1 Myr / 1 kpc)
KMSKPC_PER_MYR = 1e3 * 3.15576e13 / 3.0856775814913673e19      # 1.02271e-3
K = KMSKPC_PER_MYR                                              # (km/s/kpc)^2*kpc -> mm/s/yr
G_PC = 4.30091e-3                                               # pc (km/s)^2 / Msun
FOURPIG = 4 * np.pi * G_PC * 1e6                                # (km/s/kpc)^2 per (Msun/pc^3) = 54046.6
PNAMES = ["Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"]

# Heisler-Tremaine style fiducial: A, B (km/s/kpc), rho (Msun/pc^3)
A_HT, B_HT, RHO_HT = 15.3, -11.9, 0.1


def fiducial_T(A=A_HT, B=B_HT, rho=RHO_HT):
    """Axisymmetric, inertial-frame tidal tensor at the Sun (midplane).
    Txx = -Phi_RR = (A-B)(3A+B); Tyy = -Phi_R/R = -(A-B)^2; Tzz from Poisson."""
    Om = A - B
    Txx = Om * (3 * A + B)
    Tyy = -Om ** 2
    Tzz = -FOURPIG * rho - (Txx + Tyy)
    return np.array([Txx, Tyy, Tzz, 0.0, 0.0, 0.0])


def T_from_p(p):
    Txx, Tyy, Tzz, Txy, Txz, Tyz = p
    return np.array([[Txx, Txy, Txz], [Txy, Tyy, Tyz], [Txz, Tyz, Tzz]])


def p_from_T(T):
    return np.array([T[0, 0], T[1, 1], T[2, 2], T[0, 1], T[0, 2], T[1, 2]])


def nhat(l_deg, b_deg):
    l, b = np.radians(l_deg), np.radians(b_deg)
    return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], axis=1)


def design_linear(n, d):
    """rows: a_los [mm/s/yr] = K d n^T T n, params p (6)."""
    nx, ny, nz = n.T
    return K * d[:, None] * np.stack([nx * nx, ny * ny, nz * nz, 2 * nx * ny, 2 * nx * nz, 2 * ny * nz], 1)


CUBIC_NAMES = ["Sxxx", "Syyy", "Szzz", "Sxxy", "Sxxz", "Syyx", "Syyz", "Szzx", "Szzy", "Sxyz"]


def design_quadratic(n, d):
    """second-order term: a_i(r) ~ T_ij r_j + 1/2 S_ijk r_j r_k, S_ijk = d2 a_i/dx_j dx_k = -d3Phi
    (fully symmetric). a_los += K * d^2/2 * S_ijk n_i n_j n_k. 10 params, units (km/s/kpc)^2/kpc."""
    nx, ny, nz = n.T
    cols = [nx ** 3, ny ** 3, nz ** 3, 3 * nx * nx * ny, 3 * nx * nx * nz, 3 * ny * ny * nx,
            3 * ny * ny * nz, 3 * nz * nz * nx, 3 * nz * nz * ny, 6 * nx * ny * nz]
    return K * 0.5 * (d ** 2)[:, None] * np.stack(cols, 1)


def load_catalog(sample="S47"):
    """Mirror of clean_experiments/mock_catalog/catalog.py (PB where present, else PS).
    sample: 'S52' all rows minus J0737-3039B; 'S47' repo default (DIST_ERR/DIST <= 1);
    'S51' legacy (also drop J1721-2457)."""
    df = pd.read_csv(CSV, skiprows=[1])
    df = df[df["NAME"].notna() & (df["NAME"].str.strip() != "")].copy()
    df["NAME"] = df["NAME"].str.strip()
    df = df[df["NAME"] != "J0737-3039B"].copy()
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    has_pb = np.isfinite(df["ALOS_PB"]) & np.isfinite(df["ALOS_PB_ERR"])
    has_ps = np.isfinite(df["ALOS_PS"]) & np.isfinite(df["ALOS_PS_ERR"])
    df["has_pb"], df["has_ps"] = has_pb, has_ps
    # repo rule
    df["a"] = np.where(has_pb, df["ALOS_PB"], df["ALOS_PS"])
    df["s"] = np.where(has_pb, df["ALOS_PB_ERR"], df["ALOS_PS_ERR"])
    df["channel"] = np.where(has_pb, "PB", "PS")
    # inverse-variance combination where both exist (alternative)
    both = has_pb & has_ps
    w1, w2 = 1 / df["ALOS_PB_ERR"] ** 2, 1 / df["ALOS_PS_ERR"] ** 2
    a_w = (df["ALOS_PB"] * w1 + df["ALOS_PS"] * w2) / (w1 + w2)
    s_w = 1 / np.sqrt(w1 + w2)
    df["a_comb"] = np.where(both, a_w, df["a"])
    df["s_comb"] = np.where(both, s_w, df["s"])
    if sample == "S47":
        df = df[df["DIST_ERR"] / df["DIST"] <= 1.0]
    elif sample == "S51":
        df = df[df["NAME"] != "J1721-2457"]
    elif sample != "S52":
        raise ValueError(sample)
    df = df.reset_index(drop=True)
    return df


def wls(A, y, s):
    """weighted least squares; returns p, cov, chi2"""
    W = 1 / s ** 2
    F = A.T @ (A * W[:, None])
    cov = np.linalg.inv(F)
    p = cov @ (A.T @ (W * y))
    r = (y - A @ p) / s
    return p, cov, float(r @ r)


def corr(cov):
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)

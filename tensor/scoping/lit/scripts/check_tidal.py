# Check: axisymmetric tidal tensor at Sun in terms of Oort A,B and rho (Heisler-Tremaine form),
# the LOS quadratic-form decomposition, and units. Pure numpy, tiny.
import numpy as np
G = 4.30091e-6 * 1.0227121650537077**2   # kpc^3 / (Msun Gyr^2)
kmskpc_to_Gyr = 1.0227121650537077        # 1 km/s/kpc in 1/Gyr
v0, R0, beta = 232.8, 8.178, -0.08         # km/s, kpc, power-law slope
nu2 = 4*np.pi*G*0.1e9                      # Gyr^-2 (vertical freq^2 ~ rho=0.1 Msun/pc^3)
v0g = v0*kmskpc_to_Gyr                     # kpc/Gyr
def Phi(p):
    x, y, z = p
    R = np.hypot(x, y)
    return v0g**2/(2*beta)*(R/R0)**(2*beta) + 0.5*nu2*z**2
def hess(f, p, h=1e-3):
    H = np.zeros((3,3)); p = np.asarray(p, float)
    for i in range(3):
        for j in range(3):
            e_i = np.eye(3)[i]*h; e_j = np.eye(3)[j]*h
            H[i,j] = (f(p+e_i+e_j)-f(p+e_i-e_j)-f(p-e_i+e_j)+f(p-e_i-e_j))/(4*h*h)
    return H
T = -hess(Phi, [R0, 0, 0])
Om = v0g/R0
dvdR = beta*v0g/R0
A = 0.5*(Om - dvdR); B = -0.5*(Om + dvdR)
print("A,B [km/s/kpc]:", A/kmskpc_to_Gyr, B/kmskpc_to_Gyr)
print("T diag numeric [Gyr^-2]:", np.round(np.diag(T),2))
print("HT86 pred: Txx=(A-B)(3A+B)=%.2f  Tyy=-(A-B)^2=%.2f" % ((A-B)*(3*A+B), -(A-B)**2))
rho = -np.trace(T)/(4*np.pi*G)
print("rho from trace [Msun/pc^3]:", rho/1e9, " ; Tzz pred=-(4piG rho + 2(A^2-B^2)) =", -(4*np.pi*G*rho + 2*(A*A-B*B)), " numeric", T[2,2])
print("in-plane LOS: K_T=(Txx+Tyy)/2=%.2f vs A^2-B^2=%.2f ; C_T=(Txx-Tyy)/2=%.2f vs 2A(A-B)=%.2f" % ((T[0,0]+T[1,1])/2, A*A-B*B, (T[0,0]-T[1,1])/2, 2*A*(A-B)))
# unit conversions
kpc_m = 3.0856775814913673e19; Gyr_s = 3.15576e16; yr_s = 3.15576e7
a_unit = kpc_m/Gyr_s**2                         # 1 kpc/Gyr^2 in m/s^2
print("1 kpc/Gyr^2 = %.4e m/s^2 = %.4e mm/s/yr" % (a_unit, a_unit*1e3*yr_s))
print("1 Msun/pc^3 <-> 4piG rho = %.0f Gyr^-2" % (4*np.pi*G*1e9))
print("Moran a'_x=0.39e-10 m/s^2/kpc -> %.0f Gyr^-2 ; a'_z=-0.70e-10 -> %.0f Gyr^-2" % (0.39e-10/a_unit, -0.70e-10/a_unit))
print("1 mm/s/yr in muas/yr:", (1e-3/yr_s)/2.99792458e8*yr_s*206264.806e6)

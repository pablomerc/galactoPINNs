"""Check T = G^2 + (v.grad)G for the steady cold circular flow v = v_c(R) phi_rot in MW2022 (z=0 plane),
and that G = [[K+C, A-B],[A+B, K-C]] in the (x->GC, y->rotation) frame (here C=K=0)."""
import numpy as np, jax, jax.numpy as jnp
from mwpot import phi, T_of
R0 = 8.122
def vfield(x):
    X, Y = x[0], x[1]; R = jnp.sqrt(X * X + Y * Y)
    dphidR = jax.grad(lambda RR: phi(jnp.array([RR, 0.0, x[2]])))(R)
    vc = jnp.sqrt(R * dphidR)
    # rotation toward +Y at (-R0,0): unit vector = (Y, -X)/R  -> at (-R0,0) gives (0, +1)
    return jnp.array([vc * Y / R, -vc * X / R, 0.0])
x0 = jnp.array([-R0, 0.0, 0.0])
Gfn = jax.jacfwd(vfield)              # G_ij = d v_i / d x_j
G = np.array(Gfn(x0)); v0 = vfield(x0)
adv = np.array(jax.jvp(Gfn, (x0,), (v0,))[1])   # (v.grad) G
T = np.array(T_of(x0))
print("G (in-plane):\n", np.round(G[:2, :2], 4))
A = 0.5 * (G[0, 1] + G[1, 0]); B = 0.5 * (G[1, 0] - G[0, 1]); K = 0.5 * (G[0, 0] + G[1, 1]); C = 0.5 * (G[0, 0] - G[1, 1])
print(f"A={A:.4f} B={B:.4f} C={C:.2e} K={K:.2e}")
print("G^2 + (v.grad)G (in-plane):\n", np.round((G @ G + adv)[:2, :2], 4))
print("T (in-plane):\n", np.round(T[:2, :2], 4))
print("max diff:", np.max(np.abs((G @ G + adv)[:2, :2] - T[:2, :2])))
print("G^2 alone = (A^2-B^2) I ?", np.round((G @ G)[:2, :2], 4), A * A - B * B)

import json, sys
sys.argv = ["x", "0"]
src = open("ab_probe.py").read().split("t0 = time.time()")[0]
exec(src)
dj = json.load(open(V2 / "loo_inputs/density_truth_bubbles.json"))["R_grid"]
def rho_sph(pot, R):
    s = OBS + R * NH
    return -3 * np.mean(np.sum(acc(pot, s) * NH, 1)) / (4 * np.pi * G * R) * 1e-9
for name, pot in [("NFW", nfw(5.4e11, 15.62)), ("MW2022", mw()), ("MW2022 x1.086", mw(f=1.086)),
                  ("MW fam fit pulsars n=2000", mw(md=10**11.001, hR=6.021, hz=2.0, mh=10**11.186, rs=16.247, mb=10**10.805))]:
    print(f"{name:28s}", "  ".join(f"R={R}: {rho_sph(pot, float(R)):.4f} (truth {dj[R]['total'][0]:.4f})" for R in sorted(dj, key=float)), flush=True)

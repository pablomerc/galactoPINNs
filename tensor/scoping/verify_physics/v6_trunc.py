import numpy as np, astropy.units as u, gala.potential as gp
pot = gp.MilkyWayPotential2022()
MYR2 = (1/u.Myr**2).to((u.km/u.s/u.kpc)**2).value
def acc(x): return pot.acceleration(np.atleast_2d(x).T*u.kpc).to(u.km**2/u.s**2/u.kpc).value.T
xs = np.array([-8.122,0,0.]); T = -pot.hessian(xs[:,None]*u.kpc).to(1/u.Myr**2).value[...,0]*MYR2
for l,b in [(0,0),(180,0),(90,0),(30,0),(0,30),(90,30),(0,90)]:
    L,B = np.radians(l),np.radians(b); n = np.array([np.cos(B)*np.cos(L),np.cos(B)*np.sin(L),np.sin(B)])
    row=[]
    for d in [0.2,0.5,1,2]:
        ex = ((acc(xs+d*n)-acc(xs))*n).sum(); lin = d*n@T@n
        row.append(f'{100*(lin-ex)/ex:+.1f}%')
    print(f'l={l:3d} b={b:2d}: (lin-exact)/exact at d=0.2,0.5,1,2:', row)

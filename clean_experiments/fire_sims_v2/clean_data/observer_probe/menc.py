import sys, zipfile, struct, numpy as np, json
P=sys.argv[1]
G=4.30091e-6
zf=zipfile.ZipFile(P)
def mm(name):
    zi=zf.getinfo(name); assert zi.compress_type==0
    with open(P,'rb') as f:
        f.seek(zi.header_offset); h=f.read(30); n,e=struct.unpack('<HH',h[26:30])
        off=zi.header_offset+30+n+e; f.seek(off)
        v=np.lib.format.read_magic(f); shp,fo,dt=(np.lib.format.read_array_header_1_0(f) if v==(1,0) else np.lib.format.read_array_header_2_0(f)); off2=f.tell()
    return np.memmap(P,dtype=dt,mode='r',offset=off2,shape=shp,order='F' if fo else 'C')
pos=mm('pos.npy'); mass=mm('mass.npy'); so=np.load(zf.open('star_offset.npy'))
print(pos.shape,pos.dtype,mass.shape,mass.dtype,"star_offset",so.tolist())
edges=np.arange(0,30.01,0.05); H=np.zeros(len(edges)-1); Hz=np.zeros(len(edges)-1)
N=pos.shape[0]; ch=8_000_000
for i in range(0,N,ch):
    p=np.asarray(pos[i:i+ch],dtype=np.float64); m=np.asarray(mass[i:i+ch],dtype=np.float64)
    r=np.sqrt((p**2).sum(1)); k=r<30
    H+=np.histogram(r[k],edges,weights=m[k])[0]
M=np.cumsum(H); Re=edges[1:]
for R in [6,7,7.5,8,8.1,8.2,8.3,8.5,9,10]: print("M(<%.1f)=%.3e   sqrt(GM/r)=%.1f"%(R,np.interp(R,Re,M),np.sqrt(G*np.interp(R,Re,M)/R)))
for lab,v,R0 in [("Folsom v=238,R0=8.3",238,8.3),("Eilers19 v=229,R0=8.122",229,8.122),("v=233,R0=8.178",233,8.178)]:
    ML=v**2*R0/G; RM=np.interp(ML,M,Re); print("%-26s M_LSR=%.3e -> R_M=%.2f kpc  (scale r by %.3f, v by %.3f)"%(lab,ML,RM,R0/RM,np.sqrt(RM/R0)))

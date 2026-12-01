import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
MESH="/home/data/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply"
with open(MESH,'rb') as f:
    h=b""
    while b"end_header" not in h: h+=f.read(1)
    f.read(1); hoff=f.tell()
verts=np.memmap(MESH,dtype='<f4',mode='r',offset=hoff,shape=(19301077,3))
# load in chunks, keep points with XY radius < 6 around (0,0) and Z in [-2,10]
keep=[]
CH=2_000_000
for i in range(0,19301077,CH):
    c=np.asarray(verts[i:i+CH],dtype=np.float64)
    r=np.hypot(c[:,0],c[:,1])
    m=(r<6)&(c[:,2]>-2)&(c[:,2]<10)
    keep.append(c[m])
    log("chunk",i,"kept total", sum(len(k) for k in keep))
s=np.vstack(keep)
log("central cylinder r<6, -2<Z<10:", s.shape)
np.save("/tmp/central.npy", s.astype(np.float32))
# Z histogram 0.25 bins
hist,edges=np.histogram(s[:,2],bins=np.arange(-2,10.01,0.25))
for i,c in enumerate(hist): log(f"Z {edges[i]:5.2f}..{edges[i+1]:5.2f}: {c}")
# for Z slices, XY centroid and radial extent
for zlo,zhi in [(1.0,1.8),(1.8,2.4),(2.4,3.0),(3.0,3.6),(3.6,4.2),(4.2,4.7),(4.7,5.2),(5.2,5.8),(5.8,6.5)]:
    m=(s[:,2]>=zlo)&(s[:,2]<zhi)
    sub=s[m]
    if len(sub)<100: continue
    cen=sub[:,:2].mean(axis=0)
    r=np.hypot(sub[:,0]-cen[0],sub[:,1]-cen[1])
    log(f"Zslice {zlo}-{zhi}: n={len(sub)} XYmean={cen.round(3)} radial pct 50/90/99/max", np.percentile(r,[50,90,99,100]).round(3))
    rh,_=np.histogram(r,bins=np.arange(0,6.01,0.5))
    log("   radial hist 0.5 bins:", rh.tolist())
print("DONE",flush=True)

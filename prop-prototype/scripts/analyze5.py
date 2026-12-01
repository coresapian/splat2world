import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
up=np.array([0.0557,-0.8096,-0.5844]); up/=np.linalg.norm(up)
e1=np.array([1.,0,0]); e1-=up*(e1@up); e1/=np.linalg.norm(e1)
e2=np.cross(up,e1)
B=np.stack([e1,e2,up],axis=1)
log("e1",e1.round(4),"e2",e2.round(4),"up",up.round(4))
pts=np.load("/tmp/sparse.npy"); q=pts@B
med=np.median(q[:,:2],axis=0); log("sparse horizontal median (u,v)", med.round(3), "height median", np.median(q[:,2]).round(3))
# densest horizontal cell of sparse
H,xe,ye=np.histogram2d(q[:,0],q[:,1],bins=80,range=[[-10,10],[-10,10]])
i=np.unravel_index(np.argmax(H),H.shape); log("sparse densest cell centre uv", (xe[i[0]]+xe[i[0]+1])/2, (ye[i[1]]+ye[i[1]+1])/2, "count", H[i])

MESH="/home/data/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply"
with open(MESH,'rb') as f:
    h=b""
    while b"end_header" not in h: h+=f.read(1)
    f.read(1); hoff=f.tell()
verts=np.memmap(MESH,dtype='<f4',mode='r',offset=hoff,shape=(19301077,3))
keep=[]; CH=2_000_000
for i in range(0,19301077,CH):
    c=np.asarray(verts[i:i+CH],dtype=np.float64)@B
    r=np.hypot(c[:,0]-med[0], c[:,1]-med[1])
    m=(r<7)&(c[:,2]>-4)&(c[:,2]<1.5)
    keep.append(np.column_stack([c, r]) [m])
    log("chunk",i,"kept",sum(len(k) for k in keep))
s=np.vstack(keep); np.save("/tmp/central_up.npy", s.astype(np.float32))
log("central up-frame points", s.shape)
hist,edges=np.histogram(s[:,2],bins=np.arange(-4,1.51,0.2))
for i,cc in enumerate(hist): log(f"H {edges[i]:5.2f}..{edges[i+1]:5.2f}: {cc}")
for hlo,hhi in [(-3.2,-2.8),(-2.8,-2.5),(-2.5,-2.2),(-2.2,-1.9),(-1.9,-1.6),(-1.6,-1.3),(-1.3,-1.0),(-1.0,-0.7),(-0.7,-0.4),(-0.4,0.0)]:
    m=(s[:,2]>=hlo)&(s[:,2]<hhi)
    sub=s[m]
    if len(sub)<200: continue
    log(f"Hslice {hlo}..{hhi}: n={len(sub)} radial hist 0.5 bins (0..7):", np.histogram(sub[:,3],bins=np.arange(0,7.01,0.5))[0].tolist(), "radial pct 90/99", np.percentile(sub[:,3],[90,99]).round(2))
print("DONE",flush=True)

import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
n=np.array([-0.0163,0.5559,0.8311]); n/=np.linalg.norm(n); d=-2.6369
e1=np.array([1.,0,0]); e1-=n*(e1@n); e1/=np.linalg.norm(e1); e2=np.cross(n,e1)
B=np.stack([e1,e2,n],axis=1)
log("e1",e1.round(4),"e2",e2.round(4),"up",n.round(4))
def uvh(P):
    q=P@B; return q[:,0], q[:,1], P@n+d
for name,P in [("sparse",np.load("/tmp/sparse.npy"))]:
    u,v,h=uvh(P)
    for hmin in (0.5,1.5,2.5):
        m=h>hmin
        H,xe,ye=np.histogram2d(u[m],v[m],bins=40,range=[[-20,20],[-20,20]])
        flat=np.argsort(H.ravel())[::-1][:5]
        log(name, f"h>{hmin} n={m.sum()} top cells (u,v,count):", [ (round(float((xe[i//40]+xe[i//40+1])/2),1), round(float((ye[i%40]+ye[i%40+1])/2),1), int(H.ravel()[i])) for i in flat])
# mesh full stream: collect points h in [0.3, 7], save uvh
MESH="/home/data/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply"
with open(MESH,'rb') as f:
    hh=b""
    while b"end_header" not in hh: hh+=f.read(1)
    f.read(1); hoff=f.tell()
verts=np.memmap(MESH,dtype='<f4',mode='r',offset=hoff,shape=(19301077,3))
keep=[]; CH=2_000_000
for i in range(0,19301077,CH):
    c=np.asarray(verts[i:i+CH],dtype=np.float64)
    h=c@n+d
    m=(h>0.3)&(h<7)
    if m.sum():
        q=c[m]@B
        keep.append(np.column_stack([q[:,0],q[:,1],h[m]]).astype(np.float32))
    log("chunk",i,"kept",sum(len(k) for k in keep))
s=np.vstack(keep); np.save("/tmp/above.npy", s)
log("above-ground mesh sample points", s.shape)
u,v,h=s[:,0],s[:,1],s[:,2]
for hmin in (0.5,1.5,2.5,3.5):
    m=h>hmin
    H,xe,ye=np.histogram2d(u[m],v[m],bins=40,range=[[-20,20],[-20,20]])
    flat=np.argsort(H.ravel())[::-1][:5]
    log(f"mesh h>{hmin} n={m.sum()} top cells:", [ (round(float((xe[i//40]+xe[i//40+1])/2),1), round(float((ye[i%40]+ye[i%40+1])/2),1), int(H.ravel()[i])) for i in flat])
print("DONE",flush=True)

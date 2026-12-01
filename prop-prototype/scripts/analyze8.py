import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
n=np.array([-0.0163,0.5559,0.8311]); n/=np.linalg.norm(n); d=-2.6369
e1=np.array([1.,0,0]); e1-=n*(e1@n); e1/=np.linalg.norm(e1); e2=np.cross(n,e1)
B=np.stack([e1,e2,n],axis=1)
above=np.load("/tmp/above.npy")  # u,v,h  h in (0.3,7)
for C in [(0.,0.),(3.5,-3.5),(2.,-2.),(3.,-3.)]:
    r=np.hypot(above[:,0]-C[0], above[:,1]-C[1])
    log(f"centre {C}: above-ground points by radius: r<2 {(r<2).sum()}, r<3 {(r<3).sum()}, r<4 {(r<4).sum()}, r<5 {(r<5).sum()}")
    for hlo,hhi in [(0.3,0.7),(0.7,1.1),(1.1,1.6),(1.6,2.2),(2.2,3.0)]:
        m=(r<4)&(above[:,2]>=hlo)&(above[:,2]<hhi)
        if m.sum()>50:
            rr=r[m]
            log(f"   h {hlo}-{hhi}: n={m.sum()} radial hist 0.5:", np.histogram(rr,bins=np.arange(0,4.01,0.5))[0].tolist())
# refine centre: centroid of points h in [0.7,2.2] within r<5 of (3.5,-3.5)
r=np.hypot(above[:,0]-3.5, above[:,1]+3.5)
m=(r<5)&(above[:,2]>0.7)&(above[:,2]<2.2)
cen=above[m][:,:2].mean(axis=0); log("refined centre from h0.7-2.2 cluster:", cen.round(3), "n=", m.sum())
for it in range(3):
    r=np.hypot(above[:,0]-cen[0], above[:,1]-cen[1])
    m=(r<4)&(above[:,2]>0.5)&(above[:,2]<2.2)
    cen=above[m][:,:2].mean(axis=0); log("  iterate centre:", cen.round(3), "n=", m.sum())
np.save("/tmp/tower_centre_uv.npy", cen)
# below-ground pit check around refined centre: stream mesh, keep h in (-4,0.25), r<6 of centre
# convert centre uv back: need world point on ground plane at that uv: p = u*e1+v*e2 + t*n, with h=0 -> t chosen s.t. n.p+d=0 along... p0 = cen_u*e1+cen_v*e2 - d*n (since n.(−d n)=−d... check: n.p0 = -d*(n.n)= -d -> h=0 good)
p0=cen[0]*e1+cen[1]*e2 - d*n
log("centre world point (on ground plane):", p0.round(3))
MESH="/home/data/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply"
with open(MESH,'rb') as f:
    hh=b""
    while b"end_header" not in hh: hh+=f.read(1)
    f.read(1); hoff=f.tell()
verts=np.memmap(MESH,dtype='<f4',mode='r',offset=hoff,shape=(19301077,3))
keep=[]; CH=2_000_000
for i in range(0,19301077,CH):
    c=np.asarray(verts[i:i+CH],dtype=np.float64)
    rel=c-p0
    u=rel@e1; v=rel@e2; h=c@n+d
    r=np.hypot(u,v)
    m=(r<7)&(h>-4.5)&(h<3.0)
    keep.append(np.column_stack([u,v,h,r])[m].astype(np.float32))
s=np.vstack(keep); np.save("/tmp/tower_local.npy", s)
log("tower local points (r<7, -4.5<h<3):", s.shape)
for hlo,hhi in [(-3.5,-2.5),(-2.5,-1.5),(-1.5,-0.8),(-0.8,-0.3),(-0.3,0.15),(0.15,0.5),(0.5,0.9),(0.9,1.3),(1.3,1.8),(1.8,2.4),(2.4,3.0)]:
    m=(s[:,2]>=hlo)&(s[:,2]<hhi)
    if m.sum()>50:
        log(f"h {hlo}..{hhi}: n={m.sum()} radial hist 0.5 (0..7):", np.histogram(s[m,3],bins=np.arange(0,7.01,0.5))[0].tolist())
print("DONE",flush=True)

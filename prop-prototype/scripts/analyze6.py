import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
rng=np.random.default_rng(7)
MESH="/home/data/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply"
with open(MESH,'rb') as f:
    h=b""
    while b"end_header" not in h: h+=f.read(1)
    f.read(1); hoff=f.tell()
verts=np.memmap(MESH,dtype='<f4',mode='r',offset=hoff,shape=(19301077,3))
s=np.asarray(verts[::13],dtype=np.float64)
log("ransac sample", s.shape)
best=None
for it in range(300):
    idx=rng.integers(0,len(s),3)
    a,b,c=s[idx]
    n=np.cross(b-a,c-a); nn=np.linalg.norm(n)
    if nn<1e-9: continue
    n/=nn; d=-n@a
    inl=np.abs(s@n+d)<0.12
    cnt=inl.sum()
    if best is None or cnt>best[0]: best=(cnt,n.copy(),d)
cnt,n,d=best
log("best plane inliers", cnt, "of", len(s), "normal", n.round(4), "d", round(float(d),3))
# refine with inliers PCA
inl=np.abs(s@n+d)<0.12
P=s[inl]; cen=P.mean(axis=0)
_,_,Vt=np.linalg.svd(P-cen,full_matrices=False)
n2=Vt[2]; d2=-n2@cen
log("refined normal", n2.round(4), "centroid", cen.round(3))
# sign: cameras should be above ground (positive side)
pts=np.load("/tmp/sparse.npy")
# camera centres approx origin ring; use sparse point heights: most sparse points are on/above ground -> median height should be >=0 small
hgt=pts@n2+d2
log("sparse heights pct 1/25/50/75/99", np.percentile(hgt,[1,25,50,75,99]).round(2))
if np.median(hgt)<0: n2=-n2; d2=-d2; hgt=-hgt; log("flipped normal ->", n2.round(4))
np.save("/tmp/ground.npy", np.concatenate([n2,[d2]]))
# tower hunt: mesh sample points with height in [0.25, 4], horizontal distance from origin (in plane) 
e1=np.array([1.,0,0]); e1-=n2*(e1@n2); e1/=np.linalg.norm(e1); e2=np.cross(n2,e1)
B=np.stack([e1,e2,n2],axis=1)
q=s@B; hh=s@n2+d2
# project origin: use horizontal coords relative to ground centroid projection
cenq=cen@B
u=q[:,0]-cenq[0]; v=q[:,1]-cenq[1]
r=np.hypot(u,v)
for hlo,hhi in [(0.2,0.8),(0.8,1.4),(1.4,2.0),(2.0,2.6),(2.6,3.2)]:
    m=(hh>=hlo)&(hh<hhi)
    print(f"H {hlo}-{hhi}: n={m.sum()} radial pct50/90", np.percentile(r[m],[50,90]).round(2) if m.sum() else None, "densest uv cell:", end=" ", flush=True)
    H2,xe,ye=np.histogram2d(u[m],v[m],bins=50,range=[[-25,25],[-25,25]])
    i=np.unravel_index(np.argmax(H2),H2.shape)
    print(f"({(xe[i[0]]+xe[i[0]+1])/2:.1f},{(ye[i[1]]+ye[i[1]+1])/2:.1f}) count {int(H2[i])}", flush=True)
# densest cluster overall for above-ground points near origin region: grid 1-unit cells, height>0.3, r<15 from origin horizontal
m=(hh>0.3)&(hh<3.5)
uu=(s[m]@B)[:,:2]
# origin in uv: world origin projected
o=np.array([0.,0,0])@B
log("world origin uv", o[:2].round(2), "its height", float(d2))
H2,xe,ye=np.histogram2d(uu[:,0],uu[:,1],bins=60,range=[[-30,30],[-30,30]])
idx=np.dstack(np.unravel_index(np.argsort(H2.ravel())[::-1][:8],H2.shape))[0]
for i in idx:
    log("top above-ground cell uv centre", round(float((xe[i[0]]+xe[i[0]+1])/2),1), round(float((ye[i[1]]+ye[i[1]+1])/2),1), "count", int(H2[i]))
print("DONE",flush=True)

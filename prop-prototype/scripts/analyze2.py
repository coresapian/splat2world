import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
# camera centres from images.txt
cams=[]
with open("/home/data/nvme1/splat2world-run/work-smoke/sparse-txt-undistorted/images.txt") as f:
    lines=[l for l in f if not l.startswith('#') and l.strip()]
for i in range(0,len(lines)-1,2):
    p=lines[i].split()
    if len(p)<10: continue
    qw,qx,qy,qz=[float(x) for x in p[1:5]]
    t=np.array([float(x) for x in p[5:8]])
    # rotation matrix from quaternion (COLMAP: world->cam)
    R=np.array([
      [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
      [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
      [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]])
    C=-R.T@t
    cams.append(C)
cams=np.array(cams)
log("cameras", cams.shape, "mean", cams.mean(axis=0).round(2), "min", cams.min(axis=0).round(2), "max", cams.max(axis=0).round(2))
log("cam std per axis", cams.std(axis=0).round(2), "-> smallest-std axis is approx UP (orbit plane normal)")

MESH="/home/data/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply"
with open(MESH,'rb') as f:
    h=b""
    while b"end_header" not in h: h+=f.read(1)
    f.read(1); hoff=f.tell()
verts=np.memmap(MESH,dtype='<f4',mode='r',offset=hoff,shape=(19301077,3))
s=np.asarray(verts[::5],dtype=np.float64)
log("sample",s.shape)
# assume centre XY (COLMAP X,Y plane?) test all: radial in XZ plane and XY plane and YZ plane around medians
for axes,name in [((0,1),"XY"),((0,2),"XZ"),((1,2),"YZ")]:
    c=np.median(s[:,list(axes)],axis=0)
    r=np.hypot(s[:,axes[0]]-c[0], s[:,axes[1]]-c[1])
    for R in (3,6,10,15):
        m=r<R
        other=[a for a in (0,1,2) if a not in axes][0]
        log(name, f"r<{R}: n={m.sum()} other-axis(axis{other}) pct 1/50/99", np.percentile(s[m,other],[1,50,99]).round(2))
# Focus: sparse points near centre in XY radial (from prev analysis densest)
pts=np.load("/tmp/sparse.npy")
c=np.array([-0.09,0.12])
r=np.hypot(pts[:,0]-c[0], pts[:,1]-c[1])
for R in (2,4,6,10):
    m=r<R
    log(f"sparse XY r<{R} n={m.sum()} Z pct 0/25/50/75/100", np.percentile(pts[m,2],[0,25,50,75,100]).round(2))
    log(f"   same subset X pct", np.percentile(pts[m,0],[0,50,100]).round(2), "Y pct", np.percentile(pts[m,1],[0,50,100]).round(2))
# Mesh: distribution of Z for XY-radial bins (is Z up in mesh frame?)
for lo,hi in [(0,2),(2,4),(4,6),(6,10),(10,15),(15,25),(25,40)]:
    m=(r>=lo)&(r<hi)
    if m.sum(): log(f"mesh? sparse ring {lo}-{hi}: Z pct 5/50/95", np.percentile(pts[m,2],[5,50,95]).round(2))
print("DONE",flush=True)

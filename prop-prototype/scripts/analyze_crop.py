import numpy as np, sys, time, json
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

MESH="/home/data/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply"
# parse header
with open(MESH,'rb') as f:
    header=b""
    while b"end_header" not in header:
        header+=f.read(1)
    # consume newline after end_header
    f.read(1)
    hoff=f.tell()
log("header bytes", hoff)
nv=19301077; nf=38982897
verts=np.memmap(MESH, dtype='<f4', mode='r', offset=hoff, shape=(nv,3))
log("mesh bounds min", np.asarray(verts.min(axis=0)), "max", np.asarray(verts.max(axis=0)))
log("mesh median", np.median(verts[::997], axis=0))

# COLMAP sparse points (work-smoke undistorted txt)
pts=[]
with open("/home/data/nvme1/splat2world-run/work-smoke/sparse-txt-undistorted/points3D.txt") as f:
    for line in f:
        if line.startswith('#') or not line.strip(): continue
        p=line.split()
        pts.append([float(p[1]),float(p[2]),float(p[3])])
pts=np.array(pts)
log("sparse points", pts.shape)
log("sparse bounds min", pts.min(axis=0), "max", pts.max(axis=0))
log("sparse mean", pts.mean(axis=0), "median", np.median(pts,axis=0))
np.save("/tmp/sparse.npy", pts)

# camera positions from images.txt (X Y Z of camera center = -R^T t ; txt gives qw.. tx ty tz; easier: use mean of points as approx centre)
# 2D density grid of mesh vertices (sample every 7th to keep it fast, still ~2.7M)
s=np.asarray(verts[::7])
log("sample", s.shape)
for name, arr in [("sparse",pts),("mesh_sample",s)]:
    H, xe, ye = np.histogram2d(arr[:,0], arr[:,1], bins=60)
    i=np.unravel_index(np.argmax(H), H.shape)
    log(name, "densest 60x60 XY cell centre", (xe[i[0]]+xe[i[0]+1])/2, (ye[i[1]]+ye[i[1]+1])/2, "count", H[i])
    # radial profile around median centre
    c=np.median(arr,axis=0)
    r=np.hypot(arr[:,0]-c[0], arr[:,1]-c[1])
    hist,_=np.histogram(r, bins=20)
    log(name, "radial hist around median (20 bins to max r=%.2f):"%r.max(), hist.tolist())
    log(name, "Z percentiles 1/25/50/75/99", np.percentile(arr[:,2],[1,25,50,75,99]).round(3).tolist())
    log(name, "XY percentiles X 1/99", np.percentile(arr[:,0],[1,99]).round(3).tolist(), "Y 1/99", np.percentile(arr[:,1],[1,99]).round(3).tolist())
print("DONE", flush=True)

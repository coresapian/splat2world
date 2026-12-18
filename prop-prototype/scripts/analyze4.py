import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
ups=[]; centres=[]; fwds=[]
with open("/home/data/nvme1/splat2world-run/work-smoke/sparse-txt-undistorted/images.txt") as f:
    lines=[l for l in f if not l.startswith('#') and l.strip()]
for i in range(0,len(lines)-1,2):
    p=lines[i].split()
    if len(p)<10: continue
    qw,qx,qy,qz=[float(x) for x in p[1:5]]
    t=np.array([float(x) for x in p[5:8]])
    R=np.array([
      [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
      [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
      [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]])
    centres.append(-R.T@t)
    ups.append(R.T@np.array([0.,-1.,0.]))   # world direction of image-up
    fwds.append(R.T@np.array([0.,0.,1.]))
ups=np.array(ups); centres=np.array(centres); fwds=np.array(fwds)
up=ups.mean(axis=0); up/=np.linalg.norm(up)
log("mean camera-up vector (world):", up.round(4))
log("camera centres mean", centres.mean(axis=0).round(3), "std", centres.std(axis=0).round(3))
log("dist centres to origin pct", np.percentile(np.linalg.norm(centres,axis=1),[0,50,100]).round(2))
log("height of centres along up: pct", np.percentile(centres@up,[0,50,100]).round(2))
# look-at point: intersect view rays approx = centres + d*fwd, d = dist to origin
log("approx look points mean", (centres+np.linalg.norm(centres,axis=1)[:,None]*fwds).mean(axis=0).round(3))

# Re-express sparse points in frame: e1,e2 horizontal, up
pts=np.load("/tmp/sparse.npy")
e1=np.array([1.,0,0]); e1-=up*(e1@up); e1/=np.linalg.norm(e1)
e2=np.cross(up,e1)
B=np.stack([e1,e2,up],axis=1)  # columns
q=pts@B
log("sparse in up-frame: bounds min", q.min(axis=0).round(2), "max", q.max(axis=0).round(2))
c=np.median(q[:,:2],axis=0)
r=np.hypot(q[:,0]-c[0], q[:,1]-c[1])
for R in (2,4,6):
    m=r<R
    log(f"up-frame r<{R} n={m.sum()} height pct 0/25/50/75/100", np.percentile(q[m,2],[0,25,50,75,100]).round(2))
np.save("/tmp/upframe.npy", np.concatenate([up, e1, e2]))
# mesh central points in up frame
s=np.load("/tmp/central.npy").astype(np.float64)
qm=s@B
cen=np.array([0.,0.])  # refine later
r=np.hypot(qm[:,0],qm[:,1])
log("mesh central in up-frame, radial<6")
hist,edges=np.histogram(qm[:,2],bins=np.arange(-3,9.01,0.25))
for i,cc in enumerate(hist):
    if cc: log(f"H {edges[i]:5.2f}..{edges[i+1]:5.2f}: {cc}")
for hlo,hhi in [(-1,0),(0,0.6),(0.6,1.2),(1.2,1.8),(1.8,2.4),(2.4,3.0),(3.0,3.6)]:
    m=(qm[:,2]>=hlo)&(qm[:,2]<hhi)&(r<5)
    sub=qm[m]
    if len(sub)<200: continue
    cen2=sub[:,:2].mean(axis=0); rr=np.hypot(sub[:,0]-cen2[0],sub[:,1]-cen2[1])
    log(f"Hslice {hlo}-{hhi}: n={len(sub)} XYmean={cen2.round(3)} radial pct 50/90/99", np.percentile(rr,[50,90,99]).round(3), "hist0.5:", np.histogram(rr,bins=np.arange(0,5.01,0.5))[0].tolist())
print("DONE",flush=True)

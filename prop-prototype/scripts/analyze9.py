import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
C=[]; D=[]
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
    C.append(-R.T@t); D.append(R.T@np.array([0.,0.,1.]))
C=np.array(C); D=np.array(D)
log("cameras", C.shape)
# least squares point closest to all rays: solve (sum(I-dd^T)) x = sum((I-dd^T) c)
A=np.zeros((3,3)); b=np.zeros(3)
for c,dd in zip(C,D):
    M=np.eye(3)-np.outer(dd,dd); A+=M; b+=M@c
x=np.linalg.solve(A,b)
log("ray-intersection look-at point (world):", x.round(3))
res=np.linalg.norm(np.cross(D, (x-C)),axis=1)
log("ray miss distances pct 50/90/max:", np.percentile(res,[50,90,100]).round(3))
n=np.array([-0.0163,0.5559,0.8311]); n/=np.linalg.norm(n); d=-2.6369
e1=np.array([1.,0,0]); e1-=n*(e1@n); e1/=np.linalg.norm(e1); e2=np.cross(n,e1)
log("look-at uvh:", round(float(x@e1),3), round(float(x@e2),3), round(float(x@n+d),3))
log("camera uvh: u pct", np.percentile(C@e1,[0,50,100]).round(2), "v pct", np.percentile(C@e2,[0,50,100]).round(2), "h pct", np.percentile(C@n+d,[0,50,100]).round(2))
log("camera horizontal dist to look-at: pct", np.percentile(np.hypot(C@e1-x@e1, C@e2-x@e2),[0,50,100]).round(2))
np.save("/tmp/lookat.npy", x)
# Now local profile around look-at point, using /tmp/above.npy (u,v,h) for above, plus stream below
above=np.load("/tmp/above.npy")
lu,lv=float(x@e1),float(x@e2)
r=np.hypot(above[:,0]-lu, above[:,1]-lv)
for hlo,hhi in [(0.3,0.6),(0.6,0.9),(0.9,1.2),(1.2,1.6),(1.6,2.0),(2.0,2.6)]:
    m=(above[:,2]>=hlo)&(above[:,2]<hhi)&(r<6)
    if m.sum()>100: log(f"above h {hlo}-{hhi}: n={m.sum()} radial hist 0.5:", np.histogram(r[m],bins=np.arange(0,6.01,0.5))[0].tolist())
print("DONE",flush=True)

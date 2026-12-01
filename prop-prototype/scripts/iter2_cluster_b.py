import numpy as np, json, os
import scipy.ndimage as ndi
BASE="/home/data/nvme1/splat2world-run/prop-prototype/iter2"
Vl=np.load(os.path.join(BASE,"iter2_verts_local.npy")).astype(np.float64)
EI=np.load(os.path.join(BASE,"iter2_interior_edges.npy")); ang=np.load(os.path.join(BASE,"iter2_edge_angles_smooth.npy"))
thr=15.0; sel=ang>=thr; E=EI[sel]; mid=(Vl[E[:,0]]+Vl[E[:,1]])/2.0
r=np.hypot(mid[:,0],mid[:,1]); z=mid[:,2]
zb=np.arange(-1.70,1.401,0.03); rb=np.arange(0.0,3.151,0.03)
H,_,_=np.histogram2d(z,r,bins=[zb,rb])
peak=H>=100
lab,ncomp=ndi.label(peak,structure=np.ones((3,3),int))
print("components:",ncomp)
zbin=np.digitize(z,zb)-1; rbin=np.digitize(r,rb)-1
circles=[]; used=np.zeros(len(mid),bool)
for c in range(1,ncomp+1):
    cells=lab==c
    if H[cells].sum()<400: continue
    zi,ri=np.where(cells)
    m=(zbin>=zi.min())&(zbin<=zi.max())&(rbin>=ri.min())&(rbin<=ri.max())
    pr,pz=r[m],z[m]
    if len(pr)<400: continue
    mr,mz=np.median(pr),np.median(pz)
    for _ in range(3):
        keep=(np.abs(pr-mr)<=0.06)&(np.abs(pz-mz)<=0.06)
        if keep.sum()<150: break
        pr,pz=pr[keep],pz[keep]; mr,mz=np.median(pr),np.median(pz)
    res=np.hypot(pr-mr,pz-mz)
    idxs=np.where(m)[0]; kf=(np.abs(r[idxs]-mr)<=0.06)&(np.abs(z[idxs]-mz)<=0.06); used[idxs[kf]]=True
    circles.append({"radius":float(mr),"height_z":float(mz),"n_points":int(len(pr)),
                    "residual_median":float(np.median(res)),"residual_p90":float(np.percentile(res,90)),"residual_max":float(res.max())})
    print("circle:",circles[-1])
circles.sort(key=lambda c:-c["n_points"])
out=json.load(open(os.path.join(BASE,"feature_lines2.json")))
out["circles_b_fine_bins"]=circles; out["cluster_b_params"]={"bin":0.03,"peak_min":100,"component_min_points":400,"refine_tol":0.06}
out["leftover_sharp_points_b"]=int((~used).sum())
json.dump(out, open(os.path.join(BASE,"feature_lines2.json"),"w"), indent=2)
print("saved", len(circles), "circles (variant B)")

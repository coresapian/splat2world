import json, numpy as np
BASE="/home/data/nvme1/mapsplat-test"
names=["DSC_1174.JPG","DSC_1206.JPG","DSC_1234.JPG","DSC_1264.JPG"]
ms=json.load(open(f"{BASE}/output_bridge4/metrics.json"))
col=json.load(open(f"{BASE}/logs/colmap_scene_sparse0.json"))
ext=json.load(open(f"{BASE}/logs/scene_extent.json"))
poses=np.array(ms["camera_poses_c2w"])  # N,4,4 c2w
src=np.array([poses[i][:3,3] for i in range(4)])  # mapsplat centers
dst=np.array([col[n]["center"] for n in names])    # colmap centers
def umeyama(src,dst):
    n=len(src); ms_=src.mean(0); md=dst.mean(0); X=src-ms_; Y=dst-md
    C=(Y.T@X)/n; U,S,Vt=np.linalg.svd(C); d=np.sign(np.linalg.det(U@Vt))
    D=np.diag([1,1,d]); R=U@D@Vt; scale=(S*np.array([1,1,d])).sum()/ ( (X**2).sum()/n )
    t=md-scale*R@ms_; return scale,R,t
s,R,t=umeyama(src,dst)
aligned=(s*(R@src.T)).T+t
errs=np.linalg.norm(aligned-dst,axis=1)
for diag_name,diag in [("points_diag",ext["points_diag"]),("cam_diag",ext["cam_diag"])]:
    print(diag_name, diag, "median_pct", float(np.median(errs)/diag*100), "max_pct", float(errs.max()/diag*100), "median_abs", float(np.median(errs)), "max_abs", float(errs.max()))
print("scale", s); print("per-cam err abs", errs.tolist())
# rotation errors
def angle(Rm): 
    v=(np.trace(Rm)-1)/2; return float(np.degrees(np.arccos(np.clip(v,-1,1))))
rots=[]
for i,n in enumerate(names):
    Rms=poses[i][:3,:3]
    Rcol=np.array(col[n]["R_cam_from_world"]).T  # c2w rotation
    Rerr=(R@Rms).T@Rcol
    rots.append(angle(Rerr))
print("rotation err deg per cam", rots, "median", float(np.median(rots)), "max", float(np.max(rots)))
print("intrinsics mapsplat (fx,fy,cx,cy per view):"); print(np.array(ms["intrinsics"]).tolist())
fx=float(np.array(ms["intrinsics"])[0][0][0]); print("focal at width 518:", fx, "scaled to 6208 width:", fx*6208/518)
json.dump({"scale":float(s),"err_abs":errs.tolist(),"median_pct_points":float(np.median(errs)/ext["points_diag"]*100),"max_pct_points":float(errs.max()/ext["points_diag"]*100),"median_pct_cams":float(np.median(errs)/ext["cam_diag"]*100),"max_pct_cams":float(errs.max()/ext["cam_diag"]*100),"rot_err_deg":rots,"rot_median_deg":float(np.median(rots)),"rot_max_deg":float(np.max(rots)),"extent_points_diag":ext["points_diag"],"extent_cam_diag":ext["cam_diag"],"focal_518":fx,"focal_scaled_6208":fx*6208/518}, open(f"{BASE}/output_bridge4/pose_compare.json","w"), indent=1)

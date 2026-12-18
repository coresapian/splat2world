"""RESULTS13 diagnostics: (1) support verts per expected edge for full4 target + crop,
(2) base ring investigation: splat means vs RAW scoped3 fusion vs CLEANED scoped3,
(3) residual diagnostic compilation across R10/R11/R12/R13 detect records."""
import json
import numpy as np
from plyfile import PlyData

BASE = "/home/data/nvme1/splat2world-run"
PP = f"{BASE}/prop-prototype"
fr = json.load(open(f"{PP}/full_local_frame.json"))
E1=np.array(fr["E1_world"]); E2=np.array(fr["E2_world"]); U=np.array(fr["U_up_world"]); O=np.array(fr["origin_world_ground_centre"])
def to_local(V): return np.stack([(V-O)@E1,(V-O)@E2,(V-O)@U],1)
landmarks = {"slab top rim": (2.80,0.134), "slab underside rim": (2.742,-0.021),
             "formwork ring": (2.35,0.28), "core top inner rim": (0.497,0.869),
             "core top outer rim": (0.95,0.773), "base ring top edge": (2.141,-0.346)}
out = {}
def support(Vl, label):
    r=np.hypot(Vl[:,0],Vl[:,1]); z=Vl[:,2]
    d={}
    for k,(rr,zz) in landmarks.items():
        dist=np.hypot(r-rr,z-zz)
        d[k]={"within_0.06": int((dist<=0.06).sum()), "within_0.15": int((dist<=0.15).sum())}
    out[label]={"n_verts": int(len(Vl)), "support": d}
    print(label, len(Vl), {k:v["within_0.06"] for k,v in d.items()}, flush=True)
    return d

# full4 target + crop
support(np.load(f"{PP}/full4_toweronly_local.npy"), "full4_target_cleaned")
support(np.load(f"{PP}/full4_crop_local.npy"), "full4_crop_cleaned_all_components")
for name in ("full_toweronly_local.npy","full2_toweronly_local.npy","full2r_toweronly_local.npy","full3_toweronly_local.npy"):
    try: support(np.load(f"{PP}/{name}"), name.replace("_toweronly_local.npy",""))
    except Exception as e: print(name, "missing", e)

# base ring: RAW scoped3 mesh, cropped in-memory with same cylinder
for tag, path in (("raw_scoped3","output-full/geometry/high_quality_mesh_scoped3.ply"),
                  ("cleaned_scoped3","output-full/geometry/high_quality_mesh_scoped3_clean.ply")):
    ply=PlyData.read(f"{BASE}/{path}"); vd=ply["vertex"].data
    V=np.stack([vd["x"],vd["y"],vd["z"]],1).astype(np.float64)
    L=to_local(V); r=np.hypot(L[:,0],L[:,1]); z=L[:,2]
    inside=(r<=3.4)&(z>=-1.7)&(z<=1.35)
    Lc=L[inside]
    print(tag, "total", len(V), "in_crop", int(inside.sum()), flush=True)
    support(Lc, f"{tag}_crop")
    # low-structure profile for base ring: z stats in radial bands
    rr=np.hypot(Lc[:,0],Lc[:,1]); zz=Lc[:,2]
    bands={}
    for lo in np.arange(1.4,3.21,0.2):
        m=(rr>=lo)&(rr<lo+0.2)
        if m.sum()>10: bands[f"{lo:.1f}-{lo+0.2:.1f}"]={"n":int(m.sum()),"z_min":round(float(zz[m].min()),3),"z_p05":round(float(np.percentile(zz[m],5)),3),"z_p50":round(float(np.percentile(zz[m],50)),3)}
    out[f"{tag}_low_bands"]=bands
    print(tag, "bands", bands, flush=True)

# base ring: splat means
splat=f"{BASE}/nerficg/output/FasterGS/fastergs_full_2026-11-30-16-37-04/final.ply"
ply=PlyData.read(splat)
print("splat properties:", ply["vertex"].data.dtype.names, flush=True)
vd=ply["vertex"].data
V=np.stack([vd["x"],vd["y"],vd["z"]],1).astype(np.float64)
op=None
if "opacity" in vd.dtype.names: op=vd["opacity"]
L=to_local(V); r=np.hypot(L[:,0],L[:,1]); z=L[:,2]
in_cyl=(r<=3.4)&(z>=-1.7)&(z<=1.35)
print("splat total", len(V), "in tower cylinder", int(in_cyl.sum()), flush=True)
ring_d=np.hypot(r-2.141, z-(-0.346))
splat_info={"total_means": int(len(V)), "in_tower_cylinder": int(in_cyl.sum()),
  "near_ring_0.06": int((ring_d<=0.06).sum()), "near_ring_0.15": int((ring_d<=0.15).sum()),
  "near_ring_0.30": int((ring_d<=0.30).sum())}
if op is not None:
    # gsplat opacity stored as logit; sigmoid > 0.5 means logit > 0
    for rad in (0.06,0.15,0.30):
        m=ring_d<=rad
        splat_info[f"near_ring_{rad}_opaque_logit_gt0"]=int((op[m]>0).sum()) if m.sum() else 0
# radial band density around ring radius at low z
bands={}
for lo in np.arange(1.4,3.21,0.2):
    m=(r>=lo)&(r<lo+0.2)&(z>=-0.8)&(z<0.1)
    bands[f"{lo:.1f}-{lo+0.2:.1f}"]={"n_lowz": int(m.sum()), "z_min": round(float(z[m].min()),3) if m.sum() else None, "z_p05": round(float(np.percentile(z[m],5)),3) if m.sum() else None}
splat_info["lowz_bands"]=bands
# z histogram for r in [2.0,2.3] (ring radius band)
m=(r>=2.0)&(r<=2.3)
hist,edges=np.histogram(z[m], bins=np.arange(-1.0,1.01,0.1))
splat_info["ring_radius_band_z_hist_0.1bins"]={"counts": hist.tolist(), "edges": [round(float(e),2) for e in edges]}
out["splat"]=splat_info
print("splat ring info:", json.dumps(splat_info), flush=True)

# residual compilation
resid={}
for tag, fn, voxel in (("R10_unscoped","full_detect.json",0.31146),("R11_scoped_full2r","full2r_detect.json",0.0149487),("R12_scoped2_full3","full3_detect.json",0.0186859),("R13_scoped3_full4","full4_detect.json",0.0149487)):
    try:
        d=json.load(open(f"{PP}/{fn}"))
        cands=d.get("circles_fitted") or d.get("circles_from_clustering") or []
        resid[tag]={"voxel": voxel, "candidates":[{"radius":c.get("radius"),"height_z":c.get("height_z"),"residual_median":c.get("residual_median"),"n_points":c.get("n_points"),"accepted_at_0.04": bool(c.get("accepted")) if "accepted" in c else (c.get("residual_median") is not None and c["residual_median"]<=0.04)} for c in cands]}
    except Exception as e: resid[tag]={"error": str(e)}
out["residual_compilation"]=resid
print(json.dumps(resid, indent=1), flush=True)
json.dump(out, open(f"{PP}/full4_diag.json","w"), indent=2)
print("DONE", flush=True)

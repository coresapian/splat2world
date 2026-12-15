import sys, os
import numpy as np
sys.path.insert(0, "/home/data/nvme1/sdfleap-bench/SDFleap/scripts/eval_tnt")
from align import gof_to_gt
import trimesh
from scipy.spatial import cKDTree

B = "/home/data/nvme1/sdfleap-bench"
scene_dir = os.path.join(B, "SDFleap/data/tnt/Barn")
T = gof_to_gt(scene_dir)
gt = trimesh.load(os.path.join(scene_dir, "Barn.ply"), process=False)
gtv = np.asarray(gt.vertices)
lo, hi = gtv.min(0), gtv.max(0)
rng = np.random.default_rng(0)
tree = cKDTree(gtv[rng.choice(len(gtv), 600000, replace=False)])
for label, path in [
    ("SideA mesh_gof OLD", os.path.join(B, "SDFleap/out/tnt/Barn/mesh_gof.ply")),
    ("SideB raw TSDF", os.path.join(B, "sideb/work-barn/model/tsdf/mesh.ply")),
    ("SideB cleaned TSDF", os.path.join(B, "sideb/out-barn/geometry/high_quality_mesh.ply")),
]:
    m = trimesh.load(path, process=False)
    v = np.asarray(m.vertices)
    vt = v @ T[:3, :3].T + T[:3, 3]
    inside = np.all((vt >= lo - 0.5) & (vt <= hi + 0.5), axis=1)
    print(f"{label}: {inside.sum()}/{len(v)} verts inside GT bounds (+0.5 m)")
    if inside.sum() > 100:
        d, _ = tree.query(vt[inside], workers=8)
        print(f"   in-bounds NN-to-GT: median={np.median(d):.4f} m mean={d.mean():.4f} m p90={np.percentile(d,90):.4f} m")

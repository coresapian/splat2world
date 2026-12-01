"""Crop the tower from the FULL run's cleaned TSDF mesh, using the full
local frame (full_local_frame.json). Mirrors crop.py (smoke): cylinder
r <= 3.4, local z in [-1.7, 1.35]. Writes full4_tower_crop.ply in WORLD
coords (same convention as tower_crop.ply) plus local-coords npy."""
import json, os, time
import numpy as np
from plyfile import PlyData

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

BASE = "/home/data/nvme1/splat2world-run"
fr = json.load(open(f"{BASE}/prop-prototype/full_local_frame.json"))
E1 = np.array(fr["E1_world"]); E2 = np.array(fr["E2_world"]); U = np.array(fr["U_up_world"]); O = np.array(fr["origin_world_ground_centre"])
MESH = f"{BASE}/output-full/geometry/high_quality_mesh_scoped3_clean.ply"
ply = PlyData.read(MESH)
vd = ply["vertex"].data
V = np.stack([vd["x"], vd["y"], vd["z"]], 1).astype(np.float64)
fd = ply["face"].data["vertex_indices"]
F = np.stack(fd).astype(np.int64)
log("mesh", V.shape, F.shape)
L = np.stack([(V - O) @ E1, (V - O) @ E2, (V - O) @ U], 1)
r = np.hypot(L[:, 0], L[:, 1]); z = L[:, 2]
inside = (r <= 3.4) & (z >= -1.7) & (z <= 1.35)
log("crop verts inside:", int(inside.sum()))
remap = np.full(len(V), -1, dtype=np.int64); remap[inside] = np.arange(inside.sum())
fm = inside[F[:, 0]] & inside[F[:, 1]] & inside[F[:, 2]]
Fk = remap[F[fm]]
Vk = V[inside].astype("<f4")
log("crop faces:", len(Fk), "verts:", len(Vk))
out = f"{BASE}/prop-prototype/full4_tower_crop.ply"
hdr = (f"ply\nformat binary_little_endian 1.0\ncomment splat2world prop test full-run TSDF mesh tower crop\n"
       f"comment cylinder local r<=3.4 z in [-1.7,1.35], frame full_local_frame.json\n"
       f"element vertex {len(Vk)}\nproperty float x\nproperty float y\nproperty float z\n"
       f"element face {len(Fk)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
with open(out, "wb") as f:
    f.write(hdr); Vk.tofile(f)
    rec = np.empty((len(Fk), 13), dtype=np.uint8); rec[:, 0] = 3
    rec[:, 1:] = Fk.astype("<i4").view(np.uint8).reshape(len(Fk), 12); rec.tofile(f)
np.save(f"{BASE}/prop-prototype/full4_crop_local.npy", L[inside].astype(np.float64))
log("wrote", out, os.path.getsize(out), "bytes")
Lc = L[inside]
rr = np.hypot(Lc[:, 0], Lc[:, 1]); zz = Lc[:, 2]
print("crop local z percentiles 0/1/25/50/75/99/100:", np.percentile(zz, [0, 1, 25, 50, 75, 99, 100]).round(3).tolist())
for lo in np.arange(0, 3.4, 0.2):
    m = (rr >= lo) & (rr < lo + 0.2)
    if m.sum() > 10:
        print(f"  r {lo:3.1f}-{lo+0.2:3.1f}: n={m.sum():6d} z_p50={np.percentile(zz[m],50):7.3f} z_p99={np.percentile(zz[m],99):7.3f}")
print("DONE", flush=True)

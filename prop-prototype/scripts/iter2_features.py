import numpy as np, time, json, os
import scipy.sparse as sp
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

BASE = "/home/data/nvme1/splat2world-run/prop-prototype"
PATH = os.path.join(BASE, "tower_crop.ply")
OUT = os.path.join(BASE, "iter2")
os.makedirs(OUT, exist_ok=True)

# ---- prop-local frame, replicated exactly from iteration 1 blender script ----
E1 = np.array([0.9999, 0.0091, 0.0135]); E2 = np.array([0.0, -0.8312, 0.5560]); U = np.array([0.0163, -0.5559, -0.8311])
E1 = E1/np.linalg.norm(E1); E2 = E2/np.linalg.norm(E2); U = U/np.linalg.norm(U)
CU, CV, OFF = 0.04, 1.32, 2.6369
Cw = CU*E1 + CV*E2 - OFF*U
R = np.stack([E1, E2, U])  # rows: local = R @ (p - Cw)

# ---- parse PLY header ----
with open(PATH, 'rb') as f:
    hh = b""
    while b"end_header" not in hh: hh += f.read(1)
    f.read(1); hoff = f.tell()
txt = hh.decode('ascii', errors='ignore')
nv = nf = None
for line in txt.splitlines():
    if line.startswith("element vertex"): nv = int(line.split()[-1])
    if line.startswith("element face"): nf = int(line.split()[-1])
log("crop nv,nf", nv, nf)

Vw = np.asarray(np.memmap(PATH, dtype='<f4', mode='r', offset=hoff, shape=(nv, 3)), dtype=np.float64)
Fraw = np.memmap(PATH, dtype=np.uint8, mode='r', offset=hoff + nv*12, shape=(nf, 13))
CH = 2_000_000
F = np.empty((nf, 3), dtype=np.int32)
for i in range(0, nf, CH):
    blk = np.asarray(Fraw[i:i+CH]); F[i:i+CH] = blk[:, 1:].view('<i4').reshape(-1, 3)
    log("faces loaded chunk", i)
del Fraw

# local coordinates
Vl = (Vw - Cw) @ R.T
log("local bounds min", Vl.min(axis=0).round(3), "max", Vl.max(axis=0).round(3))
r_h = np.hypot(Vl[:, 0], Vl[:, 1]); z = Vl[:, 2]
log("local r max", r_h.max().round(3), "z range", z.min().round(3), z.max().round(3))

# ---- face normals (world frame; rotation-invariant angles) ----
fn = np.empty((nf, 3), dtype=np.float64)
area2 = np.empty(nf, dtype=np.float64)
for i in range(0, nf, CH):
    idx = F[i:i+CH]
    a = Vw[idx[:, 0]]; b = Vw[idx[:, 1]]; c = Vw[idx[:, 2]]
    nrm = np.cross(b-a, c-a); L = np.linalg.norm(nrm, axis=1)
    area2[i:i+CH] = L
    fn[i:i+CH] = nrm / np.maximum(L, 1e-30)[:, None]
    log("face normals chunk", i)

# ---- vertex normals: area-weighted average of face normals (bincount) ----
vn = np.zeros((nv, 3), dtype=np.float64)
idxf = F.ravel()
for comp in range(3):
    w = np.repeat(fn[:, comp] * area2, 3)
    vn[:, comp] = np.bincount(idxf, weights=w, minlength=nv)
L = np.linalg.norm(vn, axis=1); L[L == 0] = 1
vn = vn / L[:, None]
log("vertex normals done")

# ---- unique edges + edge->faces via sorted key (as iteration 1) ----
edges_all = np.empty((nf*3, 2), dtype=np.int32)
edges_all[:, :] = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2)
edges_all = np.sort(edges_all, axis=1)
fid_all = np.repeat(np.arange(nf, dtype=np.int32), 3)
key = edges_all[:, 0].astype(np.int64) * nv + edges_all[:, 1]
order = np.argsort(key, kind='stable'); key = key[order]; EA = edges_all[order]; FID = fid_all[order]
same = key[1:] == key[:-1]
i0 = np.where(same)[0]
uniq_mask = np.ones(len(key), dtype=bool); uniq_mask[i0+1] = False
EU = EA[uniq_mask]  # unique edges
log("unique edges:", len(EU), "interior (paired):", len(i0))

# mean edge length (sample)
samp = EU[::37]
el = np.linalg.norm(Vl[samp[:, 0]] - Vl[samp[:, 1]], axis=1)
mean_edge = float(el.mean())
log("mean edge length (local):", round(mean_edge, 4), "median", round(float(np.median(el)), 4))

# ---- adjacency smoothing of vertex normals ----
# CSR adjacency (symmetric, unique edges), plus self loop, row-normalised.
rows = np.concatenate([EU[:, 0], EU[:, 1], np.arange(nv, dtype=np.int32)])
cols = np.concatenate([EU[:, 1], EU[:, 0], np.arange(nv, dtype=np.int32)])
data = np.ones(len(rows), dtype=np.float32)
A = sp.csr_matrix((data, (rows, cols)), shape=(nv, nv))
A = A.maximum(A.T)
rs = np.asarray(A.sum(axis=1)).ravel(); rs[rs == 0] = 1
A = sp.diags(1.0/rs) @ A
k = int(min(25, max(4, round((0.09/mean_edge)**2))))
log(f"smoothing iterations k={k} (target diffusion radius ~0.09, mean edge {mean_edge:.4f})")
vs = vn.astype(np.float32)
for it in range(k):
    vs = A @ vs
    n = np.linalg.norm(vs, axis=1); n[n == 0] = 1
    vs = vs / n[:, None]
    log("smooth iter", it+1)
vs = vs.astype(np.float64)

# ---- smoothed face normals + interior edge angles ----
fs = vs[F[:, 0]] + vs[F[:, 1]] + vs[F[:, 2]]
n = np.linalg.norm(fs, axis=1); n[n == 0] = 1
fs = fs / n[:, None]
f1 = FID[i0]; f2 = FID[i0+1]
cos = np.einsum('ij,ij->i', fs[f1], fs[f2])
ang = np.degrees(np.arccos(np.clip(cos, -1, 1))).astype(np.float32)
EI = EA[i0]  # interior edge vertex pairs
stats = {"nv": int(nv), "nf": int(nf), "unique_edges": int(len(EU)), "interior_edges": int(len(EI)),
         "mean_edge": mean_edge, "smooth_k": k}
for thr in (10, 15, 20, 25, 30, 35):
    stats[f"frac_smoothed_angle_ge_{thr}"] = float((ang >= thr).mean())
    stats[f"n_smoothed_angle_ge_{thr}"] = int((ang >= thr).sum())
# raw angle stats for comparison (recompute quickly from fn)
cosr = np.einsum('ij,ij->i', fn[f1], fn[f2])
angr = np.degrees(np.arccos(np.clip(cosr, -1, 1)))
for thr in (20, 35):
    stats[f"frac_raw_angle_ge_{thr}"] = float((angr >= thr).mean())
log("angle stats:", json.dumps(stats, indent=1))
np.save(os.path.join(OUT, "iter2_interior_edges.npy"), EI)
np.save(os.path.join(OUT, "iter2_edge_angles_smooth.npy"), ang)
np.save(os.path.join(OUT, "iter2_vertex_normals_smooth_local.npy"), vs.astype(np.float32))
np.save(os.path.join(OUT, "iter2_verts_local.npy"), Vl.astype(np.float32))

# ---- ground / pit mask (vertex level), rule stated in RESULTS2 ----
nz = np.abs(vs[:, 2])
ground_vert = (
    ((nz > 0.93) & (z > -0.18) & (z < 0.18) & (r_h > 2.80)) |   # flat ground annulus around slab at site level
    ((nz > 0.93) & (z < -1.02)) |                                # pit floor sheet
    ((r_h > 2.98) & (z < -0.50))                                 # pit wall sliver at crop rim (below site level)
)
face_ground = ground_vert[F[:, 0]] & ground_vert[F[:, 1]] & ground_vert[F[:, 2]]
stats["mask_ground_vertices"] = int(ground_vert.sum())
stats["mask_ground_vertices_frac"] = float(ground_vert.mean())
stats["mask_ground_faces"] = int(face_ground.sum())
stats["mask_kept_faces"] = int((~face_ground).sum())
log("mask: ground verts", stats["mask_ground_vertices"], "faces removed", stats["mask_ground_faces"],
    "kept", stats["mask_kept_faces"])

# tower-only PLY in WORLD frame (faces kept, vertices remapped)
keep = ~face_ground
Fk = F[keep]
used = np.zeros(nv, dtype=bool); used[Fk.ravel()] = True
remap = np.full(nv, -1, dtype=np.int64); remap[used] = np.arange(int(used.sum()))
Vk = Vw[used].astype('<f4'); Fk2 = remap[Fk].astype('<i4')
outp = os.path.join(OUT, "tower_only.ply")
hdr = (f"ply\nformat binary_little_endian 1.0\ncomment iter2 tower-only (ground/pit mask removed) from tower_crop.ply\n"
       f"element vertex {len(Vk)}\nproperty float x\nproperty float y\nproperty float z\n"
       f"element face {len(Fk2)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
with open(outp, 'wb') as f:
    f.write(hdr); Vk.tofile(f)
    rec = np.empty((len(Fk2), 13), dtype=np.uint8); rec[:, 0] = 3
    rec[:, 1:] = Fk2.view(np.uint8).reshape(len(Fk2), 12); rec.tofile(f)
stats["tower_only_verts"] = int(len(Vk)); stats["tower_only_faces"] = int(len(Fk2))
stats["tower_only_bytes"] = int(os.path.getsize(outp))
np.save(os.path.join(OUT, "iter2_ground_vert_mask.npy"), ground_vert)
with open(os.path.join(OUT, "iter2_feature_stats.json"), 'w') as f:
    json.dump(stats, f, indent=2)
log("wrote", outp, stats["tower_only_bytes"], "bytes")
log("DONE")

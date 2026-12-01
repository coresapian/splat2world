"""Iteration 4 exploration: recompute full4 sharp midpoints once, save them,
then measure (a) sharp density per unit arc length, (b) per-z-band density,
(c) low-envelope radial profile for the slab, (d) core inner profile."""
import json, time
import numpy as np
import scipy.sparse as sp
from plyfile import PlyData

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

BASE = "/home/data/nvme1/splat2world-run/prop-prototype"
fr = json.load(open(f"{BASE}/full_local_frame.json"))
E1 = np.array(fr["E1_world"]); E2 = np.array(fr["E2_world"]); U = np.array(fr["U_up_world"]); O = np.array(fr["origin_world_ground_centre"])
R = np.stack([E1, E2, U])

Vk = np.load(f"{BASE}/full4_toweronly_local.npy")
# rebuild faces in local frame from the tower_only ply (world) via vertex order:
ply = PlyData.read(f"{BASE}/full4_tower_only.ply")
Fk = np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)
tnv, tnf = len(Vk), len(Fk)
log("target", tnv, tnf)
r = np.hypot(Vk[:, 0], Vk[:, 1]); z = Vk[:, 2]

# ---- smoothed normals, identical to full4_detect ----
fn = np.cross(Vk[Fk[:, 1]] - Vk[Fk[:, 0]], Vk[Fk[:, 2]] - Vk[Fk[:, 0]])
area2 = np.linalg.norm(fn, axis=1)
fn = fn / np.maximum(area2, 1e-30)[:, None]
vn = np.zeros((tnv, 3))
idxf = Fk.ravel()
for c in range(3):
    vn[:, c] = np.bincount(idxf, weights=np.repeat(fn[:, c] * area2, 3), minlength=tnv)
L = np.linalg.norm(vn, axis=1); L[L == 0] = 1
vn = vn / L[:, None]
edges_all = np.sort(np.stack([Fk[:, [0, 1]], Fk[:, [1, 2]], Fk[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
fid_all = np.repeat(np.arange(tnf, dtype=np.int64), 3)
key = edges_all[:, 0] * tnv + edges_all[:, 1]
o = np.argsort(key, kind="stable"); key = key[o]; EA = edges_all[o]; FID = fid_all[o]
same = key[1:] == key[:-1]
i0 = np.where(same)[0]
EU = EA[np.concatenate([[True], ~same])]
samp = EU[::37]
mean_edge = float(np.linalg.norm(Vk[samp[:, 0]] - Vk[samp[:, 1]], axis=1).mean())
k = int(min(25, max(4, round((0.09 / mean_edge) ** 2))))
log(f"unique {len(EU)} interior {len(i0)} mean_edge {mean_edge:.4f} k={k}")
rows = np.concatenate([EU[:, 0], EU[:, 1], np.arange(tnv)])
cols = np.concatenate([EU[:, 1], EU[:, 0], np.arange(tnv)])
A2 = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(tnv, tnv))
A2 = A2.maximum(A2.T)
rs = np.asarray(A2.sum(axis=1)).ravel(); rs[rs == 0] = 1
A2 = sp.diags(1.0 / rs) @ A2
vs = vn.astype(np.float32)
for _ in range(k):
    vs = A2 @ vs
    n = np.linalg.norm(vs, axis=1); n[n == 0] = 1
    vs = vs / n[:, None]
vs = vs.astype(np.float64)
fs = vs[Fk[:, 0]] + vs[Fk[:, 1]] + vs[Fk[:, 2]]
n = np.linalg.norm(fs, axis=1); n[n == 0] = 1
fs = fs / n[:, None]
f1, f2 = FID[i0], FID[i0 + 1]
ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fs[f1], fs[f2]), -1, 1)))
EI = EA[i0]
mid = (Vk[EI[:, 0]] + Vk[EI[:, 1]]) / 2.0
mr_ = np.hypot(mid[:, 0], mid[:, 1]); mz = mid[:, 2]
np.savez_compressed(f"{BASE}/full5_sharp.npz", mr=mr_.astype(np.float32), mz=mz.astype(np.float32), ang=ang.astype(np.float32))
log("saved sharp midpoints", len(mr_), "sel>=15:", int((ang >= 15).sum()))

sel = ang >= 15
smr, smz = mr_[sel], mz[sel]
zb = np.arange(-1.70, 1.401, 0.05); rb = np.arange(0.0, 3.151, 0.05)
H, _, _ = np.histogram2d(smz, smr, bins=[zb, rb])

EXPECTED = {"slab_top": (2.80, 0.134), "slab_under": (2.742, -0.021), "formwork": (2.38, 0.276),
            "core_inner": (0.497, 0.869), "core_outer": (0.95, 0.87), "base_ring": (2.141, -0.346)}
print("\n== sharp cells near expected edges (0.05 bins, +-2 cells) ==")
for name, (er, ez) in EXPECTED.items():
    zi = int((ez - zb[0]) / 0.05); ri = int((er - rb[0]) / 0.05)
    tot = 0; mx = 0
    for a in range(max(0, zi-2), min(len(zb)-1, zi+3)):
        for b in range(max(0, ri-2), min(len(rb)-1, ri+3)):
            tot += H[a, b]; mx = max(mx, H[a, b])
    print(f"{name:12s} exp=({er},{ez}) window_sum={int(tot)} max_cell={int(mx)}")

print("\n== per-z-band sharp totals (0.15 bands) and max cell ==")
for zlo in np.arange(-0.6, 1.05, 0.15):
    m = (smz >= zlo) & (smz < zlo + 0.15)
    if m.sum() == 0: continue
    Hb, _, _ = np.histogram2d(smz[m], smr[m], bins=[np.array([zlo, zlo+0.15]), rb])
    print(f"z {zlo:+.2f}..{zlo+0.15:+.2f}: total={int(m.sum()):6d} max_cell={int(Hb.max())}")

print("\n== arc-length normalised density: top cells per z-band ==")
# density = count / r_mid for each cell; report top-5 density cells per band
for zlo in np.arange(-0.6, 1.05, 0.15):
    zi0 = int((zlo - zb[0]) / 0.05); zi1 = zi0 + 3
    sub = H[zi0:zi1, :]
    if sub.sum() == 0: continue
    rmid = (rb[:-1] + rb[1:]) / 2
    dens = sub / np.maximum(rmid, 0.025)[None, :]
    flat = np.argsort(-dens.ravel())[:5]
    cells = []
    for f in flat:
        a, b = divmod(int(f), dens.shape[1])
        cells.append(f"(r{(rb[b]+rb[b+1])/2:.3f},z{(zb[zi0+a]+zb[zi0+a+1])/2:.3f},n={int(sub[a,b])},d={dens[a,b]:.0f})")
    print(f"z {zlo:+.2f}..: " + " ".join(cells))

print("\n== low-envelope profile: per r bin (0.05), verts with z<0.25 ==")
for a in np.arange(2.2, 3.25, 0.05):
    m = (r >= a) & (r < a + 0.05) & (z < 0.25)
    if m.sum() < 10: continue
    zz = z[m]
    print(f"r {a:.2f}: n_low={int(m.sum()):6d} z_p50={np.percentile(zz,50):+.3f} z_p90={np.percentile(zz,90):+.3f} z_p99={np.percentile(zz,99):+.3f} z_max={zz.max():+.3f}")
print("\n== slab band counts per r bin: n in z[0.08,0.19] (top surface) and z[-0.07,0.03] (underside) ==")
for a in np.arange(2.2, 3.25, 0.05):
    mr_bin = (r >= a) & (r < a + 0.05)
    ntop = int((mr_bin & (z >= 0.08) & (z < 0.19)).sum())
    nund = int((mr_bin & (z >= -0.07) & (z < 0.03)).sum())
    print(f"r {a:.2f}: n_topband={ntop:6d} n_underband={nund:6d}")

print("\n== core inner profile: per r bin (0.025) r 0.15..0.65 ==")
for a in np.arange(0.15, 0.65, 0.025):
    m = (r >= a) & (r < a + 0.025)
    if m.sum() < 10: continue
    zz = z[m]
    print(f"r {a:.3f}: n={int(m.sum()):6d} z_p50={np.percentile(zz,50):+.3f} z_p90={np.percentile(zz,90):+.3f} z_p99={np.percentile(zz,99):+.3f} z_max={zz.max():+.3f} n_z>0.8={int((zz>0.8).sum())}")

print("\n== core top band counts per r bin: n in z[0.82,0.93] ==")
for a in np.arange(0.15, 1.1, 0.05):
    m = (r >= a) & (r < a + 0.05)
    ntop = int((m & (z >= 0.82) & (z < 0.93)).sum())
    print(f"r {a:.2f}: n_topband={ntop:6d} n_all={int(m.sum())}")
print("EXPLORE_DONE", flush=True)

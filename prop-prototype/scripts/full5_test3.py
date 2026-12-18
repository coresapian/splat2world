"""Test3: (A) 0.025-bin band clustering (peak-only) on k=25 midpoints.
(B) recompute smoothed normals at k=8, examine the 3 missing edges + band pass."""
import json, time
import numpy as np
import scipy.sparse as sp
import scipy.ndimage as ndi
from plyfile import PlyData

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
BASE = "/home/data/nvme1/splat2world-run/prop-prototype"
S_SMOKE = 58858
EXPECTED = {"slab_top": (2.80, 0.134), "slab_under": (2.742, -0.021), "core_inner": (0.497, 0.869)}

def fit(pts_r, pts_z, guard):
    mr_m, mz_m = np.median(pts_r), np.median(pts_z)
    for _ in range(2):
        keep = (np.abs(pts_r - mr_m) <= 0.08) & (np.abs(pts_z - mz_m) <= 0.08)
        if keep.sum() < guard: break
        pts_r, pts_z = pts_r[keep], pts_z[keep]
        mr_m, mz_m = np.median(pts_r), np.median(pts_z)
    res = np.hypot(pts_r - mr_m, pts_z - mz_m)
    return mr_m, mz_m, len(pts_r), float(np.median(res))

def band_pass(mr_s, mz_s, bw, label):
    zb = np.arange(-1.70, 1.401, bw); rb = np.arange(0.0, 3.151, bw)
    H, _, _ = np.histogram2d(mz_s, mr_s, bins=[zb, rb])
    zbin = np.digitize(mz_s, zb) - 1; rbin = np.digitize(mr_s, rb) - 1
    rows_per_band = int(round(0.15 / bw))
    print(f"-- {label}: bins {bw}, S={len(mr_s)}")
    out = []
    for zi0 in range(0, H.shape[0], rows_per_band):
        zi1 = min(H.shape[0], zi0 + rows_per_band)
        zlo, zhi = float(zb[zi0]), float(zb[zi1])
        S_band = int(((mz_s >= zlo) & (mz_s < zhi)).sum())
        if S_band == 0: continue
        ratio_b = S_band / S_SMOKE
        # thresholds scale with bin area: base counts were for 0.05 bins
        area_scale = (bw / 0.05) ** 2
        PEAK_B = max(8, int(round(300 * ratio_b * area_scale)))
        SUP_B = max(50, int(round(800 * ratio_b))); CIRC_B = max(50, int(round(600 * ratio_b)))
        sub = H[zi0:zi1, :]
        peak = sub >= PEAK_B
        lab, ncomp = ndi.label(peak, structure=np.ones((3, 3), int))
        for c in range(1, ncomp + 1):
            cells = lab == c
            sup = int(sub[cells].sum())
            if sup < SUP_B: continue
            czi, cri = np.where(cells)
            cellset = set(zip((czi + zi0).tolist(), cri.tolist()))
            m = np.array([(a, b) in cellset for a, b in zip(zbin, rbin)])
            if m.sum() < SUP_B: continue
            r_m, z_m, npts, rmed = fit(mr_s[m], mz_s[m], CIRC_B)
            acc = bool(npts >= CIRC_B and rmed <= 0.04)
            near = [name for name, (er, ez) in EXPECTED.items() if abs(r_m - er) <= 0.17 and abs(z_m - ez) <= 0.09]
            out.append((r_m, z_m, npts, rmed, acc))
            print(f"   band [{zlo:+.2f},{zhi:+.2f}] sup={sup} fit=({r_m:.4f},{z_m:.4f}) n={npts} res={rmed:.4f} {'ACCEPT' if acc else 'reject'} {'NEAR ' + str(near) if near else ''}")
    return out

# ---------- (A) finer bins on k=25 ----------
d = np.load(f"{BASE}/full5_sharp.npz")
mr_, mz, ang = d["mr"].astype(np.float64), d["mz"].astype(np.float64), d["ang"].astype(np.float64)
sel = ang >= 15
band_pass(mr_[sel], mz[sel], 0.025, "A: k=25, 0.025 bins")

# ---------- (B) k=8 recompute ----------
Vk = np.load(f"{BASE}/full4_toweronly_local.npy")
ply = PlyData.read(f"{BASE}/full4_tower_only.ply")
Fk = np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)
tnv, tnf = len(Vk), len(Fk)
fn = np.cross(Vk[Fk[:, 1]] - Vk[Fk[:, 0]], Vk[Fk[:, 2]] - Vk[Fk[:, 0]])
area2 = np.linalg.norm(fn, axis=1)
fn = fn / np.maximum(area2, 1e-30)[:, None]
vn = np.zeros((tnv, 3)); idxf = Fk.ravel()
for c in range(3):
    vn[:, c] = np.bincount(idxf, weights=np.repeat(fn[:, c] * area2, 3), minlength=tnv)
L = np.linalg.norm(vn, axis=1); L[L == 0] = 1; vn = vn / L[:, None]
edges_all = np.sort(np.stack([Fk[:, [0, 1]], Fk[:, [1, 2]], Fk[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
fid_all = np.repeat(np.arange(tnf, dtype=np.int64), 3)
key = edges_all[:, 0] * tnv + edges_all[:, 1]
o = np.argsort(key, kind="stable"); key = key[o]; EA = edges_all[o]; FID = fid_all[o]
same = key[1:] == key[:-1]; i0 = np.where(same)[0]
EU = EA[np.concatenate([[True], ~same])]
rows = np.concatenate([EU[:, 0], EU[:, 1], np.arange(tnv)])
cols = np.concatenate([EU[:, 1], EU[:, 0], np.arange(tnv)])
A2 = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(tnv, tnv)); A2 = A2.maximum(A2.T)
rs = np.asarray(A2.sum(axis=1)).ravel(); rs[rs == 0] = 1; A2 = sp.diags(1.0 / rs) @ A2
for K in (8, 15):
    vs = vn.astype(np.float32)
    for _ in range(K):
        vs = A2 @ vs
        n = np.linalg.norm(vs, axis=1); n[n == 0] = 1; vs = vs / n[:, None]
    vs = vs.astype(np.float64)
    fs = vs[Fk[:, 0]] + vs[Fk[:, 1]] + vs[Fk[:, 2]]
    n = np.linalg.norm(fs, axis=1); n[n == 0] = 1; fs = fs / n[:, None]
    f1, f2 = FID[i0], FID[i0 + 1]
    angK = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fs[f1], fs[f2]), -1, 1)))
    EI = EA[i0]
    mid = (Vk[EI[:, 0]] + Vk[EI[:, 1]]) / 2.0
    mrK = np.hypot(mid[:, 0], mid[:, 1]); mzK = mid[:, 2]
    # threshold selection by the <=400k rule, as the harness does
    thr = 30.0
    for t in (15, 20, 25, 30):
        if int((angK >= t).sum()) <= 400000: thr = float(t); break
    selK = angK >= thr
    log(f"k={K}: thr={thr} S={int(selK.sum())}")
    for name, (er, ez) in EXPECTED.items():
        m = (np.abs(mrK[selK] - er) <= 0.10) & (np.abs(mzK[selK] - ez) <= 0.10)
        mm = (np.abs(mrK[selK] - er) <= 0.05) & (np.abs(mzK[selK] - ez) <= 0.05)
        print(f"   {name}: window+-0.10 n={int(m.sum())} window+-0.05 n={int(mm.sum())}")
    np.savez_compressed(f"{BASE}/full5_sharp_k{K}.npz", mr=mrK.astype(np.float32), mz=mzK.astype(np.float32), ang=angK.astype(np.float32))
    band_pass(mrK[selK], mzK[selK], 0.05, f"B: k={K}, 0.05 bins, thr={thr}")
print("TEST3_DONE")

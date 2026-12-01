"""Variant tests on saved sharp midpoints (full5_sharp.npz):
E2 = band clustering with PEAK-CELL-ONLY circle fitting.
Plus scatter structure near the 3 missing expected edges."""
import numpy as np
import scipy.ndimage as ndi

BASE = "/home/data/nvme1/splat2world-run/prop-prototype"
d = np.load(f"{BASE}/full5_sharp.npz")
mr_, mz, ang = d["mr"].astype(np.float64), d["mz"].astype(np.float64), d["ang"].astype(np.float64)
sel = ang >= 15
mr_s, mz_s = mr_[sel], mz[sel]
S_SMOKE = 58858
zb = np.arange(-1.70, 1.401, 0.05); rb = np.arange(0.0, 3.151, 0.05)
H, _, _ = np.histogram2d(mz_s, mr_s, bins=[zb, rb])
zbin = np.digitize(mz_s, zb) - 1; rbin = np.digitize(mr_s, rb) - 1

def fit(pts_r, pts_z, guard):
    mr_m, mz_m = np.median(pts_r), np.median(pts_z)
    for _ in range(2):
        keep = (np.abs(pts_r - mr_m) <= 0.08) & (np.abs(pts_z - mz_m) <= 0.08)
        if keep.sum() < guard: break
        pts_r, pts_z = pts_r[keep], pts_z[keep]
        mr_m, mz_m = np.median(pts_r), np.median(pts_z)
    res = np.hypot(pts_r - mr_m, pts_z - mz_m)
    return mr_m, mz_m, len(pts_r), np.median(res)

print("== E2: band clustering, peak-cell-only fit ==")
for zi0 in range(0, H.shape[0], 3):
    zi1 = min(H.shape[0], zi0 + 3)
    zlo, zhi = float(zb[zi0]), float(zb[zi1])
    S_band = int(((mz_s >= zlo) & (mz_s < zhi)).sum())
    if S_band == 0: continue
    ratio_b = S_band / S_SMOKE
    PEAK_B = max(20, int(round(300 * ratio_b))); SUP_B = max(50, int(round(800 * ratio_b))); CIRC_B = max(50, int(round(600 * ratio_b)))
    sub = H[zi0:zi1, :]
    peak = sub >= PEAK_B
    lab, ncomp = ndi.label(peak, structure=np.ones((3, 3), int))
    for c in range(1, ncomp + 1):
        cells = lab == c
        sup = int(sub[cells].sum())
        if sup < SUP_B: continue
        czi, cri = np.where(cells)
        # peak-cell-only points: midpoint's own cell belongs to this component
        cellset = set(zip((czi + zi0).tolist(), cri.tolist()))
        m = np.array([(a, b) in cellset for a, b in zip(zbin, rbin)])
        if m.sum() < SUP_B: continue
        r_m, z_m, npts, rmed = fit(mr_s[m], mz_s[m], CIRC_B)
        acc = bool(npts >= CIRC_B and rmed <= 0.04)
        print(f"band [{zlo:+.2f},{zhi:+.2f}] comp{c} sup={sup} fit=({r_m:.4f},{z_m:.4f}) n={npts} res={rmed:.4f} {'ACCEPT' if acc else 'reject'}")

print("\n== scatter near expected edges (sharp midpoints, box +-0.15) ==")
for name, (er, ez) in {"slab_top": (2.80, 0.134), "slab_under": (2.742, -0.021), "core_inner": (0.497, 0.869)}.items():
    m = (np.abs(mr_s - er) <= 0.15) & (np.abs(mz_s - ez) <= 0.15)
    pr, pz = mr_s[m], mz_s[m]
    print(f"{name}: n={m.sum()} r med={np.median(pr):.3f} mad={np.median(np.abs(pr-np.median(pr))):.3f} | z med={np.median(pz):.3f} mad={np.median(np.abs(pz-np.median(pz))):.3f} | corr(r,z)={np.corrcoef(pr, pz)[0,1]:.2f}")
    # 0.05 cell counts in the box
    Hb, _, _ = np.histogram2d(pz, pr, bins=[np.arange(ez-0.15, ez+0.151, 0.05), np.arange(er-0.15, er+0.151, 0.05)])
    print("  cells (rows z desc):")
    for i in range(Hb.shape[0]-1, -1, -1):
        print("   ", " ".join(f"{int(v):4d}" for v in Hb[i]))

print("\n== slab top: r-histogram of sharp midpoints in z [0.09,0.18] ==")
m = (mz_s >= 0.09) & (mz_s < 0.18)
hist, edges = np.histogram(mr_s[m], bins=np.arange(2.2, 3.21, 0.05))
for h, e in zip(hist, edges): print(f"  r {e:.2f}: {int(h)}")
print("\n== core top: r-histogram of sharp midpoints in z [0.82,0.93] ==")
m = (mz_s >= 0.82) & (mz_s < 0.93)
hist, edges = np.histogram(mr_s[m], bins=np.arange(0.1, 1.11, 0.05))
for h, e in zip(hist, edges): print(f"  r {e:.2f}: {int(h)}")
print("TEST2_DONE")

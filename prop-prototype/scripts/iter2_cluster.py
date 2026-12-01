import numpy as np, time, json, os
import scipy.ndimage as ndi
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

BASE = "/home/data/nvme1/splat2world-run/prop-prototype/iter2"
Vl = np.load(os.path.join(BASE, "iter2_verts_local.npy")).astype(np.float64)
EI = np.load(os.path.join(BASE, "iter2_interior_edges.npy"))
ang = np.load(os.path.join(BASE, "iter2_edge_angles_smooth.npy"))
stats = json.load(open(os.path.join(BASE, "iter2_feature_stats.json")))

# threshold rule: smallest of (15,20,25,30) whose sharp-edge count is <= 400k; else 30.
thr = 30.0
for t in (15, 20, 25, 30):
    if stats[f"n_smoothed_angle_ge_{t}"] <= 400000:
        thr = float(t); break
sel = ang >= thr
log(f"chosen smoothed-angle threshold: {thr} deg, sharp interior edges: {int(sel.sum())} of {len(ang)} ({100*sel.mean():.2f}%)")
E = EI[sel]
mid = (Vl[E[:, 0]] + Vl[E[:, 1]]) / 2.0
r = np.hypot(mid[:, 0], mid[:, 1]); z = mid[:, 2]
log("sharp midpoints:", len(mid), "r range", r.min().round(3), r.max().round(3), "z range", z.min().round(3), z.max().round(3))

# ---- cluster in (z, r) histogram space ----
zb = np.arange(-1.70, 1.401, 0.05); rb = np.arange(0.0, 3.151, 0.05)
H, _, _ = np.histogram2d(z, r, bins=[zb, rb])
peak = H >= 300
lab, ncomp = ndi.label(peak, structure=np.ones((3, 3), int))
log("peak-bin components:", ncomp)
circles = []
used = np.zeros(len(mid), dtype=bool)
for c in range(1, ncomp + 1):
    cells = lab == c
    if H[cells].sum() < 800: continue
    zi, ri = np.where(cells)
    m = (np.digitize(z, zb) - 1 >= zi.min()) & (np.digitize(z, zb) - 1 <= zi.max()) & \
        (np.digitize(r, rb) - 1 >= ri.min()) & (np.digitize(r, rb) - 1 <= ri.max())
    pts_r, pts_z = r[m], z[m]
    if len(pts_r) < 800: continue
    # refine twice around median
    mr, mz = np.median(pts_r), np.median(pts_z)
    for _ in range(2):
        keep = (np.abs(pts_r - mr) <= 0.08) & (np.abs(pts_z - mz) <= 0.08)
        if keep.sum() < 200: break
        pts_r, pts_z = pts_r[keep], pts_z[keep]
        mr, mz = np.median(pts_r), np.median(pts_z)
    res = np.hypot(pts_r - mr, pts_z - mz)
    idxs = np.where(m)[0]
    keepfull = (np.abs(r[idxs] - mr) <= 0.08) & (np.abs(z[idxs] - mz) <= 0.08)
    used[idxs[keepfull]] = True
    circles.append({"radius": float(mr), "height_z": float(mz), "n_points": int(len(pts_r)),
                    "residual_median": float(np.median(res)), "residual_p90": float(np.percentile(res, 90)),
                    "residual_max": float(res.max())})
    log("circle:", circles[-1])
circles.sort(key=lambda c: -c["n_points"])

# ---- vertical line check on leftover sharp points ----
left = mid[~used]
lr = np.hypot(left[:, 0], left[:, 1]); lz = left[:, 2]
theta = np.degrees(np.arctan2(left[:, 1], left[:, 0])) % 360.0
verts_candidates = []
tb = np.arange(0, 361, 5.0); rb2 = np.arange(0, 3.151, 0.05)
H2, _, _ = np.histogram2d(theta, lr, bins=[tb, rb2])
for ti, rj in zip(*np.where(H2 >= 200)):
    m = (np.digitize(theta, tb) - 1 == ti) & (np.digitize(lr, rb2) - 1 == rj)
    if m.sum() < 200: continue
    zspan = float(lz[m].max() - lz[m].min())
    if zspan > 0.6:
        verts_candidates.append({"theta_deg": float(theta[m].mean()), "radius": float(np.median(lr[m])),
                                 "n_points": int(m.sum()), "z_min": float(lz[m].min()), "z_max": float(lz[m].max()),
                                 "z_span": zspan})
verts_candidates.sort(key=lambda c: -c["n_points"])
log("vertical candidates:", verts_candidates[:10])

out = {"threshold_deg": thr, "sharp_edges": int(sel.sum()), "sharp_fraction": float(sel.mean()),
       "circles": circles, "vertical_candidates": verts_candidates,
       "leftover_sharp_points": int((~used).sum())}
with open(os.path.join(BASE, "feature_lines2.json"), 'w') as f:
    json.dump(out, f, indent=2)
np.save(os.path.join(BASE, "sharp2_points_local.npy"), mid.astype(np.float32))
log("wrote feature_lines2.json with", len(circles), "circles")
log("DONE")

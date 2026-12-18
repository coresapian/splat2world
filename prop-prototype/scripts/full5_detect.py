"""Iteration 4 (RESULTS14) detectors for the tower prop test. Target rule (C), amendment D global thresholds, smoothing, circle-fit refine rules and the residual acceptance (median <= 0.04) are IDENTICAL to full4_detect.py; the crop/target are unchanged (full4 crop reused). Two additions, both recorded:

 (E) BAND-NORMALISED CLUSTERING (recorded spec amendment, RESULTS14).
     RESULTS13's diagnosis: under one global bar, the formwork band
     (z 0.30-0.45) holds 10,049 of the target's 21,755 sharp edges and
     its texture sets the effective floor for every other height, so
     present-but-gentler rims in quiet bands never reach the peak bar
     (slab top best cell 106 vs the global peak bar 111; core inner
     rim's whole window holds 57 midpoints). Amendment D's scaling is
     therefore applied one level down: clustering also runs separately
     within each 0.15-tall z-band (3 histogram rows), with the SAME
     formula and floors, but S replaced by the band's own sharp-edge
     count S_band: threshold = max(floor, round(base * S_band /
     S_smoke)), floors peak 20 / support 50 / circle 50. The residual
     acceptance does not scale, here or anywhere. Bookkeeping is
     recorded under BOTH the global (D) and band (E) rules. One
     mechanical consequence: the circle-fit median-trim guard (an
     absolute 200 points in the global pass) is the band's circle
     floor in the band pass, since band clusters are smaller by
     construction.

 (F) PROFILE REPAIRS (harness only). Two extra profile rules, run
     alongside the unmodified iter3 profile and recorded separately:
     (F1) a low-envelope slab rule - the iter3 slab rule counts ALL
     verts per radial bin and saturates at the table edge because
     formwork/pit geometry fills every bin out to the crop edge; F1
     counts only verts in the slab-top band z in [0.08, 0.19] (the
     band the slab's top surface occupies in the target's own z
     histogram) and applies the same 50%-of-interior-median extent
     rule to those counts. (F2) a core-top-band density rule for the
     inner rim: per 0.05 radial bin, the density of verts in the
     core-top band z in [0.82, 0.93] per unit annulus area; the inner
     rim is the first bin, scanning outward, whose density reaches
     50% of the annulus reference density (median over r 0.55-0.70,
     the flat part of the core top), if it then stays above for the
     next two bins.

Original RESULTS13 docstring follows.

Iteration 3 (RESULTS13) detectors for the tower prop test. Identical rules to full3_detect.py (RESULTS12 fixes C and D unchanged); only the input crop changes (scoped3 mesh, voxel decoupled to 0.01495).

Same machinery as full2_detect.py (RESULTS6 spec detectors, unmodified
rules) with exactly two recorded changes, both in the prop harness:

 (C) TARGET RULE (harness only, not a spec change). full/full2 used
     "largest connected component of the crop". This script keeps an
     object's components together: process components in size order;
     keep the largest; keep any further component with >= 500 verts
     whose local-frame bounding box intersects the bounding box of the
     already-kept set expanded by GAP = 0.10 units on every side
     (chaining: the kept set's box grows as components are admitted).
     Rationale: at fine voxels, weakly observed junctions part
     (RESULTS11: the 45,733-vert core cap split at the core neck and
     the largest-component rule discarded it). 0.10 units is ~7 voxels
     at the scoped3 voxel 0.01495 and ~7x the target mean edge length:
     a bridge across a parted neck, far below any feature size.

 (D) CLUSTERING THRESHOLD SCALING (recorded spec amendment, RESULTS12).
     The acceptance counts (300 per peak (z,r) bin, 800 cluster
     support, 600 circle points) were calibrated on the smoke target,
     whose selected-threshold sharp-edge count was S_smoke = 58,858
     (iter2_feature_stats.json, thr 15 deg by the <=400k rule). They
     now scale with the target's own selected-threshold sharp-edge
     count S:  threshold = round(base * S / S_smoke), with floors
     (peak 20, support 50, circle 50) so a tiny target cannot accept
     noise. The residual acceptance (median <= 0.04) is a geometric
     tolerance and does not scale. Cluster bookkeeping is recorded
     under BOTH the old and the amended thresholds.

Usage: full3_detect.py <prefix> <crop_ply>
Writes <prefix>_tower_only.ply, <prefix>_toweronly_local.npy,
<prefix>_profile.json, <prefix>_detect.json in this folder.
"""
import json, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.ndimage as ndi
from plyfile import PlyData

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "full5"
CROP = sys.argv[2] if len(sys.argv) > 2 else "full4_tower_crop.ply"

BASE = "/home/data/nvme1/splat2world-run/prop-prototype"
fr = json.load(open(f"{BASE}/full_local_frame.json"))
E1 = np.array(fr["E1_world"]); E2 = np.array(fr["E2_world"]); U = np.array(fr["U_up_world"]); O = np.array(fr["origin_world_ground_centre"])
R = np.stack([E1, E2, U])

ply = PlyData.read(f"{BASE}/{CROP}")
vd = ply["vertex"].data
Vw = np.stack([vd["x"], vd["y"], vd["z"]], 1).astype(np.float64)
F = np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)
nv, nf = len(Vw), len(F)
log("crop", nv, "verts", nf, "faces")
Vl = (Vw - O) @ R.T

# ---- connected components (face adjacency) ----
rows = np.concatenate([F[:, 0], F[:, 1], F[:, 1], F[:, 2], F[:, 2], F[:, 0]])
cols = np.concatenate([F[:, 1], F[:, 0], F[:, 2], F[:, 1], F[:, 0], F[:, 2]])
A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nv, nv))
ncomp, labels = sp.csgraph.connected_components(A, directed=False)
sizes = np.bincount(labels)
order = np.argsort(-sizes)
log("components:", ncomp, "sizes top8:", sizes[order[:8]].tolist())

# ---- (C) component-keeping target rule ----
SIZE_FLOOR = 500
GAP = 0.10
comp_bbox = {}
for lab in order:
    if sizes[lab] < SIZE_FLOOR and lab != order[0]:
        continue
    pts = Vl[labels == lab]
    comp_bbox[int(lab)] = (pts.min(axis=0), pts.max(axis=0))
kept = [int(order[0])]
kmin, kmax = comp_bbox[int(order[0])]
kept_info = [{"label": int(order[0]), "verts": int(sizes[order[0]]),
              "bbox_min": kmin.round(3).tolist(), "bbox_max": kmax.round(3).tolist(),
              "reason": "largest component"}]
for lab in order[1:]:
    lab = int(lab)
    if lab not in comp_bbox:
        continue
    bmin, bmax = comp_bbox[lab]
    intersects = bool(((bmin <= kmax + GAP) & (bmax >= kmin - GAP)).all())
    if intersects:
        kept.append(lab)
        kept_info.append({"label": lab, "verts": int(sizes[lab]),
                          "bbox_min": bmin.round(3).tolist(), "bbox_max": bmax.round(3).tolist(),
                          "reason": f"bbox intersects kept-set bbox expanded by GAP={GAP}"})
        kmin = np.minimum(kmin, bmin); kmax = np.maximum(kmax, bmax)
log("target rule kept components:", [(k["label"], k["verts"]) for k in kept_info])
tmask = np.isin(labels, kept)
remap = np.full(nv, -1, dtype=np.int64); remap[tmask] = np.arange(tmask.sum())
fm = tmask[F[:, 0]] & tmask[F[:, 1]] & tmask[F[:, 2]]
Fk = remap[F[fm]]; Vk_w = Vw[tmask]; Vk = Vl[tmask]
hdr = (f"ply\nformat binary_little_endian 1.0\ncomment {PREFIX} tower-only target: component-keeping rule (largest + bbox-chained >= {SIZE_FLOOR} verts, GAP {GAP}) on {CROP}\n"
       f"element vertex {len(Vk_w)}\nproperty float x\nproperty float y\nproperty float z\n"
       f"element face {len(Fk)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
with open(f"{BASE}/{PREFIX}_tower_only.ply", "wb") as f:
    f.write(hdr); Vk_w.astype("<f4").tofile(f)
    rec = np.empty((len(Fk), 13), dtype=np.uint8); rec[:, 0] = 3
    rec[:, 1:] = Fk.astype("<i4").view(np.uint8).reshape(len(Fk), 12); rec.tofile(f)
log("target (component-keeping rule):", len(Vk), "verts", len(Fk), "faces")
np.save(f"{BASE}/{PREFIX}_toweronly_local.npy", Vk.astype(np.float64))
r = np.hypot(Vk[:, 0], Vk[:, 1]); z = Vk[:, 2]
tnv, tnf = len(Vk), len(Fk)

# ================= detector (i): smoothed normals =================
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
samp = EU[::37] if len(EU) > 37 else EU
mean_edge = float(np.linalg.norm(Vk[samp[:, 0]] - Vk[samp[:, 1]], axis=1).mean())
k = int(min(25, max(4, round((0.09 / mean_edge) ** 2))))
log(f"unique edges {len(EU)}, interior {len(i0)}, mean edge {mean_edge:.4f}, smoothing k={k}")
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
angr = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fn[f1], fn[f2]), -1, 1)))
det = {"nv": tnv, "nf": tnf, "unique_edges": int(len(EU)), "interior_edges": int(len(i0)),
       "mean_edge": mean_edge, "smooth_k": k,
       "components_in_crop": int(ncomp), "component_sizes_top8": sizes[order[:8]].tolist(),
       "target_rule": {"name": "component-keeping (bbox chaining)",
                       "size_floor_verts": SIZE_FLOOR, "gap_units": GAP,
                       "kept": kept_info,
                       "target_verts": int(tnv), "target_faces": int(tnf)}}
for thr in (10, 15, 20, 25, 30, 35):
    det[f"frac_smoothed_ge_{thr}"] = float((ang >= thr).mean()); det[f"n_smoothed_ge_{thr}"] = int((ang >= thr).sum())
for thr in (20, 35):
    det[f"frac_raw_ge_{thr}"] = float((angr >= thr).mean())
log("angle stats:", json.dumps({k2: det[k2] for k2 in det if k2.startswith(("frac", "n_"))}))
# clustering, iter2_cluster rules with (D) scaled acceptance
thr = 30.0
for t in (15, 20, 25, 30):
    if det[f"n_smoothed_ge_{t}"] <= 400000:
        thr = float(t); break
sel = ang >= thr
EI = EA[i0]
mid = (Vk[EI[sel, 0]] + Vk[EI[sel, 1]]) / 2.0
mr_ = np.hypot(mid[:, 0], mid[:, 1]); mz = mid[:, 2]
zb = np.arange(-1.70, 1.401, 0.05); rb = np.arange(0.0, 3.151, 0.05)
H, _, _ = np.histogram2d(mz, mr_, bins=[zb, rb])

S_SMOKE = 58858  # iter2_feature_stats.json: smoke crop sharp at selected thr 15
S = int(sel.sum())
ratio = S / S_SMOKE
def scaled(base, floor):
    return max(floor, int(round(base * ratio)))
PEAK_OLD, SUP_OLD, CIRC_OLD = 300, 800, 600
PEAK_NEW, SUP_NEW, CIRC_NEW = scaled(300, 20), scaled(800, 50), scaled(600, 50)
det["threshold_amendment"] = {
    "formula": "threshold = max(floor, round(base * S_target / S_smoke))",
    "S_smoke": S_SMOKE, "S_target": S, "ratio": ratio,
    "peak_bin": {"old": PEAK_OLD, "new": PEAK_NEW, "floor": 20},
    "cluster_support": {"old": SUP_OLD, "new": SUP_NEW, "floor": 50},
    "circle_points": {"old": CIRC_OLD, "new": CIRC_NEW, "floor": 50},
    "residual_median_max": 0.04}

def cluster_bookkeeping(peak_min, sup_min):
    peak = H >= peak_min
    lab, ncomp2 = ndi.label(peak, structure=np.ones((3, 3), int))
    comps = []
    for c in range(1, ncomp2 + 1):
        cells = lab == c
        sup = int(H[cells].sum())
        if sup < sup_min: continue
        zi, ri = np.where(cells)
        comps.append({"component": int(c), "support": sup,
                      "r_range": [round(float(rb[ri.min()]), 3), round(float(rb[ri.max() + 1]), 3)],
                      "z_range": [round(float(zb[zi.min()]), 3), round(float(zb[zi.max() + 1]), 3)],
                      "peak_bin_count": int(H[cells].max())})
    return {"peak_bins": int(peak.sum()), "peak_components": int(ncomp2), "accepted": comps}

book_old = cluster_bookkeeping(PEAK_OLD, SUP_OLD)
book_new = cluster_bookkeeping(PEAK_NEW, SUP_NEW)
det["clustering_old_thresholds"] = book_old
det["clustering_amended_thresholds"] = book_new
log("clustering OLD (300/800):", json.dumps(book_old))
log("clustering AMENDED:", json.dumps(book_new))

# circle fitting for amended-accepted clusters (iter2_cluster refine rules)
zbin = np.digitize(mz, zb) - 1; rbin = np.digitize(mr_, rb) - 1
peak_new_mask = H >= PEAK_NEW
lab_new, _ = ndi.label(peak_new_mask, structure=np.ones((3, 3), int))
circles = []
for comp in book_new["accepted"]:
    cells = lab_new == comp["component"]
    zi, ri = np.where(cells)
    m = (zbin >= zi.min()) & (zbin <= zi.max()) & (rbin >= ri.min()) & (rbin <= ri.max())
    pts_r, pts_z = mr_[m], mz[m]
    if len(pts_r) < SUP_NEW: continue
    mr_m, mz_m = np.median(pts_r), np.median(pts_z)
    for _ in range(2):
        keep = (np.abs(pts_r - mr_m) <= 0.08) & (np.abs(pts_z - mz_m) <= 0.08)
        if keep.sum() < 200: break
        pts_r, pts_z = pts_r[keep], pts_z[keep]
        mr_m, mz_m = np.median(pts_r), np.median(pts_z)
    res = np.hypot(pts_r - mr_m, pts_z - mz_m)
    entry = {"radius": round(float(mr_m), 4), "height_z": round(float(mz_m), 4),
             "n_points": int(len(pts_r)), "residual_median": round(float(np.median(res)), 4),
             "residual_p90": round(float(np.percentile(res, 90)), 4),
             "cluster_support": comp["support"], "cluster_peak_bin": comp["peak_bin_count"],
             "accepted": bool(len(pts_r) >= CIRC_NEW and np.median(res) <= 0.04)}
    circles.append(entry)
    log("circle candidate:", entry)
circles.sort(key=lambda c: -c["n_points"])
det.update({"cluster_threshold_deg": thr, "sharp_edges": S,
            "circles_fitted": circles,
            "sharp_midpoints_top_cells": []})
if len(mid):
    idx = np.digitize(mz, zb) - 1; idr = np.digitize(mr_, rb) - 1
    cells_count = {}
    for a, b in zip(idx, idr):
        if 0 <= a < len(zb) - 1 and 0 <= b < len(rb) - 1:
            cells_count[(a, b)] = cells_count.get((a, b), 0) + 1
    top = sorted(cells_count.items(), key=lambda kv: -kv[1])[:10]
    det["sharp_midpoints_top_cells"] = [{"r_mid": round(float((rb[b] + rb[b + 1]) / 2), 3),
                                         "z_mid": round(float((zb[a] + zb[a + 1]) / 2), 3),
                                         "n": int(n)} for (a, b), n in top]
log("top sharp cells:", det["sharp_midpoints_top_cells"])

# ================= amendment E: band-normalised clustering =================
BAND_H = 0.15
band_rows = 3  # histogram rows per band (row height 0.05)
band_book = []
band_circles = []
for zi0 in range(0, H.shape[0], band_rows):
    zi1 = min(H.shape[0], zi0 + band_rows)
    zlo = float(zb[zi0]); zhi = float(zb[zi1])
    in_band = (mz >= zlo) & (mz < zhi)
    S_band = int(in_band.sum())
    if S_band == 0:
        continue
    ratio_b = S_band / S_SMOKE
    def scaled_b(base, floor):
        return max(floor, int(round(base * ratio_b)))
    PEAK_B, SUP_B, CIRC_B = scaled_b(300, 20), scaled_b(800, 50), scaled_b(600, 50)
    sub = H[zi0:zi1, :]
    peak_b = sub >= PEAK_B
    lab_b, ncomp_b = ndi.label(peak_b, structure=np.ones((3, 3), int))
    accepted_b = []
    for c in range(1, ncomp_b + 1):
        cells = lab_b == c
        sup = int(sub[cells].sum())
        if sup < SUP_B: continue
        czi, cri = np.where(cells)
        accepted_b.append({"component": int(c), "support": sup,
                           "r_range": [round(float(rb[cri.min()]), 3), round(float(rb[cri.max() + 1]), 3)],
                           "z_range": [round(float(zb[zi0 + czi.min()]), 3), round(float(zb[zi0 + czi.max() + 1]), 3)],
                           "peak_bin_count": int(sub[cells].max())})
        # circle fit, same refine rules as the global pass
        m = in_band & (zbin >= zi0 + czi.min()) & (zbin <= zi0 + czi.max()) & (rbin >= cri.min()) & (rbin <= cri.max())
        pts_r, pts_z = mr_[m], mz[m]
        if len(pts_r) < SUP_B: continue
        mr_m, mz_m = np.median(pts_r), np.median(pts_z)
        for _ in range(2):
            keep = (np.abs(pts_r - mr_m) <= 0.08) & (np.abs(pts_z - mz_m) <= 0.08)
            if keep.sum() < 50: break
            pts_r, pts_z = pts_r[keep], pts_z[keep]
            mr_m, mz_m = np.median(pts_r), np.median(pts_z)
        res = np.hypot(pts_r - mr_m, pts_z - mz_m)
        entry = {"radius": round(float(mr_m), 4), "height_z": round(float(mz_m), 4),
                 "n_points": int(len(pts_r)), "residual_median": round(float(np.median(res)), 4),
                 "residual_p90": round(float(np.percentile(res, 90)), 4),
                 "cluster_support": sup, "cluster_peak_bin": int(sub[cells].max()),
                 "band_z": [zlo, zhi],
                 "accepted": bool(len(pts_r) >= CIRC_B and np.median(res) <= 0.04)}
        band_circles.append(entry)
        log("band circle candidate:", entry)
    band_book.append({"z_band": [zlo, zhi], "S_band": S_band,
                      "peak_bin": PEAK_B, "cluster_support": SUP_B, "circle_points": CIRC_B,
                      "peak_bins": int(peak_b.sum()), "peak_components": int(ncomp_b),
                      "accepted_clusters": accepted_b})
band_circles.sort(key=lambda c: -c["n_points"])
det["band_amendment"] = {
    "formula": "per 0.15 z-band: threshold = max(floor, round(base * S_band / S_smoke)), floors peak 20 / support 50 / circle 50; residual acceptance 0.04 unchanged",
    "S_smoke": S_SMOKE, "bands": band_book}
det["circles_fitted_band"] = band_circles
log("band clustering bands:", len(band_book), "band circles:", len(band_circles),
    "accepted:", sum(1 for c in band_circles if c["accepted"]))

# ================= detector (ii): radial profile (unmodified) =================
BW = 0.025
def radial_table(r_lo, r_hi):
    edges = np.arange(r_lo, r_hi + 1e-9, BW)
    rows_out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        nn = int(m.sum())
        rows_out.append({"r_mid": round((a + b) / 2, 3), "n": nn,
                         "z_max": round(float(z[m].max()), 3) if nn else None,
                         "z_p99": round(float(np.percentile(z[m], 99)), 3) if nn else None})
    return rows_out
prof = {"n_verts": tnv}
m = (r >= 1.0) & (r <= 2.5) & (z >= -0.1) & (z <= 0.6)
hist, ze = np.histogram(z[m], bins=np.arange(-0.1, 0.601, 0.02))
pk = int(np.argmax(hist)); slab_plateau = float((ze[pk] + ze[pk + 1]) / 2)
prof["slab_plateau_z_mode"] = slab_plateau; prof["slab_plateau_hist_peak_count"] = int(hist[pk])
tab = radial_table(2.30, 3.05)
band_lo, band_hi = slab_plateau - 0.06, slab_plateau + 0.06
for row in tab:
    a = row["r_mid"] - BW / 2
    row["n_topband"] = int(((r >= a) & (r < a + BW) & (z >= band_lo) & (z <= band_hi)).sum())
prof["slab_radial_table_r2.30_3.05"] = tab
n_med = float(np.median([row["n"] for row in tab if 2.40 <= row["r_mid"] <= 2.60]))
full = [row for row in tab if row["n"] >= 0.5 * n_med]
z99p = [row["z_p99"] for row in tab if 2.40 <= row["r_mid"] <= 2.75 and row["z_p99"] is not None]
prof["slab_rim_refined"] = {"radius": round(full[-1]["r_mid"] + BW / 2, 3) if full else None,
                            "z": round(float(np.median(z99p)), 3) if z99p else None,
                            "interior_median_n": n_med,
                            "rule": "iter3 refined: outer edge of last bin with n >= 50% interior median; z = median z_p99 r 2.40-2.75"}
m2 = (r >= 0.45) & (r <= 0.90) & (z >= 0.5) & (z <= 1.4)
hist2, ze2 = np.histogram(z[m2], bins=np.arange(0.5, 1.401, 0.02))
pk2 = int(np.argmax(hist2)); core_plateau = float((ze2[pk2] + ze2[pk2 + 1]) / 2)
prof["core_top_z_mode_r045_090"] = core_plateau; prof["core_top_hist_peak_count"] = int(hist2[pk2])
tab2 = radial_table(0.45, 1.30)
prof["core_radial_table_r0.45_1.30"] = tab2
inside = [row for row in tab2 if row["z_p99"] is not None and row["z_p99"] >= 0.5]
core_rim = None
if inside:
    last_in = inside[-1]
    fo = next((row for row in tab2 if row["r_mid"] > last_in["r_mid"] and (row["z_p99"] or 0) < 0.5), None)
    if fo:
        core_rim = {"radius": round((last_in["r_mid"] + fo["r_mid"]) / 2, 3), "z": last_in["z_p99"],
                    "last_inside_bin": last_in, "first_outside_bin": fo,
                    "rule": "iter3 refined: midpoint of z_p99 cliff across 0.5"}
prof["core_rim_refined"] = core_rim
mh = z > 0.95
prof["points_above_z0.95"] = {"n": int(mh.sum()),
                              "r_max": round(float(r[mh].max()), 3) if mh.sum() else None,
                              "z_max": round(float(z[mh].max()), 3) if mh.sum() else None}
log("slab rim refined:", prof["slab_rim_refined"])
log("core rim refined:", core_rim)

# ---- (F1) low-envelope slab rule: extent of the slab-top z band ----
FBW = 0.05
f1_rows = []
for a in np.arange(2.20, 3.30, FBW):
    mbin = (r >= a) & (r < a + FBW)
    f1_rows.append({"r_mid": round(a + FBW / 2, 3),
                    "n_slabtop_band": int((mbin & (z >= 0.08) & (z < 0.19)).sum()),
                    "n_low_envelope": int((mbin & (z < 0.25)).sum())})
n_med_f1 = float(np.median([row["n_slabtop_band"] for row in f1_rows if 2.40 <= row["r_mid"] <= 2.60]))
full_f1 = [row for row in f1_rows if row["n_slabtop_band"] >= 0.5 * n_med_f1]
prof["slab_rim_band_extent_F1"] = {
    "radius": round(full_f1[-1]["r_mid"] + FBW / 2, 3) if full_f1 else None,
    "interior_median_n_slabtop_band": n_med_f1,
    "table": f1_rows,
    "rule": "RESULTS14 F1: outer edge of last 0.05 bin whose slab-top band (z 0.08-0.19) count >= 50% of the r 2.40-2.60 interior median"}
log("slab rim F1:", prof["slab_rim_band_extent_F1"]["radius"], "interior median", n_med_f1)

# ---- (F2) core-top-band density rule for the inner rim ----
f2_rows = []
for a in np.arange(0.15, 1.10, FBW):
    mbin = (r >= a) & (r < a + FBW)
    area = np.pi * ((a + FBW) ** 2 - a ** 2)
    n_top = int((mbin & (z >= 0.82) & (z < 0.93)).sum())
    f2_rows.append({"r_mid": round(a + FBW / 2, 3), "n_coretop_band": n_top,
                    "density_per_unit_area": round(n_top / area, 1)})
ref_d = float(np.median([row["density_per_unit_area"] for row in f2_rows if 0.55 <= row["r_mid"] <= 0.70]))
inner_f2 = None
for i, row in enumerate(f2_rows):
    if row["density_per_unit_area"] >= 0.5 * ref_d and all(
            f2_rows[j]["density_per_unit_area"] >= 0.5 * ref_d for j in range(i, min(i + 3, len(f2_rows)))):
        inner_f2 = {"radius": round(row["r_mid"] - FBW / 2, 3), "density": row["density_per_unit_area"],
                    "reference_density": ref_d}
        break
prof["core_inner_rim_density_F2"] = {
    "inner_rim": inner_f2, "reference_density_r0.55_0.70": ref_d, "table": f2_rows,
    "rule": "RESULTS14 F2: first 0.05 bin (scanning outward) whose core-top band (z 0.82-0.93) density per unit annulus area >= 50% of the r 0.55-0.70 median density, sustained for 3 bins"}
log("core inner F2:", inner_f2, "reference density", ref_d)
log("slab plateau z-mode:", slab_plateau, "peak count", int(hist[pk]), "| core z-mode:", core_plateau, "peak", int(hist2[pk2]))

json.dump(prof, open(f"{BASE}/{PREFIX}_profile.json", "w"), indent=2)
json.dump(det, open(f"{BASE}/{PREFIX}_detect.json", "w"), indent=2)
print("DONE", flush=True)

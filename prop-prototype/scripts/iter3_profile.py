"""Iteration 3, step 1: derive the two missing rims (slab top rim, core top rim)
from the radial height profile of the tower-only mesh, in the prop-local frame.
Also scans the (r, z) density histogram for other rim candidates both previous
detectors missed. Real data only: tower_only2.ply (world frame copy of iter2's
tower_only.ply), transformed with iteration 1/2's exact local frame.
Outputs: iter3_profile.json + saves local-frame verts for the sharpness script.
"""
import numpy as np, json, os, time
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

BASE = os.path.expanduser("~/workspace/splat2world-prop-prototype")
PATH = os.path.join(BASE, "tower_only2.ply")

# ---- read binary PLY (verts only needed) ----
with open(PATH, "rb") as f:
    hh = b""
    while b"end_header" not in hh:
        hh += f.readline()
    hoff = f.tell()
nv = nf = None
for line in hh.decode("ascii", "ignore").splitlines():
    if line.startswith("element vertex"): nv = int(line.split()[-1])
    if line.startswith("element face"): nf = int(line.split()[-1])
log("tower_only verts", nv, "faces", nf)
Vw = np.asarray(np.memmap(PATH, dtype="<f4", mode="r", offset=hoff, shape=(nv, 3))).astype(np.float64)

# ---- world -> prop-local, iteration 1/2 frame (identical constants) ----
E1 = np.array([0.9999, 0.0091, 0.0135]); E2 = np.array([0.0, -0.8312, 0.5560]); U = np.array([0.0163, -0.5559, -0.8311])
E1 /= np.linalg.norm(E1); E2 /= np.linalg.norm(E2); U /= np.linalg.norm(U)
CU, CV, OFF = 0.04, 1.32, 2.6369
Cw = CU * E1 + CV * E2 - OFF * U
R = np.stack([E1, E2, U])              # rows: local = R @ (world - Cw)
Vl = (Vw - Cw) @ R.T
np.save(os.path.join(BASE, "iter3_toweronly_local.npy"), Vl.astype(np.float32))
r = np.hypot(Vl[:, 0], Vl[:, 1]); z = Vl[:, 2]
log("local frame: r range", float(r.min()), float(r.max()), "z range", float(z.min()), float(z.max()))

out = {"frame": "prop-local (iter1/2 constants)", "n_verts": int(nv)}

# ---- radial profile, bin width 0.025 ----
BW = 0.025
def radial_table(r_lo, r_hi):
    edges = np.arange(r_lo, r_hi + 1e-9, BW)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        n = int(m.sum())
        if n == 0:
            rows.append({"r_mid": round((a + b) / 2, 3), "n": 0, "z_max": None, "z_p99": None, "z_p999": None})
        else:
            zz = z[m]
            rows.append({"r_mid": round((a + b) / 2, 3), "n": n,
                         "z_max": round(float(zz.max()), 3),
                         "z_p99": round(float(np.percentile(zz, 99)), 3),
                         "z_p999": round(float(np.percentile(zz, 99.9)), 3)})
    return rows

# ---- slab top plateau height: z-mode of points at r in [1.0, 2.5], z in [-0.1, 0.6] ----
m = (r >= 1.0) & (r <= 2.5) & (z >= -0.1) & (z <= 0.6)
hist, ze = np.histogram(z[m], bins=np.arange(-0.1, 0.601, 0.02))
pk = int(np.argmax(hist)); slab_plateau = float((ze[pk] + ze[pk + 1]) / 2)
log("slab top plateau z-mode:", slab_plateau, "count in peak bin", int(hist[pk]))
out["slab_plateau_z_mode"] = slab_plateau
out["slab_plateau_hist_peak_count"] = int(hist[pk])

# slab table r 2.3..3.05 with top-band counts (band = plateau +/- 0.06)
band_lo, band_hi = slab_plateau - 0.06, slab_plateau + 0.06
tab = radial_table(2.30, 3.05)
for row in tab:
    a = row["r_mid"] - BW / 2
    mm = (r >= a) & (r < a + BW) & (z >= band_lo) & (z <= band_hi)
    row["n_topband"] = int(mm.sum())
out["slab_radial_table_r2.30_3.05"] = tab
for row in tab: log("slab", row)

# Rim rule (slab): interior reference = median n_topband over bins r in [2.40, 2.60].
# Rim radius = centre of the last bin (scanning outward) whose n_topband >= 25% of
# the interior reference; uncertainty = radial span over which n_topband falls
# from >=75% to <=25% of reference.
ref_bins = [row for row in tab if 2.40 <= row["r_mid"] <= 2.60]
ref = float(np.median([row["n_topband"] for row in ref_bins]))
out["slab_topband_interior_ref_median"] = ref
above25 = [row for row in tab if row["n_topband"] >= 0.25 * ref]
slab_rim_r = above25[-1]["r_mid"] if above25 else None
span75 = [row["r_mid"] for row in tab if row["n_topband"] >= 0.75 * ref]
span25 = [row["r_mid"] for row in tab if row["n_topband"] >= 0.25 * ref]
unc = (max(span25) - max(span75)) if span75 and span25 else None
out["slab_rim"] = {"radius": slab_rim_r, "z": slab_plateau, "rule": "last radial bin (0.025 wide) with top-band (plateau +/-0.06) count >= 25% of interior median (r 2.40-2.60)",
                   "uncertainty_radial_span_75_to_25pct": unc}
log("SLAB RIM derived:", out["slab_rim"])

# ---- core: z-mode of points at r in [0.45, 0.90], z in [0.5, 1.4] ----
m2 = (r >= 0.45) & (r <= 0.90) & (z >= 0.5) & (z <= 1.4)
hist2, ze2 = np.histogram(z[m2], bins=np.arange(0.5, 1.401, 0.02))
pk2 = int(np.argmax(hist2)); core_plateau = float((ze2[pk2] + ze2[pk2 + 1]) / 2)
log("core top z-mode (r 0.45-0.90):", core_plateau, "peak count", int(hist2[pk2]),
    "hist:", [(round(float((ze2[i] + ze2[i + 1]) / 2), 2), int(hist2[i])) for i in range(len(hist2)) if hist2[i] > 200])
out["core_top_z_mode_r045_090"] = core_plateau
out["core_top_hist_nonzero"] = [{"z_mid": round(float((ze2[i] + ze2[i + 1]) / 2), 3), "n": int(hist2[i])} for i in range(len(hist2)) if hist2[i] > 0]

tab2 = radial_table(0.45, 1.30)
blo, bhi = core_plateau - 0.06, core_plateau + 0.06
for row in tab2:
    a = row["r_mid"] - BW / 2
    mm = (r >= a) & (r < a + BW) & (z >= blo) & (z <= bhi)
    row["n_topband"] = int(mm.sum())
out["core_radial_table_r0.45_1.30"] = tab2
for row in tab2: log("core", row)
ref2_bins = [row for row in tab2 if 0.55 <= row["r_mid"] <= 0.75]
ref2 = float(np.median([row["n_topband"] for row in ref2_bins])) if ref2_bins else 0.0
out["core_topband_interior_ref_median"] = ref2
above25_2 = [row for row in tab2 if row["n_topband"] >= 0.25 * ref2] if ref2 > 0 else []
core_rim_r = above25_2[-1]["r_mid"] if above25_2 else None
span75_2 = [row["r_mid"] for row in tab2 if row["n_topband"] >= 0.75 * ref2] if ref2 > 0 else []
unc2 = (above25_2[-1]["r_mid"] - max(span75_2)) if span75_2 and above25_2 else None
out["core_rim"] = {"radius": core_rim_r, "z": core_plateau, "rule": "last radial bin with top-band (core plateau +/-0.06) count >= 25% of interior median (r 0.55-0.75)",
                   "uncertainty_radial_span_75_to_25pct": unc2}
log("CORE RIM derived:", out["core_rim"])

# ---- other-rim scan: (r, z) 2D density histogram, bin 0.03 (iter2 cluster machinery) ----
H, re_, ze_ = np.histogram2d(r, z, bins=[np.arange(0, 3.201, 0.03), np.arange(-1.0, 1.601, 0.03)])
known = [(c["radius"], c["height_z"]) for c in json.load(open(os.path.join(BASE, "feature_lines2.json")))["circles_b_fine_bins"]]
if out["slab_rim"]["radius"]: known.append((out["slab_rim"]["radius"], out["slab_rim"]["z"]))
if out["core_rim"]["radius"]: known.append((out["core_rim"]["radius"], out["core_rim"]["z"]))
cands = []
Hc = H.copy()
for i in range(1, H.shape[0] - 1):
    for j in range(1, H.shape[1] - 1):
        v = H[i, j]
        if v >= 3000 and v >= H[i-1:i+2, j-1:j+2].max() - 0 and v == H[i-1:i+2, j-1:j+2].max():
            rc, zc = (re_[i] + re_[i+1]) / 2, (ze_[j] + ze_[j+1]) / 2
            dk = min(np.hypot(rc - kr, zc - kz) for kr, kz in known)
            if dk > 0.12:
                # support = 3x3 block sum
                cands.append({"radius": round(float(rc), 3), "z": round(float(zc), 3),
                              "cell_count": int(v), "block3x3_count": int(H[i-1:i+2, j-1:j+2].sum()),
                              "dist_to_nearest_known_line": round(float(dk), 3)})
cands.sort(key=lambda c: -c["block3x3_count"])
out["other_rim_candidates_cell>=3000"] = cands
log("other-rim candidates:", cands)

# ---- refined derivations (v2 rules, written after inspecting the v1 tables) ----
# SLAB: v1's z-mode (-0.01) is the dense rim-side band, not the top surface.
# Top surface height = z_p99(r), flat 0.127-0.136 over r 2.31-2.79.
# Rim radius = total-density collapse: interior median n (r 2.40-2.60) ~30k;
# bin 2.787 still 27,175, bin 2.812 drops to 6,365 (21%), bin 2.837 to 698.
tab_s = out["slab_radial_table_r2.30_3.05"]
n_med = float(np.median([row["n"] for row in tab_s if 2.40 <= row["r_mid"] <= 2.60]))
full = [row for row in tab_s if row["n"] >= 0.5 * n_med]
slab_r2 = full[-1]["r_mid"] + BW / 2  # outer edge of last full-density bin
z99_plateau = [row["z_p99"] for row in tab_s if 2.40 <= row["r_mid"] <= 2.75 and row["z_p99"] is not None]
slab_z2 = float(np.median(z99_plateau))
out["slab_rim_refined"] = {
    "radius": round(slab_r2, 3), "z": round(slab_z2, 3),
    "rule": "radius: outer edge of last radial bin whose total vertex count >= 50% of interior median count (r 2.40-2.60); z: median of z_p99 over r 2.40-2.75 (top-surface height; z_max plateau ~0.15)",
    "uncertainty_radius": 0.03, "uncertainty_z": round(float(np.std(z99_plateau)) + 0.01, 3),
    "interior_median_n": n_med}
log("SLAB RIM refined:", out["slab_rim_refined"])

# CORE: no flat plateau - z_p99(r) slopes 0.90 (r 0.46) -> 0.77 (r 0.94), then a
# cliff: bin 0.963 has z_p99 0.095 (bin dominated by slab-level points),
# bin 0.988 z_p99 0.097. Rim = midpoint of the cliff, z = z_p99 just inside.
tab_c = out["core_radial_table_r0.45_1.30"]
inside = [row for row in tab_c if row["z_p99"] is not None and row["z_p99"] >= 0.5]
last_in = inside[-1]
first_out = next(row for row in tab_c if row["r_mid"] > last_in["r_mid"] and (row["z_p99"] or 0) < 0.5)
core_r2 = (last_in["r_mid"] + first_out["r_mid"]) / 2
out["core_rim_refined"] = {
    "radius": round(float(core_r2), 3), "z": round(float(last_in["z_p99"]), 3),
    "rule": "radius: midpoint between last radial bin with z_p99 >= 0.5 (core surface dominates the bin) and first bin below 0.5; z: z_p99 of the last inside bin (the core top surface slopes, 0.90 at r 0.46 to 0.77 at r 0.94, so the rim height is the height at the rim, not a plateau)",
    "uncertainty_radius": 0.025, "uncertainty_z": 0.02,
    "last_inside_bin": last_in, "first_outside_bin": first_out}
log("CORE RIM refined:", out["core_rim_refined"])

# where do the very highest points (z > 0.95) live? (iter1 expected core top H~1.1)
mh = z > 0.95
out["points_above_z0.95"] = {"n": int(mh.sum()),
                             "r_min": round(float(r[mh].min()), 3) if mh.sum() else None,
                             "r_max": round(float(r[mh].max()), 3) if mh.sum() else None,
                             "z_max": round(float(z[mh].max()), 3) if mh.sum() else None}
log("points z>0.95:", out["points_above_z0.95"])

json.dump(out, open(os.path.join(BASE, "iter3_profile.json"), "w"), indent=2)
log("wrote iter3_profile.json DONE")

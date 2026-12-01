"""Iteration 3: quantitative rim sharpness v2 (supersedes the v1 window-slope
measure, which failed for the slab: outside the slab rim the original has
almost no points and the tower-only mask kept only z >= 0.12 there, so an
outside-window z_p99 is meaningless for the slab).

Final measures, all from the radial z_p99(r) curve in 0.025 bins plus raw
point counts, computed identically for original / iter2 fitted / iter3 fitted:

CORE rim (a true cliff in z_p99 for all three surfaces):
  plateau = median z_p99 over r in [0.80, 0.93]; outside = median z_p99 over
  r in [1.01, 1.14]; hi = outside + 0.9*(plateau-outside); lo = outside +
  0.1*(plateau-outside).
  cliff position C = midpoint between last bin >= hi and first bin <= lo.
  transition width W = r(first bin <= lo) - r(last bin >= hi).
  approach error A = mean |z_p99_mesh - z_p99_orig| over bins r in
  [0.80, C_orig_last_hi_bin] (the approach, excluding the cliff itself).

SLAB rim (the original's surface ENDS at the rim, so no cliff exists in the
original; the fitted surfaces are closed blobs whose defect is a rounded,
over-extended shoulder):
  top height error H = median z_p99 over r in [2.70, 2.80] minus original's.
  top-height overshoot mass M = number of vertices with z >= 0.10 (near top
  surface height) at r > 2.83 (beyond the derived rim 2.80 + 0.03), as a
  percentage of all vertices with z >= 0.10. The original's own value is its
  rim-spread baseline.
  shoulder fall radius R_fall = first radial bin (0.025, from r = 2.80) whose
  z_p99 < 0.114 (rim height 0.134 - 0.02), or > 3.00 if never.
"""
import numpy as np, json, os
BASE = os.path.expanduser("~/workspace/splat2world-prop-prototype")
BW = 0.025

def read_ply_verts(path):
    with open(path, "rb") as f:
        hh = b""
        while b"end_header" not in hh:
            hh += f.readline()
        hoff = f.tell()
    nv = None
    for line in hh.decode("ascii", "ignore").splitlines():
        if line.startswith("element vertex"): nv = int(line.split()[-1])
    return np.asarray(np.memmap(path, dtype="<f4", mode="r", offset=hoff, shape=(nv, 3))).astype(np.float64)

def zp99_curve(V):
    r = np.hypot(V[:, 0], V[:, 1]); z = V[:, 2]
    edges = np.arange(0.40, 3.051, BW)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        n = int(m.sum())
        rows.append({"r_mid": round(float((a + b) / 2), 3), "n": n,
                     "z_p99": round(float(np.percentile(z[m], 99)), 3) if n >= 20 else None})
    return rows

def get(rows, rmid):
    for x in rows:
        if abs(x["r_mid"] - rmid) < 1e-6: return x["z_p99"]
    return None

meshes = {
    "original": np.load(os.path.join(BASE, "iter3_toweronly_local.npy")).astype(np.float64),
    "iter2": read_ply_verts(os.path.join(BASE, "prop2_subdivided.ply")),
    "iter3": read_ply_verts(os.path.join(BASE, "prop3_subdivided.ply")),
}
curves = {k: zp99_curve(V) for k, V in meshes.items()}

def core_metrics(rows, orig_rows):
    def med(rows, lo, hi):
        v = [x["z_p99"] for x in rows if lo <= x["r_mid"] <= hi and x["z_p99"] is not None]
        return float(np.median(v))
    plateau, outside = med(rows, 0.80, 0.93), med(rows, 1.01, 1.14)
    drop = plateau - outside
    hi_t, lo_t = outside + 0.9 * drop, outside + 0.1 * drop
    last_hi = max(x["r_mid"] for x in rows if x["z_p99"] is not None and x["z_p99"] >= hi_t and x["r_mid"] < 1.0)
    first_lo = min(x["r_mid"] for x in rows if x["z_p99"] is not None and x["z_p99"] <= lo_t and x["r_mid"] > last_hi)
    return {"plateau_zp99": round(plateau, 3), "outside_zp99": round(outside, 3),
            "cliff_position": round((last_hi + first_lo) / 2, 4),
            "transition_width": round(first_lo - last_hi, 3), "_last_hi": last_hi}

orig_core = core_metrics(curves["original"], curves["original"])
out = {"measure_definitions": "see script docstring"}
for name in meshes:
    cm = core_metrics(curves[name], curves["original"])
    # approach error vs original over r in [0.80, orig last_hi]
    diffs = []
    for x in curves[name]:
        if 0.80 <= x["r_mid"] <= orig_core["_last_hi"] and x["z_p99"] is not None:
            o = get(curves["original"], x["r_mid"])
            if o is not None: diffs.append(abs(x["z_p99"] - o))
    cm["approach_error_mean_abs_zp99"] = round(float(np.mean(diffs)), 4)
    cm["cliff_position_error_vs_original"] = round(cm["cliff_position"] - orig_core["cliff_position"], 4)
    del cm["_last_hi"]
    # slab metrics
    V = meshes[name]; r = np.hypot(V[:, 0], V[:, 1]); z = V[:, 2]
    top = z >= 0.10
    M = 100.0 * float(((r > 2.83) & top).sum()) / max(1, float(top.sum()))
    med_top = float(np.median([x["z_p99"] for x in curves[name] if 2.70 <= x["r_mid"] <= 2.80 and x["z_p99"] is not None]))
    rfall = None
    for x in curves[name]:
        if x["r_mid"] >= 2.80 and x["z_p99"] is not None and x["z_p99"] < 0.114:
            rfall = x["r_mid"]; break
    out[name] = {"core_rim": cm,
                 "slab_rim": {"top_height_median_zp99_r2.70_2.80": round(med_top, 3),
                              "top_height_error_vs_original": None,  # filled below
                              "top_height_overshoot_mass_pct_r>2.83_z>=0.10": round(M, 2),
                              "shoulder_fall_radius": rfall if rfall is not None else ">3.00",
                              "n_top_band_verts": int(top.sum())},
                 "profile_slab_r2.55_3.00": [x for x in curves[name] if 2.55 <= x["r_mid"] <= 3.00],
                 "profile_core_r0.75_1.20": [x for x in curves[name] if 0.75 <= x["r_mid"] <= 1.20]}
    print(name, "core:", cm)
    print(name, "slab:", out[name]["slab_rim"])
for name in out:
    if isinstance(out[name], dict) and "slab_rim" in out[name]:
        out[name]["slab_rim"]["top_height_error_vs_original"] = round(
            out[name]["slab_rim"]["top_height_median_zp99_r2.70_2.80"] - out["original"]["slab_rim"]["top_height_median_zp99_r2.70_2.80"], 3)
json.dump(out, open(os.path.join(BASE, "iter3_sharpness.json"), "w"), indent=2)
print("wrote iter3_sharpness.json")

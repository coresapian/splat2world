"""Iteration 6: rim sharpness for original / iter2 / iter3 / iter4a / iter5 / iter6.
Identical machinery to iter3/iter4 (radial z_p99 in 0.025 bins; core cliff
position / transition width / approach error; slab top-height error,
top-height overshoot mass beyond r 2.83, shoulder fall radius), plus the
explicit slab shoulder-break gate from RESULTS4's spec revision:
a fitted shoulder FAILS if it declines gradually over > 4 bins past the rim
or holds top height (z_p99 >= 0.114) for > 4 bins past the rim; it PASSES
only if z_p99 falls below 0.114 within <= 4 bins past r 2.80 and stays below.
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
    "iter4a": read_ply_verts(os.path.join(BASE, "prop4a_subdivided.ply")),
    "iter5": read_ply_verts(os.path.join(BASE, "prop5_subdivided.ply")),
    "iter6": read_ply_verts(os.path.join(BASE, "prop6_subdivided.ply")),
}
curves = {k: zp99_curve(V) for k, V in meshes.items()}

def core_metrics(rows):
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

orig_core = core_metrics(curves["original"])
out = {"measure_definitions": "see iter3_sharpness.py docstring; identical machinery, six surfaces; shoulder_break gate per RESULTS4 spec revision (recorded as evidence; operative slab gate from RESULTS5 is overshoot mass <= 2x original baseline)"}
for name in meshes:
    cm = core_metrics(curves[name])
    diffs = []
    for x in curves[name]:
        if 0.80 <= x["r_mid"] <= orig_core["_last_hi"] and x["z_p99"] is not None:
            o = get(curves["original"], x["r_mid"])
            if o is not None: diffs.append(abs(x["z_p99"] - o))
    cm["approach_error_mean_abs_zp99"] = round(float(np.mean(diffs)), 4)
    cm["cliff_position_error_vs_original"] = round(cm["cliff_position"] - orig_core["cliff_position"], 4)
    del cm["_last_hi"]
    V = meshes[name]; r = np.hypot(V[:, 0], V[:, 1]); z = V[:, 2]
    top = z >= 0.10
    M = 100.0 * float(((r > 2.83) & top).sum()) / max(1, float(top.sum()))
    med_top = float(np.median([x["z_p99"] for x in curves[name] if 2.70 <= x["r_mid"] <= 2.80 and x["z_p99"] is not None]))
    rfall = None
    for x in curves[name]:
        if x["r_mid"] >= 2.80 and x["z_p99"] is not None and x["z_p99"] < 0.114:
            rfall = x["r_mid"]; break
    # explicit shoulder-break gate (RESULTS4): bins past the rim r_mid > 2.80
    past = [x for x in curves[name] if x["r_mid"] > 2.80 and x["z_p99"] is not None]
    bins_at_top_height = 0
    for x in past:
        if x["z_p99"] >= 0.114: bins_at_top_height += 1
        else: break
    falls_within_4 = (rfall is not None) and (rfall <= 2.80 + 4 * BW + 1e-9)
    stays_below = True
    if rfall is not None:
        after = [x["z_p99"] for x in past if x["r_mid"] > rfall]
        stays_below = all(v < 0.114 for v in after)
    break_gate = bool(falls_within_4 and bins_at_top_height <= 4 and stays_below)
    out[name] = {"core_rim": cm,
                 "slab_rim": {"top_height_median_zp99_r2.70_2.80": round(med_top, 3),
                              "top_height_error_vs_original": None,
                              "top_height_overshoot_mass_pct_r>2.83_z>=0.10": round(M, 2),
                              "shoulder_fall_radius": rfall if rfall is not None else ">3.00",
                              "shoulder_bins_at_top_height_past_rim": bins_at_top_height,
                              "shoulder_break_gate_pass": break_gate if name != "original" else None,
                              "n_top_band_verts": int(top.sum())},
                 "profile_slab_r2.55_3.00": [x for x in curves[name] if 2.55 <= x["r_mid"] <= 3.00],
                 "profile_core_r0.75_1.20": [x for x in curves[name] if 0.75 <= x["r_mid"] <= 1.20]}
    print(name, "core:", cm)
    print(name, "slab:", out[name]["slab_rim"])
for name in out:
    if isinstance(out[name], dict) and "slab_rim" in out[name]:
        out[name]["slab_rim"]["top_height_error_vs_original"] = round(
            out[name]["slab_rim"]["top_height_median_zp99_r2.70_2.80"] - out["original"]["slab_rim"]["top_height_median_zp99_r2.70_2.80"], 3)
json.dump(out, open(os.path.join(BASE, "iter6_sharpness.json"), "w"), indent=2)
print("wrote iter6_sharpness.json")

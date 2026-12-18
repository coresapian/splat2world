"""RESULTS15 (full6): the TSDF rounded-edge completeness gate
(recorded spec amendment G), applied side by side with the old
point-fit gate on the unchanged full5/full4 tower target.

The user's decision (2026-12-02): redefine the prop completeness gate
for TSDF meshes, then re-measure the tower. One design pass,
validated on the known cases before the disputed edges are scored;
no criterion was iterated against the disputed edges.

THE OLD GATE (RESULTS6 spec, Step 4, as amended by D and E):
an expected edge passes if a fitted line exists for it - an accepted
circle (residual median <= 0.04, unchanged everywhere in this run)
from the smoothed-normal clustering (global D or band E), or the
radial-profile cliff rule. Tower score under the old gate, from
full5_detect.json / full5_profile.json (RESULTS13/14): 2 of 6
(formwork ring, core top outer rim).

THE NEW GATE (amendment G, "TSDF rounded-edge completeness gate"):
an expected edge (r0, z0) passes if it passes the OLD gate OR all
three rounded-edge criteria below. A TSDF mesh at voxel 0.01495 /
truncation 0.05979 holds edges as rounded transitions spread over
~2x the truncation distance, not as points; the criteria therefore
test for a curvature ridge that reaches the expected rim, not for a
point fit. Every threshold is a stated number with a measured
derivation (RESULTS15.md has the full table):

 G1 SUPPORT: >= 500 target verts within 0.06 of (r0, z0).
    Derivation: the measured gap is 0 (base ring, absent) against
    2,590 (core inner, the smallest present edge). 500 is the
    harness's own component-keeping size floor (full3/full4/full5
    target rule), sitting inside that gap: 500 above the absent
    case, 5x below the smallest present case.
 G2 RIDGE MASS: >= 296 sharp midpoints (smoothed normals, k=25,
    angle >= 15 deg, identical machinery to full5_detect.py) within
    +-0.10 in both r and z of (r0, z0).
    Derivation: 296 is amendment D's cluster-support threshold for
    this very target (round(800 * 21,755 / 58,858)) - the count the
    harness already requires before a cluster counts as a feature
    at all. Measured window counts in the record: slab top ~968,
    slab underside 91, core inner 57.
 G3 RIDGE REACH AND STRADDLE: among sharp midpoints with
    |z - z0| <= 0.10 and |r - r0| <= 0.35, at least 50 lie on each
    side of r0 (r < r0 and r >= r0), and the outer extent reaches
    the rim: max(r) >= r0 - 0.05.
    Derivation: 50 is the floors value of amendments D and E (the
    smallest count any detector in this harness treats as real);
    0.35 in r covers the widest measured bevel (the slab top ridge
    is ~0.3 wide in r, RESULTS14); 0.05 reach is the truncation
    distance of this fusion (0.05979) rounded down - a rounded
    transition whose curvature ridge never comes within one
    truncation length of the expected rim is not that rim's
    transition. The bevel fits in the record centre 0.11-0.18
    inside the rim, so a centroid test would re-impose the point
    model; reach-and-straddle tests the transition, not its centre.

VALIDATION (run by this script, printed before the disputed
scores): formwork ring and core top outer rim must pass the
combined gate; the base ring must fail BOTH gates and every new
criterion it can be tested against. Rejected candidate criteria
are also computed for all six edges and written to the JSON:
 X1 support alone (>= 500): passes edges with no break at all.
 X2 ridge mass alone at the D/E floor (>= 50): passes edges whose
    window holds only diffuse or neighbouring-feature midpoints.
 X3 ridge centroid point test (|median r of box midpoints - r0|
    <= 0.04): the old point model in disguise.
 X4 profile step alone (max adjacent-bin |delta z_p99| >= 0.05
    within r0 +- 0.05): the old profile detector restated.

Inputs (all on the Mac, nothing refused or refusioned):
 the committed target prop-prototype/full5_tower_only.ply (world
 frame, byte-identical target to full4), the local frame in
 ~/splat2world-prop-prototype/full_local_frame.json, and the
 recorded old-gate evidence full5_detect.json / full5_profile.json.

Usage: full6_gate.py [target_ply] [frame_json] [out_json]
Writes full6_gate.json beside the target by default.
"""
import hashlib, json, os, sys, time
import numpy as np
import scipy.sparse as sp
from plyfile import PlyData

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "full5_tower_only.ply")
FRAME = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/splat2world-prop-prototype/full_local_frame.json")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "full6_gate.json")
DET5 = os.path.join(HERE, "..", "full5_detect.json")
PRO5 = os.path.join(HERE, "..", "full5_profile.json")

raw = open(TARGET, "rb").read()
md5 = hashlib.md5(raw).hexdigest()
log("target:", TARGET, "bytes:", len(raw), "md5:", md5)

fr = json.load(open(FRAME))
E1 = np.array(fr["E1_world"]); E2 = np.array(fr["E2_world"]); U = np.array(fr["U_up_world"]); O = np.array(fr["origin_world_ground_centre"])
R = np.stack([E1, E2, U])

ply = PlyData.read(TARGET)
vd = ply["vertex"].data
Vw = np.stack([vd["x"], vd["y"], vd["z"]], 1).astype(np.float64)
F = np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)
Vl = (Vw - O) @ R.T
nv, nf = len(Vl), len(F)
log("target local:", nv, "verts", nf, "faces")
assert nv == 629341 and nf == 1209731, "target is not the full5/full4 target"
r_v = np.hypot(Vl[:, 0], Vl[:, 1]); z_v = Vl[:, 2]

# ---------- smoothed normals, identical machinery to full5_detect.py ----------
fn = np.cross(Vl[F[:, 1]] - Vl[F[:, 0]], Vl[F[:, 2]] - Vl[F[:, 0]])
area2 = np.linalg.norm(fn, axis=1)
fn = fn / np.maximum(area2, 1e-30)[:, None]
vn = np.zeros((nv, 3))
idxf = F.ravel()
for c in range(3):
    vn[:, c] = np.bincount(idxf, weights=np.repeat(fn[:, c] * area2, 3), minlength=nv)
L = np.linalg.norm(vn, axis=1); L[L == 0] = 1
vn = vn / L[:, None]
edges_all = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
fid_all = np.repeat(np.arange(nf, dtype=np.int64), 3)
key = edges_all[:, 0] * nv + edges_all[:, 1]
o = np.argsort(key, kind="stable"); key = key[o]; EA = edges_all[o]; FID = fid_all[o]
same = key[1:] == key[:-1]
i0 = np.where(same)[0]
EI = EA[i0]
EU = EA[np.concatenate([[True], ~same])]
log("unique edges", len(EU), "interior", len(i0))
assert len(EU) == 1849573 and len(i0) == 1779620, "edge counts differ from the full5 record"
rows = np.concatenate([EU[:, 0], EU[:, 1], np.arange(nv)])
cols = np.concatenate([EU[:, 1], EU[:, 0], np.arange(nv)])
A2 = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nv, nv))
A2 = A2.maximum(A2.T)
rs = np.asarray(A2.sum(axis=1)).ravel(); rs[rs == 0] = 1
A2 = sp.diags(1.0 / rs) @ A2

def midpoints_at(vs):
    fs = vs[F[:, 0]] + vs[F[:, 1]] + vs[F[:, 2]]
    n = np.linalg.norm(fs, axis=1); n[n == 0] = 1
    fs = fs / n[:, None]
    f1, f2 = FID[i0], FID[i0 + 1]
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fs[f1], fs[f2]), -1, 1)))
    sel = ang >= 15.0
    mid = (Vl[EI[sel, 0]] + Vl[EI[sel, 1]]) / 2.0
    return np.hypot(mid[:, 0], mid[:, 1]), mid[:, 2], int(sel.sum())

vs = vn.astype(np.float32)
mids = {}
for step in range(1, 26):
    vs = A2 @ vs
    n = np.linalg.norm(vs, axis=1); n[n == 0] = 1
    vs = vs / n[:, None]
    if step in (8, 15, 25):
        mr, mz, ns = midpoints_at(vs.astype(np.float64))
        mids[step] = (mr, mz)
        log(f"smoothing k={step}: sharp edges >= 15 deg: {ns}")

mr25, mz25 = mids[25]
assert len(mr25) == 21755, f"sharp count {len(mr25)} != full5 record 21755"

# ---------- old gate, from the recorded full5 evidence ----------
det5 = json.load(open(DET5)); pro5 = json.load(open(PRO5))
acc_global = [c for c in det5["circles_fitted"] if c["accepted"]]
acc_band = [c for c in det5["circles_fitted_band"] if c["accepted"]]
OLD = {
    "slab_top_rim": False,          # no accepted circle at rim height; profile rules fail (RESULTS13/14)
    "slab_underside_rim": False,    # no accepted circle; ground-coplanar at profile level
    "formwork_ring": bool(acc_global),  # presence: accepted circles in the formwork band
    "core_top_inner_rim": False,    # the accepted band circle (0.348, 0.866) is the boss base, not this rim
    "core_top_outer_rim": bool(pro5["core_rim_refined"]["radius"] == 0.95),  # profile cliff rule
    "base_ring_top_edge": False,    # absent from the splat (RESULTS13 E)
}

EDGES = [
    ("slab_top_rim",       2.800,  0.134),
    ("slab_underside_rim", 2.742, -0.021),
    ("formwork_ring",      2.380,  0.290),   # nominal: RESULTS11 retro fit (2.3795, 0.2756); old gate is presence-based
    ("core_top_inner_rim", 0.497,  0.869),
    ("core_top_outer_rim", 0.950,  0.824),
    ("base_ring_top_edge", 2.141, -0.346),
]

# ---------- gate constants (derivations in the docstring) ----------
G1_SUPPORT_MIN = 500
G2_RIDGE_MIN = 296        # amendment D cluster-support threshold for this target
G3_SIDE_MIN = 50          # amendments D/E floors value
G3_REACH = 0.05           # ~ truncation 0.05979, rounded down
BOX = 0.10                # +- window in r and z (the record's own window)
BAND_R = 0.35             # ridge span window in r (widest measured bevel ~0.3)

def profile_step(r0):
    """max adjacent-bin |delta z_p99| for 0.025 bins spanning r0 +- 0.05,
    plus the z_p99 values themselves (target verts, as full5_profile)."""
    bins = np.arange(r0 - 0.0625, r0 + 0.0626, 0.025)
    vals = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (r_v >= a) & (r_v < b)
        vals.append(float(np.percentile(z_v[m], 99)) if m.sum() >= 30 else None)
    steps = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)
             if vals[i] is not None and vals[i + 1] is not None]
    return (max(steps) if steps else None), vals

results = {}
for name, r0, z0 in EDGES:
    d = np.hypot(r_v - r0, z_v - z0)
    sup006 = int((d <= 0.06).sum()); sup015 = int((d <= 0.15).sum())
    per_k = {}
    for k in (8, 15, 25):
        mrk, mzk = mids[k]
        per_k[k] = int(((np.abs(mrk - r0) <= BOX) & (np.abs(mzk - z0) <= BOX)).sum())
    in_box = (np.abs(mr25 - r0) <= BOX) & (np.abs(mz25 - z0) <= BOX)
    box_r = mr25[in_box]
    in_band = (np.abs(mz25 - z0) <= BOX) & (np.abs(mr25 - r0) <= BAND_R)
    band_r = mr25[in_band]
    n_in = int((band_r < r0).sum()); n_out = int((band_r >= r0).sum())
    reach = float(band_r.max()) if len(band_r) else None
    step, zp99 = profile_step(r0)
    g1 = sup006 >= G1_SUPPORT_MIN
    g2 = per_k[25] >= G2_RIDGE_MIN
    g3 = (n_in >= G3_SIDE_MIN and n_out >= G3_SIDE_MIN
          and reach is not None and reach >= r0 - G3_REACH)
    new_only = bool(g1 and g2 and g3)
    old = bool(OLD[name])
    e = {
        "expected_r": r0, "expected_z": z0,
        "support_within_0.06": sup006, "support_within_0.15": sup015,
        "sharp_midpoints_box_pm0.10_by_k": {str(k): per_k[k] for k in per_k},
        "ridge_band": {"window": "|z-z0|<=0.10, |r-r0|<=0.35, k=25",
                       "n": int(len(band_r)), "n_inside_r0": n_in, "n_outside_r0": n_out,
                       "r_min": round(float(band_r.min()), 4) if len(band_r) else None,
                       "r_max": round(reach, 4) if reach is not None else None,
                       "r_median": round(float(np.median(band_r)), 4) if len(band_r) else None},
        "box_midpoint_r_median": round(float(np.median(box_r)), 4) if len(box_r) else None,
        "profile_z_p99_step_max_pm0.05": round(step, 4) if step is not None else None,
        "criteria": {
            "G1_support>=500": g1,
            "G2_ridge_mass>=296": g2,
            "G3_reach_and_straddle": bool(g3),
            "X1_support_alone>=500 (rejected candidate)": bool(g1),
            "X2_ridge_mass_alone>=50 (rejected candidate)": bool(per_k[25] >= 50),
            "X3_centroid_point_test (rejected candidate)":
                bool(len(box_r) and abs(float(np.median(box_r)) - r0) <= 0.04),
            "X4_profile_step_alone>=0.05 (rejected candidate)":
                bool(step is not None and step >= 0.05),
        },
        "old_gate_pass": old,
        "new_gate_rounded_rule_pass": new_only,
        "combined_gate_pass": bool(old or new_only),
    }
    results[name] = e
    log(name, json.dumps(e["criteria"]), "old:", old, "new:", new_only)

validation = {
    "formwork_ring_combined_pass (must be True)": results["formwork_ring"]["combined_gate_pass"],
    "core_top_outer_rim_combined_pass (must be True)": results["core_top_outer_rim"]["combined_gate_pass"],
    "base_ring_combined_pass (must be False)": results["base_ring_top_edge"]["combined_gate_pass"],
    "base_ring_new_rule_pass (must be False)": results["base_ring_top_edge"]["new_gate_rounded_rule_pass"],
}
validation["valid"] = bool(validation["formwork_ring_combined_pass (must be True)"]
                           and validation["core_top_outer_rim_combined_pass (must be True)"]
                           and not validation["base_ring_combined_pass (must be False)"]
                           and not validation["base_ring_new_rule_pass (must be False)"])
log("VALIDATION:", json.dumps(validation))

out = {
    "run": "full6 / RESULTS15",
    "target": {"file": "prop-prototype/full5_tower_only.ply", "bytes": len(raw), "md5": md5,
               "verts": nv, "faces": nf,
               "note": "world-frame PLY as committed; local (r, z) via full_local_frame.json, identical transform to full5_detect.py; vertex array byte-identical to the full4 target per RESULTS14"},
    "mesh": {"voxel": 0.0149487, "truncation": 0.0597949, "sharp_edges_k25_ge15": int(len(mr25))},
    "gate_constants": {"G1_support_min": G1_SUPPORT_MIN, "G2_ridge_min": G2_RIDGE_MIN,
                       "G3_side_min": G3_SIDE_MIN, "G3_reach_within": G3_REACH,
                       "box_pm": BOX, "band_r": BAND_R, "residual_median_max_point_fit": 0.04},
    "edges": results,
    "validation": validation,
    "scores": {
        "old_gate": f"{sum(1 for e in results.values() if e['old_gate_pass'])} of 6",
        "combined_gate": f"{sum(1 for e in results.values() if e['combined_gate_pass'])} of 6",
    },
}
json.dump(out, open(OUT, "w"), indent=2)
log("scores:", out["scores"], "->", OUT)

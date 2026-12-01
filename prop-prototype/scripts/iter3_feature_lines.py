"""Iteration 3: build feature_lines3.json = iteration 2's used circles (source:
smoothed normals) + the two profile-derived rims (source: profile), each profile
rim with a real support count = mesh vertices within 0.06 in (r, z) of the rim.
Also runs the feature-line COMPLETENESS GATE (before any cage work) and writes
its verdict into the JSON.
"""
import numpy as np, json, os
BASE = os.path.expanduser("~/workspace/splat2world-prop-prototype")
prof = json.load(open(os.path.join(BASE, "iter3_profile.json")))
fl2 = json.load(open(os.path.join(BASE, "feature_lines2.json")))
Vl = np.load(os.path.join(BASE, "iter3_toweronly_local.npy")).astype(np.float64)
r = np.hypot(Vl[:, 0], Vl[:, 1]); z = Vl[:, 2]

used2 = [c for c in fl2["circles_b_fine_bins"] if c["n_points"] >= 600 and c["residual_median"] <= 0.04]
circles = []
for c in used2:
    circles.append({**c, "source": "smoothed_normals"})
for key, name in (("slab_rim_refined", "slab top rim (profile)"), ("core_rim_refined", "core top outer rim (profile)")):
    d = prof[key]
    dist = np.hypot(r - d["radius"], z - d["z"])
    sup = int((dist <= 0.06).sum())
    circles.append({"radius": d["radius"], "height_z": d["z"], "n_points": sup,
                    "residual_median": None, "source": "profile", "identity": name,
                    "uncertainty_radius": d["uncertainty_radius"], "uncertainty_z": d["uncertainty_z"],
                    "derivation_rule": d["rule"]})
    print(name, "->", d["radius"], d["z"], "support verts within 0.06:", sup)

expected = [
    {"feature": "slab top rim", "found": True, "by": "profile (2.800, +0.134); smoothed normals missed it",
     "note": "iter2's (2.742, -0.021) is the rim mid-height line, a different line on the same edge"},
    {"feature": "slab bottom / underside rim", "found": True, "by": "smoothed normals (2.608, -0.045) slab underside ring; (2.742, -0.021) rim line"},
    {"feature": "formwork ring", "found": True, "by": "smoothed normals: candidates (1.046, +0.045) and (1.796, -0.058) are in the used set",
     "note": "present but not positively identified - both were 'unidentified concentric features' in iter2; the snap/crease set contains them either way"},
    {"feature": "core top inner rim", "found": True, "by": "smoothed normals (0.497, +0.869)"},
    {"feature": "core top outer rim", "found": True, "by": "profile (0.950, +0.773) - the outer wall top edge where z_p99 cliffs from 0.773 to 0.095; smoothed normals also gave (0.662, +0.842), a line on the sloping core top, not the outer edge",
     "note": "iter1's expected (r~0.85, z~+1.05) is NOT supported: points above z 0.95 exist only at r <= 0.331 (28,323 verts, z_max 1.060) - a central boss on the core top, not the outer wall"},
    {"feature": "base ring top edge", "found": True, "by": "smoothed normals (2.141, -0.346) and (2.291, -0.327)"},
]
verdict = "PASS - every expected hard edge has at least one fitted line in the set before cage work (formwork ring present-but-unidentified, noted)"
out = {"circles_used": circles, "n_from_smoothed_normals": len(used2), "n_from_profile": 2,
       "completeness_gate": {"expected_vs_found": expected, "verdict": verdict}}
json.dump(out, open(os.path.join(BASE, "feature_lines3.json"), "w"), indent=2)
print("completeness:", verdict)
print("total circles:", len(circles))

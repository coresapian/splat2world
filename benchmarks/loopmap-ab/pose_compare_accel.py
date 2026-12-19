#!/usr/bin/env python
"""LoopMap vs COLMAP pose comparison, same method as dvlt-test/pose_compare153.py.

Reference: the ORIGINAL binary COLMAP model at work-full/scene/sparse/0
(read-only). The phase-1 text copy at ~/keystone-vggtmu/colmap-ref-txt is
truncated at 8 MiB (23 images), as the DVLT script header records, so the
binary model is the complete reference.
Matching is by file stem (LoopMap exports .png names, COLMAP has .jpg).
Umeyama similarity alignment (scale included) of LoopMap camera centres
onto COLMAP centres; residuals as % of the COLMAP centre bounding-box
diagonal; rotation difference after alignment, in degrees.
"""
import json
from pathlib import Path

import numpy as np
import pycolmap

LM = "/home/data/nvme1/loopmap-ab/run-accel/colmap-model/sparse/0"
REF = "/home/data/nvme1/splat2world-run/work-full/scene/sparse/0"
OUT = Path("/home/data/nvme1/loopmap-ab/run-accel/pose-compare.json")


def centres_and_rotations(path):
    rec = pycolmap.Reconstruction(path)
    out = {}
    for im in rec.images.values():
        cfw = im.cam_from_world()
        R_wc = cfw.rotation.matrix()
        t_wc = np.asarray(cfw.translation)
        C = -R_wc.T @ t_wc
        out[Path(im.name).stem] = (C, R_wc.T)  # centre, c2w rotation
    return out, rec


lm, lm_rec = centres_and_rotations(LM)
ref, ref_rec = centres_and_rotations(REF)
print("loopmap: cameras", lm_rec.num_cameras(), "images", lm_rec.num_images(),
      "reg", lm_rec.num_reg_images(), "points", lm_rec.num_points3D())
cam = list(ref_rec.cameras.values())[0]
print("ref: cameras", ref_rec.num_cameras(), "images", ref_rec.num_images(),
      "reg", ref_rec.num_reg_images(), "points", ref_rec.num_points3D())
print("ref camera:", cam.model.name, "params", [round(float(p), 3) for p in cam.params],
      "size", cam.width, "x", cam.height)

names = sorted(set(lm) & set(ref))
print(f"matched {len(names)} frames by stem")
X = np.stack([lm[n][0] for n in names])  # LoopMap centres
Y = np.stack([ref[n][0] for n in names])  # COLMAP centres

muX, muY = X.mean(0), Y.mean(0)
Xc, Yc = X - muX, Y - muY
cov = (Yc.T @ Xc) / len(X)
U, D, Vt = np.linalg.svd(cov)
R2 = U @ Vt
if np.linalg.det(R2) < 0:
    U[:, -1] *= -1
    R2 = U @ Vt
s2 = D.sum() / ((Xc ** 2).sum() / len(X))
t2 = muY - s2 * R2 @ muX
Xa = (s2 * (R2 @ X.T)).T + t2
resid = np.linalg.norm(Xa - Y, axis=1)
extent = np.linalg.norm(Y.max(0) - Y.min(0))

rots = []
for j, n in enumerate(names):
    Rd = R2 @ lm[n][1]
    Rc = ref[n][1]
    dR = Rd.T @ Rc
    rots.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
rots = np.array(rots)

lm_cams = list(lm_rec.cameras.values())
fx = np.array([float(c.params[0]) for c in lm_cams])
fy = np.array([float(c.params[1]) for c in lm_cams])
scale_full = 3840 / 512

result = {
    "matched_frames": len(names),
    "umeyama_scale_loopmap_to_colmap": round(float(s2), 4),
    "scene_extent_colmap_centres": round(float(extent), 4),
    "position_resid_median_pct_extent": round(float(100 * np.median(resid) / extent), 3),
    "position_resid_p90_pct_extent": round(float(100 * np.percentile(resid, 90) / extent), 3),
    "position_resid_max_pct_extent": round(float(100 * resid.max() / extent), 3),
    "rotation_diff_deg_median": round(float(np.median(rots)), 3),
    "rotation_diff_deg_p90": round(float(np.percentile(rots, 90)), 3),
    "rotation_diff_deg_max": round(float(rots.max()), 3),
    "loopmap_focal_512_median": [round(float(np.median(fx)), 2), round(float(np.median(fy)), 2)],
    "loopmap_focal_fullres_equiv_median": [
        round(float(np.median(fx) * scale_full), 1),
        round(float(np.median(fy) * scale_full), 1),
    ],
    "colmap_ref_focal": round(float(cam.params[0]), 1),
    "colmap_ref_model": str(cam.model.name),
}
print(json.dumps(result, indent=2))
OUT.write_text(json.dumps(result, indent=2))

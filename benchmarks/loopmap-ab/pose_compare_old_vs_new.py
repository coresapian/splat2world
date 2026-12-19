#!/usr/bin/env python
"""Direct pose agreement: accelerated LoopMap (run-accel/scene.npz) vs the
original Dec 13 LoopMap (run/scene.npz), from the NPZ camera_to_world
arrays directly. Umeyama similarity alignment (scale included) of camera
centres, same method as pose_compare_loopmap.py; rotation differences
after alignment. Extent = bounding-box diagonal of the ORIGINAL LoopMap
centres. Saves run-accel/pose-compare-vs-old-loopmap.json.
"""
import json
from pathlib import Path

import numpy as np

NEW = "/home/data/nvme1/loopmap-ab/run-accel/scene.npz"
OLD = "/home/data/nvme1/loopmap-ab/run/scene.npz"
OUT = Path("/home/data/nvme1/loopmap-ab/run-accel/pose-compare-vs-old-loopmap.json")


def load(path):
    d = np.load(path)
    frames = [Path(f).stem for f in d["frames"]]
    c2w = d["camera_to_world"].astype(np.float64)
    intr = d["intrinsics"].astype(np.float64)
    return frames, c2w, intr


nf, nc2w, nintr = load(NEW)
of, oc2w, ointr = load(OLD)
common = sorted(set(nf) & set(of))
ni = {f: i for i, f in enumerate(nf)}
oi = {f: i for i, f in enumerate(of)}
X = np.stack([nc2w[ni[f], :3, 3] for f in common])  # new centres
Y = np.stack([oc2w[oi[f], :3, 3] for f in common])  # old centres
RX = np.stack([nc2w[ni[f], :3, :3] for f in common])
RY = np.stack([oc2w[oi[f], :3, :3] for f in common])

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
for j in range(len(common)):
    Rd = R2 @ RX[j]
    dR = Rd.T @ RY[j]
    rots.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
rots = np.array(rots)

result = {
    "matched_frames": len(common),
    "umeyama_scale_accel_to_old": round(float(s2), 4),
    "scene_extent_old_centres": round(float(extent), 4),
    "position_resid_median_pct_extent": round(float(100 * np.median(resid) / extent), 3),
    "position_resid_p90_pct_extent": round(float(100 * np.percentile(resid, 90) / extent), 3),
    "position_resid_max_pct_extent": round(float(100 * resid.max() / extent), 3),
    "rotation_diff_deg_median": round(float(np.median(rots)), 3),
    "rotation_diff_deg_p90": round(float(np.percentile(rots, 90)), 3),
    "rotation_diff_deg_max": round(float(rots.max()), 3),
    "accel_focal_median": [round(float(np.median(nintr[:, 0, 0])), 2), round(float(np.median(nintr[:, 1, 1])), 2)],
    "old_focal_median": [round(float(np.median(ointr[:, 0, 0])), 2), round(float(np.median(ointr[:, 1, 1])), 2)],
}
print(json.dumps(result, indent=2))
OUT.write_text(json.dumps(result, indent=2))

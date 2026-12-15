#!/usr/bin/env python3
"""Side B (Barn) mesh_gof equivalent.

scripts/eval_tnt/extract.py produces Side A's mesh_gof.ply by extracting
the SDFleap snapshot's mesh inside the ground-truth cube and converting
back to the raw (GOF COLMAP) frame. Side B has no snapshot, so this does
the geometrically identical operation on the finished TSDF mesh:
transform the mesh into the GT frame with the same gof_to_gt alignment,
crop it to the same GT cube (bounds of the GT point cloud expanded to a
cube of side = max extent, centred on the bounds midpoint, exactly as
extract.py builds its extraction box), transform back to the GOF frame,
and write mesh_gof.ply beside the cleaned mesh.
"""
import argparse, os, sys
import numpy as np
import trimesh

HERE = "/home/data/nvme1/sdfleap-bench/SDFleap/scripts/eval_tnt"
sys.path.insert(0, HERE)
from align import gof_to_gt  # noqa: E402

BASE = "/home/data/nvme1/sdfleap-bench"
GT_DIR = os.path.join(BASE, "SDFleap", "data", "tnt", "Barn")
SRC = os.path.join(BASE, "sideb", "out-barn", "geometry", "high_quality_mesh.ply")
DST = os.path.join(BASE, "sideb", "out-barn", "geometry", "mesh_gof.ply")


def crop_to_cube(mesh, mid, half):
    """Keep the part of mesh inside the axis-aligned cube mid +/- half."""
    for axis in range(3):
        for sign in (+1.0, -1.0):
            origin = np.zeros(3); origin[axis] = mid[axis] + sign * half
            normal = np.zeros(3); normal[axis] = -sign
            mesh = mesh.slice_plane(origin, normal, cap=True)
    return mesh


def selftest():
    box = trimesh.creation.box(extents=[4.0, 4.0, 4.0])
    out = crop_to_cube(box, np.zeros(3), 1.0)
    lo, hi = out.bounds
    assert np.allclose(lo, -1.0, atol=1e-6) and np.allclose(hi, 1.0, atol=1e-6), (lo, hi)
    print("selftest OK: cube crop keeps [-1,1]^3, bounds", lo, hi)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); sys.exit(0)

    T = gof_to_gt(GT_DIR)
    gt = trimesh.load(os.path.join(GT_DIR, "Barn.ply"), process=False)
    lo, hi = gt.bounds
    mid, L = (lo + hi) / 2, (hi - lo).max()
    half = L / 2
    print(f"GT bounds lo={lo} hi={hi} mid={mid} L={L}", flush=True)

    mesh = trimesh.load(SRC, process=False)
    print(f"src mesh: {len(mesh.vertices)} vertices {len(mesh.faces)} faces", flush=True)
    mesh.apply_transform(T)
    mesh = crop_to_cube(mesh, mid, half)
    print(f"cropped: {len(mesh.vertices)} vertices {len(mesh.faces)} faces", flush=True)
    mesh.apply_transform(np.linalg.inv(T))
    mesh.export(DST)
    print("wrote", DST, flush=True)

"""MVTracker adapter for splat2world scenes.

Converts calibrated scene data into MVTracker's two input formats:

1. A tensor bundle (.npz) matching the Hugging Face demo sample exactly:
   rgbs [V,T,3,H,W] uint8, depths [V,T,1,H,W] float32,
   intrs [V,T,3,3] float32, extrs [V,T,3,4] float32 (world -> camera),
   query_points [N,4] float32 as (frame_index, x, y, z) in world space.
   This is what EvaluationPredictor / the PyTorch Hub predictor consume.

2. A scene pickle (.pkl) in GenericSceneDataset format: a dict with
   "rgbs" / "depths" / "intrs" / "extrs", each a dict keyed by camera
   name, values stacked over time.

Sources for a splat2world run:
  - Cameras and poses: the undistorted COLMAP sparse model
    (PINHOLE only, same rule as tsdf_mesh.py), read with pycolmap.
  - Images: the undistorted images belonging to that model.
  - Depths: per-image depth maps. splat2world's TSDF stage saves
    every per-view map it renders (masked depth, raw depth, opacity,
    valid mask, plus an index.json naming each view's files) into
    the depths directory beside the mesh by default - point
    --depths at that directory. Maps from another source work too,
    as long as the manifest names them. This adapter does not
    invent depth: a frame with no depth file is an error, not a
    silent zero fill, unless --allow-zero-depth is passed for a dry
    structural check.

Two scene shapes are supported, and they are not interchangeable:
  - multiview: V synchronized cameras x T timestamps. This is what
    MVTracker was designed and trained for. Grouping is explicit in a
    manifest CSV: frame,view,image,depth
  - monocular: 1 camera x T frames from a single moving camera (the
    splat2world iPhone case). MVTracker accepts V=1, but the scene is
    then static-camera-motion tracking, not dynamic multi-view
    tracking. Results in this mode validate the pipeline mechanics and
    camera-motion consistency only. This limitation is recorded in the
    output metadata, not hidden.

Scene normalization follows MVTracker's own convention
(GenericSceneDataset "auto"): scale the scene so the camera-centre
radius matches a target radius (default 6.3), keeping depth, extrinsic
translations and world points consistent under the same scale, exactly
as mvtracker.datasets.utils.transform_scene does. Rotation/translation
alignment (ground plane parallel to XY) is left as an explicit caller
choice because splat2world scenes are already in a COLMAP world frame
whose up axis is not guaranteed.

No training, no inference and no model code live here. This module is
pure data conversion plus validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np


def load_colmap_cameras(scene_dir: Path):
    """Undistorted COLMAP cameras + poses, in image-name order.

    Mirrors tsdf_mesh._cameras: PINHOLE only, returns a list of dicts
    with K (3x3), extr (3x4 world->camera), width, height, name.
    Accepts the same scene argument as the TSDF stage (a scene root
    with sparse/0 inside, or sparse/ itself) and, as a fallback, the
    model directory itself. Requires pycolmap, which splat2world's
    TSDF stage already uses.
    """
    import pycolmap

    sparse = scene_dir / "sparse" / "0"
    if not sparse.is_dir():
        sparse = scene_dir / "sparse"
    if not sparse.is_dir():
        sparse = scene_dir
    reconstruction = pycolmap.Reconstruction(str(sparse))
    out = []
    for image in reconstruction.images.values():
        camera = image.camera
        if camera.model.name != "PINHOLE":
            raise ValueError(
                f"camera {camera.camera_id} is {camera.model.name}, "
                "MVTracker adapter needs the undistorted PINHOLE model"
            )
        fx, fy, cx, cy = (float(p) for p in camera.params)
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        extr = _cam_from_world_matrix(image)[:3, :].astype(np.float32)
        out.append(
            {
                "name": image.name,
                "K": K,
                "extr": extr,
                "width": int(camera.width),
                "height": int(camera.height),
            }
        )
    out.sort(key=lambda c: c["name"])
    return out


def _cam_from_world_matrix(image):
    """World-to-camera 4x4 for one pycolmap image, across API shapes.

    Same helper as tsdf_mesh._cam_from_world_matrix: pycolmap
    changed cam_from_world between a method and a property across
    3.x releases, and Rigid3d.matrix has the same variance, so both
    levels accept either shape.
    """
    transform = image.cam_from_world
    if callable(transform):
        transform = transform()
    matrix = transform.matrix
    if callable(matrix):
        matrix = matrix()
    return np.asarray(matrix, dtype=np.float64)


def camera_centers(extrs: np.ndarray) -> np.ndarray:
    """Camera centres in world space from [..,3,4] world->camera."""
    R = extrs[..., :3, :3]
    t = extrs[..., :3, 3]
    return -np.einsum("...ji,...j->...i", R, t)


def normalization_scale(extrs: np.ndarray, target_radius: float = 6.3) -> float:
    """Scale that brings the camera-centre radius to target_radius."""
    if target_radius <= 0:
        raise ValueError(f"target_radius must be positive, got {target_radius}")
    centers = camera_centers(extrs).reshape(-1, 3)
    radius = float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max())
    if radius <= 0:
        raise ValueError("camera centres have zero radius; cannot normalize")
    return target_radius / radius


def apply_scale(depths, extrs, query_points, scale: float):
    """Apply a uniform world scale consistently (transform_scene rules).

    depth (camera z) scales, extrinsic translations scale, world points
    scale. Rotations and pixel coordinates do not change.
    """
    depths = depths * np.float32(scale)
    extrs = extrs.copy()
    extrs[..., :3, 3] *= np.float32(scale)
    if query_points is not None:
        query_points = query_points.copy()
        query_points[:, 1:] *= np.float32(scale)
    return depths, extrs, query_points


def sample_query_points(depths, intrs, extrs, frame=0, count=384, seed=72):
    """Sample query points from valid depth at one frame, all views.

    Same idea as demo.py --random_query_points: unproject valid depth
    pixels to world space and sample evenly from the pool.
    """
    rng = np.random.default_rng(seed)
    pool = []
    V = depths.shape[0]
    for v in range(V):
        d = depths[v, frame, 0]
        H, W = d.shape
        ys, xs = np.nonzero(d > 0)
        if len(xs) == 0:
            continue
        z = d[ys, xs].astype(np.float32)
        Kinv = np.linalg.inv(intrs[v, frame].astype(np.float64))
        pix = np.stack([xs, ys, np.ones_like(xs)], axis=0).astype(np.float64)
        cam = (Kinv @ pix) * z
        extr4 = np.eye(4, dtype=np.float64)
        extr4[:3, :] = extrs[v, frame]
        world = (np.linalg.inv(extr4) @ np.concatenate([cam, np.ones((1, cam.shape[1]))], axis=0))[:3].T
        pool.append(world.astype(np.float32))
    if not pool:
        raise ValueError(f"no valid depth at frame {frame} in any view")
    pool = np.concatenate(pool, axis=0)
    idx = rng.choice(len(pool), size=min(count, len(pool)), replace=False)
    pts = pool[idx]
    qp = np.concatenate([np.full((len(pts), 1), float(frame), dtype=np.float32), pts], axis=1)
    return qp.astype(np.float32)


def read_manifest(path: Path):
    """Manifest CSV with header: frame,view,image,depth"""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"manifest has no rows: {path}")
    for index, r in enumerate(rows):
        row_no = index + 2  # +1 for the header, +1 for 1-based lines
        for column in ("frame", "view", "image", "depth"):
            if column not in r:
                raise ValueError(
                    f"manifest row {row_no} is missing the {column!r} "
                    f"column: {path}")
        try:
            r["frame"] = int(r["frame"])
            r["view"] = int(r["view"])
        except (TypeError, ValueError):
            raise ValueError(
                f"manifest row {row_no} has a non-integer frame/view: "
                f"{path}") from None
        r["image"] = r["image"] or ""
        r["depth"] = r["depth"] or ""
    return rows


def assemble(rows, image_dir: Path, depth_dir: Path, cameras_by_name, allow_zero_depth=False):
    """Build the [V,T,...] tensor bundle from manifest rows.

    Cameras are matched to COLMAP by the manifest's full image name,
    falling back to the basename only when exactly one camera has
    that basename, so intrinsics and extrinsics always come from the
    sparse model, never from the images. Manifest paths resolve by
    one rule: a recorded path that exists as recorded (absolute, or
    relative to the working directory) is used as-is; otherwise it
    is read relative to the given image/depth directory.
    """
    import cv2

    def resolve(base: Path, recorded: str) -> Path:
        candidate = Path(recorded)
        if candidate.is_absolute() or candidate.is_file():
            return candidate
        return base / recorded

    def camera_for(recorded: str):
        if recorded in cameras_by_name:
            return cameras_by_name[recorded]
        base = Path(recorded).name
        matches = [c for key, c in cameras_by_name.items()
                   if Path(key).name == base]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(
            f"no COLMAP camera for manifest image {recorded!r}"
            + (f" (basename matches {len(matches)} cameras)" if matches else ""))

    views = sorted({r["view"] for r in rows})
    frames = sorted({r["frame"] for r in rows})
    if views != list(range(len(views))) or frames != list(range(len(frames))):
        raise ValueError("manifest view and frame indices must be contiguous from 0")
    V, T = len(views), len(frames)
    first = cv2.imread(str(resolve(image_dir, rows[0]["image"])), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"cannot read image {rows[0]['image']}")
    H, W = first.shape[:2]
    rgbs = np.zeros((V, T, 3, H, W), dtype=np.uint8)
    depths = np.zeros((V, T, 1, H, W), dtype=np.float32)
    intrs = np.zeros((V, T, 3, 3), dtype=np.float32)
    extrs = np.zeros((V, T, 3, 4), dtype=np.float32)
    seen = set()
    for r in rows:
        v, t = r["view"], r["frame"]
        seen.add((v, t))
        img = cv2.imread(str(resolve(image_dir, r["image"])), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (H, W):
            raise ValueError(f"bad or mismatched image {r['image']}")
        rgbs[v, t] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        cam = camera_for(r["image"])
        intrs[v, t] = cam["K"]
        extrs[v, t] = cam["extr"]
        if r["depth"]:
            depth_path = resolve(depth_dir, r["depth"])
            if r["depth"].lower().endswith(".npy"):
                d = np.load(depth_path)
            else:
                raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if raw is None:
                    raise ValueError(f"cannot read depth file {r['depth']}")
                d = raw.astype(np.float32)
            if d.shape != (H, W):
                raise ValueError(f"depth shape {d.shape} != image {(H, W)} for {r['depth']}")
            depths[v, t, 0] = d
        elif not allow_zero_depth:
            raise ValueError(f"row frame={t} view={v} has no depth file")
    if len(seen) != V * T:
        raise ValueError(f"manifest is not a full V x T grid: {len(seen)} of {V*T} cells")
    return rgbs, depths, intrs, extrs


def validate_bundle(rgbs, depths, intrs, extrs, query_points):
    # Explicit raises, not asserts: asserts vanish under python -O
    # and an invalid bundle would be written with a clean report.
    V, T, _, H, W = rgbs.shape
    if depths.shape != (V, T, 1, H, W):
        raise ValueError(f"depths shape {depths.shape} != {(V, T, 1, H, W)}")
    if intrs.shape != (V, T, 3, 3):
        raise ValueError(f"intrs shape {intrs.shape} != {(V, T, 3, 3)}")
    if extrs.shape != (V, T, 3, 4):
        raise ValueError(f"extrs shape {extrs.shape} != {(V, T, 3, 4)}")
    if query_points.ndim != 2 or query_points.shape[1] != 4:
        raise ValueError(f"query_points shape {query_points.shape} is not (N, 4)")
    if len(query_points):
        frame_idx = query_points[:, 0]
        if frame_idx.min() < 0 or frame_idx.max() >= T:
            raise ValueError(
                f"query point frame indices outside [0, {T}): "
                f"{frame_idx.min()}..{frame_idx.max()}")
    valid = float((depths > 0).mean())
    finite = bool(
        np.isfinite(intrs).all()
        and np.isfinite(extrs).all()
        and np.isfinite(depths).all()
        and np.isfinite(query_points).all()
    )
    if not finite:
        raise ValueError("bundle contains non-finite values")
    return {
        "views": V, "frames": T, "height": H, "width": W,
        "queries": int(len(query_points)),
        "valid_depth_fraction": valid,
        "finite_tracks_inputs": finite,
    }


def bundle_to_scene_pkl(rgbs, depths, intrs, extrs, view_names):
    return {
        "rgbs": {n: rgbs[v] for v, n in enumerate(view_names)},
        "depths": {n: depths[v] for v, n in enumerate(view_names)},
        "intrs": {n: intrs[v] for v, n in enumerate(view_names)},
        "extrs": {n: extrs[v] for v, n in enumerate(view_names)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True, help="COLMAP scene root (sparse/0 inside) or sparse model dir (undistorted)")
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--depths", type=Path, default=Path("."))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--mode", choices=["multiview", "monocular"], required=True)
    ap.add_argument("--target-radius", type=float, default=6.3)
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--allow-zero-depth", action="store_true")
    ap.add_argument("--num-queries", type=int, default=384)
    args = ap.parse_args()
    if args.target_radius <= 0:
        raise ValueError(f"--target-radius must be positive, got {args.target_radius}")
    if args.num_queries < 1:
        raise ValueError(f"--num-queries must be at least 1, got {args.num_queries}")

    cameras = load_colmap_cameras(args.scene)
    by_name = {c["name"]: c for c in cameras}
    rows = read_manifest(args.manifest)
    rgbs, depths, intrs, extrs = assemble(rows, args.images, args.depths, by_name, args.allow_zero_depth)
    views_in_data = rgbs.shape[0]
    if args.mode == "multiview" and views_in_data < 2:
        raise ValueError(
            f"--mode multiview but the manifest holds {views_in_data} view(s)")
    if args.mode == "monocular" and views_in_data != 1:
        raise ValueError(
            f"--mode monocular but the manifest holds {views_in_data} views")

    scale = 1.0
    if not args.no_normalize:
        scale = normalization_scale(extrs, args.target_radius)
    qp = sample_query_points(depths, intrs, extrs, count=args.num_queries)
    depths, extrs, qp = apply_scale(depths, extrs, qp, scale)

    report = validate_bundle(rgbs, depths, intrs, extrs, qp)
    report.update({"mode": args.mode, "normalization_scale": scale,
                   "note": "monocular mode is pipeline validation only, not dynamic multi-view tracking"
                   if args.mode == "monocular" else "synchronized multi-view scene"})
    # Output names append to the full prefix: with_suffix would
    # replace an existing suffix, turning scene.v2 into scene.npz.
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    npz_path = Path(str(args.out_prefix) + ".npz")
    pkl_path = Path(str(args.out_prefix) + ".pkl")
    json_path = Path(str(args.out_prefix) + ".json")
    np.savez(npz_path, rgbs=rgbs, depths=depths,
             intrs=intrs, extrs=extrs, query_points=qp)
    view_names = [f"view{v}" for v in range(rgbs.shape[0])]
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle_to_scene_pkl(rgbs, depths, intrs, extrs, view_names), f)
    json_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

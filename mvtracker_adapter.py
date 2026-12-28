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

   TRUSTED INPUT ONLY: a pickle file is executable code on load.
   This adapter writes .pkl files for MVTracker's dataset loader;
   never load a .pkl from a source you do not fully trust, and
   prefer the .npz bundle (format 1) whenever the consumer accepts
   it. Nothing in this repository loads pickle files.

Sources for a splat2world run:
  - Cameras and poses: the undistorted COLMAP sparse model
    (PINHOLE only, same rule as tsdf_mesh.py), read with pycolmap.
  - Images: the undistorted images belonging to that model.
  - Depths: per-image depth maps. splat2world's TSDF stage renders
    expected depth + opacity from the trained FasterGS splat with
    gsplat and integrates it immediately without saving the maps, so
    depth maps must be rendered and saved first (same renderer call,
    render_mode="ED", opacity threshold 0.5) or supplied from another
    source. This adapter does not invent depth: a frame with no depth
    file is an error, not a silent zero fill, unless --allow-zero-depth
    is passed for a dry structural check.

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


def _cam_from_world_matrix(image):
    """World-to-camera matrix for one pycolmap image, across API shapes.

    pycolmap changed cam_from_world between a method and a property
    across 3.x releases, and Rigid3d.matrix has the same variance in
    some builds. Accept either shape at both levels instead of
    assuming one release's spelling. Same helper as tsdf_mesh.py.
    """
    transform = image.cam_from_world
    if callable(transform):
        transform = transform()
    matrix = transform.matrix
    if callable(matrix):
        matrix = matrix()
    result = np.asarray(matrix, dtype=np.float64)
    if result.shape == (4, 4):
        return result
    if result.shape == (3, 4):
        padded = np.eye(4, dtype=np.float64)
        padded[:3, :4] = result
        return padded
    raise ValueError(
        f"cam_from_world matrix must be (3, 4) or (4, 4), "
        f"got shape {result.shape}"
    )


def load_colmap_cameras(scene_dir):
    """COLMAP cameras + poses from a sparse model directory.

    Returns a list of dicts with the image name, the intrinsic
    matrix K, and the world-to-camera transform as a 3x4 "extr"
    array, in image name order. Local implementation: the previous
    gausscam alias made this whole module unimportable wherever
    the optional gausscam package was absent, including for its
    pure functions.
    """
    import pycolmap

    sparse = Path(scene_dir)
    if not (sparse / "cameras.bin").exists():
        for candidate in (sparse / "sparse" / "0", sparse / "0",
                          sparse / "sparse"):
            if candidate.is_dir():
                sparse = candidate
                break
    reconstruction = pycolmap.Reconstruction(str(sparse))
    cameras = []
    for image in reconstruction.images.values():
        camera = image.camera
        if camera.model.name != "PINHOLE":
            raise ValueError(
                f"camera {camera.camera_id} is {camera.model.name}, "
                "expected PINHOLE (run COLMAP image_undistorter first)"
            )
        fx, fy, cx, cy = camera.params
        K = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        cameras.append(
            {
                "name": image.name,
                "K": K,
                "extr": _cam_from_world_matrix(image)[:3, :4].copy(),
            }
        )
    cameras.sort(key=lambda cam: cam["name"])
    if not cameras:
        raise ValueError(f"no images in COLMAP reconstruction at {sparse}")
    return cameras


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


def grid_query_points(intrs, extrs, image_shape, frame=0, count=384):
    """Placeholder query points on a pixel grid at unit depth.

    Used only for the --allow-zero-depth dry structural check, where
    every depth is zero by construction and sample_query_points has
    nothing to unproject: points sit one unit in front of each
    camera on an even pixel grid, so the bundle shape and the
    validation still exercise the real code paths.
    """
    if count <= 0 or intrs.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32)
    H, W = image_shape
    per_view = max(1, int(np.ceil(count / intrs.shape[0])))
    side = int(np.ceil(np.sqrt(per_view)))
    xs = np.linspace(0, W - 1, side + 2)[1:-1]
    ys = np.linspace(0, H - 1, side + 2)[1:-1]
    points = []
    for v in range(intrs.shape[0]):
        Kinv = np.linalg.inv(intrs[v, frame].astype(np.float64))
        extr4 = np.eye(4, dtype=np.float64)
        extr4[:3, :] = extrs[v, frame]
        cam_to_world = np.linalg.inv(extr4)
        for y in ys:
            for x in xs:
                cam = Kinv @ np.array([x, y, 1.0])
                world = (cam_to_world @ np.concatenate([cam, [1.0]]))[:3]
                points.append(
                    [float(frame), world[0], world[1], world[2]])
    return np.asarray(points[:count], dtype=np.float32)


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
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        r["frame"] = int(r["frame"])
        r["view"] = int(r["view"])
    return rows


def assemble(rows, image_dir: Path, depth_dir: Path, cameras_by_name, allow_zero_depth=False):
    """Build the [V,T,...] tensor bundle from manifest rows.

    Cameras are matched to COLMAP by image file name, so intrinsics and
    extrinsics always come from the sparse model, never from the images.
    """
    import cv2

    if not rows:
        raise ValueError("manifest has no rows")
    views = sorted({r["view"] for r in rows})
    frames = sorted({r["frame"] for r in rows})
    if views != list(range(len(views))) or frames != list(range(len(frames))):
        raise ValueError("manifest view and frame indices must be contiguous from 0")
    V, T = len(views), len(frames)
    first = cv2.imread(str(image_dir / rows[0]["image"]), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"cannot read image {rows[0]['image']}")
    H, W = first.shape[:2]
    rgbs = np.zeros((V, T, 3, H, W), dtype=np.uint8)
    depths = np.zeros((V, T, 1, H, W), dtype=np.float32)
    intrs = np.zeros((V, T, 3, 3), dtype=np.float32)
    extrs = np.zeros((V, T, 3, 4), dtype=np.float32)
    resolved_image_dir = image_dir.resolve()
    seen = set()
    for r in rows:
        v, t = r["view"], r["frame"]
        if (v, t) in seen:
            raise ValueError(f"duplicate manifest entry for view={v}, frame={t}")
        seen.add((v, t))
        img = cv2.imread(str(image_dir / r["image"]), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (H, W):
            raise ValueError(f"bad or mismatched image {r['image']}")
        rgbs[v, t] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        # Match the camera by the manifest's full relative image
        # path: a basename match collides when two cameras share
        # file names (cam0/0001.jpg and cam1/0001.jpg). When the
        # manifest carries an absolute path inside image_dir (as
        # mvtracker_capture writes), strip image_dir first.
        cam = cameras_by_name.get(r["image"])
        if cam is None:
            img_path = Path(r["image"])
            if img_path.is_absolute():
                try:
                    rel = img_path.resolve().relative_to(resolved_image_dir).as_posix()
                    cam = cameras_by_name.get(rel)
                except ValueError:
                    pass
        if cam is None:
            raise ValueError(
                f"no COLMAP camera for manifest image {r['image']!r}")
        intrs[v, t] = cam["K"]
        extrs[v, t] = cam["extr"]
        if r["depth"]:
            if r["depth"].endswith(".npy"):
                d = np.load(depth_dir / r["depth"], allow_pickle=False)
            else:
                raw = cv2.imread(
                    str(depth_dir / r["depth"]), cv2.IMREAD_UNCHANGED)
                if raw is None:
                    raise ValueError(
                        f"cannot read depth file {r['depth']}")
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
    V, T, _, H, W = rgbs.shape
    if depths.shape != (V, T, 1, H, W):
        raise ValueError(f"depths shape {depths.shape} != {(V, T, 1, H, W)}")
    if intrs.shape != (V, T, 3, 3):
        raise ValueError(f"intrs shape {intrs.shape} != {(V, T, 3, 3)}")
    if extrs.shape != (V, T, 3, 4):
        raise ValueError(f"extrs shape {extrs.shape} != {(V, T, 3, 4)}")
    if query_points.ndim != 2 or query_points.shape[1] != 4:
        raise ValueError(f"query_points shape {query_points.shape} must be (N, 4)")
    valid = float((depths > 0).mean())
    return {
        "views": V, "frames": T, "height": H, "width": W,
        "queries": int(len(query_points)),
        "valid_depth_fraction": valid,
        "finite_tracks_inputs": bool(np.isfinite(intrs).all() and np.isfinite(extrs).all()),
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
    ap.add_argument("--scene", type=Path, required=True, help="COLMAP sparse model dir (undistorted)")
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

    cameras = load_colmap_cameras(args.scene)
    by_name = {c["name"]: c for c in cameras}
    rows = read_manifest(args.manifest)
    rgbs, depths, intrs, extrs = assemble(rows, args.images, args.depths, by_name, args.allow_zero_depth)

    scale = 1.0
    if not args.no_normalize:
        scale = normalization_scale(extrs, args.target_radius)
    if np.any(depths > 0):
        qp = sample_query_points(depths, intrs, extrs, count=args.num_queries)
    elif args.allow_zero_depth:
        # Dry structural check: no depth anywhere, so there is
        # nothing to sample from. Grid placeholders keep the bundle
        # shape honest instead of crashing the flag's only use case.
        qp = grid_query_points(
            intrs, extrs, rgbs.shape[-2:], count=args.num_queries)
    else:
        qp = sample_query_points(depths, intrs, extrs, count=args.num_queries)
    depths, extrs, qp = apply_scale(depths, extrs, qp, scale)

    report = validate_bundle(rgbs, depths, intrs, extrs, qp)
    report.update({"mode": args.mode, "normalization_scale": scale,
                   "note": "monocular mode is pipeline validation only, not dynamic multi-view tracking"
                   if args.mode == "monocular" else "synchronized multi-view scene"})
    np.savez(args.out_prefix.with_suffix(".npz"), rgbs=rgbs, depths=depths,
             intrs=intrs, extrs=extrs, query_points=qp)
    view_names = [f"view{v}" for v in range(rgbs.shape[0])]
    # Pickle output: see the module docstring. The file is only
    # safe for a consumer that trusts its source completely.
    with open(args.out_prefix.with_suffix(".pkl"), "wb") as f:
        pickle.dump(bundle_to_scene_pkl(rgbs, depths, intrs, extrs, view_names), f)
    args.out_prefix.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

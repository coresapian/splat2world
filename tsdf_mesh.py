"""TSDF mesh stage for splat2world: depths rendered from the trained
FasterGS splat, fused into a mesh with Open3D's scalable TSDF volume.

Why this route: the FasterGS trainer (a method plugin for the NeRFICG
framework) exports a standard Gaussian splat (final.ply) but its own
renderer returns only colour images, no depths, so depths are rendered
from the trained splat itself with gsplat, whose rasterizer returns
expected depth and accumulated opacity per pixel. Pixels whose
accumulated opacity is below the threshold (default 0.5) are masked out
as unreliable. Cameras are the undistorted COLMAP cameras (PINHOLE) the
splat was trained with, read with pycolmap, at the same image scale
factor training used.

Fusion uses Open3D's ScalableTSDFVolume. When --voxel-length is 0 (the
default) the voxel length is derived from a robust scene extent:
camera centres (exact) combined with the 1st-99th percentile range
of opacity-filtered splat means, so one distant floater Gaussian
cannot coarsen the voxel grid for the whole scene. The voxel length
is robust extent / 512, with the truncation distance at 4x the voxel
length. Both the raw and robust extents are printed and written to
a JSON record beside the output mesh.

This script is NOT standard-library only: it needs gsplat, Open3D,
pycolmap, torch and plyfile in the Python that runs it (the FasterGS
environment on the target machine has them; see SETUP.md). The
orchestrator's check_tools verifies all five imports in the
configured Python before any stage runs. It is a
pipeline stage invoked by orchestrator.py, not a fallback: any missing
dependency, missing input, or empty fusion raises and fails the stage.

Output: a single triangle mesh PLY at --output (the file the
orchestrator exports as geometry/high_quality_mesh.ply), plus a JSON
record at <output>.json with the fusion settings and counts.

Intermediates are saved as well, not discarded (David 2026-12-02):
every per-view intermediate the fusion computes is written to the
depth directory (default <output directory>/depths, override with
--depth-dir), one set per view, named by view index and image stem
(the index prefix keeps two views whose image names share a stem
from overwriting each other):
  <NNNN>-<stem>.depth.npy  masked depth actually fused (float32,
                           invalid pixels 0, exactly the array that
                           goes into the TSDF volume)
  <NNNN>-<stem>.depth_raw.npy  expected depth before opacity masking
  <NNNN>-<stem>.opacity.npy    accumulated opacity per pixel (float32)
  <NNNN>-<stem>.valid.npy      boolean mask: opacity >= threshold and
                           depth > 0
  index.json               per-view image name, file names, image
                           size, intrinsic matrix K, world-to-camera
                           matrix, valid-pixel fraction, plus the
                           fusion settings the maps were made with
These maps are what downstream stages (for example the MVTracker
adapter) consume, so a fusion never has to be re-rendered just to
recover them. Saving can be turned off only explicitly, with
--no-save-intermediates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _load_splat(path: Path):
    """Load a standard 3DGS PLY: means, scales, rotations, opacities, colours.

    Returns a dict of torch tensors on CUDA. Uses only the property
    layout every 3DGS trainer export shares (x/y/z, scale_*, rot_*,
    opacity, f_dc_*), which is the layout the FasterGS export writes.
    """
    import numpy as np
    import torch
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    try:
        vertex = ply["vertex"]
    except KeyError:
        raise ValueError(f"splat PLY has no vertex element: {path}") from None
    if len(vertex.data) == 0:
        raise ValueError(f"splat PLY has no Gaussians (empty vertex element): {path}")
    names = set(vertex.data.dtype.names or ())
    required = {"x", "y", "z", "opacity",
                "scale_0", "scale_1", "scale_2",
                "rot_0", "rot_1", "rot_2", "rot_3",
                "f_dc_0", "f_dc_1", "f_dc_2"}
    missing = required - names
    if missing:
        raise ValueError(f"splat PLY is missing properties: {sorted(missing)}")

    def column(name):
        return torch.tensor(
            np.asarray(vertex[name], dtype=np.float32)
        )

    means = torch.stack([column("x"), column("y"), column("z")], dim=1)
    scales = torch.exp(torch.stack(
        [column("scale_0"), column("scale_1"), column("scale_2")], dim=1))
    quats = torch.stack(
        [column("rot_0"), column("rot_1"), column("rot_2"), column("rot_3")],
        dim=1)
    quats = quats / quats.norm(dim=1, keepdim=True).clamp_min(1e-12)
    opacities = torch.sigmoid(column("opacity"))
    colours = 0.5 + 0.28209479177387814 * torch.stack(
        [column("f_dc_0"), column("f_dc_1"), column("f_dc_2")], dim=1)
    colours = colours.clamp(0.0, 1.0)
    return {
        "means": means.cuda(),
        "scales": scales.cuda(),
        "quats": quats.cuda(),
        "opacities": opacities.cuda(),
        "colours": colours.cuda(),
    }


def _cam_from_world_matrix(image):
    """World-to-camera matrix for one pycolmap image, across API shapes.

    pycolmap changed cam_from_world between a method and a property
    across 3.x releases, and Rigid3d.matrix has the same variance in
    some builds. Accept either shape at both levels instead of
    assuming one release's spelling.
    """
    import numpy as np
    transform = image.cam_from_world
    if callable(transform):
        transform = transform()
    matrix = transform.matrix
    if callable(matrix):
        matrix = matrix()
    return np.asarray(matrix, dtype=np.float64)


def _robust_extent(centres, means, opacities=None, opacity_threshold=0.5):
    """(robust_extent, raw_extent) from camera centres and splat means.

    Raw extent is the plain max-minus-min spread over centres and all
    means: one floater Gaussian at 100x the scene distance makes it
    100x too large, which is why the voxel length must not come from
    it. The robust extent keeps the camera centres exactly (they are
    measured, never outliers) and bounds the means by their
    1st-99th percentile range per axis, restricted to means whose
    opacity reaches the fusion threshold when opacities are given.
    """
    import numpy as np
    centres = np.asarray(centres, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    all_points = np.concatenate([centres, means], axis=0)
    finite_points = all_points[np.isfinite(all_points).all(axis=1)]
    if len(finite_points):
        raw = float(
            (finite_points.max(axis=0) - finite_points.min(axis=0)).max())
    else:
        raw = 0.0
    usable = means
    if opacities is not None:
        mask = np.asarray(opacities, dtype=np.float64) >= opacity_threshold
        if bool(mask.any()):
            usable = means[mask]
    finite = usable[np.isfinite(usable).all(axis=1)]
    if len(finite):
        low = np.percentile(finite, 1.0, axis=0)
        high = np.percentile(finite, 99.0, axis=0)
        robust_min = np.minimum(centres.min(axis=0), low)
        robust_max = np.maximum(centres.max(axis=0), high)
        robust = float((robust_max - robust_min).max())
    else:
        robust = float((centres.max(axis=0) - centres.min(axis=0)).max())
    return robust, raw


def _cameras(scene_dir: Path, scale_factor: float):
    """Undistorted COLMAP cameras + poses from the scene's sparse model.

    Returns a list of dicts with the intrinsic matrix K (scaled), image
    size, and the world-to-camera transform, in image name order.
    """
    import numpy as np
    import pycolmap

    sparse = scene_dir / "sparse" / "0"
    if not sparse.is_dir():
        sparse = scene_dir / "sparse"
    reconstruction = pycolmap.Reconstruction(str(sparse))
    views = []
    for image in reconstruction.images.values():
        camera = image.camera
        if camera.model.name != "PINHOLE":
            raise ValueError(
                f"camera {camera.camera_id} is {camera.model.name}, "
                "expected PINHOLE (run COLMAP image_undistorter first)"
            )
        fx, fy, cx, cy = camera.params
        width = int(round(camera.width * scale_factor))
        height = int(round(camera.height * scale_factor))
        K = np.array(
            [[fx * scale_factor, 0.0, cx * scale_factor],
             [0.0, fy * scale_factor, cy * scale_factor],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        world_to_cam = _cam_from_world_matrix(image)
        views.append(
            {
                "name": image.name,
                "K": K,
                "width": width,
                "height": height,
                "world_to_cam": world_to_cam,
            }
        )
    views.sort(key=lambda view: view["name"])
    if not views:
        raise ValueError(f"no images in COLMAP reconstruction at {sparse}")
    return views


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tsdf_mesh")
    parser.add_argument("--splat", required=True, type=Path)
    parser.add_argument("--scene", required=True, type=Path,
                        help="undistorted COLMAP scene (sparse/0 inside)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-scale-factor", type=float, default=0.5)
    parser.add_argument("--opacity-threshold", type=float, default=0.5)
    parser.add_argument("--voxel-length", type=float, default=0.0,
                        help="0 = derive from the robust scene extent")
    parser.add_argument("--depth-dir", type=Path, default=None,
                        help="where per-view intermediates are saved "
                             "(default: <output directory>/depths)")
    parser.add_argument("--no-save-intermediates", action="store_true",
                        help="do not save per-view depth/opacity/mask maps")
    args = parser.parse_args(argv)
    # The orchestrator validates its own copies of these values in
    # Config; this stage is also runnable standalone, so it must
    # reject the same bad values itself instead of rendering a full
    # pass before failing (or silently treating a negative voxel
    # length as "derive").
    if not math.isfinite(args.image_scale_factor) \
            or not 0.0 < args.image_scale_factor <= 1.0:
        raise ValueError(
            "image_scale_factor must be in (0, 1], "
            f"got {args.image_scale_factor!r}")
    if not math.isfinite(args.opacity_threshold) \
            or not 0.0 <= args.opacity_threshold <= 1.0:
        raise ValueError(
            "opacity_threshold must be between 0 and 1, "
            f"got {args.opacity_threshold!r}")
    if not math.isfinite(args.voxel_length) or args.voxel_length < 0.0:
        raise ValueError(
            "voxel_length must be zero (derive from the robust scene "
            f"extent) or positive, got {args.voxel_length!r}")

    import numpy as np
    import open3d as o3d
    import torch
    from gsplat.rendering import rasterization

    if not args.splat.is_file():
        raise FileNotFoundError(f"trained splat not found: {args.splat}")
    splat = _load_splat(args.splat)
    views = _cameras(args.scene, args.image_scale_factor)
    print(f"[tsdf_mesh] {len(views)} views, "
          f"{splat['means'].shape[0]} Gaussians", flush=True)

    # Scene extent from camera centres and splat means: the measured
    # size the voxel length is derived from.
    centres = []
    for view in views:
        rotation = view["world_to_cam"][:3, :3]
        translation = view["world_to_cam"][:3, 3]
        centres.append(-rotation.T @ translation)
    centres_np = np.stack(centres)
    means_np = splat["means"].detach().cpu().numpy()
    opacities_np = splat["opacities"].detach().cpu().numpy()
    extent, raw_extent = _robust_extent(
        centres_np, means_np, opacities_np,
        opacity_threshold=args.opacity_threshold)
    if not math.isfinite(extent) or extent <= 0.0:
        raise ValueError(f"scene extent is not usable: {extent}")
    voxel_length = args.voxel_length if args.voxel_length > 0.0 else extent / 512.0
    sdf_trunc = 4.0 * voxel_length
    print(f"[tsdf_mesh] scene extent {extent:.3f} (raw {raw_extent:.3f}), "
          f"voxel length {voxel_length:.5f}, truncation {sdf_trunc:.5f}",
          flush=True)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )

    save_intermediates = not args.no_save_intermediates
    depth_dir = args.depth_dir or (args.output.parent / "depths")
    if save_intermediates:
        depth_dir.mkdir(parents=True, exist_ok=True)
        print(f"[tsdf_mesh] saving per-view intermediates to {depth_dir}",
              flush=True)
    intermediate_index = []

    def _write_intermediate_index(complete: bool) -> Path:
        index_path = depth_dir / "index.json"
        index_path.write_text(
            json.dumps(
                {
                    "depth_renderer": "gsplat (expected depth + accumulated opacity)",
                    "opacity_threshold": args.opacity_threshold,
                    "image_scale_factor": args.image_scale_factor,
                    "scene_extent": extent,
                    "voxel_length": voxel_length,
                    "complete": complete,
                    "views": intermediate_index,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return index_path

    masked_pixels = 0
    total_pixels = 0
    # No gradients are ever used: without no_grad, autograd keeps
    # every view's rasterization graph alive and a long scene
    # exhausts a 16 GB card.
    with torch.no_grad():
        for index, view in enumerate(views):
            K_torch = torch.tensor(
                view["K"], dtype=torch.float32, device="cuda").unsqueeze(0)
            viewmat = torch.tensor(
                view["world_to_cam"], dtype=torch.float32,
                device="cuda").unsqueeze(0)
            _colours, alphas, _meta = rasterization(
                means=splat["means"],
                quats=splat["quats"],
                scales=splat["scales"],
                opacities=splat["opacities"],
                colors=splat["colours"],
                viewmats=viewmat,
                Ks=K_torch,
                width=view["width"],
                height=view["height"],
                render_mode="ED",
                packed=False,
            )
            # "ED" renders expected depth in the colour channels and the
            # accumulated opacity in alphas.
            depth_raw = _colours[0, ..., 0].detach().cpu().numpy().astype(np.float32)
            opacity = alphas[0, ..., 0].detach().cpu().numpy().astype(np.float32)
            valid = (opacity >= args.opacity_threshold) & (depth_raw > 0.0)
            masked_pixels += int((~valid).sum())
            total_pixels += int(valid.size)
            depth = np.where(valid, depth_raw, 0.0).astype(np.float32)

            if save_intermediates:
                stem = f"{index:04d}-{Path(view['name']).stem}"
                files = {
                    "depth": f"{stem}.depth.npy",
                    "depth_raw": f"{stem}.depth_raw.npy",
                    "opacity": f"{stem}.opacity.npy",
                    "valid": f"{stem}.valid.npy",
                }
                np.save(depth_dir / files["depth"], depth)
                np.save(depth_dir / files["depth_raw"], depth_raw)
                np.save(depth_dir / files["opacity"], opacity)
                np.save(depth_dir / files["valid"], valid)
                intermediate_index.append(
                    {
                        "image": view["name"],
                        "files": files,
                        "width": view["width"],
                        "height": view["height"],
                        "K": view["K"].tolist(),
                        "world_to_cam": view["world_to_cam"].tolist(),
                        "valid_fraction": float(valid.mean()),
                    }
                )
                _write_intermediate_index(complete=False)

            depth_image = o3d.geometry.Image(depth)
            extrinsic = np.eye(4)
            extrinsic[:3, :4] = view["world_to_cam"]
            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                view["width"], view["height"],
                view["K"][0, 0], view["K"][1, 1],
                view["K"][0, 2], view["K"][1, 2],
            )
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(
                    np.zeros(
                        (view["height"], view["width"], 3), dtype=np.uint8)
                ),
                depth_image,
                depth_scale=1.0,
                depth_trunc=extent,
                convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, intrinsic, extrinsic)
            print(f"[tsdf_mesh] fused view {index + 1}/{len(views)} "
                  f"({view['name']})", flush=True)

    mesh = volume.extract_triangle_mesh()
    vertices = len(mesh.vertices)
    faces = len(mesh.triangles)
    print(f"[tsdf_mesh] mesh: {vertices} vertices, {faces} faces",
          flush=True)
    if vertices == 0 or faces == 0:
        raise RuntimeError("TSDF fusion produced an empty mesh")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(args.output), mesh):
        raise RuntimeError(f"failed to write mesh: {args.output}")

    record = {
        "splat": str(args.splat),
        "scene": str(args.scene),
        "output": str(args.output),
        "views": len(views),
        "image_scale_factor": args.image_scale_factor,
        "opacity_threshold": args.opacity_threshold,
        "scene_extent": extent,
        "scene_extent_raw": raw_extent,
        "voxel_length": voxel_length,
        "sdf_trunc": sdf_trunc,
        "masked_pixels": masked_pixels,
        "total_pixels": total_pixels,
        "vertex_count": vertices,
        "face_count": faces,
        "depth_renderer": "gsplat (expected depth + accumulated opacity)",
        "fusion": "Open3D ScalableTSDFVolume",
        "intermediates_saved": save_intermediates,
        "depth_dir": str(depth_dir) if save_intermediates else None,
        "intermediate_views": len(intermediate_index) if save_intermediates else 0,
    }
    if save_intermediates:
        index_path = _write_intermediate_index(complete=True)
        print(f"[tsdf_mesh] intermediate index written to {index_path}",
              flush=True)
    record_path = args.output.with_suffix(args.output.suffix + ".json")
    record_path.write_text(json.dumps(record, indent=2) + "\n",
                           encoding="utf-8")
    print(f"[tsdf_mesh] record written to {record_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

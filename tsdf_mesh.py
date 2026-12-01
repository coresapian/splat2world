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
default) the voxel length is derived from the measured scene extent
(the largest spread of camera centres and splat means): extent / 512,
with the truncation distance at 4x the voxel length. The values actually
used are printed and written to a JSON record beside the output mesh.

This script is NOT standard-library only: it needs gsplat, Open3D,
pycolmap and torch in the Python that runs it (the FasterGS
environment on the target machine has them; see SETUP.md). It is a
pipeline stage invoked by orchestrator.py, not a fallback: any missing
dependency, missing input, or empty fusion raises and fails the stage.

Output: a single triangle mesh PLY at --output (the file the
orchestrator exports as geometry/high_quality_mesh.ply), plus a JSON
record at <output>.json with the fusion settings and counts.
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
    vertex = ply["vertex"]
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
        world_to_cam = image.cam_from_world().matrix()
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
                        help="0 = derive from measured scene extent")
    args = parser.parse_args(argv)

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
    all_points = np.concatenate([centres_np, means_np], axis=0)
    extent = float((all_points.max(axis=0) - all_points.min(axis=0)).max())
    if not math.isfinite(extent) or extent <= 0.0:
        raise ValueError(f"scene extent is not usable: {extent}")
    voxel_length = args.voxel_length if args.voxel_length > 0.0 else extent / 512.0
    sdf_trunc = 4.0 * voxel_length
    print(f"[tsdf_mesh] scene extent {extent:.3f}, voxel length "
          f"{voxel_length:.5f}, truncation {sdf_trunc:.5f}", flush=True)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )

    masked_pixels = 0
    total_pixels = 0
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
        depth = _colours[0, ..., 0].detach().cpu().numpy()
        opacity = alphas[0, ..., 0].detach().cpu().numpy()
        valid = (opacity >= args.opacity_threshold) & (depth > 0.0)
        masked_pixels += int((~valid).sum())
        total_pixels += int(valid.size)
        depth = np.where(valid, depth, 0.0).astype(np.float32)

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
        "voxel_length": voxel_length,
        "sdf_trunc": sdf_trunc,
        "masked_pixels": masked_pixels,
        "total_pixels": total_pixels,
        "vertex_count": vertices,
        "face_count": faces,
        "depth_renderer": "gsplat (expected depth + accumulated opacity)",
        "fusion": "Open3D ScalableTSDFVolume",
    }
    record_path = args.output.with_suffix(args.output.suffix + ".json")
    record_path.write_text(json.dumps(record, indent=2) + "\n",
                           encoding="utf-8")
    print(f"[tsdf_mesh] record written to {record_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

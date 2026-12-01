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
default) the voxel length is derived automatically, with the truncation
distance at 4x the voxel length. Auto derivation has two modes, chosen
with --extent-mode:

- "subject" (the default): the extent comes from the subject region,
  the part of the scene the capture actually looks at. The subject box
  is derived from the cameras and the splat (see subject_extent): the
  least-squares convergence point of the camera forward rays, the
  inner half of the opacity-filtered splat means by distance to that
  point, and that core's per-axis 1st-99th percentile range, expanded
  on every side by a margin of one eighth of the core extent (see
  subject_extent: the tight percentile box clips a subject whose own
  frame is tilted against the world axes). The voxel length is the
  core box's largest side / 512, decoupled from the margin: fusion
  integrates only depth samples whose back-projected point falls
  inside the expanded box (expanded again by the truncation
  distance), so the margin buys coverage while the fine voxel is
  spent on the subject instead of the whole terrain. Deriving the
  voxel from the expanded box instead coupled coverage to resolution
  and cost the finer voxel the margin was meant to preserve
  (RESULTS12 in the prop prototype record). Deriving from the whole
  splat extent instead put this scene's voxel at 0.311 units and fused
  its central structure at 18 voxels across, with no edges left to
  measure (RESULTS10 in the prop prototype record).
- "scene": the previous behaviour, kept reachable on purpose. The
  extent is the measured scene extent (the largest spread of camera
  centres and splat means) and the voxel length is extent / 512, with
  no restriction on which depth samples integrate.

An explicit --voxel-length above 0 always wins over both modes and
also integrates without restriction. The values actually used are
printed and written to a JSON record beside the output mesh.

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


def _as_view_matrix(matrix):
    """4x4 float64 view matrix from a pycolmap cam_from_world matrix.

    pycolmap's cam_from_world().matrix() returns a 3x4 matrix in
    current versions; gsplat's rasterization asserts a 4x4 view
    matrix, so the 3x4 form is padded into an identity 4x4 (the
    identical fix instance_recon.py already carries). A 4x4 input is
    returned unchanged; any other shape raises.
    """
    import numpy as np

    result = np.asarray(matrix, dtype=np.float64)
    if result.shape == (4, 4):
        return result.copy()
    if result.shape == (3, 4):
        padded = np.eye(4, dtype=np.float64)
        padded[:3, :4] = result
        return padded
    raise ValueError(
        f"cam_from_world matrix has shape {result.shape}, expected "
        "(3, 4) or (4, 4)"
    )


def focal_point(centres, forwards):
    """Least-squares point closest to all camera forward rays.

    The point a walkaround or orbit capture looks at: minimises the
    sum of squared perpendicular distances to the ray from each camera
    centre along its forward direction. Falls back to the mean camera
    centre if the normal equations are singular (for example a single
    camera, whose rays cannot define a convergence point).
    """
    import numpy as np

    centres = np.asarray(centres, dtype=np.float64)
    forwards = np.asarray(forwards, dtype=np.float64)
    normal = np.zeros((3, 3))
    rhs = np.zeros(3)
    for centre, forward in zip(centres, forwards):
        norm = float(np.linalg.norm(forward))
        if not math.isfinite(norm) or norm <= 0.0:
            continue
        unit = forward / norm
        projector = np.eye(3) - np.outer(unit, unit)
        normal += projector
        rhs += projector @ centre
    try:
        return np.linalg.solve(normal, rhs)
    except np.linalg.LinAlgError:
        return centres.mean(axis=0)


SUBJECT_BOX_MARGIN_FRACTION = 0.125


def subject_margin(core_extent,
                   fraction=SUBJECT_BOX_MARGIN_FRACTION):
    """Per-side margin (world units) added to the subject core box.

    The margin is a stated fraction of the core extent (the tight
    box's largest side), the same on every side and every axis, so a
    subject tilted against the world axes gains cover uniformly.
    """
    return float(fraction) * float(core_extent)


def expand_box(box_min, box_max, margin):
    """(box_min, box_max) grown by margin on every side."""
    import numpy as np

    margin = float(margin)
    return (np.asarray(box_min, dtype=np.float64) - margin,
            np.asarray(box_max, dtype=np.float64) + margin)


def margin_from_expanded_extent(
        expanded_extent, fraction=SUBJECT_BOX_MARGIN_FRACTION):
    """Recover the per-side margin from an expanded extent.

    The expanded box's largest side is the core extent plus two
    margins, and the margin is a fraction of the core extent, so the
    margin is fraction / (1 + 2 * fraction) of the expanded extent.
    """
    fraction = float(fraction)
    return fraction * float(expanded_extent) / (1.0 + 2.0 * fraction)


def subject_extent(centres, forwards, means, opacities=None,
                   opacity_threshold=0.5,
                   margin_fraction=SUBJECT_BOX_MARGIN_FRACTION):
    """Subject box for a capture.

    Returns (box_min, box_max, core_extent, expanded_extent, focal).

    The subject is what the capture looks at. The focal point is the
    forward rays' convergence point (focal_point). The subject core is
    the inner half of the finite splat means by distance to the focal
    point (distance at or below the median distance), restricted to
    means whose opacity reaches the fusion threshold when opacities
    are given, exactly the filter robust_extent in instance_recon.py
    applies. The core box is the core's per-axis 1st-99th percentile
    range, the same robust percentile idiom as robust_extent.

    The returned box is the core box expanded on every side by
    subject_margin (margin_fraction of the core extent, one eighth by
    default): fusion is restricted to that expanded box. The two
    extents are returned separately because they now have separate
    jobs: the derived voxel length (core extent / 512) comes from the
    UNEXPANDED core box, while coverage comes from the expanded box.
    Deriving the voxel from the expanded box coupled the margin to
    the resolution (measured on the DJI village scene, RESULTS12 in
    the prop prototype record: margin one eighth raised the voxel
    0.0149 to 0.0187, and the coarser mesh's fitted circles failed a
    residual acceptance the finer mesh's candidates passed). The
    margin exists because the tight percentile
    box of an inner-half core clips the subject itself when the
    subject's own frame is tilted against the world axes: measured on
    the DJI village scene (RESULTS11 in the prop prototype record),
    the un-margined box contained only 91.0% of the tower's slab rim
    circle and left everything below the slab's local z -0.43 outside
    the fused region, while a margin of one sixteenth of the extent
    already recovered every measured landmark circle in full. One
    eighth doubles that measured minimum and keeps the derived voxel
    at 0.0187 on that scene, well under the 0.05 the derivation targets.

    A whole-scene percentile range is not a substitute: on the DJI
    village scene robust_extent measures 109 units (voxel 0.213)
    because terrain fills the percentiles, while the subject core
    measures about 9 units (voxel about 0.018).
    """
    import numpy as np

    centres = np.asarray(centres, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    focal = focal_point(centres, forwards)
    usable = means
    if opacities is not None:
        mask = np.asarray(opacities, dtype=np.float64) >= opacity_threshold
        if bool(mask.any()):
            usable = means[mask]
    finite = usable[np.isfinite(usable).all(axis=1)]
    if not len(finite):
        raise ValueError("no finite splat means to derive a subject from")
    distances = np.linalg.norm(finite - focal, axis=1)
    core = finite[distances <= float(np.median(distances))]
    if not len(core):
        raise ValueError("subject core is empty")
    box_min = np.percentile(core, 1.0, axis=0)
    box_max = np.percentile(core, 99.0, axis=0)
    core_extent = float((box_max - box_min).max())
    if not math.isfinite(core_extent) or core_extent <= 0.0:
        raise ValueError(f"subject extent is not usable: {core_extent}")
    box_min, box_max = expand_box(
        box_min, box_max, subject_margin(core_extent, margin_fraction))
    expanded_extent = float((box_max - box_min).max())
    return box_min, box_max, core_extent, expanded_extent, focal


# Which extent each voxel derivation mode divides by 512, named as
# the stage record's voxel_extent_source value. Subject mode derives
# from the subject CORE extent (unexpanded), decoupled from the
# fusion box margin.
VOXEL_EXTENT_SOURCES = {
    "explicit": "explicit",
    "scene": "scene_extent",
    "subject": "subject_core_extent",
}


def resolve_voxel_length(voxel_length, extent_mode, scene_extent,
                         subject_core_extent):
    """(voxel_length, mode_used) for the fusion.

    An explicit voxel length above 0 always wins, in either mode.
    Otherwise "scene" derives from the whole scene extent and
    "subject" from the subject CORE extent (the unexpanded subject
    box's largest side), both as extent / 512. The expanded subject
    box restricts which samples fuse; it never sets the voxel.
    """
    if voxel_length > 0.0:
        return float(voxel_length), "explicit"
    if extent_mode == "scene":
        return float(scene_extent) / 512.0, "scene"
    if extent_mode == "subject":
        return float(subject_core_extent) / 512.0, "subject"
    raise ValueError(f"unknown extent mode: {extent_mode!r}")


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
        world_to_cam = _as_view_matrix(image.cam_from_world().matrix())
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
                        help="0 = derive automatically (see --extent-mode); "
                             "an explicit value always wins and integrates "
                             "without a subject restriction")
    parser.add_argument("--extent-mode", choices=("subject", "scene"),
                        default="subject",
                        help="auto derivation source when --voxel-length "
                             "is 0: 'subject' (default) derives from the "
                             "subject region and fuses only that region; "
                             "'scene' is the previous whole-scene extent "
                             "derivation with unrestricted fusion")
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
    # size of the whole scene, kept for the record and for the "scene"
    # derivation mode.
    centres = []
    forwards = []
    for view in views:
        rotation = view["world_to_cam"][:3, :3]
        translation = view["world_to_cam"][:3, 3]
        centres.append(-rotation.T @ translation)
        forwards.append(rotation.T @ np.array([0.0, 0.0, 1.0]))
    centres_np = np.stack(centres)
    means_np = splat["means"].detach().cpu().numpy()
    all_points = np.concatenate([centres_np, means_np], axis=0)
    extent = float((all_points.max(axis=0) - all_points.min(axis=0)).max())
    if not math.isfinite(extent) or extent <= 0.0:
        raise ValueError(f"scene extent is not usable: {extent}")

    # Voxel derivation. The subject box is computed only when the
    # derivation can use it (auto + subject mode); subject_box is not
    # None exactly when fusion is restricted to the subject region.
    subject_box = None
    subject_core_extent = None
    subject_expanded_extent = None
    subject_focal = None
    if args.voxel_length <= 0.0 and args.extent_mode == "subject":
        opacities_np = splat["opacities"].detach().cpu().numpy()
        box_min, box_max, subject_core_extent, \
            subject_expanded_extent, subject_focal = \
            subject_extent(
                centres_np, np.stack(forwards), means_np, opacities_np,
                opacity_threshold=args.opacity_threshold,
            )
        subject_box = (box_min, box_max)
    voxel_length, voxel_mode = resolve_voxel_length(
        args.voxel_length, args.extent_mode, extent, subject_core_extent
    )
    sdf_trunc = 4.0 * voxel_length
    print(f"[tsdf_mesh] scene extent {extent:.3f}, voxel length "
          f"{voxel_length:.5f} (mode {voxel_mode}), truncation "
          f"{sdf_trunc:.5f}", flush=True)
    if subject_box is not None:
        print(f"[tsdf_mesh] subject core extent "
              f"{subject_core_extent:.3f}, expanded extent "
              f"{subject_expanded_extent:.3f}, box min "
              f"{np.round(subject_box[0], 3).tolist()}, max "
              f"{np.round(subject_box[1], 3).tolist()}, focal "
              f"{np.round(subject_focal, 3).tolist()}", flush=True)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )

    masked_pixels = 0
    subject_masked_pixels = 0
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
        if subject_box is not None:
            # Subject mode: keep only depth samples whose
            # back-projected world point falls inside the subject
            # box, expanded by the truncation distance so surfaces on
            # the box boundary keep their full truncation band.
            rotation = view["world_to_cam"][:3, :3]
            translation = view["world_to_cam"][:3, 3]
            centre = -rotation.T @ translation
            columns, rows = np.meshgrid(
                np.arange(view["width"]), np.arange(view["height"]))
            pixels = np.stack(
                [columns, rows, np.ones_like(columns)], axis=-1)
            rays = pixels @ np.linalg.inv(view["K"]).T
            points = (rays * depth[..., None]) @ rotation.T + centre
            inside = (
                (points >= subject_box[0] - sdf_trunc).all(axis=-1)
                & (points <= subject_box[1] + sdf_trunc).all(axis=-1)
            )
            subject_masked_pixels += int((valid & ~inside).sum())
            valid &= inside
        masked_pixels += int((~valid).sum())
        total_pixels += int(valid.size)
        depth = np.where(valid, depth, 0.0).astype(np.float32)

        depth_image = o3d.geometry.Image(depth)
        extrinsic = np.eye(4)
        extrinsic[:3, :4] = view["world_to_cam"][:3, :4]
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
        "extent_mode": voxel_mode,
        "subject_extent": subject_expanded_extent,
        "subject_core_extent": subject_core_extent,
        "subject_expanded_extent": subject_expanded_extent,
        "subject_box_margin_fraction": (
            SUBJECT_BOX_MARGIN_FRACTION if subject_box is not None
            else None
        ),
        "subject_box_margin": (
            (subject_expanded_extent - subject_core_extent) / 2.0
            if subject_box is not None else None
        ),
        "voxel_extent_source": VOXEL_EXTENT_SOURCES[voxel_mode],
        "subject_box_min": (
            subject_box[0].tolist() if subject_box is not None else None
        ),
        "subject_box_max": (
            subject_box[1].tolist() if subject_box is not None else None
        ),
        "subject_focal_point": (
            subject_focal.tolist() if subject_focal is not None else None
        ),
        "voxel_length": voxel_length,
        "sdf_trunc": sdf_trunc,
        "masked_pixels": masked_pixels,
        "subject_masked_pixels": subject_masked_pixels,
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

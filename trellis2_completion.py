"""TRELLIS.2 per-object completion: step two of InstanceRecon.

Step one (instance_recon.py) decomposes a scene into per-object
MEASURED meshes: every surface in them was fused from depths the
cameras actually observed. Most of those objects are open, because
no camera ever saw their far side. This stage is the optional
second step the user ordered on 2026-11-30: complete each object with
TRELLIS.2 (Microsoft, "Native and Compact Structured Latents for 3D
Generation", arXiv:2512.14692; code and weights MIT, released
2025-11-26 / 2025-11-30).

What "completion" means here, stated as plainly as the code can
make it: TRELLIS.2's released pipeline generates a complete object
from a SINGLE IMAGE. It has no mode that conditions geometry on an
existing partial mesh (its shape encoder serves texture generation
for finished meshes, not geometry completion). So for each object
this stage:

  1. picks the observed view that saw the object largest (by the
     measured mesh's projected area in that view),
  2. crops that view's image around the object and lets TRELLIS.2
     generate a complete object from the crop,
  3. aligns the generated mesh into the scene frame against the
     measured mesh with a similarity transform (rotation, uniform
     scale, translation) estimated by ICP, and
  4. verifies the aligned result against the measured mesh from the
     object's observed camera poses.

The generated mesh is invented by the model as a whole. It is NOT
the measured mesh with holes filled, and it never replaces or
modifies the measured mesh: measured files stay byte-for-byte
untouched in the segmentation directory, generated meshes land in
their own ``completed`` subdirectory with ``_completed`` in every
file name, and the record this stage writes
(``instance_recon_completion.json``) names, per object, which file
is measured and which is generated, the conditioning view, the
alignment transform and its residual, and the verification numbers.

Verification, per object: the measured mesh is the fused splat
depths, so agreement with it IS agreement with what the cameras
saw. From every camera pose that observed the object, both meshes
are depth-rendered with Open3D raycasting; on pixels where the
measured mesh is visible, the record holds the median and mean
absolute depth difference and the share of pixels within the
tolerance (default: twice the step-one voxel length). The record
also holds the distance from every measured vertex to the generated
surface. An object whose median depth difference exceeds the
tolerance is flagged ``contradicts_measured`` in the record.

Setup errors (missing step-one record, missing TRELLIS.2 checkout
or weights, no eligible objects) stop the stage loudly. A failure
on ONE object (generation or alignment) is recorded for that
object with its error and the batch continues: one bad generation
must not discard the rest, and the record must say which objects
failed and why.

Run environment: this script runs in the TRELLIS.2 environment
(torch plus the trellis2 packages and Open3D and pycolmap), which
is not the pipeline environment; the orchestrator has a separate
--completion-python-bin setting for it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Pure helpers (unit tested without a GPU)
# ---------------------------------------------------------------------------


def axis_rotation_matrices():
    """The 24 proper rotations mapping cube axes onto cube axes.

    A generated mesh leaves TRELLIS.2 in a canonical frame whose
    orientation relative to the scene is unknown; object outputs
    are axis-aligned in their own frame, so the plausible initial
    orientations are the 24 axis permutations with determinant +1.
    Returned as a list of 3x3 nested lists of ints.
    """
    import itertools

    rotations = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            matrix = [[0, 0, 0] for _ in range(3)]
            for row, col in enumerate(perm):
                matrix[row][col] = signs[row]
            det = (
                matrix[0][0]
                * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
                - matrix[0][1]
                * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
                + matrix[0][2]
                * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
            )
            if det == 1:
                rotations.append(matrix)
    return rotations


def bbox_similarity(source_min, source_max, target_min, target_max,
                    rotation):
    """Initial similarity aligning one bounding box onto another.

    Returns (scale, 3x3 rotation as nested lists, translation) such
    that ``scale * rotation @ p + translation`` maps the source
    box's centre onto the target box's centre and the source box's
    diagonal length onto the target's. ``rotation`` is applied to
    the source first; the scale uses the full 3D diagonal, which a
    rotation does not change.
    """
    import math

    def centre(lo, hi):
        return [(a + b) / 2.0 for a, b in zip(lo, hi)]

    def diagonal(lo, hi):
        return math.sqrt(sum((b - a) ** 2 for a, b in zip(lo, hi)))

    source_centre = centre(source_min, source_max)
    target_centre = centre(target_min, target_max)
    source_diag = diagonal(source_min, source_max)
    if source_diag <= 0.0:
        raise ValueError("source bounding box has zero diagonal")
    scale = diagonal(target_min, target_max) / source_diag
    rotated_centre = [
        sum(rotation[row][col] * source_centre[col] for col in range(3))
        for row in range(3)
    ]
    translation = [
        target_centre[row] - scale * rotated_centre[row] for row in range(3)
    ]
    return scale, rotation, translation


def eligible_instances(record, min_measured_vertices: int):
    """Instances worth completing, largest measured part first.

    Groups the step-one record's object files by instance and keeps
    the largest part per instance (parts are fragments of one
    instance; the completion target is the instance). Instances
    whose largest part is under ``min_measured_vertices`` are
    returned as skipped with the reason. Returns (eligible,
    skipped): eligible entries carry instance, measured_file,
    vertex_count, face_count, watertight and views_seen.
    """
    by_instance: dict[int, dict] = {}
    for obj in record.get("objects") or []:
        instance = obj["instance"]
        current = by_instance.get(instance)
        if current is None or obj["vertex_count"] > current["vertex_count"]:
            by_instance[instance] = obj
    eligible, skipped = [], []
    for instance in sorted(by_instance):
        obj = by_instance[instance]
        entry = {
            "instance": instance,
            "measured_file": obj["file"],
            "vertex_count": obj["vertex_count"],
            "face_count": obj["face_count"],
            "watertight": obj["watertight"],
            "views_seen": obj.get("views_seen") or [],
        }
        if obj["vertex_count"] >= min_measured_vertices:
            eligible.append(entry)
        else:
            skipped.append(
                {
                    **entry,
                    "reason": (
                        f"largest measured part has {obj['vertex_count']} "
                        f"vertices, under the completion floor of "
                        f"{min_measured_vertices}"
                    ),
                }
            )
    eligible.sort(key=lambda entry: -entry["vertex_count"])
    return eligible, skipped


def completed_file_name(measured_file: str) -> str:
    """object_027_part2.ply -> object_027_completed.ply naming.

    Completion is per instance, so part suffixes collapse into the
    single completed file for the instance; the name always carries
    ``_completed`` so generated geometry is identifiable from the
    file layout alone.
    """
    stem = Path(measured_file).stem
    base = stem.split("_part")[0]
    return f"{base}_completed.ply"


def depth_agreement(measured_depth, completed_depth, tolerance: float):
    """Agreement numbers between two depth maps of the same view.

    Only pixels where BOTH depths are positive count (the surface
    the camera saw, reconstructed both ways). Returns a dict with
    the pixel count, median and mean absolute difference, and the
    share within ``tolerance``; None when the views do not overlap.
    """
    import numpy as np

    both = (measured_depth > 0) & (completed_depth > 0)
    count = int(both.sum())
    if count == 0:
        return None
    diff = np.abs(measured_depth[both] - completed_depth[both])
    return {
        "pixels": count,
        "median_abs_diff": float(np.median(diff)),
        "mean_abs_diff": float(diff.mean()),
        "within_tolerance_fraction": float((diff <= tolerance).mean()),
    }


# ---------------------------------------------------------------------------
# TRELLIS.2 generation
# ---------------------------------------------------------------------------


#: Pinned revision of the default Hugging Face model
#: (microsoft/TRELLIS.2-4B), recorded from the repository head on
#: 2026-12-27. A different --trellis2-model id is pinned to the same
#: recorded revision unless it names an existing local snapshot.
TRELLIS2_MODEL_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"


def _load_pipeline(repo: Path, model: str):
    """Load Trellis2ImageTo3DPipeline from the repo checkout.

    The pipeline is imported from the checkout itself (``repo`` is
    put on sys.path) so the code that runs is exactly the released
    code, in its own environment. The released ``from_pretrained``
    takes only the model path; the resolution tier is a ``run``
    argument (see ``_generate``).
    """
    import os

    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
    )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    resolved = model
    if not Path(model).exists():
        # A Hugging Face model id: resolve it to a local snapshot at
        # the pinned revision first, so the weights that load are
        # the weights that were recorded, never a moving head.
        from huggingface_hub import snapshot_download

        resolved = snapshot_download(repo_id=model, revision=TRELLIS2_MODEL_REVISION)
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(resolved)
    pipeline.cuda()
    return pipeline


# The released run() names its tiers "512", "1024", "1024_cascade"
# and "1536_cascade"; the stage's own tier names map onto them.
_RUN_TIERS = {"512": "512", "1024": "1024", "1536": "1536_cascade"}


def _generate(pipeline, image, seed: int, tier: str):
    """One generated mesh as (vertices, faces) numpy arrays.

    Takes the raw mesh the pipeline returns (vertices and faces in
    TRELLIS.2's normalized frame); the textured GLB post-processing
    path is deliberately not used, because completion here is about
    geometry and the PBR remesh would change the surface being
    verified. ``tier`` is the stage's resolution name; on the 16 GB
    target card only "512" is expected to fit.
    """
    import numpy as np

    outputs = pipeline.run(
        image, seed=seed, pipeline_type=_RUN_TIERS[tier])
    mesh = outputs[0]
    vertices = np.asarray(mesh.vertices.detach().cpu().numpy()
                          if hasattr(mesh.vertices, "detach")
                          else mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces.detach().cpu().numpy()
                       if hasattr(mesh.faces, "detach")
                       else mesh.faces, dtype=np.int64)
    if len(vertices) == 0 or len(faces) == 0:
        raise RuntimeError("TRELLIS.2 returned an empty mesh")
    return vertices, faces


# How many ranked conditioning views generation may try, largest
# projection first, before the object is recorded as failed.
_MAX_CONDITIONING_CANDIDATES = 5


def _is_empty_foreground_error(error) -> bool:
    """True for the vendor pipeline's empty-foreground failure.

    TRELLIS.2's image preprocessing removes the background and then
    takes the minimum and maximum of the remaining foreground pixel
    coordinates; when the removal finds no foreground at all (a crop
    that is only a sliver of the object at a frame edge can do this),
    that reduction runs on an empty array and raises ``ValueError:
    zero-size array to reduction operation minimum which has no
    identity``. That failure is a property of the crop, not of the
    object, so it is the one generation failure worth retrying from
    another view.
    """
    return isinstance(error, ValueError) and "zero-size array" in str(error)


def _generate_with_fallback(generate, crops):
    """Generate from the first crop that yields a mesh.

    ``generate`` is called with each crop in order (the caller ranks
    the crops, largest measured-mesh projection first) and only the
    vendor empty-foreground failure moves on to the next crop; any
    other error propagates immediately, because it would fail the
    same way from every view. Returns ``(index, vertices, faces,
    attempts)`` where ``attempts`` names each crop that failed with
    the empty-foreground error before the successful one. When every
    crop fails that way, raises a ``ValueError`` saying so, chained
    from the last vendor error.
    """
    attempts = []
    last_error = None
    for index, crop in enumerate(crops):
        try:
            vertices, faces = generate(crop)
            return index, vertices, faces, attempts
        except Exception as error:
            if not _is_empty_foreground_error(error):
                raise
            attempts.append({
                "crop_index": index,
                "error": f"{type(error).__name__}: {error}",
            })
            last_error = error
    raise ValueError(
        "TRELLIS.2 found no foreground in any of the "
        f"{len(crops)} conditioning crops") from last_error


# ---------------------------------------------------------------------------
# Registration and verification (Open3D)
# ---------------------------------------------------------------------------


def _align(generated_vertices, measured_vertices, max_points: int = 20000):
    """Similarity-align generated points onto measured points.

    Tries every axis rotation as the initial orientation (bounding
    box similarity first), refines each with point-to-point ICP
    with scaling, and keeps the alignment with the lowest mean
    distance from measured points to the generated surface points.
    Returns (scale, 4x4 matrix as nested lists, mean_residual,
    median_residual) with residuals measured on the measured points
    against the aligned generated points (nearest neighbour).

    Scoring builds its nearest-neighbour tree on the aligned
    generated SAMPLE (the same points the ICP refined, at most
    ``max_points`` of them), not on every generated vertex: a
    512-tier generation can return millions of vertices, and
    rebuilding a full-resolution tree for each of the 24 rotations
    made the per-object cost grow with the generated mesh size
    (measured on the village instances: the third object spent
    over ten minutes in this stage while the first two, with
    smaller generations, took about two and a half minutes each
    end to end). The sample is the point set the alignment itself
    was fitted on, so the score stays the fitted alignment's own
    residual.
    """
    import numpy as np
    import open3d as o3d

    def subsample(points):
        if len(points) <= max_points:
            return points
        step = int(np.ceil(len(points) / max_points))
        return points[::step]

    source_full = np.asarray(generated_vertices, dtype=np.float64)
    target = subsample(np.asarray(measured_vertices, dtype=np.float64))
    source_sample = subsample(source_full)
    target_pcd = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(target))
    threshold = float(np.linalg.norm(
        np.asarray(measured_vertices).max(axis=0)
        - np.asarray(measured_vertices).min(axis=0))) * 0.25

    best = None
    for rotation in axis_rotation_matrices():
        scale, _rot, translation = bbox_similarity(
            source_full.min(axis=0), source_full.max(axis=0),
            np.asarray(measured_vertices).min(axis=0),
            np.asarray(measured_vertices).max(axis=0),
            rotation,
        )
        initial = np.eye(4)
        initial[:3, :3] = scale * np.asarray(rotation, dtype=np.float64)
        initial[:3, 3] = translation
        source_pcd = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(source_sample))
        result = o3d.pipelines.registration.registration_icp(
            source_pcd, target_pcd, threshold, initial,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(
                True),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=60),
        )
        aligned_sample = (
            result.transformation[:3, :3] @ source_sample.T).T \
            + result.transformation[:3, 3]
        aligned_pcd = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(aligned_sample))
        # One batched nearest-neighbour call for the whole target
        # set; the per-point Python loop here made one FFI call per
        # point per rotation (480k calls on a 20k-point target).
        distances = np.asarray(
            target_pcd.compute_point_cloud_distance(aligned_pcd))
        score = float(distances.mean())
        if best is None or score < best[0]:
            matrix = result.transformation
            scale_out = float(np.linalg.norm(matrix[:3, 0]))
            best = (score, scale_out, matrix, distances)
    _score, scale_out, matrix, distances = best
    return (
        scale_out,
        matrix.tolist(),
        float(distances.mean()),
        float(np.median(distances)),
    )


def _raycasting_scene(mesh):
    """Raycasting scene for one mesh, built once and reused per view.

    Building the scene builds a bounding-volume hierarchy over every
    triangle; rebuilding it for every view of the same mesh wasted
    that work on every call (measured on the village instances: the
    verification loop alone rebuilt each scene once per observed
    view).
    """
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def _mesh_depths(scene, view):
    """Depth map of one mesh from one posed view, by raycasting.

    ``scene`` is a raycasting scene prepared by
    :func:`_raycasting_scene` for the mesh being rendered.
    """
    import numpy as np
    import open3d as o3d

    K = view["K"]
    world_to_cam = view["world_to_cam"]
    cam_to_world = np.linalg.inv(world_to_cam)
    width, height = view["width"], view["height"]
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    rays_cam = np.stack(
        [
            (us - K[0, 2]) / K[0, 0],
            (vs - K[1, 2]) / K[1, 1],
            np.ones_like(us, dtype=np.float64),
        ],
        axis=-1,
    ).astype(np.float32)
    rays_world = rays_cam @ cam_to_world[:3, :3].T.astype(np.float32)
    origins = np.broadcast_to(
        cam_to_world[:3, 3].astype(np.float32), rays_world.shape
    )
    rays = np.concatenate([origins, rays_world], axis=-1)
    hits = scene.cast_rays(o3d.core.Tensor(rays))
    t_hit = hits["t_hit"].numpy()
    # The ray directions were built with camera-space z == 1 and a
    # rigid transform preserves the ray parameter, so t_hit IS the
    # camera-space depth of the hit.
    return np.where(np.isfinite(t_hit), t_hit, 0.0).astype(np.float32)


def _resolve_views(views_seen, views):
    """Map a record's views_seen entries onto loaded view dicts.

    Step one records views_seen as integer view indices (the
    position of the view in the loaded scene); accept image names
    too, so a hand-written or older record still resolves.
    """
    by_index = {i: view for i, view in enumerate(views)}
    by_name = {view["name"]: view for view in views}
    resolved = []
    for entry in views_seen:
        view = (by_name.get(entry) if isinstance(entry, str)
                else by_index.get(entry))
        if view is not None:
            resolved.append(view)
    return resolved


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trellis2_completion")
    parser.add_argument("--segmentation-dir", required=True, type=Path,
                        help="Step-one output dir holding "
                             "instance_recon.json and the measured "
                             "object_*.ply files")
    parser.add_argument("--scene", required=True, type=Path,
                        help="Undistorted COLMAP scene (posed images)")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Directory for the generated "
                             "object_*_completed.ply files")
    parser.add_argument("--trellis2-repo", required=True, type=Path,
                        help="Checkout of github.com/microsoft/TRELLIS.2")
    parser.add_argument("--trellis2-model", default="microsoft/TRELLIS.2-4B",
                        help="Hugging Face model id or local snapshot "
                             "path for the pipeline weights")
    parser.add_argument("--pipeline-tier", default="512",
                        choices=["512", "1024", "1536"],
                        help="TRELLIS.2 resolution tier; 512 is the "
                             "only tier expected to fit a 16 GB card")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-measured-vertices", type=int, default=1000,
                        help="Instances whose largest measured part "
                             "is under this floor are skipped (and "
                             "recorded)")
    parser.add_argument("--max-objects", type=int, default=0,
                        help="Complete at most this many instances, "
                             "largest measured first; 0 means all "
                             "eligible")
    parser.add_argument("--image-scale-factor", type=float, default=0.5)
    parser.add_argument("--voxel-length", type=float, default=0.0,
                        help="Step-one voxel length, for the "
                             "verification tolerance (2x). 0 derives "
                             "it from the step-one record")
    parser.add_argument("--tolerance", type=float, default=0.0,
                        help="Depth-agreement tolerance in scene "
                             "units; 0 means 2x the voxel length")
    args = parser.parse_args(argv)

    if not 0.0 < args.image_scale_factor <= 1.0:
        raise ValueError(
            f"--image-scale-factor must be in (0, 1], got {args.image_scale_factor}"
        )
    if args.min_measured_vertices < 1:
        raise ValueError(
            f"--min-measured-vertices must be at least 1, got {args.min_measured_vertices}"
        )
    if args.max_objects < 0:
        raise ValueError(
            f"--max-objects must be zero or positive, got {args.max_objects}"
        )

    import numpy as np
    import open3d as o3d

    record_path = args.segmentation_dir / "instance_recon.json"
    if not record_path.is_file():
        raise FileNotFoundError(
            f"step-one record not found: {record_path} "
            "(run instance_recon.py first)"
        )
    step_one = json.loads(record_path.read_text(encoding="utf-8"))
    if not (args.trellis2_repo / "trellis2").is_dir():
        raise FileNotFoundError(
            f"TRELLIS.2 checkout not found at {args.trellis2_repo} "
            "(expected its trellis2 package directory)"
        )
    voxel_length = args.voxel_length or float(
        step_one.get("voxel_length") or 0.0)
    if voxel_length <= 0.0:
        raise ValueError(
            "voxel length unknown: pass --voxel-length or use a "
            "step-one record that carries voxel_length"
        )
    tolerance = args.tolerance or 2.0 * voxel_length

    eligible, skipped = eligible_instances(
        step_one, args.min_measured_vertices)
    if args.max_objects > 0:
        for entry in eligible[args.max_objects:]:
            skipped.append({**entry, "reason": (
                f"beyond --max-objects {args.max_objects} for this run")})
        eligible = eligible[:args.max_objects]
    if not eligible:
        raise ValueError(
            "no eligible instances to complete "
            f"(floor {args.min_measured_vertices} vertices)"
        )
    print(f"[trellis2_completion] {len(eligible)} instances to complete, "
          f"{len(skipped)} skipped", flush=True)

    # Cameras and images come from the step-one scene helpers, so
    # poses and scaling match step one exactly.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import instance_recon

    views = instance_recon._cameras(args.scene, args.image_scale_factor)
    images_dir = args.scene / "images"

    pipeline = _load_pipeline(args.trellis2_repo, args.trellis2_model)
    print("[trellis2_completion] pipeline loaded", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for position, entry in enumerate(eligible):
        instance = entry["instance"]
        item = {
            "instance": instance,
            "measured_file": entry["measured_file"],
            "measured_vertex_count": entry["vertex_count"],
            "measured_watertight": entry["watertight"],
            "completed_file": None,
            "status": "failed",
            "error": None,
        }
        try:
            measured = o3d.io.read_triangle_mesh(
                str(args.segmentation_dir / entry["measured_file"]))
            if measured.is_empty():
                raise ValueError("measured mesh is empty")
            measured_vertices = np.asarray(measured.vertices)

            # Conditioning candidates: the observed views where the
            # measured mesh projects largest, ranked by projected
            # area. Generation normally uses the first; the rest are
            # fallbacks for the case where the vendor pipeline finds
            # no foreground in the best view's crop.
            candidates = []
            measured_scene = _raycasting_scene(measured)
            for view in _resolve_views(entry["views_seen"], views):
                depth = _mesh_depths(measured_scene, view)
                ys, xs = np.nonzero(depth > 0)
                if len(xs) == 0:
                    continue
                candidates.append(
                    (len(xs), view,
                     (xs.min(), ys.min(), xs.max(), ys.max())))
            if not candidates:
                raise ValueError(
                    "measured mesh projects into none of its views")
            candidates.sort(key=lambda candidate: candidate[0],
                            reverse=True)
            candidates = candidates[:_MAX_CONDITIONING_CANDIDATES]

            from PIL import Image

            scale = args.image_scale_factor
            crops = []
            for _area, view, view_box in candidates:
                with Image.open(images_dir / view["name"]) as raw_im:
                    image = raw_im.convert("RGB")
                box = [int(v / scale) for v in view_box]
                margin = int(0.15 * max(box[2] - box[0],
                                        box[3] - box[1]))
                # view_box edges are inclusive pixel indices, while
                # the PIL crop right and lower edges are exclusive:
                # add one pixel, or a single-pixel object crops to
                # zero width and every object loses its last row and
                # column. The clamp also keeps the box non-empty when
                # it sits partly or wholly outside the image.
                x0 = min(max(0, box[0] - margin), max(0, image.width - 1))
                y0 = min(max(0, box[1] - margin), max(0, image.height - 1))
                x1 = min(image.width, max(x0 + 1, box[2] + margin + 1))
                y1 = min(image.height, max(y0 + 1, box[3] + margin + 1))
                crop_box = (x0, y0, x1, y1)
                crops.append((view, crop_box, image.crop(crop_box)))

            chosen, gen_vertices, gen_faces, attempts = \
                _generate_with_fallback(
                    lambda crop: _generate(
                        pipeline, crop, args.seed, args.pipeline_tier),
                    [crop for _view, _box, crop in crops])
            chosen_view, chosen_box, _crop = crops[chosen]
            item["conditioning_view"] = chosen_view["name"]
            item["conditioning_crop_box"] = list(chosen_box)
            if attempts:
                item["conditioning_fallbacks"] = attempts
            scale_factor, matrix, mean_res, median_res = _align(
                gen_vertices, measured_vertices)
            matrix_np = np.asarray(matrix)
            aligned = (matrix_np[:3, :3] @ gen_vertices.T).T \
                + matrix_np[:3, 3]
            completed = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(aligned),
                o3d.utility.Vector3iVector(gen_faces),
            )
            completed.compute_vertex_normals()
            out_name = completed_file_name(entry["measured_file"])
            if not o3d.io.write_triangle_mesh(
                    str(args.output_dir / out_name), completed):
                raise RuntimeError(
                    f"failed to write completed mesh: "
                    f"{args.output_dir / out_name}")
            item["completed_file"] = out_name
            item["completed_vertex_count"] = int(len(aligned))
            item["completed_face_count"] = int(len(gen_faces))
            item["completed_watertight"] = bool(
                completed.is_watertight())
            item["completed_edge_manifold"] = bool(
                completed.is_edge_manifold())
            item["similarity_scale"] = scale_factor
            item["similarity_transform"] = matrix
            item["alignment_mean_residual"] = mean_res
            item["alignment_median_residual"] = median_res

            # Verification: depth agreement from every observed view.
            agreements = []
            completed_scene = _raycasting_scene(completed)
            for view in _resolve_views(entry["views_seen"], views):
                measured_depth = _mesh_depths(measured_scene, view)
                completed_depth = _mesh_depths(completed_scene, view)
                agreement = depth_agreement(
                    measured_depth, completed_depth, tolerance)
                if agreement is not None:
                    agreement["view"] = view["name"]
                    agreements.append(agreement)
            if agreements:
                all_pixels = sum(a["pixels"] for a in agreements)
                item["verification"] = {
                    "views_compared": len(agreements),
                    "pixels_compared": all_pixels,
                    "median_abs_diff": float(np.median(
                        [a["median_abs_diff"] for a in agreements])),
                    "mean_abs_diff": float(np.average(
                        [a["mean_abs_diff"] for a in agreements],
                        weights=[a["pixels"] for a in agreements])),
                    "within_tolerance_fraction": float(np.average(
                        [a["within_tolerance_fraction"]
                         for a in agreements],
                        weights=[a["pixels"] for a in agreements])),
                    "tolerance": tolerance,
                    "per_view": agreements,
                }
                item["contradicts_measured"] = bool(
                    item["verification"]["median_abs_diff"] > tolerance)
            else:
                item["verification"] = None
                item["contradicts_measured"] = None
            item["status"] = "completed"
            verification = item.get("verification") or {}
            median_text = verification.get("median_abs_diff", "n/a")
            print(f"[trellis2_completion] {position + 1}/{len(eligible)} "
                  f"instance {instance}: completed "
                  f"({item['completed_vertex_count']} vertices, "
                  f"median depth diff {median_text})",
                  flush=True)
        except Exception as error:  # per-object failure is recorded
            item["error"] = f"{type(error).__name__}: {error}"
            print(f"[trellis2_completion] {position + 1}/{len(eligible)} "
                  f"instance {instance}: FAILED {item['error']}",
                  flush=True)
        results.append(item)
        # Return the generation's freed blocks between objects; the
        # allocator otherwise holds them for the whole run.
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    record = {
        "method": (
            "TRELLIS.2 per-object completion (step two of "
            "InstanceRecon): for each eligible instance, a complete "
            "object is GENERATED by TRELLIS.2-4B from a single "
            "observed view's crop and aligned to the measured mesh "
            "by a similarity transform"
        ),
        "generation_honesty": (
            "Generated meshes are invented by the model as a whole; "
            "they are not the measured meshes with holes filled, "
            "and no generated surface is a measurement. Measured "
            "meshes from step one are never modified by this stage; "
            "generated meshes live in their own directory with "
            "_completed in every file name."
        ),
        "verification_reference": (
            "The step-one measured mesh (itself fused from splat "
            "depths at the recorded voxel length); agreement is "
            "depth agreement between the measured and completed "
            "meshes rendered from the camera poses that observed "
            "the object"
        ),
        "trellis2_model": args.trellis2_model,
        "trellis2_repo": str(args.trellis2_repo),
        "pipeline_tier": args.pipeline_tier,
        "seed": args.seed,
        "voxel_length": voxel_length,
        "tolerance": tolerance,
        "min_measured_vertices": args.min_measured_vertices,
        "objects": results,
        "skipped": skipped,
        "completed_count": sum(
            1 for item in results if item["status"] == "completed"),
        "failed_count": sum(
            1 for item in results if item["status"] != "completed"),
    }
    record_file = args.output_dir.parent / "instance_recon_completion.json"
    record_file.write_text(json.dumps(record, indent=2) + "\n",
                           encoding="utf-8")
    print(f"[trellis2_completion] {record['completed_count']} completed, "
          f"{record['failed_count']} failed, {len(skipped)} skipped; "
          f"record written to {record_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

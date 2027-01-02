"""InstanceRecon stage for splat2world: per-object complete separate
meshes from posed RGB images, following the decomposition method of
"InstanceRecon: Instance-Decomposed Scene Reconstruction from Sparse
Views" (Schmid, von Luetzow, Hladky, Dai, Niessner, 2026-11-27).

Reality check (checked 2026-11-30): the paper's authors have released
no code and no model weights, so there is nothing of theirs to run.
The paper's learned completion step (a TRELLIS.2 generative prior
lifted to scenes, generating N volumes jointly with global attention)
is therefore NOT part of this stage, and this stage does not claim
it. What this stage implements is the paper's decomposition method,
with existing libraries:

    posed RGB images (the undistorted COLMAP images)
      -> predicted instance masks per image (Segment Anything
         automatic mask generation; the paper likewise uses predicted
         instance masks, not ground truth)
      -> depths rendered from the trained FasterGS splat with gsplat
         (expected depth + accumulated opacity, pixels under the
         opacity threshold masked out; the paper uses predicted depth,
         this pipeline already has measured geometry, so it uses it)
      -> mask lifting: each mask's valid depth pixels are
         back-projected to world points; masks from different views
         are merged into global instances by greedy view-disjoint
         association (cross-view association): candidate pairs are
         scored by shared association voxels as a fraction of the
         smaller mask's voxel count, taken best first, and a pair
         merges only when the two groups do not already contain a
         mask from the same view (one object appears once per view).
         Plain transitive merging was measured to chain nearly the
         whole scene into the terrain group through bridge masks;
         the view-disjoint rule is what keeps instances separate.
         Pixels no mask covers are not an instance; they fuse with
         the background instance's volume
      -> proximity graph over global instances (an edge joins two
         instances whose point sets come within the proximity
         distance; the edge weight grows as they get closer)
      -> proximity-weighted graph coloring with soft constraints
         into N volumes (default 4, the paper's number): the largest
         instance (the terrain / room structure) is pinned to
         volume 0, every other instance takes the volume with the
         least conflict weight, and unavoidable conflicts are
         recorded, least-close pairs first
      -> per-volume TSDF fusion (Open3D ScalableTSDFVolume): each
         volume fuses only the depth pixels belonging to its own
         instances, the paper's per-volume TSDF construction
      -> per-object meshes: each volume's fused mesh is split into
         connected components; every component at or over the minimum
         vertex count is assigned to the instance whose lifted points
         it matches best and written as one file,
         object_<instance>.ply, in the output directory

Completeness, honestly: a per-object mesh here is complete in the
sense that TSDF fusion closes it (the volume's zero level set is a
closed surface where the observations constrain it, and the record
reports Open3D's watertight and edge-manifold verdicts per object).
Surfaces no camera ever saw are closed by the TSDF truncation
surface, NOT hallucinated by a learned prior the way the paper's
model completes them. The record file says this in its
"completion_method" field, and the per-object "watertight" flags say
which objects actually came out closed.

This script is NOT standard-library only: it needs gsplat, Open3D,
pycolmap, torch, numpy, scipy and segment_anything (Segment
Anything) in the Python that runs it, plus a Segment Anything
checkpoint file. It is a pipeline stage invoked by orchestrator.py,
not a fallback: any missing dependency, missing input, or empty
result raises and fails the stage.

Output: one PLY per object in --output-dir, plus a JSON record at
<output-dir>/instance_recon.json with the settings, the proximity
graph, the volume coloring and its conflicts, and per-object counts
and completeness verdicts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


# ---------------------------------------------------------------------------
# Pure helpers (standard library + numpy only): association, proximity
# graph, graph coloring. These are unit-tested without a GPU.
# ---------------------------------------------------------------------------


class UnionFind:
    """Disjoint-set union over integer ids, for mask association."""

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, item: int) -> int:
        root = item
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while self.parent.get(item, item) != item:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def voxel_keys(points, cell_size: float):
    """Integer voxel key per point: floor(point / cell_size) per axis.

    ``points`` is an (n, 3) numpy array. Returns an (n, 3) int64 array.
    """
    import numpy as np

    if cell_size <= 0:
        raise ValueError(f"cell_size must be positive, got {cell_size!r}")
    return np.floor(np.asarray(points, dtype=np.float64) / cell_size).astype(np.int64)


def robust_extent(centres, means, opacities=None, opacity_threshold=0.5):
    """(robust_extent, raw_extent) from camera centres and splat means.

    Same derivation as tsdf_mesh.py. Raw extent is the plain
    max-minus-min spread over centres and all means: one floater
    Gaussian at 100x the scene distance makes it 100x too large,
    which is why the voxel length must not come from it. The robust
    extent keeps the camera centres exactly (they are measured,
    never outliers) and bounds the means by their 1st-99th
    percentile range per axis, restricted to means whose opacity
    reaches the fusion threshold when opacities are given.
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


def shared_voxel_counts(keys_a, keys_b) -> int:
    """Number of distinct voxels occupied by both key sets."""
    set_a = {tuple(row) for row in keys_a.tolist()}
    set_b = {tuple(row) for row in keys_b.tolist()}
    return len(set_a & set_b)


def capped_list(items, limit):
    """(first ``limit`` items, total count) for record-file lists.

    The proximity edge list of a full scene holds millions of
    entries (3,900,805 on the DJI village scene) and wrote a
    547 MB record file before this cap existed. The record keeps
    the strongest entries and the true total under a separate
    count field, so the file stays inspectable without hiding
    how much was cut.
    """
    items = list(items)
    return items[:limit], len(items)


def greedy_view_disjoint_groups(record_views, scored_pairs):
    """Merge mask records into global instances, greedily.

    ``record_views`` holds the view index of each mask record.
    ``scored_pairs`` holds (score, a, b) candidate merges between
    records of different views, in any order. Pairs are taken best
    score first (ties broken by record index, so the result is
    deterministic); a pair merges only when the two groups it would
    join do not already contain a mask from the same view, because
    one physical object appears at most once in any single view.
    Without that rule, transitive merging chains through bridge
    masks (a roof mask sharing voxels with the terrain, the terrain
    sharing voxels with a road) and collapses most of the scene
    into one group, which is what a plain shared-voxel union does
    on real Segment Anything masks (measured on the DJI village
    scene: 765 passing pairs, 1 multi-view instance).

    Returns the groups as a list of record-index lists, ordered by
    each group's smallest record index.
    """
    union_find = UnionFind()
    group_views: dict[int, set] = {
        index: {view} for index, view in enumerate(record_views)
    }
    for _score, a, b in sorted(
        scored_pairs, key=lambda pair: (-pair[0], pair[1], pair[2])
    ):
        ra, rb = union_find.find(a), union_find.find(b)
        if ra == rb:
            continue
        if group_views[ra] & group_views[rb]:
            continue
        union_find.union(a, b)
        root = union_find.find(a)
        group_views[root] = group_views.pop(ra) | group_views.pop(rb)
    groups: dict[int, list[int]] = {}
    for index in range(len(record_views)):
        groups.setdefault(union_find.find(index), []).append(index)
    return [groups[root] for root in sorted(groups)]


def proximity_edges(instances, proximity_distance: float):
    """Proximity graph edges between global instances.

    ``instances`` is a list of dicts with "points" ((n, 3) numpy
    array, already subsampled by the caller). Two instances get an
    edge when the closest pair of their points is within
    ``proximity_distance``; the weight is 1 / (1 + distance), so
    closer (more likely touching) pairs weigh more, matching the
    paper's proximity weighting. Returns a list of dicts with
    "a", "b", "distance", "weight", sorted by descending weight.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    # One tree over every instance's points, with an owner label per
    # point; each point then asks for its neighbours inside the
    # proximity distance and cross-instance neighbours give the
    # pair's closest distance. The naive all-pairs version of this
    # (one tree query per instance pair) is quadratic in the
    # instance count and does not finish on a full scene: 4,039
    # instances is about 8.1 million pairs.
    #
    # Two bounds keep the neighbour search itself finite. First,
    # each instance's points are thinned to one point per voxel of
    # a grid with cell = proximity distance / 4 before the search:
    # at the full lifted density a single point can have hundreds
    # of neighbours inside the radius and the neighbour lists of a
    # whole scene do not fit in memory (a full-scene run was
    # OOM-killed at 47 GB this way). Thinning makes the reported
    # distance an upper bound on the true closest distance, off by
    # at most about a cell diagonal; the graph feeds a soft
    # coloring, where that slack is acceptable, and the thinning is
    # recorded here rather than hidden. Second, the ball queries
    # run in chunks and are aggregated immediately, so peak memory
    # tracks one chunk's neighbour lists, not the whole scene's.
    cell = proximity_distance / 4.0 if proximity_distance > 0 else 0.0
    all_points = []
    owners = []
    for index, instance in enumerate(instances):
        points = np.asarray(instance["points"], dtype=np.float64)
        if not len(points):
            continue
        if cell > 0:
            keys = np.floor(points / cell).astype(np.int64)
            _unique, first = np.unique(
                keys, axis=0, return_index=True
            )
            points = points[np.sort(first)]
        all_points.append(points)
        owners.append(np.full(len(points), index, dtype=np.int64))
    if not all_points:
        return []
    all_points = np.concatenate(all_points, axis=0)
    owners = np.concatenate(owners, axis=0)
    tree = cKDTree(all_points)
    closest: dict[tuple[int, int], float] = {}
    chunk = 65536
    for start in range(0, len(all_points), chunk):
        stop = min(start + chunk, len(all_points))
        neighbour_lists = tree.query_ball_point(
            all_points[start:stop], r=proximity_distance, workers=-1
        )
        for offset, neighbours in enumerate(neighbour_lists):
            point_index = start + offset
            a = int(owners[point_index])
            for other in neighbours:
                if other == point_index:
                    continue
                b = int(owners[other])
                if a == b:
                    continue
                pair = (a, b) if a < b else (b, a)
                delta = all_points[point_index] - all_points[other]
                distance = float(np.sqrt(delta @ delta))
                if pair not in closest or distance < closest[pair]:
                    closest[pair] = distance
    edges = [
        {
            "a": a,
            "b": b,
            "distance": distance,
            "weight": 1.0 / (1.0 + distance),
        }
        for (a, b), distance in closest.items()
    ]
    edges.sort(key=lambda edge: -edge["weight"])
    return edges


def color_instances(num_instances: int, edges, num_volumes: int,
                    background_index: int):
    """Proximity-weighted graph coloring with soft constraints.

    The background instance is pinned to volume 0. Every other
    instance is processed in order of descending total proximity
    weight (most constrained first) and assigned the volume with the
    least total conflict weight from already-colored neighbours;
    ties go to the lowest volume number. When every volume has a
    conflict, the least-bad volume still wins and the conflicting
    edges are returned as soft conflicts (the paper tolerates
    conflicts on the least-proximate pairs rather than promising a
    perfect coloring).

    Returns (volumes, conflicts): volumes[i] is instance i's volume;
    conflicts is a list of {"a", "b", "volume", "weight"} for edges
    whose endpoints ended up sharing a volume.
    """
    if num_volumes < 2:
        raise ValueError(f"num_volumes must be at least 2, got {num_volumes!r}")
    if not 0 <= background_index < num_instances:
        raise ValueError(
            f"background_index {background_index} out of range for "
            f"{num_instances} instances"
        )
    neighbours: dict[int, list[dict]] = {i: [] for i in range(num_instances)}
    total_weight = [0.0] * num_instances
    for edge in edges:
        neighbours[edge["a"]].append({"other": edge["b"], "weight": edge["weight"]})
        neighbours[edge["b"]].append({"other": edge["a"], "weight": edge["weight"]})
        total_weight[edge["a"]] += edge["weight"]
        total_weight[edge["b"]] += edge["weight"]

    volumes: list[int | None] = [None] * num_instances
    volumes[background_index] = 0
    order = sorted(
        (i for i in range(num_instances) if i != background_index),
        key=lambda i: (-total_weight[i], i),
    )
    for i in order:
        conflict_by_volume = [0.0] * num_volumes
        for link in neighbours[i]:
            other_volume = volumes[link["other"]]
            if other_volume is not None:
                conflict_by_volume[other_volume] += link["weight"]
        volumes[i] = min(
            range(num_volumes), key=lambda v: (conflict_by_volume[v], v)
        )

    conflicts = [
        {
            "a": edge["a"],
            "b": edge["b"],
            "volume": volumes[edge["a"]],
            "weight": edge["weight"],
        }
        for edge in edges
        if volumes[edge["a"]] == volumes[edge["b"]]
    ]
    return [int(v) for v in volumes], conflicts


# ---------------------------------------------------------------------------
# Splat loading and camera reading (same patterns as tsdf_mesh.py)
# ---------------------------------------------------------------------------


def _load_splat(path: Path):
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
        return torch.tensor(np.asarray(vertex[name], dtype=np.float32))

    means = torch.stack([column("x"), column("y"), column("z")], dim=1)
    scales = torch.exp(torch.stack(
        [column("scale_0"), column("scale_1"), column("scale_2")], dim=1))
    quats = torch.stack(
        [column("rot_0"), column("rot_1"), column("rot_2"), column("rot_3")],
        dim=1)
    quats = quats / quats.norm(dim=1, keepdim=True).clamp_min(1e-12)
    opacities = torch.sigmoid(column("opacity"))
    # Full harmonics: f_dc plus every f_rest coefficient present,
    # reshaped to (N, coefficients, 3) for the rasterizer. The PLY
    # f_rest order is coefficient-major, then channel. Degree is
    # derived from the coefficient count and never reduced.
    rest_names = sorted(
        (name for name in names if name.startswith("f_rest_")),
        key=lambda name: int(name.split("_")[-1]))
    if len(rest_names) % 3:
        raise ValueError(
            f"f_rest count {len(rest_names)} is not a multiple of 3")
    dc = torch.stack(
        [column("f_dc_0"), column("f_dc_1"), column("f_dc_2")], dim=1)
    if rest_names:
        rest = torch.stack([column(name) for name in rest_names], dim=1)
        rest = rest.reshape(-1, len(rest_names) // 3, 3)
        colours = torch.cat([dc.unsqueeze(1), rest], dim=1)
    else:
        colours = dc.unsqueeze(1)
    coeff_count = colours.shape[1]
    sh_degree = int(round(coeff_count ** 0.5)) - 1
    if (sh_degree + 1) ** 2 != coeff_count:
        raise ValueError(
            f"harmonic coefficient count {coeff_count} is not a "
            "complete degree")
    return {
        "means": means.cuda(),
        "scales": scales.cuda(),
        "quats": quats.cuda(),
        "opacities": opacities.cuda(),
        "colours": colours.cuda(),
        "sh_degree": sh_degree,
    }


def _cam_from_world_matrix(image):
    """World-to-camera matrix for one pycolmap image, across API shapes.

    pycolmap changed cam_from_world between a method and a property
    across 3.x releases, and Rigid3d.matrix has the same variance in
    some builds. Accept either shape at both levels instead of
    assuming one release's spelling. Same helper as tsdf_mesh.py.
    """
    import numpy as np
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


def _cameras(scene_dir: Path, scale_factor: float):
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


def _render_depths(splat, views, opacity_threshold: float):
    """Render expected depth + opacity per view with gsplat.

    Returns a list parallel to ``views`` of (depth, valid) numpy
    arrays, where valid marks pixels at or over the opacity
    threshold with positive depth.
    """
    import numpy as np
    import torch
    from gsplat.rendering import rasterization

    rendered = []
    # No gradients are ever used: without no_grad, autograd keeps
    # every view's rasterization graph alive and a long scene
    # exhausts a 16 GB card (same note as tsdf_mesh.py).
    with torch.no_grad():
        for index, view in enumerate(views):
            K_torch = torch.tensor(
                view["K"], dtype=torch.float32, device="cuda").unsqueeze(0)
            viewmat = torch.tensor(
                view["world_to_cam"], dtype=torch.float32,
                device="cuda").unsqueeze(0)
            colours, alphas, _meta = rasterization(
                means=splat["means"],
                quats=splat["quats"],
                scales=splat["scales"],
                opacities=splat["opacities"],
                colors=splat["colours"],
                sh_degree=splat["sh_degree"],
                viewmats=viewmat,
                Ks=K_torch,
                width=view["width"],
                height=view["height"],
                render_mode="ED",
                packed=False,
            )
            depth = colours[0, ..., 0].detach().cpu().numpy()
            opacity = alphas[0, ..., 0].detach().cpu().numpy()
            valid = (opacity >= opacity_threshold) & (depth > 0.0) & np.isfinite(depth)
            rendered.append((depth.astype(np.float32), valid))
            print(f"[instance_recon] rendered depth "
                  f"{index + 1}/{len(views)} ({view['name']})",
                  flush=True)
    return rendered


def _segment_view(image_path: Path, width: int, height: int, generator):
    """Segment Anything automatic masks for one image, as an id map.

    Returns an int32 array of (height, width) at the rendered size:
    each pixel holds the index of the smallest mask covering it
    (small masks are objects, large masks are the surfaces behind
    them), or -1 where no mask covers the pixel. The image is read
    at its stored size and the mask map is resized to the rendered
    size with nearest-neighbour sampling, so mask ids survive.
    """
    import cv2
    import numpy as np

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"posed image not readable: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    masks = generator.generate(image)
    id_map = np.full(image.shape[:2], -1, dtype=np.int32)
    # Largest first, so the smallest covering mask is painted last
    # and wins each pixel.
    for mask_index, mask in sorted(
        enumerate(masks), key=lambda pair: -int(pair[1]["area"])
    ):
        id_map[mask["segmentation"]] = mask_index
    if (id_map.shape[1], id_map.shape[0]) != (width, height):
        id_map = cv2.resize(
            id_map, (width, height), interpolation=cv2.INTER_NEAREST
        )
    return id_map, len(masks)


def _back_project(depth, valid, id_map, view, stride: int):
    """World points for sampled valid pixels, grouped by mask id.

    Returns a dict mask_id -> (n, 3) numpy array of world points.
    Pixels whose mask id is -1 are grouped under -1 (unassigned).
    """
    import numpy as np

    ys, xs = np.nonzero(valid[::stride, ::stride])
    if len(xs) == 0:
        return {}
    sub_depth = depth[::stride, ::stride][ys, xs]
    sub_ids = id_map[::stride, ::stride][ys, xs]
    xs_full = xs.astype(np.float64) * stride
    ys_full = ys.astype(np.float64) * stride
    K = view["K"]
    cam_points = np.stack(
        [
            (xs_full - K[0, 2]) * sub_depth / K[0, 0],
            (ys_full - K[1, 2]) * sub_depth / K[1, 1],
            sub_depth,
        ],
        axis=1,
    )
    rotation = view["world_to_cam"][:3, :3]
    translation = view["world_to_cam"][:3, 3]
    world = (cam_points - translation) @ rotation
    grouped: dict[int, list] = {}
    for mask_id in np.unique(sub_ids):
        grouped[int(mask_id)] = world[sub_ids == mask_id]
    return grouped


# ---------------------------------------------------------------------------
# Main stage
# ---------------------------------------------------------------------------


def _extract_component(mesh, triangle_ids):
    """Submesh holding exactly ``triangle_ids`` of ``mesh``.

    TriangleMesh.select_by_index works on vertices: it keeps every
    triangle whose vertices are all selected, so a neighbouring
    cluster that shares a pinched vertex can leak triangles into
    this component. Selecting by triangle keeps exactly the
    cluster's own faces and only the vertices they use.
    """
    import numpy as np
    import open3d as o3d

    triangles = np.asarray(mesh.triangles)[np.asarray(triangle_ids)]
    used = np.unique(triangles.reshape(-1))
    component = o3d.geometry.TriangleMesh()
    component.vertices = o3d.utility.Vector3dVector(
        np.asarray(mesh.vertices)[used])
    component.triangles = o3d.utility.Vector3iVector(
        np.searchsorted(used, triangles))
    if mesh.has_vertex_normals():
        component.vertex_normals = o3d.utility.Vector3dVector(
            np.asarray(mesh.vertex_normals)[used])
    if mesh.has_vertex_colors():
        component.vertex_colors = o3d.utility.Vector3dVector(
            np.asarray(mesh.vertex_colors)[used])
    return component


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="instance_recon")
    parser.add_argument("--splat", required=True, type=Path)
    parser.add_argument("--scene", required=True, type=Path,
                        help="undistorted COLMAP scene (sparse/0 + images/)")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="per-object meshes and the record go here")
    parser.add_argument("--sam-checkpoint", required=True, type=Path)
    parser.add_argument("--sam-model-type", default="vit_h")
    parser.add_argument("--image-scale-factor", type=float, default=0.5)
    parser.add_argument("--opacity-threshold", type=float, default=0.5)
    parser.add_argument("--voxel-length", type=float, default=0.0,
                        help="0 = derive from measured scene extent")
    parser.add_argument("--num-volumes", type=int, default=4)
    parser.add_argument("--proximity-distance", type=float, default=0.0,
                        help="0 = derive as 10x the voxel length")
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.86)
    parser.add_argument("--stability-score-thresh", type=float, default=0.92)
    parser.add_argument("--min-mask-region-area", type=int, default=100)
    parser.add_argument("--lift-stride", type=int, default=4,
                        help="sample every Nth pixel when lifting masks")
    parser.add_argument("--association-cell-multiplier", type=float,
                        default=8.0,
                        help="association voxel size = voxel length x this")
    parser.add_argument("--association-min-shared-voxels", type=int,
                        default=8)
    parser.add_argument("--association-min-overlap-fraction", type=float,
                        default=0.02,
                        help="a cross-view mask pair becomes a merge "
                             "candidate when its shared voxels reach this "
                             "fraction of the smaller mask's voxel count; "
                             "candidates merge greedily, best first, and "
                             "only between groups with no view in common")
    parser.add_argument("--min-instance-points", type=int, default=200,
                        help="lifted sample points an instance needs "
                             "to survive")
    parser.add_argument("--min-object-vertices", type=int, default=100,
                        help="connected components under this are dropped "
                             "and recorded")
    parser.add_argument("--max-views", type=int, default=0,
                        help="0 = all views; a positive value limits the "
                             "run to the first N views (smoke runs)")
    args = parser.parse_args(argv)

    # Validate the numeric arguments before any heavy import or model
    # load: a bad value must fail in milliseconds, not after Segment
    # Anything is on the card.
    if args.num_volumes < 2:
        raise ValueError(
            f"--num-volumes must be at least 2, got {args.num_volumes}")
    if not 0.0 < args.image_scale_factor <= 1.0:
        raise ValueError(
            "--image-scale-factor must be in (0, 1], "
            f"got {args.image_scale_factor}")
    if not 0.0 <= args.opacity_threshold <= 1.0:
        raise ValueError(
            "--opacity-threshold must be between 0 and 1, "
            f"got {args.opacity_threshold}")
    if args.voxel_length < 0.0:
        raise ValueError(
            f"--voxel-length must be zero or positive, got {args.voxel_length}")
    if args.proximity_distance < 0.0:
        raise ValueError(
            "--proximity-distance must be zero or positive, "
            f"got {args.proximity_distance}")
    if args.points_per_side < 1:
        raise ValueError(
            f"--points-per-side must be at least 1, got {args.points_per_side}")
    if not 0.0 <= args.pred_iou_thresh <= 1.0:
        raise ValueError(
            f"--pred-iou-thresh must be between 0 and 1, got {args.pred_iou_thresh}")
    if not 0.0 <= args.stability_score_thresh <= 1.0:
        raise ValueError(
            "--stability-score-thresh must be between 0 and 1, "
            f"got {args.stability_score_thresh}")
    if args.min_mask_region_area < 0:
        raise ValueError(
            "--min-mask-region-area must be zero or positive, "
            f"got {args.min_mask_region_area}")
    if args.lift_stride < 1:
        raise ValueError(
            f"--lift-stride must be at least 1, got {args.lift_stride}")
    if args.association_cell_multiplier <= 0.0:
        raise ValueError(
            "--association-cell-multiplier must be positive, "
            f"got {args.association_cell_multiplier}")
    if args.association_min_shared_voxels < 1:
        raise ValueError(
            "--association-min-shared-voxels must be at least 1, "
            f"got {args.association_min_shared_voxels}")
    if not 0.0 <= args.association_min_overlap_fraction <= 1.0:
        raise ValueError(
            "--association-min-overlap-fraction must be between 0 and 1, "
            f"got {args.association_min_overlap_fraction}")
    if args.min_instance_points < 1:
        raise ValueError(
            "--min-instance-points must be at least 1, "
            f"got {args.min_instance_points}")
    if args.min_object_vertices < 1:
        raise ValueError(
            "--min-object-vertices must be at least 1, "
            f"got {args.min_object_vertices}")
    if args.max_views < 0:
        raise ValueError(
            f"--max-views must be zero or positive, got {args.max_views}")

    import numpy as np
    import open3d as o3d
    import torch
    from scipy.spatial import cKDTree
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    if not args.splat.is_file():
        raise FileNotFoundError(f"trained splat not found: {args.splat}")
    if not args.sam_checkpoint.is_file():
        raise FileNotFoundError(
            f"Segment Anything checkpoint not found: {args.sam_checkpoint}"
        )
    if args.sam_model_type not in sam_model_registry:
        raise ValueError(
            f"unknown Segment Anything model type: {args.sam_model_type!r} "
            f"(known: {sorted(sam_model_registry)})"
        )

    views = _cameras(args.scene, args.image_scale_factor)
    if args.max_views > 0:
        views = views[: args.max_views]
    images_dir = args.scene / "images"
    for view in views:
        if not (images_dir / view["name"]).is_file():
            raise FileNotFoundError(
                f"posed image not found: {images_dir / view['name']}"
            )
    splat = _load_splat(args.splat)
    print(f"[instance_recon] {len(views)} views, "
          f"{splat['means'].shape[0]} Gaussians", flush=True)

    # Scene extent and voxel length, derived exactly as tsdf_mesh.py.
    centres = []
    for view in views:
        rotation = view["world_to_cam"][:3, :3]
        translation = view["world_to_cam"][:3, 3]
        centres.append(-rotation.T @ translation)
    centres_np = np.stack(centres)
    means_np = splat["means"].detach().cpu().numpy()
    opacities_np = splat["opacities"].detach().cpu().numpy()
    extent, raw_extent = robust_extent(
        centres_np, means_np, opacities_np,
        opacity_threshold=args.opacity_threshold,
    )
    if not math.isfinite(extent) or extent <= 0.0:
        raise ValueError(f"scene extent is not usable: {extent}")
    voxel_length = args.voxel_length if args.voxel_length > 0.0 else extent / 512.0
    sdf_trunc = 4.0 * voxel_length
    proximity_distance = (
        args.proximity_distance
        if args.proximity_distance > 0.0
        else 10.0 * voxel_length
    )
    association_cell = voxel_length * args.association_cell_multiplier
    print(f"[instance_recon] scene extent {extent:.3f} (raw "
          f"{raw_extent:.3f}), voxel length "
          f"{voxel_length:.5f}, truncation {sdf_trunc:.5f}, proximity "
          f"distance {proximity_distance:.3f}, association cell "
          f"{association_cell:.3f}", flush=True)

    rendered = _render_depths(splat, views, args.opacity_threshold)
    del splat
    torch.cuda.empty_cache()

    print(f"[instance_recon] loading Segment Anything "
          f"({args.sam_model_type}) from {args.sam_checkpoint}", flush=True)
    sam = sam_model_registry[args.sam_model_type](
        checkpoint=str(args.sam_checkpoint)
    )
    sam.to(device="cuda")
    generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=args.min_mask_region_area,
    )

    # Pass 1: segment every view, lift every mask to world points,
    # and associate masks across views by shared association voxels.
    mask_records: list[dict] = []  # one per (view, mask), in order
    id_maps: list = []
    for view_index, view in enumerate(views):
        id_map, mask_count = _segment_view(
            images_dir / view["name"], view["width"], view["height"],
            generator,
        )
        id_maps.append(id_map)
        # Mask generation leaves the allocator holding large freed
        # blocks; return them between views or the reserved pool
        # grows until a later view runs out of memory (seen at view
        # 7 of 24 on the 16 GB card without this).
        torch.cuda.empty_cache()
        depth, valid = rendered[view_index]
        grouped = _back_project(
            depth, valid, id_map, view, args.lift_stride
        )
        for mask_id in sorted(grouped):
            if mask_id < 0:
                # Pixels no mask covers are not an instance. They
                # still fuse, with the background instance's volume
                # (pass 2), but they take no part in association:
                # as a record they would bridge every mask in the
                # view into one group.
                continue
            record_index = len(mask_records)
            points = grouped[mask_id]
            keys = voxel_keys(points, association_cell)
            mask_records.append(
                {
                    "index": record_index,
                    "view": view_index,
                    "mask_id": mask_id,
                    "points": points,
                    "voxel_set": {tuple(row) for row in keys.tolist()},
                }
            )
        print(f"[instance_recon] view {view_index + 1}/{len(views)} "
              f"({view['name']}): {mask_count} masks, "
              f"{len(grouped)} with valid depth", flush=True)

    # Pass 1 is over: Segment Anything is not used again, so free its
    # weights and the generator now instead of holding VRAM through
    # the association and TSDF passes.
    del generator, sam
    torch.cuda.empty_cache()

    # Candidate pairs come from an inverted voxel index (only mask
    # records sharing at least one association voxel can overlap);
    # a plain all-pairs pass over thousands of lifted masks would be
    # far too slow.
    from collections import Counter

    voxel_owners: dict[tuple, list[int]] = {}
    for record in mask_records:
        for voxel in record["voxel_set"]:
            voxel_owners.setdefault(voxel, []).append(record["index"])
    shared_counts: Counter = Counter()
    for owners in voxel_owners.values():
        for x in range(len(owners)):
            for y in range(x + 1, len(owners)):
                a, b = owners[x], owners[y]
                if mask_records[a]["view"] == mask_records[b]["view"]:
                    continue
                shared_counts[(a, b)] += 1
    scored_pairs = []
    for (a, b), shared in shared_counts.items():
        if shared < args.association_min_shared_voxels:
            continue
        smaller = min(
            len(mask_records[a]["voxel_set"]),
            len(mask_records[b]["voxel_set"]),
        )
        if not smaller:
            continue
        fraction = shared / smaller
        if fraction >= args.association_min_overlap_fraction:
            scored_pairs.append((fraction, a, b))
    merged_groups = greedy_view_disjoint_groups(
        [record["view"] for record in mask_records], scored_pairs
    )

    # Global instances: merged mask groups at or over the point floor.
    instances: list[dict] = []
    dropped_groups = []
    for members in merged_groups:
        points = np.concatenate(
            [mask_records[m]["points"] for m in members], axis=0
        )
        views_seen = sorted({mask_records[m]["view"] for m in members})
        if len(points) < args.min_instance_points:
            dropped_groups.append(
                {
                    "mask_records": members,
                    "points": int(len(points)),
                    "views": views_seen,
                    "reason": (
                        f"under the minimum instance point floor of "
                        f"{args.min_instance_points}"
                    ),
                }
            )
            continue
        instances.append(
            {
                "mask_records": members,
                "points": points,
                "views": views_seen,
            }
        )
    if not instances:
        raise RuntimeError(
            "instance association produced no instance at or over the "
            f"minimum point floor of {args.min_instance_points}"
        )
    # Deterministic order: largest first. Index 0 after sorting by
    # size would be the background candidate, but background is
    # chosen by point count explicitly below, not by position.
    instances.sort(key=lambda inst: -len(inst["points"]))
    background_index = int(
        np.argmax([len(inst["points"]) for inst in instances])
    )
    print(f"[instance_recon] {len(mask_records)} lifted masks -> "
          f"{len(instances)} global instances "
          f"({len(dropped_groups)} groups dropped under the point "
          f"floor); background instance {background_index} "
          f"({len(instances[background_index]['points'])} points)",
          flush=True)

    # Per-view pixel -> global instance maps, for per-volume fusion.
    record_to_instance: dict[int, int] = {}
    for instance_index, instance in enumerate(instances):
        for member in instance["mask_records"]:
            record_to_instance[member] = instance_index
    record_by_view_mask: dict[tuple[int, int], int] = {
        (record["view"], record["mask_id"]): record["index"]
        for record in mask_records
    }
    instance_id_maps: list = []
    for view_index, id_map in enumerate(id_maps):
        instance_map = np.full(id_map.shape, -1, dtype=np.int32)
        for mask_id in np.unique(id_map):
            if mask_id < 0:
                continue
            record_index = record_by_view_mask.get(
                (view_index, int(mask_id))
            )
            if record_index is None:
                continue
            instance_index = record_to_instance.get(record_index)
            if instance_index is not None:
                instance_map[id_map == mask_id] = instance_index
        instance_id_maps.append(instance_map)

    # The mask records' point sets and voxel sets are dead weight
    # from here on (instances hold their own concatenated points);
    # drop the references before the graph and fusion phases, which
    # are the memory-heavy ones.
    for record in mask_records:
        record["points"] = None
        record["voxel_set"] = None

    # Proximity graph + coloring (pure helpers above).
    subsampled = []
    for instance in instances:
        points = instance["points"]
        if len(points) > 2000:
            choice = np.random.default_rng(0).choice(
                len(points), size=2000, replace=False
            )
            points = points[choice]
        subsampled.append({"points": points})
    edges = proximity_edges(subsampled, proximity_distance)
    volumes, conflicts = color_instances(
        len(instances), edges, args.num_volumes, background_index
    )
    print(f"[instance_recon] proximity graph: {len(edges)} edges; "
          f"coloring into {args.num_volumes} volumes with "
          f"{len(conflicts)} soft conflicts", flush=True)
    for instance_index, instance in enumerate(instances):
        instance["volume"] = volumes[instance_index]
        instance["subsampled_points"] = subsampled[instance_index]["points"]

    # Pass 2: per-volume TSDF fusion. Each volume fuses only the
    # depth pixels whose global instance belongs to that volume;
    # unassigned pixels (no surviving instance) go to the background
    # instance's volume, so the scene stays fully covered.
    background_volume = volumes[background_index]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    objects: list[dict] = []
    components_dropped = []
    for volume_index in range(args.num_volumes):
        member_instances = [
            i for i in range(len(instances)) if volumes[i] == volume_index
        ]
        if not member_instances:
            print(f"[instance_recon] volume {volume_index}: no instances, "
                  "skipped", flush=True)
            continue
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
        )
        member_set = set(member_instances)
        for view_index, view in enumerate(views):
            depth, valid = rendered[view_index]
            instance_map = instance_id_maps[view_index]
            in_volume = np.isin(instance_map, list(member_set))
            if volume_index == background_volume:
                in_volume |= instance_map < 0
            masked_depth = np.where(
                valid & in_volume, depth, 0.0
            ).astype(np.float32)
            if not np.any(masked_depth > 0.0):
                continue
            depth_image = o3d.geometry.Image(masked_depth)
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
                        (view["height"], view["width"], 3), dtype=np.uint8
                    )
                ),
                depth_image,
                depth_scale=1.0,
                depth_trunc=extent,
                convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, intrinsic, extrinsic)
        mesh = volume.extract_triangle_mesh()
        print(f"[instance_recon] volume {volume_index}: "
              f"{len(member_instances)} instances, fused mesh "
              f"{len(mesh.vertices)} vertices, "
              f"{len(mesh.triangles)} faces", flush=True)
        if len(mesh.vertices) == 0:
            continue
        mesh = mesh.remove_duplicated_vertices().remove_duplicated_triangles()
        clusters, counts, _areas = mesh.cluster_connected_triangles()
        clusters = np.asarray(clusters)
        counts = np.asarray(counts)
        trees = {
            i: cKDTree(instances[i]["subsampled_points"])
            for i in member_instances
        }
        parts_per_instance: dict[int, int] = {}
        for cluster_index in range(len(counts)):
            triangle_ids = np.nonzero(clusters == cluster_index)[0]
            if len(triangle_ids) == 0:
                continue
            vertex_ids = np.unique(
                np.asarray(mesh.triangles)[triangle_ids].reshape(-1)
            )
            if len(vertex_ids) < args.min_object_vertices:
                components_dropped.append(
                    {
                        "volume": volume_index,
                        "vertices": int(len(vertex_ids)),
                        "reason": (
                            f"under the minimum object vertex floor of "
                            f"{args.min_object_vertices}"
                        ),
                    }
                )
                continue
            component = _extract_component(mesh, triangle_ids)
            vertices_np = np.asarray(component.vertices)
            sample = vertices_np
            if len(sample) > 500:
                choice = np.random.default_rng(0).choice(
                    len(sample), size=500, replace=False
                )
                sample = sample[choice]
            best_instance, best_fraction = None, -1.0
            for instance_index in member_instances:
                distances, _ = trees[instance_index].query(sample, k=1)
                fraction = float(
                    np.mean(distances <= association_cell * 2.0)
                )
                if fraction > best_fraction:
                    best_instance, best_fraction = instance_index, fraction
            part = parts_per_instance.get(best_instance, 0)
            parts_per_instance[best_instance] = part + 1
            if part == 0:
                filename = f"object_{best_instance:03d}.ply"
            else:
                filename = f"object_{best_instance:03d}_part{part + 1}.ply"
            target = args.output_dir / filename
            if not o3d.io.write_triangle_mesh(str(target), component):
                raise RuntimeError(f"failed to write object mesh: {target}")
            objects.append(
                {
                    "file": filename,
                    "instance": int(best_instance),
                    "volume": volume_index,
                    "is_background": bool(best_instance == background_index),
                    "assignment_fraction": best_fraction,
                    "vertex_count": int(len(component.vertices)),
                    "face_count": int(len(component.triangles)),
                    "watertight": bool(component.is_watertight()),
                    "edge_manifold": bool(component.is_edge_manifold()),
                    "views_seen": instances[best_instance]["views"],
                    "lifted_points": int(
                        len(instances[best_instance]["points"])
                    ),
                }
            )
            print(f"[instance_recon] wrote {filename}: "
                  f"{len(component.vertices)} vertices, "
                  f"{len(component.triangles)} faces, instance "
                  f"{best_instance}, volume {volume_index}, watertight "
                  f"{component.is_watertight()}", flush=True)

    if not objects:
        raise RuntimeError(
            "per-volume TSDF fusion produced no object mesh at or over "
            f"the minimum vertex floor of {args.min_object_vertices}"
        )
    objects.sort(key=lambda obj: obj["file"])

    record_list_limit = 1000
    edges_record, edge_count = capped_list(
        [
            {
                "a": int(edge["a"]),
                "b": int(edge["b"]),
                "distance": edge["distance"],
                "weight": edge["weight"],
            }
            for edge in edges
        ],
        record_list_limit,
    )
    conflicts_record, conflict_count = capped_list(
        conflicts, record_list_limit
    )
    record = {
        "record_list_limit": record_list_limit,
        "method": (
            "InstanceRecon decomposition (Schmid et al. 2026): predicted "
            "instance masks, per-volume TSDF, proximity-weighted graph "
            "coloring, connected-component extraction"
        ),
        "completion_method": (
            "TSDF closure only: surfaces are closed by the fused TSDF "
            "volume; the paper's learned TRELLIS.2 generative completion "
            "is not included because the authors have released no code "
            "or weights (checked 2026-11-30)"
        ),
        "mask_source": (
            "Segment Anything automatic mask generation on the posed "
            "undistorted RGB images"
        ),
        "depth_source": (
            "gsplat expected depth rendered from the trained FasterGS "
            "splat, masked at the opacity threshold"
        ),
        "splat": str(args.splat),
        "scene": str(args.scene),
        "output_dir": str(args.output_dir),
        "views": len(views),
        "image_scale_factor": args.image_scale_factor,
        "opacity_threshold": args.opacity_threshold,
        "scene_extent": extent,
        "raw_extent": raw_extent,
        "voxel_length": voxel_length,
        "sdf_trunc": sdf_trunc,
        "num_volumes": args.num_volumes,
        "proximity_distance": proximity_distance,
        "association_cell": association_cell,
        "sam_model_type": args.sam_model_type,
        "sam_checkpoint": str(args.sam_checkpoint),
        "points_per_side": args.points_per_side,
        "lifted_masks": len(mask_records),
        "global_instances": len(instances),
        "background_instance": background_index,
        "proximity_edge_count": edge_count,
        "proximity_edges": edges_record,
        "coloring_conflict_count": conflict_count,
        "coloring_conflicts": conflicts_record,
        "instances": [
            {
                "instance": i,
                "volume": int(instances[i]["volume"]),
                "is_background": bool(i == background_index),
                "lifted_points": int(len(instances[i]["points"])),
                "views_seen": instances[i]["views"],
                "mask_records": instances[i]["mask_records"],
            }
            for i in range(len(instances))
        ],
        "dropped_instance_groups": dropped_groups,
        "dropped_components": components_dropped,
        "objects": objects,
        "object_count": len(objects),
    }
    record_path = args.output_dir / "instance_recon.json"
    record_path.write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[instance_recon] {len(objects)} object meshes written to "
          f"{args.output_dir}; record written to {record_path}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

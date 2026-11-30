"""splat2world Phase 1: minimal pipeline orchestrator.

Pipeline (one input, end to end):

    iPhone video or image folder
      -> frame extraction          (ffmpeg, video inputs only)
      -> SfM                       (COLMAP: feature_extractor, matcher, mapper)
      -> training + mesh           (Gaussian Opacity Fields: train.py,
                                    extract_mesh.py)
      -> export                    (trained splat and GOF mesh copied into
                                    the output layout)
      -> mesh cleanup              (Phase 7, Automation Layer duty 6:
                                    outlier removal and small component
                                    filtering on the exported mesh, in
                                    place; see clean_mesh)
      -> collision mesh            (PlayCanvas splat-transform: voxelize,
                                    external fill, carve, collision mesh)

Output layout (under --output-dir):

    geometry/high_quality_mesh.ply   faithful mesh from GOF
    geometry/collision_mesh.glb     collision mesh from splat-transform
    geometry/scene.voxel.json/.bin  voxel grid written by splat-transform
    visuals/scene.ply                trained Gaussian splat
    segmentation/                    reserved for Phase 3 (VCAR)
    metadata.json                    inputs, parameters, stage timings,
                                     output file paths, and, under the
                                     top-level key "mesh_cleanup", the
                                     cleanup counts and thresholds

Phase 7 metadata note: this branch adds exactly one new top-level
metadata key, "mesh_cleanup". The Phase 2 VRAM work adds its own key
"vram" and the Phase 4 quality work adds "quality_checks"; nothing in
"mesh_cleanup" uses those names, and no Phase 1 key is renamed.

House rule, enforced throughout: NO FALLBACKS. A missing external tool is
detected before anything runs and raises FileNotFoundError naming the tool.
A stage that exits non-zero, or an expected output file that does not
appear, raises RuntimeError immediately. Nothing is substituted, skipped,
or retried with a different tool.

Standard library only. The external tools (COLMAP, ffmpeg, a Gaussian
Opacity Fields checkout, and splat-transform) are invoked as subprocesses
and must already be installed on the machine that runs this script
(the target machine is an RTX 4060 Ti 16 GB box; this file itself is
platform-independent).
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class Config:
    """All inputs for one pipeline run. Paths may be given as str or Path."""

    input_path: Path
    output_dir: Path
    work_dir: Path
    gof_dir: Path
    python_bin: str = "python"
    colmap_bin: str = "colmap"
    ffmpeg_bin: str = "ffmpeg"
    splat_transform_bin: str = "splat-transform"
    iterations: int = 30000
    resolution: int = 2
    fps: float = 2.0
    seed_pos: str = "0,1.6,0"
    voxel_size: float = 0.05
    collision_mesh: str = "smooth"
    matcher: str = "sequential"
    cleanup_enabled: bool = True
    cleanup_outlier_sigma: float = 5.0
    cleanup_min_component_vertices: int = 10
    cleanup_min_component_fraction: float = 0.01

    def __post_init__(self) -> None:
        self.input_path = Path(self.input_path)
        self.output_dir = Path(self.output_dir)
        self.work_dir = Path(self.work_dir)
        self.gof_dir = Path(self.gof_dir)
        if self.cleanup_outlier_sigma <= 0:
            raise ValueError("cleanup_outlier_sigma must be greater than zero")
        if self.cleanup_min_component_vertices < 1:
            raise ValueError("cleanup_min_component_vertices must be at least 1")
        if not 0.0 <= self.cleanup_min_component_fraction <= 1.0:
            raise ValueError(
                "cleanup_min_component_fraction must be between 0 and 1"
            )


# ---------------------------------------------------------------------------
# Path helpers (pure)
# ---------------------------------------------------------------------------


def scene_dir(cfg: Config) -> Path:
    """COLMAP scene directory: images/, database.db, sparse/0 live here."""
    return cfg.work_dir / "scene"


def images_dir(cfg: Config) -> Path:
    return scene_dir(cfg) / "images"


def database_path(cfg: Config) -> Path:
    return scene_dir(cfg) / "database.db"


def sparse_dir(cfg: Config) -> Path:
    return scene_dir(cfg) / "sparse"


def model_dir(cfg: Config) -> Path:
    """GOF model directory (train.py -m)."""
    return cfg.work_dir / "model"


def gof_mesh_path(cfg: Config) -> Path:
    """Mesh written by GOF extract_mesh.py for the configured iteration."""
    return (
        model_dir(cfg)
        / "test"
        / f"ours_{cfg.iterations}"
        / "fusion"
        / "mesh_binary_search_7.ply"
    )


def splat_path(cfg: Config) -> Path:
    """Trained Gaussian splat written by GOF train.py."""
    return (
        model_dir(cfg)
        / "point_cloud"
        / f"iteration_{cfg.iterations}"
        / "point_cloud.ply"
    )


def mesh_out_path(cfg: Config) -> Path:
    return cfg.output_dir / "geometry" / "high_quality_mesh.ply"


def splat_out_path(cfg: Config) -> Path:
    return cfg.output_dir / "visuals" / "scene.ply"


def voxel_out_path(cfg: Config) -> Path:
    return cfg.output_dir / "geometry" / "scene.voxel.json"


def collision_glb_path(cfg: Config) -> Path:
    """The .collision.glb splat-transform writes next to the voxel json."""
    return cfg.output_dir / "geometry" / "scene.collision.glb"


def collision_out_path(cfg: Config) -> Path:
    return cfg.output_dir / "geometry" / "collision_mesh.glb"


def metadata_path(cfg: Config) -> Path:
    return cfg.output_dir / "metadata.json"


def output_paths(cfg: Config) -> dict[str, str]:
    """Every file the pipeline promises, keyed by short name."""
    return {
        "high_quality_mesh": str(mesh_out_path(cfg)),
        "collision_mesh": str(collision_out_path(cfg)),
        "scene_splat": str(splat_out_path(cfg)),
        "voxel_json": str(voxel_out_path(cfg)),
        "metadata": str(metadata_path(cfg)),
    }


# ---------------------------------------------------------------------------
# Command builders (pure: no side effects, no subprocesses)
# ---------------------------------------------------------------------------


def build_frame_extract_command(cfg: Config) -> list[str]:
    """ffmpeg: extract frames from the input video into scene/images."""
    return [
        cfg.ffmpeg_bin,
        "-y",
        "-i",
        str(cfg.input_path),
        "-vf",
        f"fps={cfg.fps}",
        str(images_dir(cfg) / "frame_%06d.jpg"),
    ]


def build_colmap_commands(cfg: Config) -> list[list[str]]:
    """COLMAP: feature_extractor, matcher (per cfg.matcher), mapper.

    The mapper writes the sparse model to <sparse_dir>/0/..., which is the
    layout GOF (3DGS data format) expects under scene_dir.
    """
    db = str(database_path(cfg))
    images = str(images_dir(cfg))
    if cfg.matcher == "sequential":
        matcher_cmd = [cfg.colmap_bin, "sequential_matcher", "--database_path", db]
    elif cfg.matcher == "exhaustive":
        matcher_cmd = [cfg.colmap_bin, "exhaustive_matcher", "--database_path", db]
    else:
        raise ValueError(
            f"unknown matcher {cfg.matcher!r}: expected 'sequential' or 'exhaustive'"
        )
    return [
        [
            cfg.colmap_bin,
            "feature_extractor",
            "--database_path",
            db,
            "--image_path",
            images,
            "--ImageReader.single_camera",
            "1",
        ],
        matcher_cmd,
        [
            cfg.colmap_bin,
            "mapper",
            "--database_path",
            db,
            "--image_path",
            images,
            "--output_path",
            str(sparse_dir(cfg)),
        ],
    ]


def build_gof_commands(cfg: Config) -> list[list[str]]:
    """GOF: train, then extract_mesh. Both run with cwd=cfg.gof_dir."""
    return [
        [
            cfg.python_bin,
            "train.py",
            "-s",
            str(scene_dir(cfg)),
            "-m",
            str(model_dir(cfg)),
            "-r",
            str(cfg.resolution),
            "--iterations",
            str(cfg.iterations),
        ],
        [
            cfg.python_bin,
            "extract_mesh.py",
            "-m",
            str(model_dir(cfg)),
            "--iteration",
            str(cfg.iterations),
        ],
    ]


def build_collision_command(cfg: Config) -> list[str]:
    """splat-transform: one run, one .voxel.json output, .collision.glb beside it.

    Input is the exported splat at output/visuals/scene.ply, so in
    run_pipeline this stage runs after the export copy, not before it.
    """
    return [
        cfg.splat_transform_bin,
        str(splat_out_path(cfg)),
        "--filter-cluster",
        "--seed-pos",
        cfg.seed_pos,
        "--voxel-size",
        str(cfg.voxel_size),
        "--voxel-external-fill",
        "--voxel-carve",
        "--collision-mesh",
        cfg.collision_mesh,
        str(voxel_out_path(cfg)),
    ]


# ---------------------------------------------------------------------------
# Input classification and tool checks
# ---------------------------------------------------------------------------


def classify_input(cfg: Config) -> str:
    """Return 'video' or 'images'. Anything else raises ValueError."""
    path = cfg.input_path
    if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
        return "video"
    if path.is_dir():
        if not find_images(path):
            raise ValueError(f"input directory contains no image files: {path}")
        return "images"
    raise ValueError(
        f"input must be a video file {sorted(VIDEO_SUFFIXES)} or a directory "
        f"of images, got: {path}"
    )


def find_images(folder: Path) -> list[Path]:
    """Image files directly inside folder, sorted by name."""
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def check_tools(cfg: Config, input_kind: str) -> None:
    """Verify every required external tool exists. Missing -> FileNotFoundError.

    No fallbacks and no substitutes: this runs before any stage starts so a
    misconfigured machine fails in seconds, not halfway through a training.
    """
    binaries = [
        ("COLMAP", cfg.colmap_bin),
        ("splat-transform", cfg.splat_transform_bin),
        ("Python (for GOF)", cfg.python_bin),
    ]
    if input_kind == "video":
        binaries.append(("ffmpeg", cfg.ffmpeg_bin))
    for name, binary in binaries:
        if shutil.which(binary) is None:
            raise FileNotFoundError(
                f"required tool not found: {name} (looked for {binary!r} on PATH)"
            )
    for script in ("train.py", "extract_mesh.py"):
        candidate = cfg.gof_dir / script
        if not candidate.is_file():
            raise FileNotFoundError(
                f"required tool not found: Gaussian Opacity Fields {script} "
                f"(looked for {candidate})"
            )



# ---------------------------------------------------------------------------
# Mesh cleanup (Phase 7, Automation Layer duty 6)
# ---------------------------------------------------------------------------
#
# Cleanup runs on the extracted high-quality mesh only, after mesh
# extraction and the export copy, in place at
# geometry/high_quality_mesh.ply, and before every downstream consumer:
# the Phase 6 mesh-to-GLB conversion (which must read the cleaned PLY),
# and the delivered mesh itself. It does NOT touch
# visuals/scene.ply: that file is the appearance layer, and it is also
# the collision stage's input, so the collision stage is unchanged by
# cleanup. No external tool is used: the PLY reader, writer, and
# cleanup below are standard library only, like the rest of this file.
#
# The two rules, both stated in full in USAGE.md:
#
# 1. Outlier removal. Connected components are built from faces that
#    share a vertex (a vertex in no face is its own component). The
#    largest component, by vertex count, is the main body. Its
#    centroid, and the mean and standard deviation of its vertices'
#    distances from that centroid, define the scale of the scene.
#    A separate component is an outlier component when its centroid
#    is farther from the main body centroid than both the main
#    body's radius (its farthest vertex distance) and the mean plus
#    cleanup_outlier_sigma times the standard deviation. A vertex
#    of the main body itself is a spike outlier when its distance
#    exceeds that same mean plus sigma times standard deviation
#    limit. Every face that touches a removed vertex is removed.
#    The default sigma is 5.0: a conservative five standard
#    deviations, so legitimate corners of a room, which sit well
#    inside that limit in a connected mesh, are not cut, while
#    stray geometry tens of units away is.
#
# 2. Small component filtering. After outlier removal, components
#    are rebuilt. A component other than the largest is dropped
#    when its vertex count is below the larger of
#    cleanup_min_component_vertices (default 10 vertices: below
#    that a fragment carries no usable surface) and
#    cleanup_min_component_fraction times the largest component's
#    vertex count (default 0.01, one percent: the floor scales
#    with scene size instead of staying absolute). The largest
#    component is always kept, even if it is itself small, so a
#    tiny but clean mesh passes through unchanged in counts.

_PLY_SCALAR_TYPES = {
    "char": ("b", 1), "int8": ("b", 1),
    "uchar": ("B", 1), "uint8": ("B", 1),
    "short": ("h", 2), "int16": ("h", 2),
    "ushort": ("H", 2), "uint16": ("H", 2),
    "int": ("i", 4), "int32": ("i", 4),
    "uint": ("I", 4), "uint32": ("I", 4),
    "float": ("f", 4), "float32": ("f", 4),
    "double": ("d", 8), "float64": ("d", 8),
}


class PlyMesh:
    """A parsed PLY mesh: header shape plus vertex and face rows.

    Each row is a list of values aligned with the matching property
    list; a list property's value is itself a list.
    """

    def __init__(self, fmt, comments, vertex_properties, face_properties,
                 vertices, faces):
        self.format = fmt
        self.comments = comments
        self.vertex_properties = vertex_properties
        self.face_properties = face_properties
        self.vertices = vertices
        self.faces = faces

    def positions(self):
        """(x, y, z) per vertex, located by property name."""
        names = [name for name, _kind in self.vertex_properties]
        try:
            ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
        except ValueError:
            raise ValueError("PLY vertex element has no x, y, z properties")
        return [(row[ix], row[iy], row[iz]) for row in self.vertices]

    def face_indices(self):
        """Vertex index list per face, located by the list property."""
        for idx, (_name, kind) in enumerate(self.face_properties):
            if kind[0] == "list":
                return [list(row[idx]) for row in self.faces]
        raise ValueError("PLY face element has no list property for indices")


def _parse_ply_header(raw):
    """Split raw PLY bytes into (format, comments, elements, body)."""
    lines = []
    pos = 0
    while True:
        end = raw.find(b"\n", pos)
        if end == -1:
            raise ValueError("PLY header has no end_header line")
        line = raw[pos:end].rstrip(b"\r").decode("ascii")
        pos = end + 1
        lines.append(line)
        if line == "end_header":
            break
    if not lines or lines[0] != "ply":
        raise ValueError("not a PLY file: first line is not 'ply'")
    fmt = None
    comments = []
    elements = []  # [name, count, [(prop_name, kind), ...]]
    current = None
    for line in lines[1:-1]:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "comment":
            comments.append(line[len("comment"):].strip())
        elif parts[0] == "element":
            current = [parts[1], int(parts[2]), []]
            elements.append(current)
        elif parts[0] == "property" and current is not None:
            if parts[1] == "list":
                kind = ("list", parts[2], parts[3])
                current[2].append((parts[4], kind))
            else:
                current[2].append((parts[2], ("scalar", parts[1])))
        else:
            raise ValueError(f"unsupported PLY header line: {line!r}")
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"unsupported PLY format: {fmt!r}")
    return fmt, comments, elements, raw[pos:]


def _ply_struct(fmt, type_name):
    code, _size = _PLY_SCALAR_TYPES[type_name]
    endian = "<" if fmt == "binary_little_endian" else ">"
    return struct.Struct(endian + code)


def read_ply_mesh(path):
    """Read a vertex/face PLY file (ascii or binary) into a PlyMesh."""
    raw = Path(path).read_bytes()
    fmt, comments, elements, body = _parse_ply_header(raw)
    names = [name for name, _count, _props in elements]
    if names != ["vertex", "face"]:
        raise ValueError(
            f"unsupported PLY elements {names}: expected ['vertex', 'face']"
        )
    rows_by_element = {}
    if fmt == "ascii":
        tokens = body.decode("ascii").split()
        cursor = 0

        def take():
            nonlocal cursor
            value = tokens[cursor]
            cursor += 1
            return value

        for name, count, props in elements:
            rows = []
            for _ in range(count):
                row = []
                for _pname, kind in props:
                    if kind[0] == "list":
                        n = int(take())
                        item_code = _PLY_SCALAR_TYPES[kind[2]][0]
                        row.append([
                            struct.unpack(item_code, struct.pack(item_code, float(take())))[0]
                            if item_code in "fd" else int(take())
                            for _ in range(n)
                        ])
                    elif _PLY_SCALAR_TYPES[kind[1]][0] in "fd":
                        row.append(float(take()))
                    else:
                        row.append(int(take()))
                rows.append(row)
            rows_by_element[name] = rows
    else:
        offset = 0
        for name, count, props in elements:
            rows = []
            compiled = []
            for _pname, kind in props:
                if kind[0] == "list":
                    compiled.append((kind, _ply_struct(fmt, kind[1]),
                                       _ply_struct(fmt, kind[2])))
                else:
                    compiled.append((kind, _ply_struct(fmt, kind[1]), None))
            for _ in range(count):
                row = []
                for kind, first, second in compiled:
                    if kind[0] == "list":
                        n = first.unpack_from(body, offset)[0]
                        offset += first.size
                        values = []
                        for _ in range(n):
                            values.append(second.unpack_from(body, offset)[0])
                            offset += second.size
                        row.append(values)
                    else:
                        row.append(first.unpack_from(body, offset)[0])
                        offset += first.size
                rows.append(row)
            rows_by_element[name] = rows
    _vn, _vc, vertex_props = elements[0]
    _fn, _fc, face_props = elements[1]
    return PlyMesh(fmt, comments, vertex_props, face_props,
                   rows_by_element["vertex"], rows_by_element["face"])


def _format_ascii_value(kind, value):
    if kind[0] == "scalar" and _PLY_SCALAR_TYPES[kind[1]][0] in "fd":
        return repr(float(value))
    return str(int(value))


def write_ply_mesh(path, mesh):
    """Write a PlyMesh back in its original format and property shape."""
    header_lines = ["ply"]
    if mesh.format == "ascii":
        header_lines.append("format ascii 1.0")
    else:
        header_lines.append(f"format {mesh.format} 1.0")
    for comment in mesh.comments:
        header_lines.append(f"comment {comment}" if comment else "comment")
    for name, rows, props in (
        ("vertex", mesh.vertices, mesh.vertex_properties),
        ("face", mesh.faces, mesh.face_properties),
    ):
        header_lines.append(f"element {name} {len(rows)}")
        for pname, kind in props:
            if kind[0] == "list":
                header_lines.append(
                    f"property list {kind[1]} {kind[2]} {pname}")
            else:
                header_lines.append(f"property {kind[1]} {pname}")
    header_lines.append("end_header")
    header = ("\n".join(header_lines) + "\n").encode("ascii")
    chunks = [header]
    if mesh.format == "ascii":
        lines = []
        for rows, props in ((mesh.vertices, mesh.vertex_properties),
                            (mesh.faces, mesh.face_properties)):
            for row in rows:
                parts = []
                for value, (_pname, kind) in zip(row, props):
                    if kind[0] == "list":
                        parts.append(str(len(value)))
                        item_kind = ("scalar", kind[2])
                        parts.extend(
                            _format_ascii_value(item_kind, item)
                            for item in value)
                    else:
                        parts.append(_format_ascii_value(kind, value))
                lines.append(" ".join(parts))
        chunks.append(("\n".join(lines) + "\n").encode("ascii"))
    else:
        body = bytearray()
        for rows, props in ((mesh.vertices, mesh.vertex_properties),
                            (mesh.faces, mesh.face_properties)):
            for row in rows:
                for value, (_pname, kind) in zip(row, props):
                    if kind[0] == "list":
                        body += _ply_struct(mesh.format, kind[1]).pack(len(value))
                        item_struct = _ply_struct(mesh.format, kind[2])
                        for item in value:
                            body += item_struct.pack(item)
                    else:
                        body += _ply_struct(mesh.format, kind[1]).pack(value)
        chunks.append(bytes(body))
    Path(path).write_bytes(b"".join(chunks))


def _connected_components(vertex_count, faces):
    """Components of vertices joined by faces; isolated vertices alone."""
    parent = list(range(vertex_count))

    def find(a, parent=parent):
        # Iterative find with full path compression. ``parent`` is bound
        # as a default argument so lookups stay local. This changes only
        # the internal shape of the union-find tree, never the partition:
        # the returned groups are built by scanning vertices in increasing
        # order, so each group is sorted and groups are ordered by their
        # smallest vertex, regardless of which member is the tree root.
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for face in faces:
        if not face:
            continue
        # ``first_root`` is exactly what find(face[0]) would return on
        # each iteration of the original loop: after a union it is the
        # root face[0] was just attached under, and after a non-union it
        # is unchanged. Keeping it in a local avoids a redundant find.
        first_root = find(face[0])
        for other in face[1:]:
            other_root = find(other)
            if first_root != other_root:
                parent[first_root] = other_root
                first_root = other_root
    groups = {}
    for vertex in range(vertex_count):
        root = find(vertex)
        group = groups.get(root)
        if group is None:
            groups[root] = [vertex]
        else:
            group.append(vertex)
    return list(groups.values())


def _centroid(positions, indices):
    n = len(indices)
    return tuple(sum(positions[i][axis] for i in indices) / n
                 for axis in range(3))


def _distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def clean_mesh(positions, faces, outlier_sigma=5.0,
               min_component_vertices=10, min_component_fraction=0.01):
    """Apply both cleanup rules to (positions, faces).

    Returns (keep_vertices, keep_faces, stats): sorted vertex indices
    and face indices (into the input lists) that survive, plus the
    counts dict stored under metadata key "mesh_cleanup" (without
    the enabled/skipped wrapper, which clean_mesh_file adds).
    """
    vertex_count = len(positions)
    face_count = len(faces)
    stats = {
        "vertices_before": vertex_count,
        "faces_before": face_count,
        "vertices_after": vertex_count,
        "faces_after": face_count,
        "outlier_vertices_removed": 0,
        "outlier_faces_removed": 0,
        "small_component_vertices_removed": 0,
        "small_component_faces_removed": 0,
        "components_before": 0,
        "components_after": 0,
        "components_dropped_outlier": 0,
        "components_dropped_small": 0,
        "thresholds": {
            "outlier_sigma": outlier_sigma,
            "min_component_vertices": min_component_vertices,
            "min_component_fraction": min_component_fraction,
        },
    }
    if vertex_count == 0:
        return [], [], stats

    print(f"[mesh_cleanup] clean_mesh: {vertex_count} vertices, "
          f"{face_count} faces; computing connected components",
          flush=True)
    components = _connected_components(vertex_count, faces)
    stats["components_before"] = len(components)
    print(f"[mesh_cleanup] components before: {len(components)}; "
          f"checking outlier components", flush=True)
    largest = max(components, key=lambda comp: (len(comp), comp))
    center = _centroid(positions, largest)
    distances = [_distance(positions[i], center) for i in largest]
    mean = sum(distances) / len(distances)
    variance = sum((d - mean) ** 2 for d in distances) / len(distances)
    limit = mean + outlier_sigma * math.sqrt(variance)
    radius = max(distances)

    removed_vertices = set()
    dropped_outlier_components = 0
    for comp in components:
        # Components are a disjoint partition, so a component whose set
        # equals set(largest) would share every vertex with largest and
        # therefore be largest itself. The identity test is exact and
        # avoids rebuilding set(largest) once per component.
        if comp is largest:
            continue
        comp_center = _centroid(positions, comp)
        if _distance(comp_center, center) > max(radius, limit):
            removed_vertices.update(comp)
            dropped_outlier_components += 1
    for vertex, dist in zip(largest, distances):
        if dist > limit:
            removed_vertices.add(vertex)
    outlier_faces = {
        idx for idx, face in enumerate(faces)
        if any(v in removed_vertices for v in face)
    }
    stats["outlier_vertices_removed"] = len(removed_vertices)
    stats["outlier_faces_removed"] = len(outlier_faces)
    stats["components_dropped_outlier"] = dropped_outlier_components

    print(f"[mesh_cleanup] outlier removal: {len(removed_vertices)} "
          f"vertices, {len(outlier_faces)} faces removed; "
          f"recomputing remaining components", flush=True)
    keep_vertices = [v for v in range(vertex_count)
                     if v not in removed_vertices]
    keep_faces = [f for f in range(face_count) if f not in outlier_faces]

    # Small component filtering, on the components that remain.
    remaining_components = _connected_components(
        vertex_count, [faces[f] for f in keep_faces])
    # _connected_components covers every vertex; restrict to kept ones
    # and drop groups that lost all their vertices to outlier removal.
    remaining_components = [
        [v for v in comp if v not in removed_vertices]
        for comp in remaining_components
    ]
    remaining_components = [c for c in remaining_components if c]
    print(f"[mesh_cleanup] remaining components: "
          f"{len(remaining_components)}; filtering small components",
          flush=True)
    dropped_small_components = 0
    if remaining_components:
        largest_after = max(remaining_components,
                            key=lambda comp: (len(comp), comp))
        floor = max(min_component_vertices,
                    math.ceil(min_component_fraction * len(largest_after)))
        small_vertices = set()
        small_components = 0
        for comp in remaining_components:
            # Same disjoint-partition argument as for ``largest`` above:
            # the identity test is exact, no set rebuild is needed.
            if comp is largest_after:
                continue
            if len(comp) < floor:
                small_vertices.update(comp)
                small_components += 1
        # Every component counted here is non-empty, so it contributes
        # at least one vertex; small_components is therefore exactly the
        # number of whole components the small filter drops.
        dropped_small_components = small_components
        if small_vertices:
            small_faces = {
                f for f in keep_faces
                if any(v in small_vertices for v in faces[f])
            }
            stats["small_component_vertices_removed"] = len(small_vertices)
            stats["small_component_faces_removed"] = len(small_faces)
            stats["components_dropped_small"] = small_components
            keep_vertices = [v for v in keep_vertices
                             if v not in small_vertices]
            keep_faces = [f for f in keep_faces if f not in small_faces]

    # components_after is derived exactly from remaining_components,
    # with no third _connected_components call:
    # - Small filtering removes whole remaining components only (every
    #   vertex of a dropped component, and no other vertex, goes into
    #   small_vertices), and largest_after is always kept, so at least
    #   one component survives whenever remaining_components is non-empty.
    # - No face joins two different remaining components, by definition
    #   of that grouping, so every face removed as a small face has all
    #   its vertices in a dropped component. Removing those faces and
    #   vertices therefore cannot split, merge, or otherwise change any
    #   surviving component.
    # - Hence the final components are exactly the surviving remaining
    #   components. (In the old code the dropped vertices reappeared in
    #   the third grouping only as components with no kept vertex, which
    #   its count filtered out, giving this same number.)
    # - remaining_components is empty exactly when the kept set before
    #   small filtering was empty, and small filtering only removes
    #   vertices, so keep_vertices is empty in that case too; the first
    #   branch covers it with the old code's 0.
    if not keep_vertices:
        stats["components_after"] = 0
    else:
        stats["components_after"] = (
            len(remaining_components) - dropped_small_components)
    stats["vertices_after"] = len(keep_vertices)
    stats["faces_after"] = len(keep_faces)
    print(f"[mesh_cleanup] clean_mesh done: {stats['vertices_after']} "
          f"vertices, {stats['faces_after']} faces, "
          f"{stats['components_after']} components remain", flush=True)
    return keep_vertices, keep_faces, stats


def mesh_cleanup_thresholds(cfg):
    return {
        "outlier_sigma": cfg.cleanup_outlier_sigma,
        "min_component_vertices": cfg.cleanup_min_component_vertices,
        "min_component_fraction": cfg.cleanup_min_component_fraction,
    }


def skipped_mesh_cleanup(cfg, reason):
    """The metadata "mesh_cleanup" value when no cleanup was run."""
    return {
        "enabled": bool(cfg.cleanup_enabled),
        "skipped": True,
        "reason": reason,
        "vertices_before": None,
        "faces_before": None,
        "vertices_after": None,
        "faces_after": None,
        "outlier_vertices_removed": 0,
        "outlier_faces_removed": 0,
        "small_component_vertices_removed": 0,
        "small_component_faces_removed": 0,
        "components_before": None,
        "components_after": None,
        "components_dropped_outlier": 0,
        "components_dropped_small": 0,
        "thresholds": mesh_cleanup_thresholds(cfg),
    }


def clean_mesh_file(path, cfg):
    """Clean one PLY mesh file in place; return the metadata dict.

    The file is rewritten only when something was actually removed,
    so a clean mesh keeps its exact original bytes.
    """
    mesh = read_ply_mesh(path)
    positions = mesh.positions()
    faces = mesh.face_indices()
    keep_vertices, keep_faces, stats = clean_mesh(
        positions, faces,
        outlier_sigma=cfg.cleanup_outlier_sigma,
        min_component_vertices=cfg.cleanup_min_component_vertices,
        min_component_fraction=cfg.cleanup_min_component_fraction,
    )
    result = {"enabled": True, "skipped": False, "reason": None}
    result.update(stats)
    removed = (stats["vertices_before"] - stats["vertices_after"]
               + stats["faces_before"] - stats["faces_after"])
    if removed:
        remap = {old: new for new, old in enumerate(keep_vertices)}
        mesh.vertices = [mesh.vertices[old] for old in keep_vertices]
        face_index_pos = next(
            idx for idx, (_n, kind) in enumerate(mesh.face_properties)
            if kind[0] == "list")
        new_faces = []
        for old_face in keep_faces:
            row = list(mesh.faces[old_face])
            row[face_index_pos] = [remap[v] for v in row[face_index_pos]]
            new_faces.append(row)
        mesh.faces = new_faces
        write_ply_mesh(path, mesh)
    print(f"[mesh_cleanup] {path}: vertices "
          f"{stats['vertices_before']} -> {stats['vertices_after']}, "
          f"faces {stats['faces_before']} -> {stats['faces_after']} "
          f"(outliers: {stats['outlier_vertices_removed']} vertices, "
          f"{stats['outlier_faces_removed']} faces; small components: "
          f"{stats['components_dropped_small']} dropped)", flush=True)
    return result


# ---------------------------------------------------------------------------
# Stage execution
# ---------------------------------------------------------------------------


def _run(stage: str, command: list[str], cwd: Path | None = None) -> float:
    """Run one command with visible progress. Returns elapsed seconds.

    check semantics are handled manually so a failure raises RuntimeError
    naming the stage, the exit code, and the exact command.
    """
    print(f"[{stage}] $ {shlex.join(command)}", flush=True)
    start = time.perf_counter()
    result = subprocess.run(command, cwd=cwd)
    elapsed = time.perf_counter() - start
    if result.returncode != 0:
        raise RuntimeError(
            f"stage {stage!r} failed with exit code {result.returncode}: "
            f"{shlex.join(command)}"
        )
    print(f"[{stage}] done in {elapsed:.1f}s", flush=True)
    return elapsed


def _planned_stages(cfg: Config, input_kind: str) -> list[tuple[str, list[str], Path | None]]:
    """(stage name, command, cwd) for every subprocess stage, in run order."""
    stages: list[tuple[str, list[str], Path | None]] = []
    if input_kind == "video":
        stages.append(("frame_extract", build_frame_extract_command(cfg), None))
    for command in build_colmap_commands(cfg):
        stages.append((f"colmap_{command[1]}", command, None))
    train_cmd, extract_cmd = build_gof_commands(cfg)
    stages.append(("gof_train", train_cmd, cfg.gof_dir))
    stages.append(("gof_extract_mesh", extract_cmd, cfg.gof_dir))
    stages.append(("collision", build_collision_command(cfg), None))
    return stages


def _make_output_layout(cfg: Config) -> None:
    for sub in ("geometry", "visuals", "segmentation"):
        (cfg.output_dir / sub).mkdir(parents=True, exist_ok=True)


def _write_metadata(cfg: Config, metadata: dict) -> dict:
    _make_output_layout(cfg)
    with open(metadata_path(cfg), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    return metadata


def _base_metadata(cfg: Config, dry_run: bool, durations: dict[str, float],
                   mesh_cleanup: dict | None = None) -> dict:
    if mesh_cleanup is None:
        mesh_cleanup = skipped_mesh_cleanup(cfg, "cleanup not run")
    return {
        "input": str(cfg.input_path),
        "dry_run": dry_run,
        "iterations": cfg.iterations,
        "resolution": cfg.resolution,
        "seed_pos": cfg.seed_pos,
        "voxel_size": cfg.voxel_size,
        "collision_mesh": cfg.collision_mesh,
        "matcher": cfg.matcher,
        "stage_durations_seconds": durations,
        "mesh_cleanup": mesh_cleanup,
        "outputs": output_paths(cfg),
        "output_dir": str(cfg.output_dir),
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(cfg: Config, dry_run: bool = False) -> dict:
    """Run the Phase 1 pipeline (or, with dry_run, only print the plan).

    Returns the metadata dict that is also written to
    <output_dir>/metadata.json.
    """
    input_kind = classify_input(cfg)
    planned = _planned_stages(cfg, input_kind)

    if dry_run:
        _make_output_layout(cfg)
        print("dry run: no tools checked, no subprocesses run", flush=True)
        for stage, command, _cwd in planned:
            print(f"[{stage}] would run: {shlex.join(command)}", flush=True)
        durations = {stage: 0.0 for stage, _cmd, _cwd in planned}
        durations["mesh_cleanup"] = 0.0
        return _write_metadata(
            cfg,
            _base_metadata(
                cfg, True, durations,
                mesh_cleanup=skipped_mesh_cleanup(
                    cfg, "dry_run: cleanup not run"),
            ),
        )

    check_tools(cfg, input_kind)

    _make_output_layout(cfg)
    images_dir(cfg).mkdir(parents=True, exist_ok=True)
    sparse_dir(cfg).mkdir(parents=True, exist_ok=True)
    model_dir(cfg).mkdir(parents=True, exist_ok=True)

    durations: dict[str, float] = {}

    if input_kind == "images":
        start = time.perf_counter()
        images = find_images(cfg.input_path)
        print(f"[prepare_images] copying {len(images)} images into {images_dir(cfg)}", flush=True)
        for image in images:
            shutil.copy2(image, images_dir(cfg) / image.name)
        durations["prepare_images"] = time.perf_counter() - start

    # Every planned stage except collision runs first: the collision
    # command reads the exported splat (output/visuals/scene.ply), which
    # only exists after the export copy below.
    for stage, command, cwd in planned:
        if stage == "collision":
            continue
        durations[stage] = _run(stage, command, cwd=cwd)

    # Export: the trained splat and the GOF mesh move into the output layout.
    for source, target, label in (
        (splat_path(cfg), splat_out_path(cfg), "trained splat (point_cloud.ply)"),
        (gof_mesh_path(cfg), mesh_out_path(cfg), "GOF mesh (mesh_binary_search_7.ply)"),
    ):
        if not source.is_file():
            raise RuntimeError(f"expected output missing after training: {label}: {source}")
        shutil.copy2(source, target)
        print(f"[export] {label}: {source} -> {target}", flush=True)

    # Mesh cleanup (Phase 7, duty 6): in place on the exported mesh,
    # after extraction and export, before the collision stage and
    # before any downstream GLB conversion in a merged pipeline.
    # The collision stage reads visuals/scene.ply, not this mesh, and
    # cleanup does not touch scene.ply, so collision input is unchanged.
    cleanup_start = time.perf_counter()
    if cfg.cleanup_enabled:
        mesh_cleanup = clean_mesh_file(mesh_out_path(cfg), cfg)
    else:
        mesh_cleanup = skipped_mesh_cleanup(cfg, "cleanup disabled")
        print("[mesh_cleanup] disabled by configuration", flush=True)
    durations["mesh_cleanup"] = time.perf_counter() - cleanup_start

    collision_stage, collision_command, collision_cwd = next(
        entry for entry in planned if entry[0] == "collision"
    )
    durations[collision_stage] = _run(collision_stage, collision_command, cwd=collision_cwd)

    # splat-transform writes its .collision.glb beside the voxel json;
    # rename it to the output layout's name.
    produced = collision_glb_path(cfg)
    if not produced.is_file():
        raise RuntimeError(
            f"expected output missing after collision stage: {produced} "
            f"(splat-transform writes it next to {voxel_out_path(cfg)})"
        )
    produced.replace(collision_out_path(cfg))
    print(f"[export] collision mesh: {produced} -> {collision_out_path(cfg)}", flush=True)

    metadata = _base_metadata(cfg, False, durations,
                              mesh_cleanup=mesh_cleanup)
    return _write_metadata(cfg, metadata)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> tuple[Config, bool]:
    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description=(
            "splat2world Phase 1: video or image folder -> COLMAP -> "
            "Gaussian Opacity Fields -> splat-transform collision mesh."
        ),
    )
    parser.add_argument("--input-path", "--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--gof-dir", required=True, type=Path)
    parser.add_argument("--python-bin", default="python")
    parser.add_argument("--colmap-bin", default="colmap")
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--splat-transform-bin", default="splat-transform")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--resolution", type=int, default=2)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--seed-pos", default="0,1.6,0")
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--collision-mesh", default="smooth", choices=("smooth", "faces"))
    parser.add_argument("--matcher", default="sequential", choices=("sequential", "exhaustive"))
    parser.add_argument("--cleanup-outlier-sigma", type=float, default=5.0)
    parser.add_argument("--cleanup-min-component-vertices", type=int, default=10)
    parser.add_argument("--cleanup-min-component-fraction", type=float, default=0.01)
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    work_dir = args.work_dir
    if work_dir is None:
        # Scratch space (COLMAP scene + GOF model) lives beside the output
        # folder, never inside it, so the output layout stays clean.
        name = args.output_dir.name or "output"
        work_dir = args.output_dir.parent / f"{name}-work"
    cfg = Config(
        input_path=args.input_path,
        output_dir=args.output_dir,
        work_dir=work_dir,
        gof_dir=args.gof_dir,
        python_bin=args.python_bin,
        colmap_bin=args.colmap_bin,
        ffmpeg_bin=args.ffmpeg_bin,
        splat_transform_bin=args.splat_transform_bin,
        iterations=args.iterations,
        resolution=args.resolution,
        fps=args.fps,
        seed_pos=args.seed_pos,
        voxel_size=args.voxel_size,
        collision_mesh=args.collision_mesh,
        matcher=args.matcher,
        cleanup_enabled=not args.no_cleanup,
        cleanup_outlier_sigma=args.cleanup_outlier_sigma,
        cleanup_min_component_vertices=args.cleanup_min_component_vertices,
        cleanup_min_component_fraction=args.cleanup_min_component_fraction,
    )
    return cfg, args.dry_run


def main(argv: list[str] | None = None) -> int:
    cfg, dry_run = _parse_args(argv)
    try:
        run_pipeline(cfg, dry_run=dry_run)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        # Expected, user-facing failures (missing tool, failed stage, bad
        # input) print one clear line, not a traceback.
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"metadata written to {metadata_path(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

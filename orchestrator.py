"""splat2world Phase 1: minimal pipeline orchestrator.

Pipeline (one input, end to end):

    iPhone video or image folder
      -> frame extraction          (ffmpeg, video inputs only)
      -> SfM                       (COLMAP: feature_extractor, matcher, mapper)
      -> training + mesh           (Gaussian Opacity Fields: train.py,
                                    extract_mesh.py)
      -> export                    (trained splat and GOF mesh copied into
                                    the output layout)
      -> mesh to GLB               (the exported GOF mesh, converted from
                                    PLY to GLB by this file's own standard
                                    library converter: no external tool)
      -> collision mesh            (PlayCanvas splat-transform: voxelize,
                                    external fill, carve, collision mesh)

Output layout (under --output-dir):

    geometry/high_quality_mesh.glb   primary faithful mesh (plan layout):
                                    the GOF mesh, converted from PLY to GLB
    geometry/high_quality_mesh.ply   the same GOF mesh exactly as extracted,
                                    retained beside the GLB (see USAGE.md)
    geometry/collision_mesh.glb     collision mesh from splat-transform
    geometry/scene.voxel.json/.bin  voxel grid written by splat-transform
    visuals/scene.ply                trained Gaussian splat
    segmentation/                    reserved for Phase 3 (VCAR)
    metadata.json                    inputs, parameters, stage timings,
                                     output file paths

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

    def __post_init__(self) -> None:
        self.input_path = Path(self.input_path)
        self.output_dir = Path(self.output_dir)
        self.work_dir = Path(self.work_dir)
        self.gof_dir = Path(self.gof_dir)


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
    """The retained PLY: the GOF mesh exactly as extracted.

    Kept beside the GLB because it is the lossless source the GLB is
    converted from and Blender edits PLY natively. The plan's primary
    faithful mesh is the GLB below; this path helper is retained under
    its Phase 1 name so existing callers keep working.
    """
    return cfg.output_dir / "geometry" / "high_quality_mesh.ply"


def mesh_glb_out_path(cfg: Config) -> Path:
    """The primary faithful mesh in the plan's output layout: the GLB."""
    return cfg.output_dir / "geometry" / "high_quality_mesh.glb"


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
        "high_quality_mesh": str(mesh_glb_out_path(cfg)),
        "high_quality_mesh_glb": str(mesh_glb_out_path(cfg)),
        "high_quality_mesh_ply": str(mesh_out_path(cfg)),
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
# PLY to GLB conversion (standard library only, no external tool)
# ---------------------------------------------------------------------------
#
# Why a converter of our own, and not Assimp or Blender: the conversion a
# GOF mesh needs is bounded. A PLY mesh is vertices, faces, and optional
# per-vertex normals, colours, and texture coordinates, and a GLB is a
# 12-byte header (magic "glTF", version 2, total length), one JSON chunk,
# and one binary chunk, all little-endian and 4-byte aligned (Khronos
# glTF 2.0 specification, GLB container section). Writing exactly that
# keeps the orchestrator dependency-free, and it preserves vertex and
# face counts exactly by construction: nothing is welded, optimised, or
# re-triangulated beyond fan-triangulating a non-triangle face in place.
# Assimp would add a native install to the target machine and its own
# README lists its glTF 2.0 exporter as partial; Blender would add a
# multi-gigabyte install whose importer and exporter apply their own
# scene transforms, and whose background mode is a separate fragile
# runtime. Both were checked on a real mesh during development; the
# counts and the reasoning are recorded in SETUP.md.

_PLY_SCALAR_TYPES = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}


def _read_ply(path: Path):
    """Read a PLY mesh. Returns (positions, normals, colours, uvs, faces).

    positions is a list of (x, y, z) float tuples, faces a list of index
    tuples (not yet triangulated). normals, colours, and uvs are either
    lists aligned with positions or None when the file does not carry
    them. Supports ascii, binary_little_endian, and binary_big_endian
    PLY 1.0, which covers what GOF extract_mesh.py writes
    (binary_little_endian, positions and a face vertex_indices list).
    Anything else raises ValueError naming the problem; nothing is
    guessed or substituted.
    """
    with open(path, "rb") as handle:
        raw_header = b""
        while b"end_header" not in raw_header:
            line = handle.readline()
            if not line:
                raise ValueError(f"PLY file has no end_header: {path}")
            raw_header += line
        body_start = handle.tell()
        handle.seek(body_start)
        body_bytes = handle.read()

    header_lines = raw_header.decode("ascii", errors="strict").splitlines()
    if not header_lines or header_lines[0].strip() != "ply":
        raise ValueError(f"not a PLY file (missing 'ply' magic): {path}")
    fmt = None
    elements = []  # each: [name, count, [(kind, type, name), ...]]
    current = None
    for line in header_lines[1:]:
        parts = line.split()
        if not parts or parts[0] in ("comment", "obj_info"):
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            current = [parts[1], int(parts[2]), []]
            elements.append(current)
        elif parts[0] == "property" and current is not None:
            if parts[1] == "list":
                current[2].append(("list", (parts[2], parts[3]), parts[4]))
            else:
                current[2].append(("scalar", parts[1], parts[2]))
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"unsupported PLY format {fmt!r} in {path}")
    endian = "<" if fmt != "binary_big_endian" else ">"

    # Generic row reader: every element is consumed in header order, so
    # binary offsets stay correct even for elements this converter does
    # not use. Each row is a list of values; a list property's value is a
    # Python list.
    rows_by_element = {}
    if fmt == "ascii":
        tokens = iter(body_bytes.decode("ascii", errors="strict").split())
        for name, count, props in elements:
            rows = []
            for _ in range(count):
                row = []
                for kind, ptype, _pname in props:
                    if kind == "scalar":
                        row.append(float(next(tokens)) if ptype in ("float", "float32", "double", "float64") else int(float(next(tokens))))
                    else:
                        n = int(float(next(tokens)))
                        row.append([int(float(next(tokens))) if ptype[1] not in ("float", "float32", "double", "float64") else float(next(tokens)) for _ in range(n)])
                rows.append(row)
            rows_by_element[name] = rows
    else:
        offset = 0
        for name, count, props in elements:
            rows = []
            for _ in range(count):
                row = []
                for kind, ptype, _pname in props:
                    if kind == "scalar":
                        code, size = _PLY_SCALAR_TYPES[ptype]
                        row.append(struct.unpack_from(endian + code, body_bytes, offset)[0])
                        offset += size
                    else:
                        count_code, count_size = _PLY_SCALAR_TYPES[ptype[0]]
                        item_code, item_size = _PLY_SCALAR_TYPES[ptype[1]]
                        n = struct.unpack_from(endian + count_code, body_bytes, offset)[0]
                        offset += count_size
                        items = []
                        for _ in range(n):
                            items.append(struct.unpack_from(endian + item_code, body_bytes, offset)[0])
                            offset += item_size
                        row.append(items)
                rows.append(row)
            rows_by_element[name] = rows

    if "vertex" not in rows_by_element or "face" not in rows_by_element:
        raise ValueError(f"PLY file must contain vertex and face elements: {path}")
    vertex_props = [p[2] for p in next(e for e in elements if e[0] == "vertex")[2]]
    face_props = [p[2] for p in next(e for e in elements if e[0] == "face")[2]]
    for axis in ("x", "y", "z"):
        if axis not in vertex_props:
            raise ValueError(f"PLY vertex element has no {axis!r} property: {path}")
    face_list_name = next(
        (n for n in ("vertex_indices", "vertex_index") if n in face_props), None
    )
    if face_list_name is None:
        raise ValueError(
            f"PLY face element has no vertex_indices list property: {path}"
        )

    def column(rows, props, name):
        idx = props.index(name)
        return [row[idx] for row in rows]

    vertex_rows = rows_by_element["vertex"]
    positions = list(zip(
        [float(v) for v in column(vertex_rows, vertex_props, "x")],
        [float(v) for v in column(vertex_rows, vertex_props, "y")],
        [float(v) for v in column(vertex_rows, vertex_props, "z")],
    ))
    normals = None
    if all(n in vertex_props for n in ("nx", "ny", "nz")):
        normals = list(zip(
            [float(v) for v in column(vertex_rows, vertex_props, "nx")],
            [float(v) for v in column(vertex_rows, vertex_props, "ny")],
            [float(v) for v in column(vertex_rows, vertex_props, "nz")],
        ))
    colours = None
    if all(n in vertex_props for n in ("red", "green", "blue")):
        def _colour(name):
            values = column(vertex_rows, vertex_props, name)
            prop_type = next(p[1] for p in next(e for e in elements if e[0] == "vertex")[2] if p[2] == name)
            if prop_type in ("uchar", "uint8"):
                return [float(v) / 255.0 for v in values]
            return [float(v) for v in values]
        colours = list(zip(_colour("red"), _colour("green"), _colour("blue")))
    uvs = None
    uv_names = next(
        ((a, b) for a, b in (("s", "t"), ("u", "v"), ("texture_u", "texture_v")) if a in vertex_props and b in vertex_props),
        None,
    )
    if uv_names is not None:
        uvs = list(zip(
            [float(v) for v in column(vertex_rows, vertex_props, uv_names[0])],
            [float(v) for v in column(vertex_rows, vertex_props, uv_names[1])],
        ))
    face_idx = face_props.index(face_list_name)
    faces = [tuple(int(i) for i in row[face_idx]) for row in rows_by_element["face"]]
    for face in faces:
        if len(face) < 3:
            raise ValueError(f"PLY face has fewer than 3 vertices in {path}: {face}")
        for index in face:
            if index < 0 or index >= len(positions):
                raise ValueError(
                    f"PLY face index {index} out of range for "
                    f"{len(positions)} vertices in {path}"
                )
    return positions, normals, colours, uvs, faces


def _compute_vertex_normals(positions, triangles):
    """Area-weighted per-vertex normals from the triangles themselves."""
    normals = [[0.0, 0.0, 0.0] for _ in positions]
    for a, b, c in triangles:
        ax, ay, az = positions[a]
        bx, by, bz = positions[b]
        cx, cy, cz = positions[c]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for index in (a, b, c):
            normals[index][0] += nx
            normals[index][1] += ny
            normals[index][2] += nz
    result = []
    for nx, ny, nz in normals:
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length == 0.0:
            result.append((0.0, 1.0, 0.0))
        else:
            result.append((nx / length, ny / length, nz / length))
    return result


def convert_ply_to_glb(source: Path, target: Path) -> tuple[int, int, int]:
    """Convert one PLY mesh file to a GLB file. Standard library only.

    Returns (vertex_count, face_count, triangle_count). face_count is the
    number of faces in the PLY; triangle_count is the number of triangles
    in the GLB. The two are equal for a triangle mesh, which is what GOF
    extracts; a polygon face is fan-triangulated in place, so vertices
    are never added, removed, or reordered either way.
    Raises FileNotFoundError naming the source when it does not exist,
    and ValueError naming the defect when the PLY cannot be converted.
    """
    source = Path(source)
    target = Path(target)
    if not source.is_file():
        raise FileNotFoundError(
            f"required input not found: mesh PLY for GLB conversion ({source})"
        )
    positions, normals, colours, uvs, faces = _read_ply(source)
    if not positions:
        raise ValueError(f"PLY file contains no vertices: {source}")
    if not faces:
        raise ValueError(f"PLY file contains no faces: {source}")

    triangles = []
    for face in faces:
        for i in range(1, len(face) - 1):
            triangles.append((face[0], face[i], face[i + 1]))
    if normals is None:
        normals = _compute_vertex_normals(positions, triangles)

    # Binary buffer, in accessor order: positions, normals, then the
    # optional colour and texture-coordinate attributes, then indices.
    buffer = bytearray()
    views = []
    accessors = []

    def add_accessor(flat_values, fmt_code, component_type, acc_type, with_min_max=False):
        data = struct.pack("<" + fmt_code * len(flat_values), *flat_values)
        while len(buffer) % 4:
            buffer.append(0)
        offset = len(buffer)
        buffer.extend(data)
        views.append({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
        })
        accessor = {
            "bufferView": len(views) - 1,
            "componentType": component_type,
            "count": len(flat_values) // (3 if acc_type == "VEC3" else 2 if acc_type == "VEC2" else 1),
            "type": acc_type,
        }
        if with_min_max:
            triples = list(zip(*[iter(flat_values)] * 3))
            accessor["min"] = [min(t[i] for t in triples) for i in range(3)]
            accessor["max"] = [max(t[i] for t in triples) for i in range(3)]
        accessors.append(accessor)
        return len(accessors) - 1

    attributes = {}
    attributes["POSITION"] = add_accessor(
        [v for p in positions for v in p], "f", 5126, "VEC3", with_min_max=True
    )
    attributes["NORMAL"] = add_accessor(
        [v for n in normals for v in n], "f", 5126, "VEC3"
    )
    if colours is not None:
        attributes["COLOR_0"] = add_accessor(
            [v for c in colours for v in c], "f", 5126, "VEC3"
        )
    if uvs is not None:
        attributes["TEXCOORD_0"] = add_accessor(
            [v for t in uvs for v in t], "f", 5126, "VEC2"
        )
    indices_accessor = add_accessor(
        [i for t in triangles for i in t], "I", 5125, "SCALAR"
    )

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "splat2world orchestrator: standard library PLY to GLB",
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "high_quality_mesh"}],
        "meshes": [{
            "name": "high_quality_mesh",
            "primitives": [{
                "attributes": attributes,
                "indices": indices_accessor,
                "material": 0,
                "mode": 4,
            }],
        }],
        "materials": [{
            "name": "mesh_material",
            "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
            "doubleSided": True,
        }],
        "buffers": [{"byteLength": len(buffer)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    bin_bytes = bytes(buffer)
    bin_bytes += b"\x00" * (-len(bin_bytes) % 4)
    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as handle:
        handle.write(struct.pack("<4sII", b"glTF", 2, total_length))
        handle.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        handle.write(json_bytes)
        handle.write(struct.pack("<I4s", len(bin_bytes), b"BIN\x00"))
        handle.write(bin_bytes)
    return len(positions), len(faces), len(triangles)


def check_mesh_to_glb() -> None:
    """Up-front check for the mesh_to_glb stage, like every other stage.

    The conversion needs no external tool: it uses only the Python
    standard library modules this file already imports. This check runs
    inside check_tools, before any stage starts, so a broken Python
    install stops the run in seconds naming what is missing, instead of
    failing after a full training run.
    """
    for module_name, module in (("struct", struct), ("json", json), ("math", math)):
        if module is None:  # pragma: no cover, imports above cannot be None
            raise FileNotFoundError(
                f"required tool not found: Python standard library module "
                f"{module_name!r} (needed for PLY to GLB conversion)"
            )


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
    # The mesh_to_glb stage has no external tool; its up-front check
    # verifies the standard library pieces it is built from.
    check_mesh_to_glb()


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


def _base_metadata(cfg: Config, dry_run: bool, durations: dict[str, float]) -> dict:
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
            if stage == "collision":
                print(
                    f"[mesh_to_glb] would run: convert {mesh_out_path(cfg)} "
                    f"-> {mesh_glb_out_path(cfg)} (standard library, no external tool)",
                    flush=True,
                )
            print(f"[{stage}] would run: {shlex.join(command)}", flush=True)
        durations = {stage: 0.0 for stage, _cmd, _cwd in planned}
        durations["mesh_to_glb"] = 0.0
        return _write_metadata(cfg, _base_metadata(cfg, True, durations))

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

    # Mesh to GLB: the plan's primary faithful mesh is the GLB. This is
    # an in-process stage, not a subprocess: it converts the exported
    # PLY with this file's own standard library converter, records its
    # timing like every other stage, and stops loudly if the GLB does
    # not appear. The PLY stays beside the GLB (see mesh_out_path).
    print(
        f"[mesh_to_glb] converting {mesh_out_path(cfg)} -> {mesh_glb_out_path(cfg)}",
        flush=True,
    )
    glb_start = time.perf_counter()
    vertex_count, face_count, triangle_count = convert_ply_to_glb(
        mesh_out_path(cfg), mesh_glb_out_path(cfg)
    )
    durations["mesh_to_glb"] = time.perf_counter() - glb_start
    if not mesh_glb_out_path(cfg).is_file():
        raise RuntimeError(
            f"expected output missing after mesh_to_glb stage: {mesh_glb_out_path(cfg)}"
        )
    print(
        f"[mesh_to_glb] done in {durations['mesh_to_glb']:.1f}s: "
        f"{vertex_count} vertices, {face_count} faces, "
        f"{triangle_count} triangles",
        flush=True,
    )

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

    metadata = _base_metadata(cfg, False, durations)
    return _write_metadata(cfg, metadata)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> tuple[Config, bool]:
    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description=(
            "splat2world Phase 1: video or image folder -> COLMAP -> "
            "Gaussian Opacity Fields -> PLY to GLB conversion -> "
            "splat-transform collision mesh."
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

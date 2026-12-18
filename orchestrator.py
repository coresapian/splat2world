"""splat2world pipeline orchestrator (Phase 1 pipeline, Phase 2 VRAM monitoring, Phase 3 VCAR segmentation, Phase 4 quality checks).

Pipeline (one input, end to end):

    iPhone video or image folder
      -> frame extraction          (ffmpeg, video inputs only)
      -> SfM                       (COLMAP: feature_extractor, matcher, mapper)
      -> image undistortion        (COLMAP image_undistorter: PINHOLE
                                    cameras and undistorted images, the
                                    scene form the trainer consumes)
      -> training                  (FasterGS, a method plugin for the
                                    NeRFICG framework: train.py with a
                                    generated config, Colmap dataset on
                                    the undistorted scene)
      -> mesh                      (TSDF depth fusion: depths rendered
                                    from the trained splat with gsplat,
                                    fused with Open3D's scalable TSDF
                                    volume by tsdf_mesh.py)
      -> export                    (trained splat and TSDF mesh copied
                                    into the output layout)
          -> mesh to GLB               (the exported TSDF mesh, converted from
                                         PLY to GLB in-process, standard library
                                         only)
      -> segmentation              (VCAR, only with --segment: its own
                                    batch runner, see below)
      -> instance reconstruction   (InstanceRecon, only with
                                    --instance-recon: per-object
                                    complete separate meshes, see
                                    below; mutually exclusive with
                                    --segment, because both write
                                    output/segmentation/object_*.ply)
      -> object completion         (TRELLIS.2, only with
                                    --complete-objects: GENERATED
                                    complete object per instance,
                                    aligned to the measured mesh,
                                    written to
                                    segmentation/completed/; the
                                    measured meshes are never
                                    modified)
      -> collision mesh            (PlayCanvas splat-transform: voxelize,
                                    external fill, carve, collision mesh)
      -> quality checks            (Phase 4: verify the real outputs, see
                                    run_quality_checks; a failed check
                                    fails the whole run, after metadata
                                    has been written with the failure)

    While the FasterGS training stage runs, video memory
    (VRAM) use is polled with nvidia-smi and the peak is recorded in
    metadata.json (Phase 2, part 1). Monitoring is instrumentation only:
    it never kills or fails the training run, and if nvidia-smi is absent
    or fails, metadata records that monitoring was unavailable and the
    pipeline continues. That exception applies to monitoring only; the
    pipeline stages themselves still get no fallbacks.
VCAR reality check (checked against github.com/DDKK0526/VCAR on
2026-11-29): VCAR has no command that segments every object in a scene
automatically. Every object needs a prompt (a text prompt, or foreground
and background points, or a box, on a chosen training view), and its only
non-interactive entry point is a benchmark reproduction runner,
eval_utils/run_lerf_ovs.py, which reads a prompt configuration file in
VCAR's own comma-separated format, a data root holding the trained model,
the source images and camera reconstruction, and ground-truth masks for
evaluation, and writes one segment.ply per configured object plus a
summary file. Its interactive and training-view programs are graphical
interfaces a person drives by hand, so they cannot be automated here.
This stage therefore drives that runner exactly as it is, with the
caller's own configuration and data root, and copies each per-object
segment.ply into output/segmentation/ as object_<object_name>.ply. No
other segmenter is substituted when VCAR or its inputs are missing.
VCAR also needs its SAM3 service (sam3_segment_api.py) already running;
the runner talks to it at --vcar-api-url and fails if it is not there.

InstanceRecon reality check (checked against the paper, "InstanceRecon:
Instance-Decomposed Scene Reconstruction from Sparse Views", Schmid,
von Luetzow, Hladky, Dai, Niessner, 2026-11-27): the authors have
released no code and no model weights, so there is no authors' program
to drive the way VCAR is driven above. The paper's learned completion
step (a TRELLIS.2 generative prior generating all volumes jointly) is
therefore not part of this stage. The stage script beside this file,
instance_recon.py, implements the paper's decomposition method with
existing libraries: predicted instance masks from Segment Anything
automatic mask generation on the posed undistorted images, depths
rendered from the trained splat with gsplat, mask lifting to 3D with
cross-view association, a proximity graph over the lifted instances,
proximity-weighted graph coloring with soft constraints into N
volumes (default 4, the paper's number; the largest instance, the
terrain or room structure, is pinned to volume 0), per-volume TSDF
fusion of only that volume's instances' depth pixels, and
connected-component extraction into output/segmentation/object_*.ply.
Completeness is TSDF closure only, recorded per object with Open3D's
watertight verdict; no surface is hallucinated by a learned prior.

Object completion (only with --complete-objects, which requires
--instance-recon) is the separate second step the user ordered: for
each instance, TRELLIS.2 (Microsoft, MIT, arXiv:2512.14692)
GENERATES a complete object from a single observed view and the
stage aligns it to the measured mesh by a similarity transform.
Generated geometry is invented, not measured: it is written to
segmentation/completed/ with _completed in every file name, the
measured meshes are never modified, and the completion record
names per object which file is measured and which is generated,
with the alignment residual and depth-agreement verification
against the measured mesh from the object's observed poses.

Output layout (under --output-dir):

    geometry/high_quality_mesh.ply   faithful mesh from TSDF depth fusion
    geometry/collision_mesh.glb     collision mesh from splat-transform
    geometry/scene.voxel.json/.bin  voxel grid written by splat-transform
    visuals/scene.ply                trained Gaussian splat
    segmentation/object_*.ply        per-object Gaussian subsets from VCAR
                                     (only when --segment is given; the
                                     folder is created empty otherwise)
                                     OR per-object complete meshes from
                                     the InstanceRecon stage (only when
                                     --instance-recon is given; the two
                                     stages never run together)
    segmentation/lerf_ovs_summary.csv  VCAR runner summary (with --segment)
    segmentation/instance_recon.json InstanceRecon stage record (with
                                     --instance-recon): settings, the
                                     proximity graph, the volume
                                     coloring and its conflicts, and
                                     per-object counts and watertight
                                     verdicts
    segmentation/completed/          GENERATED per-object meshes from
                                     TRELLIS.2 completion (only when
                                     --complete-objects is given):
                                     object_<instance>_completed.ply,
                                     aligned into the scene frame;
                                     never a replacement for the
                                     measured object_*.ply files
    segmentation/instance_recon_completion.json
                                     Completion stage record: per
                                     object the measured file, the
                                     generated file, the conditioning
                                     view, the alignment transform
                                     and residual, and the
                                     depth-agreement verification
    metadata.json                    inputs, parameters, stage timings,
                                     output file paths, and (Phase 4) the
                                     quality check results under the single
                                     top-level key "quality_checks"

Phase 4 metadata note: this branch adds exactly one new top-level
metadata key, "quality_checks". The Phase 2 VRAM work adds its own
top-level key, "vram", in a separate branch. The two do not overlap:
nothing in "quality_checks" is named "vram", and no Phase 1 key is
renamed or reused.

House rule, enforced throughout: NO FALLBACKS. A missing external tool is
detected before anything runs and raises FileNotFoundError naming the tool.
A stage that exits non-zero, or an expected output file that does not
appear, raises RuntimeError immediately. Nothing is substituted, skipped,
or retried with a different tool.

The pipeline code is standard library only, except for the mesh
cleanup fast path, which uses numpy and scipy when they are installed
and falls back to the pure-Python implementation when they are not
(see SETUP.md). The external tools (COLMAP, ffmpeg, a NeRFICG
framework checkout with the FasterGS method plugin, the TSDF mesh script
tsdf_mesh.py beside this file (which needs gsplat, Open3D and pycolmap in
the Python that runs it), VCAR when segmentation is requested, and
splat-transform) are invoked as subprocesses
and must already be installed on the machine that runs this script
(the target machine is an RTX 4060 Ti 16 GB box; this file itself is
platform-independent).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import shutil
import struct
import subprocess
import sys
import threading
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
    nerficg_dir: Path
    python_bin: str = "python"
    colmap_bin: str = "colmap"
    ffmpeg_bin: str = "ffmpeg"
    splat_transform_bin: str = "splat-transform"
    iterations: int = 30000
    image_scale_factor: float = 0.5
    # TSDF mesh stage settings. depth_opacity_threshold = 0.5: a rendered
    # pixel whose accumulated opacity is below this is treated as
    # unreliable and masked out of the fusion, the rule the live FasterGS
    # run's TSDF route was built with. tsdf_voxel_length = 0.0 means the
    # TSDF script derives the voxel length automatically (subject
    # extent / 512 by default, truncation 4x the voxel length; see
    # tsdf_mesh.py's --extent-mode) and records the values it used; a
    # positive value pins the voxel length in scene units.
    depth_opacity_threshold: float = 0.5
    tsdf_voxel_length: float = 0.0
    tsdf_script: Path | None = None
    fps: float = 2.0
    seed_pos: str = "0,1.6,0"
    voxel_size: float = 0.05
    collision_mesh: str = "smooth"
    matcher: str = "sequential"
    cleanup_enabled: bool = True
    cleanup_outlier_sigma: float = 5.0
    cleanup_min_component_vertices: int = 10
    cleanup_min_component_fraction: float = 0.01
    nvidia_smi_bin: str = "nvidia-smi"
    vram_poll_interval_seconds: float = 1.0
    segment: bool = False
    vcar_dir: Path | None = None
    vcar_config: Path | None = None
    vcar_data_root: Path | None = None
    vcar_api_url: str = "http://localhost:8000"
    # InstanceRecon stage settings (only with --instance-recon).
    # instance_recon_num_volumes = 4: the paper's volume count; touching
    # objects are colored into different volumes so they stay separate
    # meshes. instance_recon_proximity_distance = 0.0 means the stage
    # script derives it from the TSDF voxel length (10x). The Segment
    # Anything settings name the mask predictor the paper's "predicted
    # instance masks" role is filled by in this pipeline.
    instance_recon: bool = False
    instance_recon_script: Path | None = None
    sam_checkpoint: Path | None = None
    sam_model_type: str = "vit_h"
    instance_recon_num_volumes: int = 4
    instance_recon_proximity_distance: float = 0.0
    instance_recon_min_object_vertices: int = 100
    # TRELLIS.2 completion settings (only with --complete-objects,
    # which requires --instance-recon: it consumes that stage's
    # record and measured meshes). Completion GENERATES a complete
    # object per instance with TRELLIS.2 from one observed view and
    # aligns it to the measured mesh; the measured mesh is never
    # modified. The stage runs in the TRELLIS.2 environment, not the
    # pipeline environment, so it has its own Python binary setting.
    complete_objects: bool = False
    completion_script: Path | None = None
    completion_python_bin: str | None = None
    trellis2_repo: Path | None = None
    trellis2_model: str = "microsoft/TRELLIS.2-4B"
    completion_pipeline_tier: str = "512"
    completion_seed: int = 0
    completion_min_measured_vertices: int = 1000
    completion_max_objects: int = 0
    # Phase 4 quality thresholds. Every threshold is a named setting here,
    # never a number buried in a check. Reasoning for each default:
    #
    # quality_min_registered_fraction = 0.5: at least half of the frames
    # COLMAP was given must end up registered in the sparse model. The
    # pipeline extracts frames at 2 frames per second from a slow walk,
    # so neighbouring frames overlap heavily and a healthy run registers
    # nearly all of them. Below half, structure from motion failed to
    # lock onto the scene and every later stage is built on a partial
    # camera path, so the outputs cannot be trusted.
    quality_min_registered_fraction: float = 0.5
    # quality_min_mesh_vertices = 1000 and quality_min_mesh_faces = 1000:
    # a room-scale mesh fused by TSDF depth fusion from a trained splat
    # has many thousands of vertices and faces. A count under 1000 can
    # only be a degenerate or nearly empty fusion, not a usable geometry
    # source of truth.
    quality_min_mesh_vertices: int = 1000
    quality_min_mesh_faces: int = 1000
    # quality_min_gaussians = 10000: FasterGS training for 30000
    # iterations on a room-scale scene produces hundreds of thousands of
    # Gaussians. Under 10000 means training was truncated or the scene
    # collapsed, and the splat will not be photoreal.
    quality_min_gaussians: int = 10000
    # quality_min_collision_mesh_bytes = 1024: a binary glTF (GLB) file
    # carrying real collision geometry is at least several kilobytes
    # (a 12 byte header, a JSON chunk, and a binary geometry chunk).
    # Under 1024 bytes it can hold no real geometry, so this floor is a
    # stricter form of the "exists and is non-empty" requirement.
    quality_min_collision_mesh_bytes: int = 1024
    # quality_min_segment_gaussians = 1: a per-object Gaussian subset can
    # legitimately be far smaller than the whole-scene splat, so the
    # whole-scene floor must not be reused for segments. The only floor
    # that is always right is at least one Gaussian: a segment PLY with
    # zero vertices is an empty shell, not a segmented object.
    quality_min_segment_gaussians: int = 1

    def __post_init__(self) -> None:
        self.input_path = Path(self.input_path)
        self.output_dir = Path(self.output_dir)
        self.work_dir = Path(self.work_dir)
        self.nerficg_dir = Path(self.nerficg_dir)
        if self.tsdf_script is None:
            self.tsdf_script = Path(__file__).with_name("tsdf_mesh.py")
        else:
            self.tsdf_script = Path(self.tsdf_script)
        if self.instance_recon_script is None:
            self.instance_recon_script = Path(__file__).with_name(
                "instance_recon.py"
            )
        else:
            self.instance_recon_script = Path(self.instance_recon_script)
        if self.sam_checkpoint is not None:
            self.sam_checkpoint = Path(self.sam_checkpoint)
        if self.segment and self.instance_recon:
            raise ValueError(
                "segmentation (--segment) and instance reconstruction "
                "(--instance-recon) cannot both be enabled: both write "
                "output/segmentation/object_*.ply"
            )
        if self.instance_recon_num_volumes < 2:
            raise ValueError(
                "instance_recon_num_volumes must be at least 2, "
                f"got {self.instance_recon_num_volumes!r}"
            )
        if self.instance_recon_proximity_distance < 0.0:
            raise ValueError(
                "instance_recon_proximity_distance must be zero (derive "
                "from the voxel length) or positive, got "
                f"{self.instance_recon_proximity_distance!r}"
            )
        if self.instance_recon_min_object_vertices < 1:
            raise ValueError(
                "instance_recon_min_object_vertices must be at least 1, "
                f"got {self.instance_recon_min_object_vertices!r}"
            )
        if self.completion_script is None:
            self.completion_script = Path(__file__).with_name(
                "trellis2_completion.py"
            )
        else:
            self.completion_script = Path(self.completion_script)
        if self.trellis2_repo is not None:
            self.trellis2_repo = Path(self.trellis2_repo)
        if self.complete_objects and not self.instance_recon:
            raise ValueError(
                "object completion (--complete-objects) requires "
                "instance reconstruction (--instance-recon): it "
                "consumes that stage's record and measured meshes"
            )
        if self.completion_pipeline_tier not in ("512", "1024", "1536"):
            raise ValueError(
                "completion_pipeline_tier must be one of 512, 1024, "
                f"1536, got {self.completion_pipeline_tier!r}"
            )
        if self.completion_min_measured_vertices < 1:
            raise ValueError(
                "completion_min_measured_vertices must be at least "
                f"1, got {self.completion_min_measured_vertices!r}"
            )
        if self.completion_max_objects < 0:
            raise ValueError(
                "completion_max_objects must be zero (all eligible) "
                f"or positive, got {self.completion_max_objects!r}"
            )
        if not 0.0 < self.image_scale_factor <= 1.0:
            raise ValueError(
                "image_scale_factor must be in (0, 1], "
                f"got {self.image_scale_factor!r}"
            )
        if not 0.0 <= self.depth_opacity_threshold <= 1.0:
            raise ValueError(
                "depth_opacity_threshold must be between 0 and 1, "
                f"got {self.depth_opacity_threshold!r}"
            )
        if self.tsdf_voxel_length < 0.0:
            raise ValueError(
                "tsdf_voxel_length must be zero (derive automatically) "
                f"or positive, got {self.tsdf_voxel_length!r}"
            )
        if self.cleanup_outlier_sigma <= 0:
            raise ValueError("cleanup_outlier_sigma must be greater than zero")
        if self.cleanup_min_component_vertices < 1:
            raise ValueError("cleanup_min_component_vertices must be at least 1")
        if not 0.0 <= self.cleanup_min_component_fraction <= 1.0:
            raise ValueError(
                "cleanup_min_component_fraction must be between 0 and 1"
            )
        if self.vram_poll_interval_seconds <= 0:
            raise ValueError(
                "vram_poll_interval_seconds must be greater than zero, "
                f"got {self.vram_poll_interval_seconds!r}"
            )
        if self.vcar_dir is not None:
            self.vcar_dir = Path(self.vcar_dir)
        if self.vcar_config is not None:
            self.vcar_config = Path(self.vcar_config)
        if self.vcar_data_root is not None:
            self.vcar_data_root = Path(self.vcar_data_root)
        if not 0.0 < self.quality_min_registered_fraction <= 1.0:
            raise ValueError(
                "quality_min_registered_fraction must be in (0, 1], "
                f"got {self.quality_min_registered_fraction!r}"
            )
        for name in (
            "quality_min_mesh_vertices",
            "quality_min_mesh_faces",
            "quality_min_gaussians",
            "quality_min_collision_mesh_bytes",
            "quality_min_segment_gaussians",
        ):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero, got {value!r}")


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


def sparse_model_dir(cfg: Config) -> Path:
    """First COLMAP sparse model: sparse/0 (images.bin or images.txt here)."""
    return sparse_dir(cfg) / "0"


def undistorted_dir(cfg: Config) -> Path:
    """Undistorted scene written by COLMAP image_undistorter.

    Holds undistorted images and a sparse model with PINHOLE cameras.
    The FasterGS trainer consumes this scene (its Colmap dataset reads
    the undistorted images), and the TSDF stage reads its cameras, for
    the same reason the live run undistorted before training: the
    trainer's loader expects PINHOLE cameras, and rendered depths must
    match the cameras the splat was trained with.
    """
    return cfg.work_dir / "scene_undistorted"


def undistorted_sparse_dir(cfg: Config) -> Path:
    """Sparse model inside the undistorted scene (sparse/ under it)."""
    return undistorted_dir(cfg) / "sparse" / "0"


def model_dir(cfg: Config) -> Path:
    """Trainer output directory (the NeRFICG run's output path)."""
    return cfg.work_dir / "model"


def fastergs_config_path(cfg: Config) -> Path:
    """Generated NeRFICG config for the FasterGS training run."""
    return cfg.work_dir / "fastergs_config.yaml"


def tsdf_mesh_path(cfg: Config) -> Path:
    """Mesh written by the TSDF fusion stage (tsdf_mesh.py)."""
    return model_dir(cfg) / "tsdf" / "mesh.ply"


def splat_path(cfg: Config) -> Path:
    """Trained Gaussian splat exported by the FasterGS run (final.ply)."""
    return model_dir(cfg) / "final.ply"


def mesh_out_path(cfg: Config) -> Path:
    """The retained PLY: the TSDF mesh exactly as fused.

    Kept beside the GLB because it is the lossless source the GLB is
    converted from and Blender edits PLY natively. The plan's primary
    faithful mesh is the GLB below; this path helper is retained under
    its Phase 1 name so existing callers keep working.
    """
    return cfg.output_dir / "geometry" / "high_quality_mesh.ply"


def mesh_glb_out_path(cfg: Config) -> Path:
    """The primary faithful mesh in the plan's output layout: the GLB.

    Same name and path as the Phase 6 branch, whose mesh_to_glb stage
    converts the retained PLY above into this GLB.
    """
    return cfg.output_dir / "geometry" / "high_quality_mesh.glb"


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
    PLY 1.0, which covers what Open3D's TSDF extraction writes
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
    in the GLB. The two are equal for a triangle mesh, which is what
    TSDF fusion produces; a polygon face is fan-triangulated in place,
    so vertices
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


def splat_out_path(cfg: Config) -> Path:
    return cfg.output_dir / "visuals" / "scene.ply"


def voxel_out_path(cfg: Config) -> Path:
    return cfg.output_dir / "geometry" / "scene.voxel.json"


def collision_glb_path(cfg: Config) -> Path:
    """The .collision.glb splat-transform writes next to the voxel json."""
    return cfg.output_dir / "geometry" / "scene.collision.glb"


def collision_out_path(cfg: Config) -> Path:
    return cfg.output_dir / "geometry" / "collision_mesh.glb"


def segmentation_out_dir(cfg: Config) -> Path:
    return cfg.output_dir / "segmentation"


def vcar_staging_dir(cfg: Config) -> Path:
    """Where the VCAR runner writes, inside the work folder.

    The runner writes <scene>/<object>/segment.ply under this folder plus
    its summary file at the top; the pipeline then copies the promised
    files into output/segmentation/.
    """
    return cfg.work_dir / "vcar_output"


def vcar_summary_staging_path(cfg: Config) -> Path:
    return vcar_staging_dir(cfg) / "lerf_ovs_summary.csv"


def segmentation_summary_out_path(cfg: Config) -> Path:
    return segmentation_out_dir(cfg) / "lerf_ovs_summary.csv"


def instance_recon_record_path(cfg: Config) -> Path:
    """The InstanceRecon stage's JSON record, in the segmentation dir."""
    return segmentation_out_dir(cfg) / "instance_recon.json"


def completed_out_dir(cfg: Config) -> Path:
    """Generated (completed) object meshes: their own directory.

    Generated geometry never sits beside the measured meshes
    without distinction: it lives in segmentation/completed/ and
    every file name carries _completed.
    """
    return segmentation_out_dir(cfg) / "completed"


def completion_record_path(cfg: Config) -> Path:
    """The TRELLIS.2 completion stage's JSON record."""
    return segmentation_out_dir(cfg) / "instance_recon_completion.json"


def completion_python(cfg: Config) -> str:
    """The Python that runs the completion stage.

    The TRELLIS.2 environment is separate from the pipeline
    environment; --completion-python-bin names its interpreter and
    falls back to the pipeline Python when unset.
    """
    return cfg.completion_python_bin or cfg.python_bin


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
        "segmentation_dir": str(segmentation_out_dir(cfg)),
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

    The mapper writes the sparse model to <sparse_dir>/0/..., the layout
    the COLMAP image undistortion stage below consumes.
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


def build_undistort_command(cfg: Config) -> list[str]:
    """COLMAP image_undistorter: PINHOLE cameras + undistorted images.

    Writes the undistorted scene (images plus sparse model) that the
    FasterGS trainer and the TSDF stage consume.
    """
    return [
        cfg.colmap_bin,
        "image_undistorter",
        "--image_path",
        str(images_dir(cfg)),
        "--input_path",
        str(sparse_model_dir(cfg)),
        "--output_path",
        str(undistorted_dir(cfg)),
        "--output_type",
        "COLMAP",
    ]


def fastergs_config_text(cfg: Config) -> str:
    """The NeRFICG config for one FasterGS training run, as text.

    The settings are the ones the live FasterGS run on the 4060 Ti box
    actually used: the framework's Colmap dataset on the undistorted
    scene, IMAGE_SCALE_FACTOR 0.5 (half-scale training images), APPLY_PCA
    false so the splat stays in the COLMAP coordinate frame the mesh
    stage needs, and checkpoint saving on (final checkpoint plus
    training state, so a long run is resumable). Every other setting
    takes the framework's own default, exactly as in the live run, whose
    config started from the authors' example config.
    """
    return (
        "DATASET:\n"
        "  TYPE: Colmap\n"
        f"  PATH: {undistorted_dir(cfg)}\n"
        f"  IMAGE_SCALE_FACTOR: {cfg.image_scale_factor}\n"
        "METHOD:\n"
        "  TYPE: FasterGS\n"
        "TRAINING:\n"
        f"  ITERATIONS: {cfg.iterations}\n"
        "  APPLY_PCA: false\n"
        "  CHECKPOINT:\n"
        "    SAVE_FINAL_CHECKPOINT: true\n"
        "    SAVE_TRAINING_STATE: true\n"
        "OUTPUT:\n"
        f"  PATH: {model_dir(cfg)}\n"
    )


def build_train_command(cfg: Config) -> list[str]:
    """FasterGS training through the NeRFICG framework's train.py.

    Runs with cwd=cfg.nerficg_dir; the config is the generated file at
    fastergs_config_path(cfg), written by run_pipeline before the stage
    runs (and by the dry-run path never: a dry run writes no config and
    the printed command names the path it would use).
    """
    return [
        cfg.python_bin,
        "train.py",
        "--config",
        str(fastergs_config_path(cfg)),
    ]


def build_tsdf_command(cfg: Config) -> list[str]:
    """TSDF mesh stage: tsdf_mesh.py renders depths and fuses them.

    The script renders every training view's depth and accumulated
    opacity from the trained splat with gsplat, masks pixels below
    cfg.depth_opacity_threshold, and fuses the depths with Open3D's
    scalable TSDF volume, writing tsdf_mesh_path(cfg). It runs with the
    caller's Python (cfg.python_bin), which must have gsplat, Open3D
    and pycolmap installed; see SETUP.md.
    """
    return [
        cfg.python_bin,
        str(cfg.tsdf_script),
        "--splat",
        str(splat_path(cfg)),
        "--scene",
        str(undistorted_dir(cfg)),
        "--output",
        str(tsdf_mesh_path(cfg)),
        "--image-scale-factor",
        str(cfg.image_scale_factor),
        "--opacity-threshold",
        str(cfg.depth_opacity_threshold),
        "--voxel-length",
        str(cfg.tsdf_voxel_length),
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


def _require_vcar_settings(cfg: Config) -> None:
    """Segmentation needs all three VCAR inputs; name any that are missing."""
    missing = []
    if cfg.vcar_dir is None:
        missing.append("--vcar-dir")
    if cfg.vcar_config is None:
        missing.append("--vcar-config")
    if cfg.vcar_data_root is None:
        missing.append("--vcar-data-root")
    if missing:
        raise ValueError(
            "segmentation (--segment) requires " + ", ".join(missing)
        )


def build_vcar_command(cfg: Config) -> list[str]:
    """VCAR: its own LERF-OVS batch runner, run with cwd=cfg.vcar_dir.

    This is the only non-interactive program VCAR ships. It reads the
    prompt configuration file and the data root (trained model, source
    images and camera reconstruction, ground-truth masks) and writes one
    segment.ply per configured object under the staging folder.
    """
    _require_vcar_settings(cfg)
    return [
        cfg.python_bin,
        "eval_utils/run_lerf_ovs.py",
        "--config",
        str(cfg.vcar_config),
        "--data-root",
        str(cfg.vcar_data_root),
        "--output",
        str(vcar_staging_dir(cfg)),
        "--api-url",
        cfg.vcar_api_url,
    ]


def _require_instance_recon_settings(cfg: Config) -> None:
    """InstanceRecon needs its script and a Segment Anything checkpoint."""
    missing = []
    if cfg.sam_checkpoint is None:
        missing.append("--sam-checkpoint")
    if missing:
        raise ValueError(
            "instance reconstruction (--instance-recon) requires "
            + ", ".join(missing)
        )


def build_instance_recon_command(cfg: Config) -> list[str]:
    """InstanceRecon stage: instance_recon.py beside this file.

    The script reads the trained splat and the undistorted COLMAP
    scene (the posed images and cameras), predicts instance masks
    with Segment Anything, lifts and associates them in 3D, colors
    the instances into volumes by proximity, fuses one TSDF volume
    per volume, and writes one complete mesh per object into the
    segmentation output directory, plus its JSON record there. It
    runs with the caller's Python (cfg.python_bin), which must have
    gsplat, Open3D, pycolmap, scipy and segment_anything installed;
    see SETUP.md.
    """
    _require_instance_recon_settings(cfg)
    return [
        cfg.python_bin,
        str(cfg.instance_recon_script),
        "--splat",
        str(splat_path(cfg)),
        "--scene",
        str(undistorted_dir(cfg)),
        "--output-dir",
        str(segmentation_out_dir(cfg)),
        "--sam-checkpoint",
        str(cfg.sam_checkpoint),
        "--sam-model-type",
        cfg.sam_model_type,
        "--image-scale-factor",
        str(cfg.image_scale_factor),
        "--opacity-threshold",
        str(cfg.depth_opacity_threshold),
        "--voxel-length",
        str(cfg.tsdf_voxel_length),
        "--num-volumes",
        str(cfg.instance_recon_num_volumes),
        "--proximity-distance",
        str(cfg.instance_recon_proximity_distance),
        "--min-object-vertices",
        str(cfg.instance_recon_min_object_vertices),
    ]


def _require_completion_settings(cfg: Config) -> None:
    """Completion needs a TRELLIS.2 checkout to import and run."""
    if cfg.trellis2_repo is None:
        raise ValueError(
            "object completion (--complete-objects) requires "
            "--trellis2-repo"
        )


def build_completion_command(cfg: Config) -> list[str]:
    """TRELLIS.2 completion stage: trellis2_completion.py.

    Runs in the TRELLIS.2 environment (completion_python), reads
    the InstanceRecon record and measured meshes from the
    segmentation directory, and writes generated meshes to
    segmentation/completed/ plus its record beside them. The
    measured meshes are inputs only; the stage never writes to
    their paths.
    """
    _require_completion_settings(cfg)
    return [
        completion_python(cfg),
        str(cfg.completion_script),
        "--segmentation-dir",
        str(segmentation_out_dir(cfg)),
        "--scene",
        str(undistorted_dir(cfg)),
        "--output-dir",
        str(completed_out_dir(cfg)),
        "--trellis2-repo",
        str(cfg.trellis2_repo),
        "--trellis2-model",
        cfg.trellis2_model,
        "--pipeline-tier",
        cfg.completion_pipeline_tier,
        "--seed",
        str(cfg.completion_seed),
        "--image-scale-factor",
        str(cfg.image_scale_factor),
        "--min-measured-vertices",
        str(cfg.completion_min_measured_vertices),
        "--max-objects",
        str(cfg.completion_max_objects),
    ]


def read_vcar_targets(cfg: Config) -> list[tuple[str, str]]:
    """(scene_name, object_name) for every row of the VCAR configuration.

    The configuration format is VCAR's own: one row per object, with at
    least scene_name and object_name columns (the prompt columns are the
    runner's business, not this file's). A row without either name raises
    ValueError, because its output file could not be named or found.
    """
    _require_vcar_settings(cfg)
    targets: list[tuple[str, str]] = []
    with open(cfg.vcar_config, newline="", encoding="utf-8-sig") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            scene = (row.get("scene_name") or "").strip()
            obj = (row.get("object_name") or "").strip()
            if not scene or not obj:
                raise ValueError(
                    f"VCAR configuration row {row_index + 2} is missing "
                    f"scene_name or object_name: {cfg.vcar_config}"
                )
            targets.append((scene, obj))
    if not targets:
        raise ValueError(f"VCAR configuration has no object rows: {cfg.vcar_config}")
    return targets


def expected_segmentation_outputs(cfg: Config) -> list[tuple[Path, Path]]:
    """(runner output, pipeline output) for every configured object."""
    return [
        (
            vcar_staging_dir(cfg) / scene / obj / "segment.ply",
            segmentation_out_dir(cfg) / f"object_{obj}.ply",
        )
        for scene, obj in read_vcar_targets(cfg)
    ]


def copy_segmentation_outputs(cfg: Config) -> list[str]:
    """Copy every VCAR per-object file into output/segmentation/.

    A configured object whose segment.ply did not appear, or a missing
    runner summary, raises RuntimeError. Nothing is skipped silently.
    Returns the pipeline output paths, in configuration order.
    """
    outputs: list[str] = []
    for source, target in expected_segmentation_outputs(cfg):
        if not source.is_file():
            raise RuntimeError(
                f"expected output missing after VCAR segmentation: {source}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        print(f"[export] VCAR object: {source} -> {target}", flush=True)
        outputs.append(str(target))
    summary = vcar_summary_staging_path(cfg)
    if not summary.is_file():
        raise RuntimeError(
            f"expected output missing after VCAR segmentation: {summary}"
        )
    shutil.copy2(summary, segmentation_summary_out_path(cfg))
    print(
        f"[export] VCAR summary: {summary} -> {segmentation_summary_out_path(cfg)}",
        flush=True,
    )
    return outputs


def _vcar_env(cfg: Config) -> dict[str, str]:
    """Environment for the VCAR runner, following VCAR's own setup notes.

    VCAR documents PYTHONPATH as its root plus its gaussiansplatting
    folder for its programs; the batch runner imports both packages.
    """
    env = dict(os.environ)
    roots = [str(cfg.vcar_dir), str(cfg.vcar_dir / "gaussiansplatting")]
    existing = env.get("PYTHONPATH")
    if existing:
        roots.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(roots)
    return env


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
        ("Python (for the NeRFICG framework and the TSDF stage)", cfg.python_bin),
    ]
    if input_kind == "video":
        binaries.append(("ffmpeg", cfg.ffmpeg_bin))
    for name, binary in binaries:
        if shutil.which(binary) is None:
            raise FileNotFoundError(
                f"required tool not found: {name} (looked for {binary!r} on PATH)"
            )
    candidate = cfg.nerficg_dir / "train.py"
    if not candidate.is_file():
        raise FileNotFoundError(
            f"required tool not found: NeRFICG framework train.py "
            f"(looked for {candidate})"
        )
    candidate = cfg.nerficg_dir / "src" / "Methods" / "FasterGS"
    if not candidate.is_dir():
        raise FileNotFoundError(
            f"required tool not found: FasterGS method plugin "
            f"(looked for {candidate})"
        )
    if not cfg.tsdf_script.is_file():
        raise FileNotFoundError(
            f"required tool not found: TSDF mesh script "
            f"(looked for {cfg.tsdf_script})"
        )
    if cfg.segment:
        _require_vcar_settings(cfg)
        for script in ("eval_utils/run_lerf_ovs.py", "sam3_segment_api.py"):
            candidate = cfg.vcar_dir / script
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"required tool not found: VCAR {script} "
                    f"(looked for {candidate})"
                )
        if not cfg.vcar_config.is_file():
            raise FileNotFoundError(
                f"required tool not found: VCAR configuration file "
                f"(looked for {cfg.vcar_config})"
            )
        if not cfg.vcar_data_root.is_dir():
            raise FileNotFoundError(
                f"required tool not found: VCAR data root "
                f"(looked for {cfg.vcar_data_root})"
            )
    if cfg.instance_recon:
        _require_instance_recon_settings(cfg)
        if not cfg.instance_recon_script.is_file():
            raise FileNotFoundError(
                f"required tool not found: InstanceRecon stage script "
                f"(looked for {cfg.instance_recon_script})"
            )
        if not cfg.sam_checkpoint.is_file():
            raise FileNotFoundError(
                f"required tool not found: Segment Anything checkpoint "
                f"(looked for {cfg.sam_checkpoint})"
            )
    if cfg.complete_objects:
        _require_completion_settings(cfg)
        if not cfg.completion_script.is_file():
            raise FileNotFoundError(
                f"required tool not found: TRELLIS.2 completion stage "
                f"script (looked for {cfg.completion_script})"
            )
        if not (cfg.trellis2_repo / "trellis2").is_dir():
            raise FileNotFoundError(
                f"required tool not found: TRELLIS.2 checkout "
                f"(looked for {cfg.trellis2_repo})"
            )
    # The mesh_to_glb stage has no external tool; its up-front check
    # verifies the standard library pieces it is built from.
    check_mesh_to_glb()


# ---------------------------------------------------------------------------
# VRAM monitoring (Phase 2, part 1: instrumentation only, never a stage)
# ---------------------------------------------------------------------------


def build_nvidia_smi_command(nvidia_smi_bin: str) -> list[str]:
    """nvidia-smi: memory used per graphics card, in mebibytes, no header."""
    return [
        nvidia_smi_bin,
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ]


def parse_nvidia_smi_memory_used(output: str) -> list[int]:
    """Parse nvidia-smi csv,noheader,nounits memory.used output.

    One line per graphics card, one integer (mebibytes) per line. Extra
    comma-separated fields after the first are ignored, so output with
    additional queried fields still parses. Empty output returns an empty
    list. A non-empty line whose first field is not an integer raises
    ValueError: garbage from the tool must be visible, not silently read
    as zero.
    """
    values: list[int] = []
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        first = stripped.split(",", 1)[0].strip()
        try:
            values.append(int(first))
        except ValueError:
            raise ValueError(
                f"unparseable nvidia-smi memory.used line: {line!r}"
            ) from None
    return values


def _sample_vram_used_mib(nvidia_smi_bin: str) -> int:
    """One live sample: the largest memory.used across graphics cards.

    Raises FileNotFoundError if nvidia-smi is absent, RuntimeError if it
    exits non-zero or reports no values. Callers that monitor must catch
    these; see VramMonitor.
    """
    if shutil.which(nvidia_smi_bin) is None:
        raise FileNotFoundError(
            f"nvidia-smi not found (looked for {nvidia_smi_bin!r} on PATH)"
        )
    result = subprocess.run(
        build_nvidia_smi_command(nvidia_smi_bin),
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"nvidia-smi failed with exit code {result.returncode}"
        )
    values = parse_nvidia_smi_memory_used(result.stdout)
    if not values:
        raise RuntimeError("nvidia-smi reported no memory.used values")
    return max(values)


class VramMonitor:
    """Poll graphics card memory in a background thread and track the peak.

    Monitoring must never kill, slow, or fail the work it watches, so
    every sampling error is caught inside the monitor: it is recorded in
    ``unavailable_reason`` and polling stops (for a missing nvidia-smi) or
    the sample is skipped. ``sampler`` is injectable for tests: a callable
    returning one sample in mebibytes, or raising like the real sampler.
    """

    def __init__(
        self,
        nvidia_smi_bin: str = "nvidia-smi",
        poll_interval_seconds: float = 1.0,
        sampler=None,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError(
                "poll_interval_seconds must be greater than zero, "
                f"got {poll_interval_seconds!r}"
            )
        self.nvidia_smi_bin = nvidia_smi_bin
        self.poll_interval_seconds = float(poll_interval_seconds)
        self._sampler = sampler if sampler is not None else (
            lambda: _sample_vram_used_mib(self.nvidia_smi_bin)
        )
        self.peak_mib: int | None = None
        self.sample_count: int = 0
        self.available: bool = False
        self.unavailable_reason: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fatal = False

    def sample_once(self) -> int | None:
        """Take one sample, updating the peak. Never raises."""
        try:
            value = self._sampler()
        except FileNotFoundError as error:
            self.unavailable_reason = str(error)
            self._fatal = True
            return None
        except Exception as error:  # monitoring must never fail the run
            self.unavailable_reason = f"{type(error).__name__}: {error}"
            return None
        if value is None:
            self.unavailable_reason = "nvidia-smi sampler returned no value"
            return None
        value = int(value)
        self.available = True
        self.unavailable_reason = None
        self.sample_count += 1
        if self.peak_mib is None or value > self.peak_mib:
            self.peak_mib = value
        return value

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            if self._fatal:
                break
            self._stop.wait(self.poll_interval_seconds)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="vram-monitor", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.poll_interval_seconds + 5.0)
            self._thread = None

    def to_dict(self) -> dict:
        """The metadata.json ``vram`` entry for the training stage."""
        return {
            "stage": "fastergs_train",
            "available": self.available,
            "peak_mib": self.peak_mib,
            "samples": self.sample_count,
            "nvidia_smi_bin": self.nvidia_smi_bin,
            "poll_interval_seconds": self.poll_interval_seconds,
            "unavailable_reason": self.unavailable_reason,
        }


def _unavailable_vram(cfg: Config, reason: str) -> dict:
    monitor = VramMonitor(
        nvidia_smi_bin=cfg.nvidia_smi_bin,
        poll_interval_seconds=cfg.vram_poll_interval_seconds,
    )
    monitor.unavailable_reason = reason
    return monitor.to_dict()


# ---------------------------------------------------------------------------
# Quality checks (Phase 4)
# ---------------------------------------------------------------------------
#
# These checks read the files the pipeline actually produced. They do not
# trust stage exit codes: a stage can exit zero and still leave an empty
# or degenerate file behind. Every check records the measured value and
# the threshold it was compared against, so metadata.json alone shows
# whether a run was good and by how much.


def parse_ply_header(path: Path) -> dict:
    """Parse a PLY file header. Returns format and element counts.

    The result is {"format": str, "vertex_count": int, "face_count": int},
    where a missing element counts as 0. Raises ValueError when the file
    does not start with the PLY magic, has no format line, has no vertex
    element, or has no end_header line. Only the header is read; the body
    (ASCII or binary) is never decoded, which is all a count check needs.
    """
    with open(path, "rb") as handle:
        raw = handle.read(65536)
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise ValueError(f"PLY header is not ASCII text: {path}") from None
    lines = text.splitlines()
    if not lines or lines[0].strip() != "ply":
        raise ValueError(f"not a PLY file (missing 'ply' magic line): {path}")
    ply_format = None
    counts: dict[str, int] = {}
    saw_end_header = False
    for line in lines[1:]:
        stripped = line.strip()
        if stripped == "end_header":
            saw_end_header = True
            break
        if stripped.startswith("format "):
            ply_format = stripped.split()[1]
        elif stripped.startswith("element "):
            parts = stripped.split()
            if len(parts) != 3:
                raise ValueError(f"malformed PLY element line {line!r} in {path}")
            try:
                counts[parts[1]] = int(parts[2])
            except ValueError:
                raise ValueError(
                    f"malformed PLY element count {line!r} in {path}"
                ) from None
    if ply_format is None:
        raise ValueError(f"PLY file has no format line: {path}")
    if not saw_end_header:
        raise ValueError(f"PLY file has no end_header line: {path}")
    if "vertex" not in counts:
        raise ValueError(f"PLY file has no vertex element: {path}")
    return {
        "format": ply_format,
        "vertex_count": counts["vertex"],
        "face_count": counts.get("face", 0),
    }


def parse_glb_mesh_counts(path: Path) -> dict:
    """Vertex and triangle counts of a GLB mesh, from its own structure.

    A GLB is a 12-byte header (magic "glTF", version 2, total length),
    then a JSON chunk describing the scene, then a binary chunk (Khronos
    glTF 2.0 specification, GLB container section). The first mesh's
    first primitive carries the geometry: its POSITION accessor's count
    is the vertex count, and its index accessor's count divided by 3 is
    the triangle count (primitive mode 4, triangles, which is what the
    Phase 6 converter writes). Raises ValueError naming the defect when
    the container, the JSON chunk, or the mesh structure is not what a
    converted mesh must be. Only the header and JSON chunk are read;
    the binary chunk is never decoded.
    """
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"GLB file is truncated (under 20 bytes): {path}")
    magic, version, declared = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"GLB file has bad magic bytes (not glTF): {path}")
    if version != 2:
        raise ValueError(f"GLB file is not version 2 (found {version}): {path}")
    if declared != len(data):
        raise ValueError(
            f"GLB declared length {declared} does not match file size "
            f"{len(data)}: {path}"
        )
    chunk_length, chunk_type = struct.unpack_from("<I4s", data, 12)
    if chunk_type != b"JSON":
        raise ValueError(f"GLB first chunk is not JSON: {path}")
    if 20 + chunk_length > len(data):
        raise ValueError(f"GLB JSON chunk overruns the file: {path}")
    try:
        gltf = json.loads(data[20:20 + chunk_length])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"GLB JSON chunk does not parse: {path}: {error}") from None
    try:
        primitive = gltf["meshes"][0]["primitives"][0]
        accessors = gltf["accessors"]
        vertex_count = accessors[primitive["attributes"]["POSITION"]]["count"]
        index_count = accessors[primitive["indices"]]["count"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(
            f"GLB has no readable first mesh primitive with POSITION and "
            f"index accessors: {path}: {error}"
        ) from None
    if primitive.get("mode", 4) != 4:
        raise ValueError(
            f"GLB first primitive is not triangles (mode "
            f"{primitive.get('mode')}): {path}"
        )
    if index_count % 3 != 0:
        raise ValueError(
            f"GLB index count {index_count} is not divisible by 3: {path}"
        )
    return {"vertex_count": vertex_count, "triangle_count": index_count // 3}


def count_colmap_registered_images(model_dir_path: Path) -> int:
    """Number of images COLMAP registered in one sparse model directory.

    COLMAP writes the sparse model in the format it was asked for; this
    pipeline does not set an output type, so the mapper's own format is
    read as written. A binary model stores the registered image count as
    the first little-endian unsigned 64-bit integer of images.bin. A text
    model lists two lines per image in images.txt after its comment
    header, and the header itself states the image count. Reading either
    format is parsing COLMAP output, not substituting a tool. When
    neither file exists, FileNotFoundError names the directory.
    """
    binary = model_dir_path / "images.bin"
    if binary.is_file():
        with open(binary, "rb") as handle:
            head = handle.read(8)
        if len(head) != 8:
            raise ValueError(f"COLMAP images.bin is truncated (under 8 bytes): {binary}")
        return struct.unpack("<Q", head)[0]
    text = model_dir_path / "images.txt"
    if text.is_file():
        for line in text.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped.startswith("# Number of images:"):
                rest = stripped[len("# Number of images:"):].strip()
                return int(rest.split(",", 1)[0].strip().split()[0])
        raise ValueError(
            f"COLMAP images.txt has no '# Number of images:' header line: {text}"
        )
    raise FileNotFoundError(
        f"COLMAP sparse model has neither images.bin nor images.txt: {model_dir_path}"
    )


def quality_thresholds(cfg: Config) -> dict:
    """Every Phase 4 threshold in force for this run, by setting name."""
    return {
        "quality_min_registered_fraction": cfg.quality_min_registered_fraction,
        "quality_min_mesh_vertices": cfg.quality_min_mesh_vertices,
        "quality_min_mesh_faces": cfg.quality_min_mesh_faces,
        "quality_min_gaussians": cfg.quality_min_gaussians,
        "quality_min_collision_mesh_bytes": cfg.quality_min_collision_mesh_bytes,
        "quality_min_segment_gaussians": cfg.quality_min_segment_gaussians,
        "instance_recon_min_object_vertices": (
            cfg.instance_recon_min_object_vertices
        ),
    }


def configured_segmentation_objects(cfg: Config) -> list[str]:
    """Object names a segmentation run was configured to produce.

    The names come from the VCAR prompt configuration file, in
    configuration order: the format is VCAR's own comma-separated
    format with at least scene_name and object_name columns, the same
    rows the Phase 3 stage reads to name its outputs
    (output/segmentation/object_<object_name>.ply). Raises ValueError
    when no configuration is set, the file is missing, a row lacks
    either name, or the file has no object rows. The quality check
    turns that into a failed check, not a crash.
    """
    if cfg.vcar_config is None:
        raise ValueError("segmentation is enabled but no VCAR configuration is set")
    if not cfg.vcar_config.is_file():
        raise ValueError(f"VCAR configuration file does not exist: {cfg.vcar_config}")
    objects: list[str] = []
    with open(cfg.vcar_config, newline="", encoding="utf-8-sig") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            scene = (row.get("scene_name") or "").strip()
            obj = (row.get("object_name") or "").strip()
            if not scene or not obj:
                raise ValueError(
                    f"VCAR configuration row {row_index + 2} is missing "
                    f"scene_name or object_name: {cfg.vcar_config}"
                )
            objects.append(obj)
    if not objects:
        raise ValueError(f"VCAR configuration has no object rows: {cfg.vcar_config}")
    return objects


def skipped_quality_checks(cfg: Config, reason: str) -> dict:
    """The metadata "quality_checks" value when no check was run."""
    return {
        "passed": None,
        "skipped": True,
        "reason": reason,
        "thresholds": quality_thresholds(cfg),
        "checks": [],
        "summary": {},
    }


def _check(name: str, passed: bool, measured: dict, thresholds: dict, detail: str) -> dict:
    print(f"[quality] {name}: {'PASS' if passed else 'FAIL'}: {detail}", flush=True)
    return {
        "name": name,
        "passed": passed,
        "skipped": False,
        "measured": measured,
        "thresholds": thresholds,
        "detail": detail,
    }


def _skipped_check(name: str, measured: dict, thresholds: dict, detail: str) -> dict:
    """A check that does not apply to this run: neither a pass nor a fail."""
    print(f"[quality] {name}: SKIP: {detail}", flush=True)
    return {
        "name": name,
        "passed": None,
        "skipped": True,
        "measured": measured,
        "thresholds": thresholds,
        "detail": detail,
    }


def run_quality_checks(cfg: Config, mesh_cleanup: dict | None = None) -> dict:
    """Run every Phase 4 check against the real outputs of a finished run.

    Returns the dict stored under metadata key "quality_checks": an
    overall "passed" flag, the thresholds in force, one entry per check
    (name, passed, measured values, thresholds used, plain detail), and a
    flat "summary" of the headline counts. This function never raises for
    a bad output; a missing, empty, or malformed file is a failed check,
    recorded as such. ensure_quality_passed turns a failed result into
    the loud run failure. A check that does not apply to a run (the
    segmentation check on a run without segmentation) records itself
    with passed=None and skipped=True, and counts toward neither the
    passes nor the failures.

    mesh_cleanup is the Phase 7 cleanup stage's own result dict (the
    value stored under metadata key "mesh_cleanup"), when the caller
    has one. The merged pipeline's run_pipeline computes that dict for
    its metadata and passes it here too, the same way it is passed to
    _base_metadata on the Phase 7 branch. When it shows cleanup ran
    (enabled and not skipped), the mesh check cross-checks its measured
    counts against the cleanup record's after counts, and a disagreement
    fails the mesh check. When no dict is supplied, as on this branch
    alone, the cross-check records itself as not run.
    """
    checks: list[dict] = []
    summary: dict = {}

    # Check 1: COLMAP registered a sane fraction of the extracted frames.
    extracted = len(find_images(images_dir(cfg))) if images_dir(cfg).is_dir() else 0
    registered = None
    registered_error = None
    try:
        registered = count_colmap_registered_images(sparse_model_dir(cfg))
    except (FileNotFoundError, ValueError) as error:
        registered_error = str(error)
    fraction = (registered / extracted) if (registered is not None and extracted) else 0.0
    summary["colmap_extracted_images"] = extracted
    summary["colmap_registered_images"] = registered
    summary["colmap_registered_fraction"] = fraction
    checks.append(
        _check(
            "colmap_registered_fraction",
            registered is not None
            and extracted > 0
            and fraction >= cfg.quality_min_registered_fraction,
            {
                "extracted_images": extracted,
                "registered_images": registered,
                "registered_fraction": fraction,
                "error": registered_error,
            },
            {"quality_min_registered_fraction": cfg.quality_min_registered_fraction},
            (
                f"COLMAP registered {registered} of {extracted} extracted images "
                f"(fraction {fraction:.3f}, minimum "
                f"{cfg.quality_min_registered_fraction})"
                if registered is not None
                else f"COLMAP registered count could not be read: {registered_error}"
            ),
        )
    )

    # Check 2: the high-quality mesh exists, is non-empty, parses as a
    # PLY, and carries a plausible number of vertices and faces.
    mesh_path = mesh_out_path(cfg)
    mesh_measured: dict = {"path": str(mesh_path), "size_bytes": None,
                            "format": None, "vertex_count": None, "face_count": None,
                            "error": None}
    mesh_passed = False
    if not mesh_path.is_file():
        mesh_measured["error"] = "file does not exist"
        mesh_detail = f"high-quality mesh does not exist: {mesh_path}"
    elif mesh_path.stat().st_size == 0:
        mesh_measured["size_bytes"] = 0
        mesh_measured["error"] = "file is empty"
        mesh_detail = f"high-quality mesh is empty: {mesh_path}"
    else:
        mesh_measured["size_bytes"] = mesh_path.stat().st_size
        try:
            header = parse_ply_header(mesh_path)
            mesh_measured.update(header)
            mesh_passed = (
                header["vertex_count"] >= cfg.quality_min_mesh_vertices
                and header["face_count"] >= cfg.quality_min_mesh_faces
            )
            mesh_detail = (
                f"high-quality mesh is a {header['format']} PLY with "
                f"{header['vertex_count']} vertices (minimum "
                f"{cfg.quality_min_mesh_vertices}) and {header['face_count']} "
                f"faces (minimum {cfg.quality_min_mesh_faces})"
            )
        except ValueError as error:
            mesh_measured["error"] = str(error)
            mesh_detail = f"high-quality mesh does not parse as a PLY: {error}"
    # Cleanup cross-check (Phase 7): when the cleanup stage ran, its own
    # record states exactly how many vertices and faces the cleaned mesh
    # holds (vertices_after, faces_after), and cleanup rewrote this same
    # file in place before any conversion. If the file on disk disagrees
    # with that record, either the cleaned file is not the file that was
    # exported, or something rewrote it after cleanup; both are real
    # defects, so a disagreement fails this check, it does not warn.
    mesh_measured["cleanup_vertices_after"] = (
        mesh_cleanup.get("vertices_after") if mesh_cleanup else None
    )
    mesh_measured["cleanup_faces_after"] = (
        mesh_cleanup.get("faces_after") if mesh_cleanup else None
    )
    if mesh_cleanup is None:
        mesh_measured["cleanup_cross_check"] = "not_run"
    elif mesh_cleanup.get("skipped") or not mesh_cleanup.get("enabled"):
        mesh_measured["cleanup_cross_check"] = "skipped"
    elif (
        mesh_measured["vertex_count"] is not None
        and mesh_measured["vertex_count"] == mesh_cleanup.get("vertices_after")
        and mesh_measured["face_count"] == mesh_cleanup.get("faces_after")
    ):
        mesh_measured["cleanup_cross_check"] = "match"
        mesh_detail += (
            f"; mesh cleanup cross-check: file counts match the cleanup "
            f"record exactly ({mesh_cleanup.get('vertices_after')} vertices, "
            f"{mesh_cleanup.get('faces_after')} faces after cleanup)"
        )
    else:
        mesh_measured["cleanup_cross_check"] = "mismatch"
        mesh_passed = False
        mesh_detail += (
            f"; mesh cleanup cross-check FAILED: file holds "
            f"{mesh_measured['vertex_count']} vertices and "
            f"{mesh_measured['face_count']} faces, but the cleanup record "
            f"says {mesh_cleanup.get('vertices_after')} vertices and "
            f"{mesh_cleanup.get('faces_after')} faces after cleanup"
        )
    summary["mesh_vertex_count"] = mesh_measured["vertex_count"]
    summary["mesh_face_count"] = mesh_measured["face_count"]
    summary["mesh_size_bytes"] = mesh_measured["size_bytes"]
    summary["mesh_cleanup_counts_match"] = (
        True if mesh_measured["cleanup_cross_check"] == "match"
        else False if mesh_measured["cleanup_cross_check"] == "mismatch"
        else None
    )
    checks.append(
        _check(
            "high_quality_mesh_ply",
            mesh_passed,
            mesh_measured,
            {
                "quality_min_mesh_vertices": cfg.quality_min_mesh_vertices,
                "quality_min_mesh_faces": cfg.quality_min_mesh_faces,
            },
            mesh_detail,
        )
    )

    # Check 3: the primary mesh GLB (Phase 6 mesh_to_glb stage, which is
    # unconditional in the merged pipeline) exists, is non-empty, is a
    # valid GLB container, and its accessor counts meet the same floors
    # as the PLY check, because it is the same mesh in a second format.
    # Cross-check: the GLB vertex count must equal the PLY vertex count
    # exactly, and the GLB triangle count must equal the PLY face count
    # exactly. The Phase 6 converter never adds, removes, or reorders
    # vertices, and a TSDF mesh is a triangle mesh, so any divergence
    # means the GLB was not converted from the retained PLY of this run.
    glb_path = mesh_glb_out_path(cfg)
    glb_measured: dict = {"path": str(glb_path), "size_bytes": None,
                          "vertex_count": None, "triangle_count": None,
                          "ply_vertex_count": mesh_measured["vertex_count"],
                          "ply_face_count": mesh_measured["face_count"],
                          "counts_match": None, "error": None}
    glb_passed = False
    if not glb_path.is_file():
        glb_measured["error"] = "file does not exist"
        glb_detail = f"high-quality mesh GLB does not exist: {glb_path}"
    elif glb_path.stat().st_size == 0:
        glb_measured["size_bytes"] = 0
        glb_measured["error"] = "file is empty"
        glb_detail = f"high-quality mesh GLB is empty: {glb_path}"
    else:
        glb_measured["size_bytes"] = glb_path.stat().st_size
        try:
            counts = parse_glb_mesh_counts(glb_path)
            glb_measured.update(counts)
            glb_measured["counts_match"] = (
                mesh_measured["vertex_count"] is not None
                and counts["vertex_count"] == mesh_measured["vertex_count"]
                and counts["triangle_count"] == mesh_measured["face_count"]
            )
            glb_passed = (
                counts["vertex_count"] >= cfg.quality_min_mesh_vertices
                and counts["triangle_count"] >= cfg.quality_min_mesh_faces
                and glb_measured["counts_match"]
            )
            glb_detail = (
                f"high-quality mesh GLB has {counts['vertex_count']} vertices "
                f"(minimum {cfg.quality_min_mesh_vertices}) and "
                f"{counts['triangle_count']} triangles (minimum "
                f"{cfg.quality_min_mesh_faces}); PLY cross-check: "
                f"{mesh_measured['vertex_count']} vertices and "
                f"{mesh_measured['face_count']} faces, counts "
                f"{'match exactly' if glb_measured['counts_match'] else 'DO NOT match'}"
            )
        except ValueError as error:
            glb_measured["error"] = str(error)
            glb_detail = f"high-quality mesh GLB is not a valid mesh GLB: {error}"
    summary["mesh_glb_vertex_count"] = glb_measured["vertex_count"]
    summary["mesh_glb_triangle_count"] = glb_measured["triangle_count"]
    summary["mesh_glb_size_bytes"] = glb_measured["size_bytes"]
    summary["mesh_counts_match"] = glb_measured["counts_match"]
    checks.append(
        _check(
            "high_quality_mesh_glb",
            glb_passed,
            glb_measured,
            {
                "quality_min_mesh_vertices": cfg.quality_min_mesh_vertices,
                "quality_min_mesh_faces": cfg.quality_min_mesh_faces,
            },
            glb_detail,
        )
    )

    # Check 4: the trained splat exists, parses as a PLY, and carries a
    # plausible Gaussian count. In a splat PLY each vertex is one Gaussian.
    splat = splat_out_path(cfg)
    splat_measured: dict = {"path": str(splat), "size_bytes": None,
                             "format": None, "gaussian_count": None, "error": None}
    splat_passed = False
    if not splat.is_file():
        splat_measured["error"] = "file does not exist"
        splat_detail = f"trained splat does not exist: {splat}"
    elif splat.stat().st_size == 0:
        splat_measured["size_bytes"] = 0
        splat_measured["error"] = "file is empty"
        splat_detail = f"trained splat is empty: {splat}"
    else:
        splat_measured["size_bytes"] = splat.stat().st_size
        try:
            header = parse_ply_header(splat)
            splat_measured["format"] = header["format"]
            splat_measured["gaussian_count"] = header["vertex_count"]
            splat_passed = header["vertex_count"] >= cfg.quality_min_gaussians
            splat_detail = (
                f"trained splat is a {header['format']} PLY with "
                f"{header['vertex_count']} Gaussians (minimum "
                f"{cfg.quality_min_gaussians})"
            )
        except ValueError as error:
            splat_measured["error"] = str(error)
            splat_detail = f"trained splat does not parse as a PLY: {error}"
    summary["gaussian_count"] = splat_measured["gaussian_count"]
    summary["splat_size_bytes"] = splat_measured["size_bytes"]
    checks.append(
        _check(
            "splat_gaussian_count",
            splat_passed,
            splat_measured,
            {"quality_min_gaussians": cfg.quality_min_gaussians},
            splat_detail,
        )
    )

    # Check 5: the collision mesh GLB exists, is large enough to hold
    # real geometry, and carries a valid binary glTF header whose stated
    # length matches the file size.
    collision = collision_out_path(cfg)
    collision_measured: dict = {"path": str(collision), "size_bytes": None,
                                 "glb_version": None, "glb_declared_length": None,
                                 "error": None}
    collision_passed = False
    if not collision.is_file():
        collision_measured["error"] = "file does not exist"
        collision_detail = f"collision mesh does not exist: {collision}"
    else:
        size = collision.stat().st_size
        collision_measured["size_bytes"] = size
        if size == 0:
            collision_measured["error"] = "file is empty"
            collision_detail = f"collision mesh is empty: {collision}"
        elif size < 12:
            collision_measured["error"] = "file is shorter than a GLB header"
            collision_detail = (
                f"collision mesh is {size} bytes, shorter than the 12 byte "
                f"GLB header: {collision}"
            )
        else:
            with open(collision, "rb") as handle:
                header_bytes = handle.read(12)
            magic, version, declared = struct.unpack("<4sII", header_bytes)
            collision_measured["glb_version"] = version
            collision_measured["glb_declared_length"] = declared
            if magic != b"glTF":
                collision_measured["error"] = "missing glTF magic bytes"
                collision_detail = f"collision mesh is not a GLB (bad magic): {collision}"
            elif version != 2:
                collision_measured["error"] = f"unsupported GLB version {version}"
                collision_detail = (
                    f"collision mesh GLB version is {version}, expected 2: {collision}"
                )
            elif declared != size:
                collision_measured["error"] = (
                    f"GLB declared length {declared} does not match file size {size}"
                )
                collision_detail = collision_measured["error"]
            else:
                collision_passed = size >= cfg.quality_min_collision_mesh_bytes
                collision_detail = (
                    f"collision mesh is a valid GLB version 2 of {size} bytes "
                    f"(minimum {cfg.quality_min_collision_mesh_bytes})"
                )
    summary["collision_mesh_size_bytes"] = collision_measured["size_bytes"]
    checks.append(
        _check(
            "collision_mesh_glb",
            collision_passed,
            collision_measured,
            {"quality_min_collision_mesh_bytes": cfg.quality_min_collision_mesh_bytes},
            collision_detail,
        )
    )

    # Check 6: segmentation outputs, only on a segmentation run. The
    # Phase 3 stage is opt-in (--segment): without it the segmentation
    # folder is created empty and that is NOT a failure, so this check
    # records itself as skipped. With it, every configured object must
    # have its object_<object_name>.ply in output/segmentation/, each
    # parsing as a PLY with at least the segment Gaussian floor, and
    # the VCAR runner summary must be present and non-empty. The
    # configured names come from the same configuration rows the
    # Phase 3 stage reads; on this branch alone nothing sets segment,
    # so in a Phase 4 only run this check is always skipped.
    seg_thresholds = {"quality_min_segment_gaussians": cfg.quality_min_segment_gaussians}
    summary["segmentation_enabled"] = bool(cfg.segment)
    if not cfg.segment:
        summary["segmentation_expected_objects"] = 0
        summary["segmentation_present_objects"] = 0
        checks.append(
            _skipped_check(
                "segmentation_outputs",
                {"enabled": False, "expected_objects": [], "files": [],
                 "summary_file": None},
                seg_thresholds,
                "segmentation was not enabled for this run, so there are "
                "no segmentation outputs to check; an empty segmentation "
                "folder is not a failure",
            )
        )
    else:
        seg_measured: dict = {"enabled": True, "expected_objects": [],
                              "files": [], "summary_file": None, "error": None}
        seg_passed = True
        seg_details: list[str] = []
        try:
            objects = configured_segmentation_objects(cfg)
        except ValueError as error:
            objects = []
            seg_passed = False
            seg_measured["error"] = str(error)
            seg_details.append(str(error))
        seg_measured["expected_objects"] = objects
        present = 0
        for obj in objects:
            target = segmentation_out_dir(cfg) / f"object_{obj}.ply"
            entry: dict = {"object": obj, "path": str(target),
                           "size_bytes": None, "gaussian_count": None,
                           "error": None}
            if not target.is_file():
                entry["error"] = "file does not exist"
                seg_passed = False
                seg_details.append(f"object {obj!r}: missing {target}")
            elif target.stat().st_size == 0:
                entry["size_bytes"] = 0
                entry["error"] = "file is empty"
                seg_passed = False
                seg_details.append(f"object {obj!r}: file is empty")
            else:
                entry["size_bytes"] = target.stat().st_size
                try:
                    header = parse_ply_header(target)
                    entry["gaussian_count"] = header["vertex_count"]
                    if header["vertex_count"] >= cfg.quality_min_segment_gaussians:
                        present += 1
                    else:
                        seg_passed = False
                        seg_details.append(
                            f"object {obj!r}: {header['vertex_count']} Gaussians, "
                            f"under the floor of {cfg.quality_min_segment_gaussians}"
                        )
                except ValueError as error:
                    entry["error"] = str(error)
                    seg_passed = False
                    seg_details.append(f"object {obj!r}: does not parse as a PLY: {error}")
            seg_measured["files"].append(entry)
        summary_file = segmentation_summary_out_path(cfg)
        summary_entry: dict = {"path": str(summary_file), "size_bytes": None,
                               "error": None}
        if not summary_file.is_file():
            summary_entry["error"] = "file does not exist"
            seg_passed = False
            seg_details.append(f"VCAR summary does not exist: {summary_file}")
        elif summary_file.stat().st_size == 0:
            summary_entry["size_bytes"] = 0
            summary_entry["error"] = "file is empty"
            seg_passed = False
            seg_details.append(f"VCAR summary is empty: {summary_file}")
        else:
            summary_entry["size_bytes"] = summary_file.stat().st_size
        seg_measured["summary_file"] = summary_entry
        summary["segmentation_expected_objects"] = len(objects)
        summary["segmentation_present_objects"] = present
        checks.append(
            _check(
                "segmentation_outputs",
                seg_passed,
                seg_measured,
                seg_thresholds,
                (
                    f"segmentation produced {present} of {len(objects)} configured "
                    f"objects plus the VCAR summary in {segmentation_out_dir(cfg)}"
                    if seg_passed
                    else "segmentation outputs incomplete: " + "; ".join(seg_details)
                ),
            )
        )

    # Check 7: InstanceRecon per-object meshes, only on an
    # instance-recon run. The stage is opt-in (--instance-recon) and
    # mutually exclusive with VCAR segmentation: without it this
    # check records itself as skipped. With it, the stage record
    # must exist, name at least one object, and every named object
    # file must exist in output/segmentation/, parse as a PLY, and
    # hold at least the configured minimum vertex count. Watertight
    # verdicts are reported in the record but do not pass or fail
    # this check: TSDF closure on partially observed objects is a
    # measured property of the run, not a promise.
    ir_thresholds = {
        "instance_recon_min_object_vertices": (
            cfg.instance_recon_min_object_vertices
        )
    }
    summary["instance_recon_enabled"] = bool(cfg.instance_recon)
    if not cfg.instance_recon:
        summary["instance_recon_objects"] = 0
        checks.append(
            _skipped_check(
                "instance_recon_outputs",
                {"enabled": False, "record": None, "files": []},
                ir_thresholds,
                "instance reconstruction was not enabled for this run, "
                "so there are no per-object meshes to check",
            )
        )
    else:
        ir_measured: dict = {
            "enabled": True,
            "record": str(instance_recon_record_path(cfg)),
            "files": [],
            "error": None,
        }
        ir_passed = True
        ir_details: list[str] = []
        record_objects: list = []
        record_file = instance_recon_record_path(cfg)
        if not record_file.is_file():
            ir_passed = False
            ir_measured["error"] = "record file does not exist"
            ir_details.append(f"InstanceRecon record does not exist: {record_file}")
        else:
            try:
                record_data = json.loads(record_file.read_text(encoding="utf-8"))
                record_objects = record_data.get("objects") or []
            except (OSError, json.JSONDecodeError) as error:
                ir_passed = False
                ir_measured["error"] = str(error)
                ir_details.append(f"InstanceRecon record is not readable: {error}")
        if record_file.is_file() and ir_measured["error"] is None and not record_objects:
            ir_passed = False
            ir_details.append("InstanceRecon record names no objects")
        present_ir = 0
        for obj in record_objects:
            filename = obj.get("file") if isinstance(obj, dict) else None
            target = segmentation_out_dir(cfg) / filename if filename else None
            entry: dict = {
                "file": filename,
                "path": str(target) if target else None,
                "vertex_count": None,
                "error": None,
            }
            if target is None:
                entry["error"] = "record entry has no file name"
                ir_passed = False
                ir_details.append("InstanceRecon record entry has no file name")
            elif not target.is_file():
                entry["error"] = "file does not exist"
                ir_passed = False
                ir_details.append(f"object {filename!r}: missing {target}")
            else:
                try:
                    vertex_count, _face_count = read_ply_counts(target)
                    entry["vertex_count"] = vertex_count
                    if vertex_count >= cfg.instance_recon_min_object_vertices:
                        present_ir += 1
                    else:
                        ir_passed = False
                        ir_details.append(
                            f"object {filename!r}: {vertex_count} vertices, "
                            f"under the floor of "
                            f"{cfg.instance_recon_min_object_vertices}"
                        )
                except ValueError as error:
                    entry["error"] = str(error)
                    ir_passed = False
                    ir_details.append(
                        f"object {filename!r}: does not parse as a PLY: {error}"
                    )
            ir_measured["files"].append(entry)
        summary["instance_recon_objects"] = present_ir
        checks.append(
            _check(
                "instance_recon_outputs",
                ir_passed,
                ir_measured,
                ir_thresholds,
                (
                    f"instance reconstruction produced {present_ir} "
                    f"per-object meshes in {segmentation_out_dir(cfg)}"
                    if ir_passed
                    else "instance reconstruction outputs incomplete: "
                    + "; ".join(ir_details)
                ),
            )
        )

    # Check 8: TRELLIS.2 completion outputs, only on a completion
    # run. The completion record must exist; every object it marks
    # completed must have its generated file present in
    # segmentation/completed/, parsing as a PLY and meeting the
    # same vertex floor as measured objects; and the measured file
    # it names must still exist (completion never overwrites the
    # measured mesh). Failed or skipped objects in the record do
    # not fail this check: they are recorded outcomes, reported in
    # the metadata. Watertight verdicts are reported, not gated.
    co_thresholds = {
        "instance_recon_min_object_vertices": (
            cfg.instance_recon_min_object_vertices
        )
    }
    summary["completion_enabled"] = bool(cfg.complete_objects)
    if not cfg.complete_objects:
        summary["completion_objects"] = 0
        checks.append(
            _skipped_check(
                "completion_outputs",
                {"enabled": False, "record": None, "files": []},
                co_thresholds,
                "object completion was not enabled for this run, so "
                "there are no generated meshes to check",
            )
        )
    else:
        co_measured: dict = {
            "enabled": True,
            "record": str(completion_record_path(cfg)),
            "files": [],
            "error": None,
        }
        co_passed = True
        co_details: list[str] = []
        record_objects = []
        record_file = completion_record_path(cfg)
        if not record_file.is_file():
            co_passed = False
            co_measured["error"] = "record file does not exist"
            co_details.append(
                f"completion record does not exist: {record_file}")
        else:
            try:
                record_data = json.loads(
                    record_file.read_text(encoding="utf-8"))
                record_objects = record_data.get("objects") or []
            except (OSError, json.JSONDecodeError) as error:
                co_passed = False
                co_measured["error"] = str(error)
                co_details.append(
                    f"completion record is not readable: {error}")
        present_co = 0
        for obj in record_objects:
            if not isinstance(obj, dict) or obj.get("status") != "completed":
                continue
            filename = obj.get("completed_file")
            target = completed_out_dir(cfg) / filename if filename else None
            entry: dict = {
                "file": filename,
                "path": str(target) if target else None,
                "vertex_count": None,
                "error": None,
            }
            measured_name = obj.get("measured_file")
            measured_target = (
                segmentation_out_dir(cfg) / measured_name
                if measured_name else None
            )
            if target is None:
                entry["error"] = "record entry has no completed file name"
                co_passed = False
                co_details.append(
                    "completion record entry has no completed file name")
            elif not target.is_file():
                entry["error"] = "file does not exist"
                co_passed = False
                co_details.append(
                    f"completed object {filename!r}: missing {target}")
            elif measured_target is None or not measured_target.is_file():
                entry["error"] = "measured file does not exist"
                co_passed = False
                co_details.append(
                    f"completed object {filename!r}: its measured "
                    f"mesh {measured_name!r} is missing")
            else:
                try:
                    vertex_count, _face_count = read_ply_counts(target)
                    entry["vertex_count"] = vertex_count
                    if vertex_count >= cfg.instance_recon_min_object_vertices:
                        present_co += 1
                    else:
                        co_passed = False
                        co_details.append(
                            f"completed object {filename!r}: "
                            f"{vertex_count} vertices, under the floor "
                            f"of {cfg.instance_recon_min_object_vertices}"
                        )
                except ValueError as error:
                    entry["error"] = str(error)
                    co_passed = False
                    co_details.append(
                        f"completed object {filename!r}: does not "
                        f"parse as a PLY: {error}"
                    )
            co_measured["files"].append(entry)
        summary["completion_objects"] = present_co
        checks.append(
            _check(
                "completion_outputs",
                co_passed,
                co_measured,
                co_thresholds,
                (
                    f"object completion produced {present_co} "
                    f"generated meshes in {completed_out_dir(cfg)}"
                    if co_passed
                    else "completion outputs incomplete: "
                    + "; ".join(co_details)
                ),
            )
        )

    graded = [entry for entry in checks if entry["passed"] is not None]
    passed = all(entry["passed"] for entry in graded)
    print(
        f"[quality] overall: {'PASS' if passed else 'FAIL'} "
        f"({sum(1 for entry in graded if entry['passed'])}/{len(graded)} checks passed, "
        f"{len(checks) - len(graded)} skipped)",
        flush=True,
    )
    return {
        "passed": passed,
        "skipped": False,
        "reason": None,
        "thresholds": quality_thresholds(cfg),
        "checks": checks,
        "summary": summary,
    }


def ensure_quality_passed(quality: dict) -> None:
    """Raise RuntimeError naming every failed check. No-op when all pass."""
    if quality.get("skipped") or quality.get("passed"):
        return
    failed = [entry for entry in quality["checks"] if entry["passed"] is False]
    names = ", ".join(entry["name"] for entry in failed)
    details = "; ".join(
        f"{entry['name']}: {entry['detail']}" for entry in failed
    )
    raise RuntimeError(
        f"quality checks failed ({len(failed)} of {len(quality['checks'])}): "
        f"{names}. {details}"
    )


# ---------------------------------------------------------------------------
# Stage execution
# ---------------------------------------------------------------------------


def _run(
    stage: str,
    command: list[str],
    cwd: Path | None = None,
    vram_monitor: VramMonitor | None = None,
    env: dict[str, str] | None = None,
) -> float:
    """Run one command with visible progress. Returns elapsed seconds.

    check semantics are handled manually so a failure raises RuntimeError
    naming the stage, the exit code, and the exact command. If a VRAM
    monitor is given, it polls in the background for exactly the duration
    of this command and is always stopped afterwards, even on failure;
    the monitor itself never raises.
    """
    print(f"[{stage}] $ {shlex.join(command)}", flush=True)
    start = time.perf_counter()
    if vram_monitor is not None:
        vram_monitor.start()
    try:
        result = subprocess.run(command, cwd=cwd, env=env)
    finally:
        if vram_monitor is not None:
            vram_monitor.stop()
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
    stages.append(
        ("colmap_image_undistorter", build_undistort_command(cfg), None)
    )
    stages.append(("fastergs_train", build_train_command(cfg), cfg.nerficg_dir))
    stages.append(("tsdf_mesh", build_tsdf_command(cfg), None))
    if cfg.instance_recon:
        stages.append(
            ("instance_recon", build_instance_recon_command(cfg), None)
        )
    if cfg.complete_objects:
        stages.append(
            ("trellis2_completion", build_completion_command(cfg), None)
        )
    if cfg.segment:
        stages.append(("vcar_segmentation", build_vcar_command(cfg), cfg.vcar_dir))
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


def _segmentation_metadata(
    cfg: Config, outputs: list[str] | None = None
) -> dict:
    return {
        "enabled": cfg.segment,
        "config": str(cfg.vcar_config) if cfg.vcar_config else None,
        "data_root": str(cfg.vcar_data_root) if cfg.vcar_data_root else None,
        "api_url": cfg.vcar_api_url,
        "outputs": outputs or [],
        "summary": (
            str(segmentation_summary_out_path(cfg)) if cfg.segment else None
        ),
    }


def skipped_instance_recon(cfg: Config, reason: str) -> dict:
    """The metadata ``instance_recon`` entry when the stage did not run."""
    return {
        "enabled": cfg.instance_recon,
        "ran": False,
        "skipped": True,
        "reason": reason,
        "script": str(cfg.instance_recon_script),
        "sam_checkpoint": str(cfg.sam_checkpoint) if cfg.sam_checkpoint else None,
        "sam_model_type": cfg.sam_model_type,
        "num_volumes": cfg.instance_recon_num_volumes,
        "proximity_distance": cfg.instance_recon_proximity_distance,
        "min_object_vertices": cfg.instance_recon_min_object_vertices,
        "record": None,
        "object_count": None,
        "objects": [],
    }


def read_instance_recon_record(cfg: Config) -> dict:
    """The metadata ``instance_recon`` entry from the stage's record.

    Called once, after the stage ran, so the numbers describe exactly
    the record the stage wrote into the segmentation directory. A
    missing or malformed record after a successful stage is a loud
    RuntimeError, never a silent empty entry.
    """
    record_file = instance_recon_record_path(cfg)
    if not record_file.is_file():
        raise RuntimeError(
            f"expected output missing after instance_recon stage: {record_file}"
        )
    try:
        record = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"instance_recon record is not readable JSON: {record_file}: {error}"
        ) from error
    objects = record.get("objects")
    if not isinstance(objects, list):
        raise RuntimeError(
            f"instance_recon record has no objects list: {record_file}"
        )
    return {
        "enabled": True,
        "ran": True,
        "skipped": False,
        "reason": None,
        "script": str(cfg.instance_recon_script),
        "sam_checkpoint": str(cfg.sam_checkpoint) if cfg.sam_checkpoint else None,
        "sam_model_type": cfg.sam_model_type,
        "num_volumes": cfg.instance_recon_num_volumes,
        "proximity_distance": cfg.instance_recon_proximity_distance,
        "min_object_vertices": cfg.instance_recon_min_object_vertices,
        "record": str(record_file),
        "method": record.get("method"),
        "completion_method": record.get("completion_method"),
        "global_instances": record.get("global_instances"),
        "coloring_conflicts": record.get("coloring_conflicts"),
        "object_count": len(objects),
        "objects": objects,
    }


def skipped_object_completion(cfg: Config, reason: str) -> dict:
    """The metadata ``object_completion`` entry when it did not run."""
    return {
        "enabled": cfg.complete_objects,
        "ran": False,
        "skipped": True,
        "reason": reason,
        "script": str(cfg.completion_script),
        "trellis2_repo": str(cfg.trellis2_repo) if cfg.trellis2_repo else None,
        "trellis2_model": cfg.trellis2_model,
        "pipeline_tier": cfg.completion_pipeline_tier,
        "record": None,
        "completed_count": None,
        "objects": [],
    }


def read_completion_record(cfg: Config) -> dict:
    """The metadata ``object_completion`` entry from its record.

    Same contract as read_instance_recon_record: a missing or
    malformed record after a successful stage is a loud
    RuntimeError.
    """
    record_file = completion_record_path(cfg)
    if not record_file.is_file():
        raise RuntimeError(
            f"expected output missing after trellis2_completion "
            f"stage: {record_file}"
        )
    try:
        record = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"completion record is not readable JSON: "
            f"{record_file}: {error}"
        ) from error
    objects = record.get("objects")
    if not isinstance(objects, list):
        raise RuntimeError(
            f"completion record has no objects list: {record_file}"
        )
    return {
        "enabled": True,
        "ran": True,
        "skipped": False,
        "reason": None,
        "script": str(cfg.completion_script),
        "trellis2_repo": str(cfg.trellis2_repo) if cfg.trellis2_repo else None,
        "trellis2_model": cfg.trellis2_model,
        "pipeline_tier": cfg.completion_pipeline_tier,
        "record": str(record_file),
        "method": record.get("method"),
        "generation_honesty": record.get("generation_honesty"),
        "completed_count": record.get("completed_count"),
        "failed_count": record.get("failed_count"),
        "objects": objects,
    }


def read_ply_counts(path: Path) -> tuple[int, int]:
    """(vertex count, face count) from a PLY file header.

    In a trained splat PLY each vertex is one Gaussian; in the TSDF
    mesh PLY each face is one triangle. Only the header
    is read (the element lines sit before end_header, near the top of
    the file). Raises ValueError when the file does not start with the
    PLY magic, has no end_header within the first 64 KB, or declares
    no vertex element: a count that cannot be read must be loud, never
    a silent zero.
    """
    with open(path, "rb") as handle:
        raw = handle.read(65536)
    if not raw.startswith(b"ply"):
        raise ValueError(f"not a PLY file (missing ply magic): {path}")
    header_end = raw.find(b"end_header")
    if header_end == -1:
        raise ValueError(f"PLY header has no end_header in the first 64 KB: {path}")
    counts: dict[str, int] = {}
    for line in raw[:header_end].decode("ascii", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "element":
            try:
                counts[parts[1]] = int(parts[2])
            except ValueError:
                raise ValueError(
                    f"PLY element line has a non-integer count: {line!r} in {path}"
                ) from None
    if "vertex" not in counts:
        raise ValueError(f"PLY file has no vertex element: {path}")
    return counts["vertex"], counts.get("face", 0)


def _output_counts(cfg: Config) -> dict:
    """Plan-required counts for metadata, read from the exported files.

    Called once, after the export copies exist, so the numbers describe
    exactly the files in the output layout (visuals/scene.ply and
    geometry/high_quality_mesh.ply), not the work folder originals.
    """
    gaussian_count, _splat_faces = read_ply_counts(splat_out_path(cfg))
    mesh_vertex_count, mesh_face_count = read_ply_counts(mesh_out_path(cfg))
    return {
        "gaussian_count": gaussian_count,
        "mesh_vertex_count": mesh_vertex_count,
        # The plan names this the mesh triangle count; Phase 4 and
        # Phase 5 already call the same number mesh_face_count, so both
        # names are written, always with the same value.
        "mesh_triangle_count": mesh_face_count,
        "mesh_face_count": mesh_face_count,
    }


def _base_metadata(
    cfg: Config,
    dry_run: bool,
    durations: dict[str, float],
    segmentation_outputs: list[str] | None = None,
    vram: dict | None = None,
    quality_checks: dict | None = None,
    mesh_cleanup: dict | None = None,
    counts: dict | None = None,
    instance_recon: dict | None = None,
    object_completion: dict | None = None,
) -> dict:
    if vram is None:
        vram = _unavailable_vram(cfg, "monitoring not run")
    if quality_checks is None:
        quality_checks = skipped_quality_checks(cfg, "quality checks not run")
    if mesh_cleanup is None:
        mesh_cleanup = skipped_mesh_cleanup(cfg, "cleanup not run")
    if instance_recon is None:
        instance_recon = skipped_instance_recon(cfg, "instance_recon not run")
    if object_completion is None:
        object_completion = skipped_object_completion(
            cfg, "object completion not run")
    if counts is None:
        # No exported files to count (a dry run): the keys are still
        # written, as null, so a reader can tell "not counted" apart
        # from a pre Phase 8 file that has no count keys at all.
        counts = {
            "gaussian_count": None,
            "mesh_vertex_count": None,
            "mesh_triangle_count": None,
            "mesh_face_count": None,
        }
    return {
        "input": str(cfg.input_path),
        "dry_run": dry_run,
        "iterations": cfg.iterations,
        "trainer": "FasterGS",
        "mesh_route": (
            "TSDF depth fusion (gsplat rendered depths, Open3D "
            "ScalableTSDFVolume)"
        ),
        "image_scale_factor": cfg.image_scale_factor,
        "depth_opacity_threshold": cfg.depth_opacity_threshold,
        "tsdf_voxel_length": cfg.tsdf_voxel_length,
        "fps": cfg.fps,
        "seed_pos": cfg.seed_pos,
        "voxel_size": cfg.voxel_size,
        "collision_mesh": cfg.collision_mesh,
        "matcher": cfg.matcher,
        "stage_durations_seconds": durations,
        "total_duration_seconds": sum(durations.values()),
        "gaussian_count": counts["gaussian_count"],
        "mesh_vertex_count": counts["mesh_vertex_count"],
        "mesh_triangle_count": counts["mesh_triangle_count"],
        "mesh_face_count": counts["mesh_face_count"],
        "mesh_cleanup": mesh_cleanup,
        "vram": vram,
        "segmentation": _segmentation_metadata(cfg, segmentation_outputs),
        "instance_recon": instance_recon,
        "object_completion": object_completion,
        "outputs": output_paths(cfg),
        "output_dir": str(cfg.output_dir),
        # Phase 4: the only top-level key this branch adds. Phase 2 adds
        # its peak video memory under its own separate key, "vram".
        "quality_checks": quality_checks,
    }


# ---------------------------------------------------------------------------
# Mesh cleanup (Phase 7)
# ---------------------------------------------------------------------------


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




# ---------------------------------------------------------------------------
# Fast mesh cleanup: numpy + scipy machinery, genuinely parallel connected
# components, pure-Python fallback.
#
# _clean_mesh_pure below is the 884d9ce implementation, kept verbatim. The
# fast path must return exactly the same (keep_vertices, keep_faces, stats)
# for every input; clean_mesh dispatches to it only when the input has a
# regular shape the fast path handles exactly (uniform face width >= 1,
# in-range non-negative indices, three numeric position columns), and the
# fast path itself bails out to the pure code whenever a floating-point
# decision lands within a generous epsilon of its threshold (see
# _clean_mesh_fast_arrays), so borderline rounding can never flip a
# removal decision. Set the environment variable
# SPLAT2WORLD_CLEANUP_FAST=0 to force the pure-Python path.
#
# Parallel connected components: the star edges of all faces are split
# into one chunk per worker process. Each worker runs scipy's compiled
# connected_components on its chunk (in its own process, so chunks really
# do run on separate cores) and returns only "representative pair" edges:
# for each chunk-local component, an edge from its smallest vertex to
# every other member. The main process unions those pairs with one more
# compiled connected_components call. The pair graph has the same
# connectivity as the full edge set (each chunk component is connected
# through its pairs, and every original edge joins vertices that share a
# chunk component), and it is far smaller (at most one edge per touched
# vertex per chunk). Labels are then canonicalised to the smallest vertex
# of each component, which reproduces the pure code's grouping exactly:
# groups sorted ascending, ordered by their smallest vertex.
# ---------------------------------------------------------------------------

_CLEANUP_FAST_ENV = "SPLAT2WORLD_CLEANUP_FAST"
_PARALLEL_CC_MIN_EDGES = 200_000
_CC_CHUNK_EDGES = {}


def _fast_libs():
    """(numpy, coo_matrix, scipy connected_components) or None."""
    try:
        import numpy as np
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components as sp_cc
    except Exception:
        return None
    return np, coo_matrix, sp_cc


def _cc_chunk_pairs(chunk_range):
    """Pool worker: representative pair edges for one edge chunk."""
    np, coo_matrix, sp_cc = _fast_libs()
    start, end = chunk_range
    edges = _CC_CHUNK_EDGES["edges"][start:end]
    if len(edges) == 0:
        return None
    touched, inverse = np.unique(edges, return_inverse=True)
    local = inverse.reshape(edges.shape)
    graph = coo_matrix(
        (np.ones(len(local), dtype=np.int8), (local[:, 0], local[:, 1])),
        shape=(len(touched), len(touched)))
    _count, labels = sp_cc(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    sorted_vertices = touched[order]
    sorted_labels = labels[order]
    starts = np.flatnonzero(
        np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
    sizes = np.diff(np.r_[starts, len(sorted_vertices)])
    is_first = np.zeros(len(sorted_vertices), dtype=bool)
    is_first[starts] = True
    left = np.repeat(sorted_vertices[starts], sizes - 1)
    right = sorted_vertices[~is_first]
    if len(left) == 0:
        return None
    return np.stack([left, right], axis=1)


def _cc_labels_fast(libs, vertex_count, faces_arr, workers):
    """Canonical component label per vertex (label = smallest member)."""
    np, coo_matrix, sp_cc = libs
    n = vertex_count
    if n == 0:
        return np.zeros(0, dtype=np.int64), 1
    if faces_arr.shape[1] > 1:
        first = np.repeat(faces_arr[:, 0], faces_arr.shape[1] - 1)
        others = faces_arr[:, 1:].reshape(-1)
        edges = np.stack([first, others], axis=1)
    else:
        edges = np.zeros((0, 2), dtype=np.int64)
    labels = None
    used_workers = 1
    if len(edges) >= _PARALLEL_CC_MIN_EDGES and workers > 1:
        import multiprocessing as mp
        step = (len(edges) + workers - 1) // workers
        chunks = [(s, min(len(edges), s + step))
                  for s in range(0, len(edges), step)]
        _CC_CHUNK_EDGES["edges"] = edges
        try:
            try:
                ctx = mp.get_context("fork")
            except ValueError:
                ctx = mp.get_context()
            pair_blocks = []
            with ctx.Pool(processes=min(workers, len(chunks))) as pool:
                for block in pool.map(_cc_chunk_pairs, chunks):
                    if block is not None:
                        pair_blocks.append(block)
            used_workers = min(workers, len(chunks))
        finally:
            _CC_CHUNK_EDGES.pop("edges", None)
        if pair_blocks:
            pairs = np.concatenate(pair_blocks)
            graph = coo_matrix(
                (np.ones(len(pairs), dtype=np.int8),
                 (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            _count, labels = sp_cc(graph, directed=False)
    if labels is None:
        if len(edges):
            graph = coo_matrix(
                (np.ones(len(edges), dtype=np.int8),
                 (edges[:, 0], edges[:, 1])), shape=(n, n))
            _count, labels = sp_cc(graph, directed=False)
        else:
            labels = np.arange(n)
    # Canonicalise: order vertices by label (stable, so each group stays
    # ascending), then relabel each group with its first (smallest) vertex.
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    starts = np.flatnonzero(
        np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
    sizes = np.diff(np.r_[starts, n])
    canonical = np.empty(n, dtype=np.int64)
    canonical[order] = np.repeat(order[starts], sizes)
    return canonical, used_workers


def _largest_component(libs, labels, counts, comp_ids, member_mask=None):
    """Reproduce max(components, key=(len, comp)) from canonical labels.

    Returns (label, members list). Ties in size are broken by comparing
    the sorted member lists lexicographically, exactly like the pure
    code; only the tied candidates' member lists are materialised.
    """
    np = libs[0]
    sizes = counts[comp_ids]
    best_size = int(sizes.max())
    candidates = comp_ids[sizes == best_size]
    best_label, best_members = None, None
    for label in candidates:
        if member_mask is None:
            members = np.flatnonzero(labels == label)
        else:
            members = np.flatnonzero((labels == label) & member_mask)
        members = members.tolist()
        if best_members is None or (len(members), members) > (
                len(best_members), best_members):
            best_label, best_members = int(label), members
    return best_label, best_members


def _clean_mesh_fast_arrays(libs, positions, faces_arr, outlier_sigma,
                            min_component_vertices, min_component_fraction,
                            workers):
    """Fast clean on numpy arrays; None means "use the pure code".

    positions: float64 array (n, 3). faces_arr: int64 array (f, k), k >= 1.
    Floating-point rigour: per-vertex distances are computed from three
    squared terms in the same order as _distance, and component centroid
    sums accumulate per component in ascending vertex order via bincount.
    The centroid of the largest component, the distance mean and the
    variance use numpy pairwise summation, which can differ from the pure
    code's left-to-right sums by a few units in the last place. That can
    only matter for a decision whose value sits within that error of its
    threshold, so if any decision value is within a generous epsilon
    (1e-6 relative) of its threshold this function returns None and the
    pure code decides the whole mesh exactly.
    """
    np = libs[0]
    vertex_count = int(positions.shape[0])
    face_count = int(faces_arr.shape[0])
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
    labels, used = _cc_labels_fast(libs, vertex_count, faces_arr, workers)
    counts = np.bincount(labels, minlength=vertex_count)
    comp_ids = np.flatnonzero(counts)
    comp_index = np.searchsorted(comp_ids, labels)
    stats["components_before"] = int(len(comp_ids))
    print(f"[mesh_cleanup] components before: {len(comp_ids)}; "
          f"checking outlier components (parallel CC workers: {used})",
          flush=True)
    largest_label, largest_members = _largest_component(
        libs, labels, counts, comp_ids)
    largest_idx = np.asarray(largest_members, dtype=np.int64)
    # Centroids of every component: bincount accumulates in ascending
    # vertex order within each component, matching _centroid's order.
    group_count = len(comp_ids)
    sums = np.stack([
        np.bincount(comp_index, weights=positions[:, axis],
                    minlength=group_count)
        for axis in range(3)], axis=1)
    centroids = sums / counts[comp_ids][:, None]
    center = centroids[int(np.searchsorted(comp_ids, largest_label))]
    diffs = positions[largest_idx] - center
    distances = np.sqrt((diffs * diffs).sum(axis=1))
    mean = float(distances.mean())
    variance = float(((distances - mean) ** 2).mean())
    limit = mean + outlier_sigma * math.sqrt(variance)
    radius = float(distances.max())
    threshold = max(radius, limit)
    comp_dists = np.sqrt(((centroids - center) ** 2).sum(axis=1))
    eps = 1e-6 * max(1.0, abs(threshold), abs(limit))
    if (np.any(np.abs(comp_dists - threshold) <= eps)
            or np.any(np.abs(distances - limit) <= eps)):
        print("[mesh_cleanup] fast path: a removal decision is within "
              "1e-6 of its threshold; deferring to the pure-Python "
              "implementation for exact floating-point behaviour",
              flush=True)
        return None
    outlier_group = comp_dists > threshold
    outlier_group[int(np.searchsorted(comp_ids, largest_label))] = False
    removed = outlier_group[comp_index]
    removed[largest_idx[distances > limit]] = True
    dropped_outlier = int(outlier_group.sum())
    if face_count:
        outlier_faces_mask = removed[faces_arr].any(axis=1)
    else:
        outlier_faces_mask = np.zeros(0, dtype=bool)
    stats["outlier_vertices_removed"] = int(removed.sum())
    stats["outlier_faces_removed"] = int(outlier_faces_mask.sum())
    stats["components_dropped_outlier"] = dropped_outlier
    print(f"[mesh_cleanup] outlier removal: {stats['outlier_vertices_removed']} "
          f"vertices, {stats['outlier_faces_removed']} faces removed; "
          f"recomputing remaining components", flush=True)
    keep_faces_idx = np.flatnonzero(~outlier_faces_mask)
    kept = ~removed
    labels2, used2 = _cc_labels_fast(
        libs, vertex_count, faces_arr[keep_faces_idx], workers)
    counts2 = np.bincount(labels2[kept], minlength=vertex_count) \
        if vertex_count else np.zeros(0, dtype=np.int64)
    present_ids = np.flatnonzero(counts2)
    print(f"[mesh_cleanup] remaining components: {len(present_ids)}; "
          f"filtering small components (parallel CC workers: {used2})",
          flush=True)
    small_vertex_mask = np.zeros(vertex_count, dtype=bool)
    small_faces_mask = np.zeros(len(keep_faces_idx), dtype=bool)
    dropped_small = 0
    if len(present_ids):
        largest2_label, largest2_members = _largest_component(
            libs, labels2, counts2, present_ids, member_mask=kept)
        floor = max(min_component_vertices,
                    math.ceil(min_component_fraction * len(largest2_members)))
        small_groups = present_ids[
            (counts2[present_ids] < floor) & (present_ids != largest2_label)]
        dropped_small = int(len(small_groups))
        if dropped_small:
            small_vertex_mask = np.isin(labels2, small_groups) & kept
            if len(keep_faces_idx):
                small_faces_mask = small_vertex_mask[
                    faces_arr[keep_faces_idx]].any(axis=1)
            stats["small_component_vertices_removed"] = int(
                small_vertex_mask.sum())
            stats["small_component_faces_removed"] = int(
                small_faces_mask.sum())
            stats["components_dropped_small"] = dropped_small
    keep_vertices_arr = np.flatnonzero(kept & ~small_vertex_mask)
    keep_faces_arr = keep_faces_idx[~small_faces_mask]
    if len(keep_vertices_arr) == 0:
        stats["components_after"] = 0
    else:
        stats["components_after"] = int(len(present_ids) - dropped_small)
    stats["vertices_after"] = int(len(keep_vertices_arr))
    stats["faces_after"] = int(len(keep_faces_arr))
    print(f"[mesh_cleanup] clean_mesh done: {stats['vertices_after']} "
          f"vertices, {stats['faces_after']} faces, "
          f"{stats['components_after']} components remain", flush=True)
    return (keep_vertices_arr.tolist(), keep_faces_arr.tolist(), stats)


def _clean_mesh_fast(positions, faces, outlier_sigma,
                     min_component_vertices, min_component_fraction):
    """Try the fast path on list inputs; None means use the pure code."""
    libs = _fast_libs()
    if libs is None:
        return None
    np = libs[0]
    try:
        positions_arr = np.asarray(positions, dtype=np.float64)
        if positions_arr.ndim != 2 or positions_arr.shape[1] != 3:
            return None
        if len(faces) == 0:
            faces_arr = np.zeros((0, 1), dtype=np.int64)
        else:
            width = len(faces[0])
            if width == 0 or any(len(face) != width for face in faces):
                return None
            faces_arr = np.asarray(faces, dtype=np.int64)
            if faces_arr.ndim != 2 or faces_arr.shape[1] != width:
                return None
        if faces_arr.size:
            if int(faces_arr.min()) < 0 or int(faces_arr.max()) >= len(positions):
                return None
    except (ValueError, TypeError):
        return None
    workers = os.cpu_count() or 1
    print(f"[mesh_cleanup] fast path: numpy/scipy, up to {workers} "
          f"worker processes for connected components", flush=True)
    return _clean_mesh_fast_arrays(
        libs, positions_arr, faces_arr, outlier_sigma,
        min_component_vertices, min_component_fraction, workers)


def clean_mesh(positions, faces, outlier_sigma=5.0,
               min_component_vertices=10, min_component_fraction=0.01):
    """Apply both cleanup rules to (positions, faces).

    Returns (keep_vertices, keep_faces, stats): sorted vertex indices
    and face indices (into the input lists) that survive, plus the
    counts dict stored under metadata key "mesh_cleanup" (without
    the enabled/skipped wrapper, which clean_mesh_file adds).

    Uses the numpy/scipy fast path when it is available and the input
    shape allows it (see the fast-path notes above); otherwise, and
    whenever SPLAT2WORLD_CLEANUP_FAST=0, the pure-Python implementation
    (_clean_mesh_pure, the original code) runs. Both paths return
    identical results.
    """
    if os.environ.get(_CLEANUP_FAST_ENV, "1") != "0":
        result = _clean_mesh_fast(
            positions, faces, outlier_sigma, min_component_vertices,
            min_component_fraction)
        if result is not None:
            return result
        print("[mesh_cleanup] fallback: pure python", flush=True)
    return _clean_mesh_pure(
        positions, faces, outlier_sigma, min_component_vertices,
        min_component_fraction)



def _clean_mesh_pure(positions, faces, outlier_sigma=5.0,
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




def _clean_mesh_file_binary_fast(path, cfg):
    """Fast clean_mesh_file for binary PLY with a regular layout.

    Handles exactly: binary format, vertex properties all scalar with
    float/double x, y, z, and a single face list property whose counts
    are all the same width. Anything else returns None and the caller
    runs the original code, which also reproduces the original errors
    for malformed files. Output bytes are built with the same header
    text as write_ply_mesh and the raw vertex/face row layout, so a
    rewritten file is byte-identical to the original writer's output.
    """
    libs = _fast_libs()
    if libs is None or os.environ.get(_CLEANUP_FAST_ENV, "1") == "0":
        return None
    np = libs[0]
    raw = Path(path).read_bytes()
    fmt, comments, elements, body = _parse_ply_header(raw)
    if fmt == "ascii" or [e[0] for e in elements] != ["vertex", "face"]:
        return None
    _vn, vertex_count, vertex_props = elements[0]
    _fn, face_count, face_props = elements[1]
    if any(kind[0] != "scalar" for _name, kind in vertex_props):
        return None
    if len(face_props) != 1 or face_props[0][1][0] != "list":
        return None
    endian = "<" if fmt == "binary_little_endian" else ">"
    names = [name for name, _kind in vertex_props]
    if not all(axis in names for axis in ("x", "y", "z")):
        return None
    for axis in ("x", "y", "z"):
        kind = vertex_props[names.index(axis)][1]
        if _PLY_SCALAR_TYPES[kind[1]][0] not in "fd":
            return None
    vertex_dtype = np.dtype([
        (name, endian + _PLY_SCALAR_TYPES[kind[1]][0])
        for name, kind in vertex_props])
    _list_name, list_kind = face_props[0]
    if _PLY_SCALAR_TYPES[list_kind[2]][0] in "fd":
        return None
    count_dtype = np.dtype(endian + _PLY_SCALAR_TYPES[list_kind[1]][0])
    item_dtype = np.dtype(endian + _PLY_SCALAR_TYPES[list_kind[2]][0])
    vertex_bytes = vertex_count * vertex_dtype.itemsize
    if len(body) < vertex_bytes:
        return None
    face_dtype = None
    for width in (3, 4, 2, 5, 6, 1, 7, 8):
        candidate = np.dtype([("count", count_dtype),
                              ("idx", item_dtype, width)])
        if vertex_bytes + face_count * candidate.itemsize != len(body):
            continue
        rows = np.frombuffer(body, dtype=candidate, count=face_count,
                             offset=vertex_bytes)
        if face_count and not bool((rows["count"] == width).all()):
            continue
        face_dtype = candidate
        break
    if face_dtype is None:
        return None
    vertex_rows = np.frombuffer(body, dtype=vertex_dtype,
                                count=vertex_count)
    face_rows = np.frombuffer(body, dtype=face_dtype, count=face_count,
                              offset=vertex_bytes)
    faces_arr = face_rows["idx"].astype(np.int64)
    if face_count and (int(faces_arr.min()) < 0
                       or int(faces_arr.max()) >= vertex_count):
        return None
    positions = np.stack(
        [vertex_rows[axis].astype(np.float64) for axis in ("x", "y", "z")],
        axis=1)
    workers = os.cpu_count() or 1
    print(f"[mesh_cleanup] fast path: numpy/scipy, binary PLY via numpy, "
          f"up to {workers} worker processes for connected components",
          flush=True)
    cleaned = _clean_mesh_fast_arrays(
        libs, positions, faces_arr, cfg.cleanup_outlier_sigma,
        cfg.cleanup_min_component_vertices,
        cfg.cleanup_min_component_fraction, workers)
    if cleaned is None:
        return None
    keep_vertices, keep_faces, stats = cleaned
    result = {"enabled": True, "skipped": False, "reason": None}
    result.update(stats)
    removed = (stats["vertices_before"] - stats["vertices_after"]
               + stats["faces_before"] - stats["faces_after"])
    if removed:
        header_lines = ["ply", f"format {fmt} 1.0"]
        for comment in comments:
            header_lines.append(
                f"comment {comment}" if comment else "comment")
        header_lines.append(f"element vertex {len(keep_vertices)}")
        for pname, kind in vertex_props:
            header_lines.append(f"property {kind[1]} {pname}")
        header_lines.append(f"element face {len(keep_faces)}")
        for pname, kind in face_props:
            header_lines.append(
                f"property list {kind[1]} {kind[2]} {pname}")
        header_lines.append("end_header")
        header = ("\n".join(header_lines) + "\n").encode("ascii")
        remap = np.zeros(vertex_count, dtype=np.int64)
        remap[np.asarray(keep_vertices, dtype=np.int64)] = np.arange(
            len(keep_vertices))
        new_faces = np.empty(len(keep_faces), dtype=face_dtype)
        kept_face_rows = face_rows[np.asarray(keep_faces, dtype=np.int64)]
        new_faces["count"] = kept_face_rows["count"]
        new_faces["idx"] = remap[kept_face_rows["idx"]].astype(
            face_rows["idx"].dtype)
        Path(path).write_bytes(
            header
            + vertex_rows[np.asarray(keep_vertices, dtype=np.int64)].tobytes()
            + new_faces.tobytes())
    print(f"[mesh_cleanup] {path}: vertices "
          f"{stats['vertices_before']} -> {stats['vertices_after']}, "
          f"faces {stats['faces_before']} -> {stats['faces_after']} "
          f"(outliers: {stats['outlier_vertices_removed']} vertices, "
          f"{stats['outlier_faces_removed']} faces; small components: "
          f"{stats['components_dropped_small']} dropped)", flush=True)
    return result


def clean_mesh_file(path, cfg):
    """Clean one PLY mesh file in place; return the metadata dict.

    The file is rewritten only when something was actually removed,
    so a clean mesh keeps its exact original bytes.
    """
    fast_result = _clean_mesh_file_binary_fast(path, cfg)
    if fast_result is not None:
        return fast_result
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
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(cfg: Config, dry_run: bool = False) -> dict:
    """Run the pipeline (or, with dry_run, only print the plan).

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
        vram = _unavailable_vram(cfg, "dry_run: monitoring not run")
        planned_outputs: list[str] = []
        if cfg.segment and cfg.vcar_config is not None and cfg.vcar_config.is_file():
            planned_outputs = [
                str(target)
                for _source, target in expected_segmentation_outputs(cfg)
            ]
        durations["mesh_to_glb"] = 0.0
        durations["mesh_cleanup"] = 0.0
        return _write_metadata(
            cfg,
            _base_metadata(
                cfg,
                True,
                durations,
                planned_outputs,
                vram=vram,
                quality_checks=skipped_quality_checks(
                    cfg, "dry run: no outputs were produced, so no check was run"
                ),
                mesh_cleanup=skipped_mesh_cleanup(
                    cfg, "dry_run: cleanup not run"),
                instance_recon=skipped_instance_recon(
                    cfg, "dry_run: instance reconstruction not run"),
                object_completion=skipped_object_completion(
                    cfg, "dry_run: object completion not run"),
            )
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

    # VRAM monitoring covers only the training stage: that is the stage
    # the 16 GB budget in ENGINEERING_PLAN.md is about. One monitor for
    # the whole run_pipeline call, started and stopped inside _run.
    vram_monitor = VramMonitor(
        nvidia_smi_bin=cfg.nvidia_smi_bin,
        poll_interval_seconds=cfg.vram_poll_interval_seconds,
    )

    # The FasterGS config is generated before the training stage runs:
    # the framework reads its dataset, method and checkpoint settings
    # from this one file.
    fastergs_config_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    fastergs_config_path(cfg).write_text(fastergs_config_text(cfg), encoding="utf-8")
    print(f"[fastergs_train] config written to {fastergs_config_path(cfg)}", flush=True)

    # Every planned stage except collision and segmentation runs first:
    # the collision command reads the exported splat
    # (output/visuals/scene.ply), which only exists after the export copy
    # below, and segmentation is ordered after mesh extraction and before
    # collision by the plan, in the block after the export copy.
    for stage, command, cwd in planned:
        if stage in ("collision", "vcar_segmentation"):
            continue
        durations[stage] = _run(
            stage,
            command,
            cwd=cwd,
            vram_monitor=vram_monitor if stage == "fastergs_train" else None,
        )

    # Export: the trained splat and the TSDF mesh move into the output layout.
    for source, target, label in (
        (splat_path(cfg), splat_out_path(cfg), "trained splat (final.ply)"),
        (tsdf_mesh_path(cfg), mesh_out_path(cfg), "TSDF mesh (mesh.ply)"),
    ):
        if not source.is_file():
            raise RuntimeError(f"expected output missing after training: {label}: {source}")
        shutil.copy2(source, target)
        print(f"[export] {label}: {source} -> {target}", flush=True)

    segmentation_outputs: list[str] = []
    if cfg.segment:
        vcar_stage, vcar_command, vcar_cwd = next(
            entry for entry in planned if entry[0] == "vcar_segmentation"
        )
        durations[vcar_stage] = _run(
            vcar_stage, vcar_command, cwd=vcar_cwd, env=_vcar_env(cfg)
        )
        segmentation_outputs = copy_segmentation_outputs(cfg)

    # Mesh cleanup (Phase 7, duty 6): in place on the exported mesh,
    # after extraction and export, before the GLB conversion below and
    # before the collision stage. The collision stage reads
    # visuals/scene.ply, not this mesh, and cleanup does not touch
    # scene.ply, so collision input is unchanged.
    cleanup_start = time.perf_counter()
    if cfg.cleanup_enabled:
        mesh_cleanup = clean_mesh_file(mesh_out_path(cfg), cfg)
    else:
        mesh_cleanup = skipped_mesh_cleanup(cfg, "cleanup disabled")
        print("[mesh_cleanup] disabled by configuration", flush=True)
    durations["mesh_cleanup"] = time.perf_counter() - cleanup_start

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

    # Phase 4: verify what the pipeline actually produced. Metadata is
    # written first, with the full check results, so a failed run still
    # leaves a readable record of exactly what was wrong. Only then does
    # a failure raise, so the run fails loudly and is never reported as
    # a success.
    quality_start = time.perf_counter()
    quality = run_quality_checks(cfg, mesh_cleanup=mesh_cleanup)
    durations["quality_checks"] = time.perf_counter() - quality_start
    if cfg.instance_recon:
        instance_recon_meta = read_instance_recon_record(cfg)
    else:
        instance_recon_meta = skipped_instance_recon(
            cfg, "instance reconstruction not enabled for this run"
        )
    if cfg.complete_objects:
        completion_meta = read_completion_record(cfg)
    else:
        completion_meta = skipped_object_completion(
            cfg, "object completion not enabled for this run"
        )
    metadata = _base_metadata(cfg, False, durations, segmentation_outputs, vram=vram_monitor.to_dict(), quality_checks=quality, mesh_cleanup=mesh_cleanup, counts=_output_counts(cfg), instance_recon=instance_recon_meta, object_completion=completion_meta)
    _write_metadata(cfg, metadata)
    ensure_quality_passed(quality)
    return metadata


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> tuple[Config, bool]:
    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description=(
            "splat2world: video or image folder -> COLMAP -> "
            "FasterGS training in the NeRFICG framework (with VRAM "
            "monitoring) -> TSDF depth fusion mesh -> "
            "VCAR segmentation (with --segment) -> "
            "PLY to GLB conversion -> splat-transform collision mesh -> "
                "Phase 4 quality checks."
        ),
    )
    parser.add_argument("--input-path", "--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--nerficg-dir", required=True, type=Path)
    parser.add_argument("--python-bin", default="python")
    parser.add_argument("--colmap-bin", default="colmap")
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--splat-transform-bin", default="splat-transform")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--image-scale-factor", type=float, default=0.5)
    parser.add_argument("--depth-opacity-threshold", type=float, default=0.5)
    parser.add_argument("--tsdf-voxel-length", type=float, default=0.0)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--seed-pos", default="0,1.6,0")
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--collision-mesh", default="smooth", choices=("smooth", "faces"))
    parser.add_argument("--matcher", default="sequential", choices=("sequential", "exhaustive"))
    parser.add_argument("--cleanup-outlier-sigma", type=float, default=5.0)
    parser.add_argument("--cleanup-min-component-vertices", type=int, default=10)
    parser.add_argument("--cleanup-min-component-fraction", type=float, default=0.01)
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--nvidia-smi-bin", default="nvidia-smi")
    parser.add_argument("--vram-poll-interval", type=float, default=1.0, dest="vram_poll_interval")
    parser.add_argument("--segment", action="store_true")
    parser.add_argument("--vcar-dir", type=Path, default=None)
    parser.add_argument("--vcar-config", type=Path, default=None)
    parser.add_argument("--vcar-data-root", type=Path, default=None)
    parser.add_argument("--vcar-api-url", default="http://localhost:8000")
    parser.add_argument("--instance-recon", action="store_true")
    parser.add_argument("--instance-recon-script", type=Path, default=None)
    parser.add_argument("--sam-checkpoint", type=Path, default=None)
    parser.add_argument("--sam-model-type", default="vit_h")
    parser.add_argument("--instance-recon-num-volumes", type=int, default=4)
    parser.add_argument("--instance-recon-proximity-distance", type=float, default=0.0)
    parser.add_argument("--instance-recon-min-object-vertices", type=int, default=100)
    parser.add_argument("--complete-objects", action="store_true")
    parser.add_argument("--completion-script", type=Path, default=None)
    parser.add_argument("--completion-python-bin", default=None)
    parser.add_argument("--trellis2-repo", type=Path, default=None)
    parser.add_argument("--trellis2-model", default="microsoft/TRELLIS.2-4B")
    parser.add_argument("--completion-pipeline-tier", default="512")
    parser.add_argument("--completion-seed", type=int, default=0)
    parser.add_argument("--completion-min-measured-vertices", type=int, default=1000)
    parser.add_argument("--completion-max-objects", type=int, default=0)
    parser.add_argument("--quality-min-registered-fraction", type=float, default=0.5)
    parser.add_argument("--quality-min-mesh-vertices", type=int, default=1000)
    parser.add_argument("--quality-min-mesh-faces", type=int, default=1000)
    parser.add_argument("--quality-min-gaussians", type=int, default=10000)
    parser.add_argument("--quality-min-collision-mesh-bytes", type=int, default=1024)
    parser.add_argument("--quality-min-segment-gaussians", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    work_dir = args.work_dir
    if work_dir is None:
        # Scratch space (COLMAP scene + trainer model) lives beside the output
        # folder, never inside it, so the output layout stays clean.
        name = args.output_dir.name or "output"
        work_dir = args.output_dir.parent / f"{name}-work"
    cfg = Config(
        input_path=args.input_path,
        output_dir=args.output_dir,
        work_dir=work_dir,
        nerficg_dir=args.nerficg_dir,
        python_bin=args.python_bin,
        colmap_bin=args.colmap_bin,
        ffmpeg_bin=args.ffmpeg_bin,
        splat_transform_bin=args.splat_transform_bin,
        iterations=args.iterations,
        image_scale_factor=args.image_scale_factor,
        depth_opacity_threshold=args.depth_opacity_threshold,
        tsdf_voxel_length=args.tsdf_voxel_length,
        fps=args.fps,
        seed_pos=args.seed_pos,
        voxel_size=args.voxel_size,
        collision_mesh=args.collision_mesh,
        matcher=args.matcher,
        cleanup_enabled=not args.no_cleanup,
        cleanup_outlier_sigma=args.cleanup_outlier_sigma,
        cleanup_min_component_vertices=args.cleanup_min_component_vertices,
        cleanup_min_component_fraction=args.cleanup_min_component_fraction,
        nvidia_smi_bin=args.nvidia_smi_bin,
        vram_poll_interval_seconds=args.vram_poll_interval,
        segment=args.segment,
        vcar_dir=args.vcar_dir,
        vcar_config=args.vcar_config,
        vcar_data_root=args.vcar_data_root,
        vcar_api_url=args.vcar_api_url,
        instance_recon=args.instance_recon,
        instance_recon_script=args.instance_recon_script,
        sam_checkpoint=args.sam_checkpoint,
        sam_model_type=args.sam_model_type,
        instance_recon_num_volumes=args.instance_recon_num_volumes,
        instance_recon_proximity_distance=args.instance_recon_proximity_distance,
        instance_recon_min_object_vertices=args.instance_recon_min_object_vertices,
        complete_objects=args.complete_objects,
        completion_script=args.completion_script,
        completion_python_bin=args.completion_python_bin,
        trellis2_repo=args.trellis2_repo,
        trellis2_model=args.trellis2_model,
        completion_pipeline_tier=args.completion_pipeline_tier,
        completion_seed=args.completion_seed,
        completion_min_measured_vertices=args.completion_min_measured_vertices,
        completion_max_objects=args.completion_max_objects,
        quality_min_registered_fraction=args.quality_min_registered_fraction,
        quality_min_mesh_vertices=args.quality_min_mesh_vertices,
        quality_min_mesh_faces=args.quality_min_mesh_faces,
        quality_min_gaussians=args.quality_min_gaussians,
        quality_min_collision_mesh_bytes=args.quality_min_collision_mesh_bytes,
        quality_min_segment_gaussians=args.quality_min_segment_gaussians,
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

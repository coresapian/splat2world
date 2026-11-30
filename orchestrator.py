"""splat2world pipeline orchestrator (Phase 1 pipeline, Phase 2 VRAM monitoring, Phase 3 VCAR segmentation, Phase 4 quality checks).

Pipeline (one input, end to end):

    iPhone video or image folder
      -> frame extraction          (ffmpeg, video inputs only)
      -> SfM                       (COLMAP: feature_extractor, matcher, mapper)
      -> training + mesh           (Gaussian Opacity Fields: train.py,
                                    extract_mesh.py)
      -> export                    (trained splat and GOF mesh copied into
                                    the output layout)
      -> segmentation              (VCAR, only with --segment: its own
                                    batch runner, see below)
      -> collision mesh            (PlayCanvas splat-transform: voxelize,
                                    external fill, carve, collision mesh)
      -> quality checks            (Phase 4: verify the real outputs, see
                                    run_quality_checks; a failed check
                                    fails the whole run, after metadata
                                    has been written with the failure)

    While the Gaussian Opacity Fields training stage runs, video memory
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

Output layout (under --output-dir):

    geometry/high_quality_mesh.ply   faithful mesh from GOF
    geometry/collision_mesh.glb     collision mesh from splat-transform
    geometry/scene.voxel.json/.bin  voxel grid written by splat-transform
    visuals/scene.ply                trained Gaussian splat
    segmentation/object_*.ply        per-object Gaussian subsets from VCAR
                                     (only when --segment is given; the
                                     folder is created empty otherwise)
    segmentation/lerf_ovs_summary.csv  VCAR runner summary (with --segment)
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

Standard library only. The external tools (COLMAP, ffmpeg, a Gaussian
Opacity Fields checkout, VCAR when segmentation is requested, and
splat-transform) are invoked as subprocesses
and must already be installed on the machine that runs this script
(the target machine is an RTX 4060 Ti 16 GB box; this file itself is
platform-independent).
"""

from __future__ import annotations

import argparse
import csv
import json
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
    nvidia_smi_bin: str = "nvidia-smi"
    vram_poll_interval_seconds: float = 1.0
    segment: bool = False
    vcar_dir: Path | None = None
    vcar_config: Path | None = None
    vcar_data_root: Path | None = None
    vcar_api_url: str = "http://localhost:8000"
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
    # a room-scale mesh extracted by marching tetrahedra from a trained
    # opacity field has many thousands of vertices and faces. A count
    # under 1000 can only be a degenerate or nearly empty extraction,
    # not a usable geometry source of truth.
    quality_min_mesh_vertices: int = 1000
    quality_min_mesh_faces: int = 1000
    # quality_min_gaussians = 10000: Gaussian Opacity Fields training for
    # 30000 iterations on a room-scale scene produces hundreds of
    # thousands of Gaussians. Under 10000 means training was truncated
    # or the scene collapsed, and the splat will not be photoreal.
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
        self.gof_dir = Path(self.gof_dir)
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


def mesh_glb_out_path(cfg: Config) -> Path:
    """The primary faithful mesh in the plan's output layout: the GLB.

    Same name and path as the Phase 6 branch, whose mesh_to_glb stage
    converts the retained PLY above into this GLB.
    """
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


def metadata_path(cfg: Config) -> Path:
    return cfg.output_dir / "metadata.json"


def output_paths(cfg: Config) -> dict[str, str]:
    """Every file the pipeline promises, keyed by short name."""
    return {
        "high_quality_mesh": str(mesh_out_path(cfg)),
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
            "stage": "gof_train",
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
    # vertices, and a GOF mesh is a triangle mesh, so any divergence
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
    train_cmd, extract_cmd = build_gof_commands(cfg)
    stages.append(("gof_train", train_cmd, cfg.gof_dir))
    stages.append(("gof_extract_mesh", extract_cmd, cfg.gof_dir))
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


def _base_metadata(
    cfg: Config,
    dry_run: bool,
    durations: dict[str, float],
    segmentation_outputs: list[str] | None = None,
    vram: dict | None = None,
    quality_checks: dict | None = None,
) -> dict:
    if vram is None:
        vram = _unavailable_vram(cfg, "monitoring not run")
    if quality_checks is None:
        quality_checks = skipped_quality_checks(cfg, "quality checks not run")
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
        "vram": vram,
        "segmentation": _segmentation_metadata(cfg, segmentation_outputs),
        "outputs": output_paths(cfg),
        "output_dir": str(cfg.output_dir),
        # Phase 4: the only top-level key this branch adds. Phase 2 adds
        # its peak video memory under its own separate key, "vram".
        "quality_checks": quality_checks,
    }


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
            print(f"[{stage}] would run: {shlex.join(command)}", flush=True)
        durations = {stage: 0.0 for stage, _cmd, _cwd in planned}
        vram = _unavailable_vram(cfg, "dry_run: monitoring not run")
        planned_outputs: list[str] = []
        if cfg.segment and cfg.vcar_config is not None and cfg.vcar_config.is_file():
            planned_outputs = [
                str(target)
                for _source, target in expected_segmentation_outputs(cfg)
            ]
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
            vram_monitor=vram_monitor if stage == "gof_train" else None,
        )

    # Export: the trained splat and the GOF mesh move into the output layout.
    for source, target, label in (
        (splat_path(cfg), splat_out_path(cfg), "trained splat (point_cloud.ply)"),
        (gof_mesh_path(cfg), mesh_out_path(cfg), "GOF mesh (mesh_binary_search_7.ply)"),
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
    quality = run_quality_checks(cfg)
    durations["quality_checks"] = time.perf_counter() - quality_start
    metadata = _base_metadata(cfg, False, durations, segmentation_outputs, vram=vram_monitor.to_dict(), quality_checks=quality)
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
            "Gaussian Opacity Fields (with VRAM monitoring) -> "
            "VCAR segmentation (with --segment) -> "
            "splat-transform collision mesh -> Phase 4 quality checks."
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
    parser.add_argument("--nvidia-smi-bin", default="nvidia-smi")
    parser.add_argument("--vram-poll-interval", type=float, default=1.0, dest="vram_poll_interval")
    parser.add_argument("--segment", action="store_true")
    parser.add_argument("--vcar-dir", type=Path, default=None)
    parser.add_argument("--vcar-config", type=Path, default=None)
    parser.add_argument("--vcar-data-root", type=Path, default=None)
    parser.add_argument("--vcar-api-url", default="http://localhost:8000")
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
        nvidia_smi_bin=args.nvidia_smi_bin,
        vram_poll_interval_seconds=args.vram_poll_interval,
        segment=args.segment,
        vcar_dir=args.vcar_dir,
        vcar_config=args.vcar_config,
        vcar_data_root=args.vcar_data_root,
        vcar_api_url=args.vcar_api_url,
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

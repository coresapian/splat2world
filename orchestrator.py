"""splat2world Phase 1: minimal pipeline orchestrator.

Pipeline (one input, end to end):

    iPhone video or image folder
      -> frame extraction          (ffmpeg, video inputs only)
      -> SfM                       (COLMAP: feature_extractor, matcher, mapper)
      -> training + mesh           (Gaussian Opacity Fields: train.py,
                                    extract_mesh.py)
      -> export                    (trained splat and GOF mesh copied into
                                    the output layout)
      -> collision mesh            (PlayCanvas splat-transform: voxelize,
                                    external fill, carve, collision mesh)

    While the Gaussian Opacity Fields training stage runs, video memory
    (VRAM) use is polled with nvidia-smi and the peak is recorded in
    metadata.json (Phase 2, part 1). Monitoring is instrumentation only:
    it never kills or fails the training run, and if nvidia-smi is absent
    or fails, metadata records that monitoring was unavailable and the
    pipeline continues. That exception applies to monitoring only; the
    pipeline stages themselves still get no fallbacks.

Output layout (under --output-dir):

    geometry/high_quality_mesh.ply   faithful mesh from GOF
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
import shlex
import shutil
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
# Stage execution
# ---------------------------------------------------------------------------


def _run(
    stage: str,
    command: list[str],
    cwd: Path | None = None,
    vram_monitor: VramMonitor | None = None,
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
        result = subprocess.run(command, cwd=cwd)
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


def _base_metadata(
    cfg: Config, dry_run: bool, durations: dict[str, float], vram: dict | None = None
) -> dict:
    if vram is None:
        vram = _unavailable_vram(cfg, "monitoring not run")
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
        vram = _unavailable_vram(cfg, "dry_run: monitoring not run")
        return _write_metadata(cfg, _base_metadata(cfg, True, durations, vram=vram))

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

    # Every planned stage except collision runs first: the collision
    # command reads the exported splat (output/visuals/scene.ply), which
    # only exists after the export copy below.
    for stage, command, cwd in planned:
        if stage == "collision":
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

    metadata = _base_metadata(cfg, False, durations, vram=vram_monitor.to_dict())
    return _write_metadata(cfg, metadata)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> tuple[Config, bool]:
    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description=(
            "splat2world: video or image folder -> COLMAP -> "
            "Gaussian Opacity Fields (with VRAM monitoring) -> "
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
    parser.add_argument("--nvidia-smi-bin", default="nvidia-smi")
    parser.add_argument("--vram-poll-interval", type=float, default=1.0, dest="vram_poll_interval")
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

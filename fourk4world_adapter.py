"""4K4World feed-forward front end for splat2world.

Pipeline (one input, end to end):

    image folder (3-9 images, 5 preferred)
      -> 4K4World inference        (external checkout: infer.py run with
                                    the Python of its own conda
                                    environment; poses by COLMAP with a
                                    Depth Anything 3 fallback inside
                                    4K4World, depth by UniMatch)
      -> export                     (gaussians.ply copied to
                                    visuals/scene.ply, the two rendered
                                    videos copied beside it)
      -> web copy                   (PlayCanvas splat-transform:
                                    web/scene.distribution.spz, a lossy
                                    distribution copy only; the lossless
                                    visuals/scene.ply is the judged
                                    default and is never replaced by SPZ;
                                    scenes over 2,000,000 Gaussians also
                                    need a streamed RAD copy for the
                                    viewer, which this adapter does not
                                    build: it records the count in
                                    metadata so the requirement is
                                    visible, and raises if a RAD tool
                                    was not supplied for such a scene)
      -> metadata.json              (splat2world output layout plus one
                                    top-level "front_end" key carrying
                                    the 4K4World run facts)

Measured on the target machine (RTX 4060 Ti 16 GB, 2026-12-12,
examples/phone_captured_1, five 5712x3213 phone images):

    COLMAP poses 6.69 s, UniMatch depth 1.47 s, feed-forward
    reconstruction 6.13 s, 1,347,328 Gaussians, PLY 334,138,876 bytes,
    SPZ 29,757,665 bytes, videos 3840x2160 H.264 24 fps 5.0 s.
    The 4K4World default field-of-view mode "three-base" ran out of
    graphics memory on this card (13.89 GiB in use, a 970 MiB
    allocation failed), so this adapter defaults to "none" (single
    base). The mode is an explicit argument, never silently changed:
    a failed run raises, it is not retried in another mode.

House rule, same as orchestrator.py: NO FALLBACKS. A missing external
tool is detected before anything runs and raises FileNotFoundError
naming the tool. A stage that exits non-zero, or an expected output
file that does not appear, raises RuntimeError immediately. Nothing is
substituted, skipped, or retried with a different tool.

This file is standard library only. The external tools (the 4K4World
checkout with its environment, and splat-transform) are invoked as
subprocesses and must already be installed on the machine that runs
this script (the target machine is an RTX 4060 Ti 16 GB box).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RAD_GAUSSIAN_THRESHOLD = 2_000_000
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic"}


def count_gaussians(ply_path: Path) -> int:
    """Return the vertex count from a binary or ASCII PLY header."""
    lines: list[str] = []
    bytes_read = 0
    saw_end_header = False
    with ply_path.open("rb") as handle:
        while bytes_read < 65536:
            raw_line = handle.readline(65536 - bytes_read)
            if not raw_line:
                break
            bytes_read += len(raw_line)
            try:
                line = raw_line.decode("ascii").strip()
            except UnicodeDecodeError:
                raise RuntimeError(f"PLY header is not ASCII text: {ply_path}") from None
            lines.append(line)
            if line == "end_header":
                saw_end_header = True
                break
    if not lines or lines[0] != "ply" or not saw_end_header:
        raise RuntimeError(f"invalid or truncated PLY header: {ply_path}")
    for line in lines[1:-1]:
        parts = line.split()
        if len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
            try:
                count = int(parts[2])
            except ValueError:
                raise RuntimeError(f"malformed vertex count in PLY header: {ply_path}") from None
            if count < 0:
                raise RuntimeError(f"negative vertex count in PLY header: {ply_path}")
            return count
    raise RuntimeError(f"no 'element vertex' line in PLY header: {ply_path}")


def list_input_images(input_dir: Path) -> list[Path]:
    images = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not 3 <= len(images) <= 9:
        raise RuntimeError(
            f"4K4World needs 3-9 input images (5 preferred); "
            f"found {len(images)} in {input_dir}"
        )
    return images


def _require_file(path: Path, what: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


def _run(command: list[str], what: str) -> None:
    print(f"[{what}] {' '.join(command)}", flush=True)
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"{what} failed with exit code {completed.returncode}")


def build_metadata(
    *,
    scene_name: str,
    input_dir: Path,
    images: list[Path],
    fov_mode: str,
    iterations: int,
    gaussians: int,
    timings: dict[str, float],
    ply_bytes: int,
    spz_bytes: int | None,
    rad_bytes: int | None = None,
) -> dict:
    return {
        "scene_name": scene_name,
        "front_end": {
            "name": "4K4World",
            "type": "feed-forward, no per-scene training",
            "fov_mode": fov_mode,
            "iterations": iterations,
            "input_images": [p.name for p in images],
            "gaussians": gaussians,
            "timings_s": timings,
            "rad_required": gaussians > RAD_GAUSSIAN_THRESHOLD,
        },
        "inputs": {"input_dir": str(input_dir), "num_images": len(images)},
        "outputs": {
            "visuals/scene.ply": {"bytes": ply_bytes, "role": "lossless master PLY, judged default", "lossless": True, "judged_default": True},
            **(
                {"web/scene.distribution.spz": {"bytes": spz_bytes, "role": "lossy SPZ distribution copy, not the master", "lossless": False, "judged_default": False, "derived_from": "visuals/scene.ply"}}
                if spz_bytes is not None
                else {}
            ),
            **(
                {"web/scene.distribution.rad": {"bytes": rad_bytes, "role": "lossy streamed RAD distribution copy, not the master", "lossless": False, "judged_default": False, "derived_from": "visuals/scene.ply"}}
                if rad_bytes is not None
                else {}
            ),
            "interpolation.mp4": {"role": "rendered interpolation video"},
            "spiral.mp4": {"role": "rendered spiral video"},
        },
    }


def run(
    *,
    input_dir: Path,
    output_dir: Path,
    fourk4world_dir: Path,
    python: Path,
    splat_transform: Path | None = None,
    rad_builder: Path | None = None,
    fov_mode: str = "none",
    iterations: int = 0,
    scene_name: str | None = None,
) -> dict:
    input_dir = input_dir.resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input image folder not found: {input_dir}")
    images = list_input_images(input_dir)
    infer_py = _require_file(fourk4world_dir / "infer.py", "4K4World infer.py")
    _require_file(python, "4K4World environment Python")
    if splat_transform is not None:
        _require_file(splat_transform, "splat-transform")
    if rad_builder is not None:
        _require_file(rad_builder, "RAD builder")

    scene_name = scene_name or input_dir.name
    raw_output = output_dir / "_4k4world_raw"
    timings: dict[str, float] = {}

    started = time.monotonic()
    _run(
        [
            str(python), str(infer_py),
            "--input", str(input_dir),
            "--output", str(raw_output),
            "--fov-mode", fov_mode,
            "--iterations", str(iterations),
        ],
        "4K4World inference",
    )
    timings["inference_total"] = round(time.monotonic() - started, 3)

    raw_ply = _require_file(raw_output / "gaussians.ply", "4K4World gaussians.ply")
    gaussians = count_gaussians(raw_ply)
    if gaussians > RAD_GAUSSIAN_THRESHOLD:
        # Over the threshold the delivery rule needs BOTH web copies.
        # Supplying only --splat-transform used to satisfy this check
        # while the RAD copy was never built, shipping a lossy distribution copy alone.
        missing = []
        if splat_transform is None:
            missing.append("--splat-transform (for web/scene.distribution.spz)")
        if rad_builder is None:
            missing.append("--rad-builder (for web/scene.distribution.rad)")
        if missing:
            raise RuntimeError(
                f"scene has {gaussians} Gaussians "
                f"(> {RAD_GAUSSIAN_THRESHOLD}): the viewer delivery "
                "rule requires a streamed RAD copy in addition to "
                "SPZ; supply " + " and ".join(missing) +
                " rather than shipping a lossy distribution copy alone"
            )

    visuals = output_dir / "visuals"
    web = output_dir / "web"
    visuals.mkdir(parents=True, exist_ok=True)
    scene_ply = visuals / "scene.ply"
    shutil.copy2(raw_ply, scene_ply)
    for video in ("interpolation.mp4", "spiral.mp4"):
        shutil.copy2(_require_file(raw_output / video, f"4K4World {video}"),
                     output_dir / video)

    spz_bytes: int | None = None
    rad_bytes: int | None = None
    if splat_transform is not None:
        web.mkdir(parents=True, exist_ok=True)
        spz = web / "scene.distribution.spz"
        _run([str(splat_transform), "-w", str(scene_ply), str(spz)],
             "splat-transform SPZ")
        spz_bytes = _require_file(spz, "scene.distribution.spz").stat().st_size
        if gaussians > RAD_GAUSSIAN_THRESHOLD:
            rad = web / "scene.distribution.rad"
            _run([str(rad_builder), str(spz), str(rad)], "RAD build")
            rad_bytes = _require_file(rad, "scene.distribution.rad").stat().st_size

    metadata = build_metadata(
        scene_name=scene_name,
        input_dir=input_dir,
        images=images,
        fov_mode=fov_mode,
        iterations=iterations,
        gaussians=gaussians,
        timings=timings,
        ply_bytes=scene_ply.stat().st_size,
        spz_bytes=spz_bytes,
        rad_bytes=rad_bytes,
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 4K4World as a splat2world feed-forward front end."
    )
    parser.add_argument("--input", required=True, type=Path,
                        help="folder with 3-9 input images (5 preferred)")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fourk4world-dir", required=True, type=Path,
                        help="4K4World checkout (contains infer.py)")
    parser.add_argument("--python", required=True, type=Path,
                        help="Python of the 4K4World conda environment")
    parser.add_argument("--splat-transform", type=Path, default=None,
                        help="splat-transform executable for web/scene.distribution.spz")
    parser.add_argument("--rad-builder", type=Path, default=None,
                        help="RAD builder executable (takes the SPZ path "
                             "then the RAD path); required for scenes "
                             "over 2,000,000 Gaussians")
    parser.add_argument("--fov-mode", default="none",
                        choices=["none", "expand", "folded", "three-base"],
                        help="default 'none': 'three-base' ran out of "
                             "graphics memory on the 16 GB target card in "
                             "the 2026-12-12 measured run")
    parser.add_argument("--iterations", type=int, default=0,
                        choices=[0, 1, 2, 3])
    parser.add_argument("--scene-name", default=None)
    args = parser.parse_args(argv)
    run(
        input_dir=args.input,
        output_dir=args.output_dir,
        fourk4world_dir=args.fourk4world_dir,
        python=args.python,
        splat_transform=args.splat_transform,
        rad_builder=args.rad_builder,
        fov_mode=args.fov_mode,
        iterations=args.iterations,
        scene_name=args.scene_name,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

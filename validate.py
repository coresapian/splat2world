"""splat2world Phase 5: validation harness.

Reads a finished pipeline run's output folder (and, when available, its
work folder) and prints a one page verdict against VALIDATION.md.

    python validate.py <output-dir> [--work-dir <work-dir>] [--json]

Exit code: 0 for PASS or WARN, 1 for FAIL, 2 when the output folder
itself cannot be read at all.

Standard library only, plus shared_parsers.py beside this file
(the PLY, GLB container, and COLMAP model readers, shared with
orchestrator.py). No fallbacks in the house sense: a missing
required output is a FAIL naming the file, never a substituted check.

What is read, and where it comes from:

    metadata.json                 Phase 1 fields (see orchestrator.py),
                                  plus richer Phase 2 / Phase 4 fields
                                  when present (recognised, not required)
    visuals/scene.ply             PLY header vertex count = Gaussian count
    geometry/high_quality_mesh.ply  PLY header vertex and face counts
    geometry/collision_mesh.glb   binary glTF header (magic, version)
    geometry/scene.voxel.json     must exist and parse as JSON
    segmentation/*.ply            per object files (Phase 3)
    <work>/scene/images/          extracted frames (count)
    <work>/scene/sparse/0/images.bin  COLMAP registered images (count,
                                  or images.txt for a text model)

Phase 4's layout is settled (branch phase4-quality, commits 30a6ad2
and 8d568a1, the latter adding the fifth check segmentation_outputs,
per entry skipped flags, and the segmentation summary keys),
verified against its orchestrator.py): one top level key
"quality_checks" with passed, skipped, reason, thresholds, checks,
summary. See check 11 in validate_run and VALIDATION.md. The summary
values are used when present; the file based checks remain the
independent source, and a pre Phase 4 run without the key warns in
check 11 instead of failing.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import shared_parsers

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

# Thresholds. Every number here is stated in VALIDATION.md; keep the two
# in sync when either changes.
FRAMES_PASS = 50
FRAMES_WARN = 20
REGISTRATION_PASS = 90.0
REGISTRATION_WARN = 75.0
ITERATIONS_PASS = 30000
ITERATIONS_WARN = 7000
RUNTIME_PASS_SECONDS = 4 * 60 * 60
RUNTIME_WARN_SECONDS = 8 * 60 * 60
GAUSSIANS_PASS = 50000
GAUSSIANS_WARN = 10000
MESH_VERTICES_PASS = 10000
MESH_VERTICES_WARN = 1000
MESH_FACES_PASS = 5000
MESH_FACES_WARN = 500
COLLISION_PASS_BYTES = 1024
VRAM_PASS_MIB = 15000
VRAM_CARD_MIB = 16384

REQUIRED_STAGES = (
    "colmap_mapper",
    "colmap_image_undistorter",
    "fastergs_train",
    "tsdf_mesh",
    "collision",
)
DVLT_REQUIRED_STAGES = (
    "dvlt_infer",
    "dvlt_build_input",
    "dvlt_refine",
    "colmap_image_undistorter",
    "fastergs_train",
    "tsdf_mesh",
    "collision",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class Check:
    name: str
    status: str
    detail: str


@dataclass
class Report:
    output_dir: str
    checks: list[Check] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if any(check.status == FAIL for check in self.checks):
            return FAIL
        if any(check.status == WARN for check in self.checks):
            return WARN
        return PASS

    def exit_code(self) -> int:
        return 1 if self.verdict == FAIL else 0


# ---------------------------------------------------------------------------
# Small parsers (pure, standard library only)
# ---------------------------------------------------------------------------


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


parse_ply_header = shared_parsers.parse_ply_header_lenient


def parse_glb_header(path: Path) -> dict | None:
    """Return {'version': int, 'length': int} for a binary glTF, or None."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(12)
    except OSError:
        return None
    if len(raw) < 12 or raw[:4] != b"glTF":
        return None
    version, length = struct.unpack("<II", raw[4:12])
    return {"version": version, "length": length}


def ply_expected_triangle_count(path: Path, header: dict) -> int | None:
    """Expected triangle count after fan triangulation, ASCII PLYs only.

    Phase 6's converter fan-triangulates non-triangle faces in place:
    a face with n vertices becomes n - 2 triangles, while vertices
    are never welded or reordered. For an ASCII PLY whose face lines
    can be read, return the expected triangle count; for any other
    file (binary body, unreadable, face lines not matching the
    header's face count) return None, meaning parity must be judged
    by direct equality. TSDF fusion produces triangle meshes,
    so this path exists for completeness, not for real pipeline runs.
    """
    if header.get("format") != "ascii":
        return None
    try:
        lines = path.read_text(encoding="ascii", errors="replace").splitlines()
    except OSError:
        return None
    header_end = None
    for idx, line in enumerate(lines):
        if line.strip() == "end_header":
            header_end = idx
            break
    if header_end is None:
        return None
    body_lines = [line for line in lines[header_end + 1 :] if line.strip()]
    vertex_count = header.get("vertex", 0)
    face_count = header.get("face", 0)
    # Real ASCII PLYs contain vertex_count lines followed by face_count lines;
    # structural test fixtures may omit the vertex lines and include only faces.
    if len(body_lines) == vertex_count + face_count:
        face_lines = body_lines[vertex_count:]
    elif len(body_lines) == face_count:
        face_lines = body_lines
    else:
        face_lines = body_lines
    expected = 0
    seen = 0
    for line in face_lines:
        parts = line.split()
        if not parts or not parts[0].isdigit():
            continue
        count = int(parts[0])
        if (
            count >= 3
            and len(parts) == count + 1
            and all(p.lstrip("-").isdigit() for p in parts)
        ):
            expected += count - 2
            seen += 1
    if seen != face_count:
        return None
    return expected


def parse_glb_mesh_counts(path: Path) -> dict | None:
    """Validate a GLB's structure and return its mesh counts.

    Returns {'vertices': int, 'faces': int, 'declared_length': int,
    'file_size': int} for a structurally valid binary glTF version 2
    file (magic, declared length equal to the file size, a JSON chunk
    first and a BIN chunk second), or None when the structure is
    invalid or no mesh primitive counts can be read. Counts come from
    the accessors named by the first mesh's first primitive: the
    POSITION accessor count is the vertex count, and the indices
    accessor count divided by 3 is the face count. The container
    parsing lives in shared_parsers.py, shared with
    orchestrator.py; only the header and JSON chunk are read.
    """
    try:
        file_size, declared_length, document, bin_header = \
            shared_parsers.glb_header_json(path)
    except (OSError, ValueError):
        return None
    if len(bin_header) < 8:
        return None
    bin_length, bin_type = struct.unpack("<I4s", bin_header)
    if bin_type != b"BIN\x00" or bin_length > file_size:
        return None
    try:
        vertices, faces = shared_parsers.glb_first_primitive_counts(
            document, path)
    except ValueError:
        return None
    return {
        "vertices": vertices,
        "faces": faces,
        "declared_length": declared_length,
        "file_size": file_size,
    }


def count_colmap_registered_images(images_txt: Path) -> int | None:
    """Count images in a COLMAP text model images.txt, or None.

    Format: comment lines start with '#'; each image takes two lines
    (the image line, then its points line, which may be empty). The
    counting itself lives in shared_parsers.py.
    """
    try:
        return shared_parsers.images_txt_entry_count(images_txt)
    except OSError:
        return None


def count_colmap_registered_images_bin(images_bin: Path) -> int | None:
    """Count images in a COLMAP binary model images.bin, or None.

    COLMAP's mapper writes binary models by default: images.bin opens
    with the registered image count as a little-endian unsigned
    64-bit integer, the same fact the orchestrator reads from its own
    work folder. (VALIDATION.md used to claim a standard-library
    script cannot read the binary model; it can, and this does.)
    The read itself lives in shared_parsers.py.
    """
    try:
        return shared_parsers.images_bin_count(images_bin)
    except (OSError, ValueError):
        return None


def find_number(data: object, names: tuple[str, ...]) -> float | None:
    """First numeric value whose key is in names, searching nested dicts."""
    if isinstance(data, dict):
        for key, value in data.items():
            if key in names and _is_number(value):
                return float(value)
        for value in data.values():
            found = find_number(value, names)
            if found is not None:
                return found
    return None


def summary_number(metadata: object, name: str) -> float | None:
    """A number from quality_checks.summary only, or None.

    find_number searches the whole metadata dict in key order, so a
    top-level key with the same name (mesh_vertex_count is both a
    top-level count and a Phase 4 summary key) shadows the summary
    value: a cross-check written against the summary silently reads
    the top level instead, and a divergence between the two records
    goes undetected. Cross-checks that mean the summary must look
    there explicitly, which is what this does. Booleans are not
    numbers here (isinstance(True, int) is True in Python).
    """
    if not isinstance(metadata, dict):
        return None
    quality = metadata.get("quality_checks")
    if not isinstance(quality, dict):
        return None
    summary = quality.get("summary")
    if not isinstance(summary, dict):
        return None
    value = summary.get(name)
    if _is_number(value):
        return float(value)
    return None


def get_vram_info(metadata: dict) -> tuple[float | None, str | None]:
    """Peak VRAM and an unavailable reason, from Phase 2's exact shape.

    Phase 2 (branch phase2-vram, commit 3e61d42) writes ONE top level
    key, "vram", whose value is an object with: stage, available,
    peak_mib (integer or null, mebibytes, largest nvidia-smi
    memory.used during fastergs_train), samples, nvidia_smi_bin,
    poll_interval_seconds, unavailable_reason (string or null).

    Semantics from Phase 2: available=false means monitoring did not
    run (no nvidia-smi, or a dry run). The pipeline still succeeds, so
    available=false by itself is NOT a failure: this function returns
    (None, reason) and the check warns. Only a reported peak is judged
    against the thresholds.

    Returns (peak_mib, None) when a peak was reported, (None, reason)
    when monitoring was unavailable, (None, None) when no VRAM data is
    present at all. Older recognised spellings (vram_peak_mb and
    friends) are still accepted as a fallback for pre Phase 2 files.
    """
    vram = metadata.get("vram")
    if isinstance(vram, dict):
        if vram.get("available") is False:
            reason = vram.get("unavailable_reason")
            return None, str(reason) if reason else "monitoring unavailable"
        peak = vram.get("peak_mib")
        if _is_number(peak):
            return float(peak), None
        return None, "vram object present but peak_mib is null"
    exact = find_number(metadata, ("vram_peak_mb", "peak_vram_mb", "vram_max_mb"))
    if exact is not None:
        return exact, None
    return None, None


def find_vram_peak_mb(metadata: dict) -> float | None:
    """Peak VRAM from get_vram_info (kept for callers).

    The Phase 2 value is MiB. A pre Phase 2 vram_peak_mb value, if one
    is ever read, is compared against the same MiB thresholds; the
    difference is under 5 percent and no such file exists yet.
    """
    peak, _reason = get_vram_info(metadata)
    return peak


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _default_work_dir(output_dir: Path) -> Path:
    name = output_dir.name or "output"
    return output_dir.parent / f"{name}-work"


def validate_run(
    output_dir: Path,
    work_dir: Path | None = None,
    *,
    auto_work_dir: bool = True,
) -> Report:
    output_dir = Path(output_dir)
    report = Report(output_dir=str(output_dir))
    checks = report.checks

    if work_dir is None and auto_work_dir:
        candidate = _default_work_dir(output_dir)
        if candidate.is_dir():
            work_dir = candidate
    if work_dir is not None:
        work_dir = Path(work_dir)

    # 1. Metadata present and real.
    metadata: dict = {}
    metadata_file = output_dir / "metadata.json"
    if not metadata_file.is_file():
        checks.append(Check("metadata", FAIL, "metadata.json missing"))
    else:
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError("metadata.json is not a JSON object")
        except (ValueError, OSError) as error:
            checks.append(Check("metadata", FAIL, f"metadata.json unreadable: {error}"))
            metadata = {}
        else:
            if metadata.get("dry_run") is True:
                checks.append(
                    Check("metadata", FAIL, "metadata.json is a dry run, not a real run")
                )
            else:
                checks.append(Check("metadata", PASS, "metadata.json present, real run"))

    durations = metadata.get("stage_durations_seconds")
    if not isinstance(durations, dict):
        durations = {}

    # 2. Frames extracted.
    frames: int | None = None
    if work_dir is not None and (work_dir / "scene" / "images").is_dir():
        frames = sum(
            1
            for entry in (work_dir / "scene" / "images").iterdir()
            if entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES
        )
    if frames is None:
        from_metadata = find_number(
            metadata,
            ("frames_extracted", "frame_count", "colmap_extracted_images"),
        )
        if from_metadata is not None:
            frames = int(from_metadata)
    if frames is None:
        checks.append(
            Check("frames_extracted", WARN, "cannot be verified (no work folder, no metadata field)")
        )
    elif frames >= FRAMES_PASS:
        checks.append(Check("frames_extracted", PASS, f"{frames} frames"))
    elif frames >= FRAMES_WARN:
        checks.append(Check("frames_extracted", WARN, f"{frames} frames (pass is {FRAMES_PASS}+)"))
    else:
        checks.append(Check("frames_extracted", FAIL, f"{frames} frames (fail is under {FRAMES_WARN})"))

    # 3. COLMAP registration rate.
    rate: float | None = None
    rate_detail = ""
    if work_dir is not None:
        sparse_root = work_dir / "scene" / "sparse"
        if sparse_root.is_dir():
            candidates = []
            primary = sparse_root / "0"
            if primary.is_dir():
                candidates.append(primary)
            for entry in sorted(sparse_root.iterdir(), key=lambda p: p.name):
                if (
                    entry.is_dir()
                    and not entry.name.startswith(".")
                    and entry != primary
                ):
                    candidates.append(entry)
            for sparse_model in candidates:
                registered = None
                images_bin = sparse_model / "images.bin"
                if images_bin.is_file():
                    registered = count_colmap_registered_images_bin(images_bin)
                if registered is None:
                    images_txt = sparse_model / "images.txt"
                    if images_txt.is_file():
                        registered = count_colmap_registered_images(images_txt)
                if registered is not None:
                    if frames:
                        rate = 100.0 * registered / frames
                        rate_detail = f"{registered} of {frames} images registered"
                    break
    if rate is None:
        # Phase 4's exact summary key is a fraction in [0, 1], not a
        # percent: quality_checks.summary.colmap_registered_fraction.
        fraction = summary_number(metadata, "colmap_registered_fraction")
        if fraction is None:
            fraction = find_number(metadata, ("colmap_registered_fraction",))
        if fraction is not None:
            rate = fraction * 100.0 if fraction <= 1.0 else fraction
            rate_detail = "rate from Phase 4 quality_checks summary"
    if rate is None:
        from_metadata = find_number(metadata, ("registration_rate",))
        registered_meta = summary_number(metadata, "colmap_registered_images")
        if registered_meta is None:
            registered_meta = find_number(
                metadata, ("registered_images", "colmap_registered_images")
            )
        if from_metadata is not None:
            rate = from_metadata
            rate_detail = f"rate from metadata: {rate:.1f} percent"
        elif registered_meta is not None and frames:
            rate = 100.0 * registered_meta / frames
            rate_detail = f"{int(registered_meta)} of {frames} images registered (metadata)"
    if rate is None:
        checks.append(
            Check("colmap_registration", WARN, "cannot be verified (no COLMAP model, no metadata field)")
        )
    elif rate >= REGISTRATION_PASS:
        checks.append(Check("colmap_registration", PASS, f"{rate:.1f} percent, {rate_detail}"))
    elif rate >= REGISTRATION_WARN:
        checks.append(Check("colmap_registration", WARN, f"{rate:.1f} percent, {rate_detail}"))
    else:
        checks.append(Check("colmap_registration", FAIL, f"{rate:.1f} percent, {rate_detail}"))

    # 4. Training completion.
    iterations = metadata.get("iterations")
    required_stages = (
        DVLT_REQUIRED_STAGES
        if metadata.get("pose_source") == "dvlt-refined"
        else REQUIRED_STAGES
    )
    missing_stages = [
        stage
        for stage in required_stages
        if not _is_number(durations.get(stage)) or durations[stage] <= 0
    ]
    if not _is_number(iterations):
        checks.append(Check("training_completion", FAIL, "metadata has no iteration count"))
    elif missing_stages:
        checks.append(
            Check(
                "training_completion",
                FAIL,
                f"stage timings missing or zero for: {', '.join(missing_stages)}",
            )
        )
    elif iterations >= ITERATIONS_PASS:
        checks.append(Check("training_completion", PASS, f"{int(iterations)} iterations, all stages timed"))
    elif iterations >= ITERATIONS_WARN:
        checks.append(
            Check("training_completion", WARN, f"{int(iterations)} iterations (pass is {ITERATIONS_PASS})")
        )
    else:
        checks.append(
            Check("training_completion", FAIL, f"{int(iterations)} iterations (fail is under {ITERATIONS_WARN})")
        )

    # 5. Run time.
    total_seconds = sum(value for value in durations.values() if _is_number(value))
    if total_seconds <= 0:
        checks.append(Check("run_time", FAIL, "no stage timings in metadata"))
    elif total_seconds <= RUNTIME_PASS_SECONDS:
        checks.append(Check("run_time", PASS, f"total stage time {total_seconds:.0f}s"))
    elif total_seconds <= RUNTIME_WARN_SECONDS:
        checks.append(Check("run_time", WARN, f"total stage time {total_seconds:.0f}s (pass is 4h or less)"))
    else:
        checks.append(Check("run_time", FAIL, f"total stage time {total_seconds:.0f}s (fail is over 8h)"))

    # 6. Splat sanity.
    splat_file = output_dir / "visuals" / "scene.ply"
    summary_gaussians = summary_number(metadata, "gaussian_count")
    top_gaussians = metadata.get("gaussian_count") if metadata else None
    if not _is_number(top_gaussians):
        top_gaussians = None
    if not splat_file.is_file():
        checks.append(Check("splat_sanity", FAIL, "visuals/scene.ply missing"))
    else:
        header = parse_ply_header(splat_file)
        if header is None:
            checks.append(Check("splat_sanity", FAIL, "visuals/scene.ply is not a valid PLY"))
        else:
            count = header["vertex"]
            splat_mismatch = (
                summary_gaussians is not None and int(summary_gaussians) != count
            ) or (top_gaussians is not None and int(top_gaussians) != count)
            if splat_mismatch:
                detail = (
                    f"{count} Gaussians in PLY header (counts disagree: "
                    f"Phase 4 summary says {summary_gaussians}, top level says "
                    f"{top_gaussians})"
                )
            else:
                detail = f"{count} Gaussians"
            if count >= GAUSSIANS_PASS:
                checks.append(
                    Check("splat_sanity", WARN if splat_mismatch else PASS, detail)
                )
            elif count >= GAUSSIANS_WARN:
                checks.append(Check("splat_sanity", WARN, f"{detail} (pass is {GAUSSIANS_PASS}+)"))
            else:
                checks.append(Check("splat_sanity", FAIL, f"{detail} (fail is under {GAUSSIANS_WARN})"))

    # 7. Mesh sanity (the retained PLY; since Phase 6 the GLB graded
    # in check 12 is the primary mesh and this PLY is its lossless
    # conversion source, kept as a supporting record).
    mesh_file = output_dir / "geometry" / "high_quality_mesh.ply"
    glb_file = output_dir / "geometry" / "high_quality_mesh.glb"
    if not mesh_file.is_file():
        if glb_file.is_file():
            checks.append(
                Check("mesh_sanity", WARN, "geometry/high_quality_mesh.ply missing; the Phase 6 GLB is present and graded in check 12")
            )
        else:
            checks.append(Check("mesh_sanity", FAIL, "geometry/high_quality_mesh.ply missing"))
    else:
        header = parse_ply_header(mesh_file)
        if header is None:
            checks.append(Check("mesh_sanity", FAIL, "high_quality_mesh.ply is not a valid PLY"))
        else:
            vertices, faces = header["vertex"], header["face"]
            detail = f"{vertices} vertices, {faces} faces"
            # Cross-check against Phase 4's exact summary keys
            # (quality_checks.summary.mesh_vertex_count and
            # mesh_face_count). Two records of the same file that
            # disagree are a warn, never a silent pass.
            summary_vertices = summary_number(metadata, "mesh_vertex_count")
            summary_faces = summary_number(metadata, "mesh_face_count")
            top_vertices = metadata.get("mesh_vertex_count") if metadata else None
            top_faces = metadata.get("mesh_face_count") if metadata else None
            if not _is_number(top_vertices):
                top_vertices = None
            if not _is_number(top_faces):
                top_faces = None
            mismatch = (
                (summary_vertices is not None and int(summary_vertices) != vertices)
                or (summary_faces is not None and int(summary_faces) != faces)
                or (top_vertices is not None and int(top_vertices) != vertices)
                or (top_faces is not None and int(top_faces) != faces)
            )
            if mismatch:
                detail += (
                    f" (counts disagree: Phase 4 summary says "
                    f"{summary_vertices} vertices, {summary_faces} faces; "
                    f"top level says {top_vertices} vertices, {top_faces} "
                    f"faces; the PLY header says {vertices} vertices, "
                    f"{faces} faces)"
                )
            # Cross-check against Phase 7's mesh_cleanup record
            # (branch phase7-cleanup, commit 086bfb3): on a run where
            # cleanup ran, vertices_after and faces_after are the
            # counts of the mesh file in the output folder. A skipped
            # record (dry run, counts null) grades nothing.
            # Phase 4's own cleanup cross-check verdict (commit
            # 86c743f): quality_checks.summary.mesh_cleanup_counts_match
            # is false exactly when Phase 4 found the mesh file counts
            # differing from the cleanup record. Absent on pre
            # 86c743f metadata, which changes nothing here.
            quality_for_cleanup = metadata.get("quality_checks") if metadata else None
            p4_cleanup_match = None
            if isinstance(quality_for_cleanup, dict) and isinstance(
                quality_for_cleanup.get("summary"), dict
            ):
                p4_cleanup_match = quality_for_cleanup["summary"].get(
                    "mesh_cleanup_counts_match"
                )
            if p4_cleanup_match is False:
                mismatch = True
                detail += " (Phase 4 mesh_cleanup_counts_match is false)"
            cleanup = metadata.get("mesh_cleanup") if metadata else None
            if isinstance(cleanup, dict) and cleanup.get("skipped") is not True:
                after_vertices = cleanup.get("vertices_after")
                after_faces = cleanup.get("faces_after")
                cleanup_mismatch = (
                    _is_number(after_vertices) and int(after_vertices) != vertices
                ) or (_is_number(after_faces) and int(after_faces) != faces)
                if cleanup_mismatch:
                    mismatch = True
                    detail += (
                        f" (Phase 7 mesh_cleanup says {after_vertices} vertices, "
                        f"{after_faces} faces after cleanup: mismatch)"
                    )
            if vertices >= MESH_VERTICES_PASS and faces >= MESH_FACES_PASS:
                checks.append(Check("mesh_sanity", WARN if mismatch else PASS, detail))
            elif vertices >= MESH_VERTICES_WARN and faces >= MESH_FACES_WARN:
                checks.append(Check("mesh_sanity", WARN, f"{detail} (pass is {MESH_VERTICES_PASS}+ vertices, {MESH_FACES_PASS}+ faces)"))
            else:
                checks.append(Check("mesh_sanity", FAIL, f"{detail} (fail is under {MESH_VERTICES_WARN} vertices or {MESH_FACES_WARN} faces)"))

    # 8. Collision mesh presence.
    collision_file = output_dir / "geometry" / "collision_mesh.glb"
    voxel_file = output_dir / "geometry" / "scene.voxel.json"
    voxel_ok = False
    if voxel_file.is_file():
        try:
            json.loads(voxel_file.read_text(encoding="utf-8"))
            voxel_ok = True
        except (ValueError, OSError):
            voxel_ok = False
    if not collision_file.is_file():
        checks.append(Check("collision_mesh", FAIL, "geometry/collision_mesh.glb missing"))
    else:
        glb = parse_glb_header(collision_file)
        size = collision_file.stat().st_size
        if glb is None or glb["version"] != 2:
            checks.append(Check("collision_mesh", FAIL, "collision_mesh.glb is not binary glTF version 2"))
        elif glb["length"] != size:
            checks.append(
                Check(
                    "collision_mesh",
                    FAIL,
                    f"collision_mesh.glb declared length {glb['length']} does not match file size {size}",
                )
            )
        elif size < COLLISION_PASS_BYTES:
            checks.append(Check("collision_mesh", WARN, f"collision_mesh.glb valid glTF but only {size} bytes"))
        elif not voxel_ok:
            checks.append(Check("collision_mesh", WARN, "collision_mesh.glb valid, scene.voxel.json missing or invalid"))
        else:
            checks.append(Check("collision_mesh", PASS, f"collision_mesh.glb valid glTF v2, {size} bytes, voxel JSON valid"))

    # 9. Segmentation (Phase 3 exact shape, branch phase3-vcar,
    # commits aa9f015 + 641f760, verified against its orchestrator.py).
    # VCAR has no automatic all object segmentation: every graded
    # object was configured by a prompt, so this check grades ONLY
    # the configured outputs, never whether all objects in the scene
    # were found. With --segment, metadata "segmentation" has
    # enabled=true, an outputs list, and a summary path; the folder
    # must hold object_<object_name>.ply per configured object plus
    # lerf_ovs_summary.csv. Without --segment, enabled=false and the
    # empty folder is by design, which passes as not applicable.
    segmentation_dir = output_dir / "segmentation"
    seg_meta = metadata.get("segmentation") if metadata else None
    if isinstance(seg_meta, dict) and "enabled" in seg_meta:
        if seg_meta.get("enabled") is False:
            checks.append(
                Check(
                    "segmentation",
                    PASS,
                    "segmentation not enabled for this run (enabled=false), empty folder is by design",
                )
            )
        else:
            objects = (
                sorted(segmentation_dir.glob("object_*.ply"))
                if segmentation_dir.is_dir()
                else []
            )
            summary_file = segmentation_dir / "lerf_ovs_summary.csv"
            missing_listed = []
            listed = seg_meta.get("outputs")
            resolved_output = output_dir.resolve()
            if isinstance(listed, list):
                for entry in listed:
                    raw_entry = str(entry)
                    if not raw_entry or "\x00" in raw_entry:
                        missing_listed.append(raw_entry)
                        continue
                    candidate = Path(raw_entry)
                    if not candidate.is_absolute():
                        resolved_cand = (output_dir / candidate).resolve()
                        if not resolved_cand.is_relative_to(resolved_output):
                            missing_listed.append(raw_entry)
                            continue
                        candidate = resolved_cand
                    else:
                        resolved_cand = candidate.resolve()
                        if resolved_cand.is_relative_to(resolved_output):
                            candidate = resolved_cand
                        elif candidate.name and candidate.name not in (".", ".."):
                            # An absolute path recorded on the machine
                            # that ran the pipeline: on any other machine
                            # (or a moved output folder) resolve it
                            # against this output folder's segmentation
                            # directory, where the file actually lives.
                            candidate = (
                                output_dir / "segmentation" / candidate.name
                            ).resolve()
                            if not candidate.is_relative_to(resolved_output):
                                missing_listed.append(raw_entry)
                                continue
                        else:
                            missing_listed.append(raw_entry)
                            continue
                    if not candidate.is_file():
                        missing_listed.append(raw_entry)
            # Cross-check against Phase 4's summary counts (commit
            # 8d568a1): segmentation_expected_objects and
            # segmentation_present_objects under quality_checks.summary.
            expected_objects = summary_number(metadata, "segmentation_expected_objects")
            if expected_objects is None:
                expected_objects = find_number(metadata, ("segmentation_expected_objects",))
            present_objects = summary_number(metadata, "segmentation_present_objects")
            if present_objects is None:
                present_objects = find_number(metadata, ("segmentation_present_objects",))
            count_conflict = None
            if (
                expected_objects is not None
                and present_objects is not None
                and present_objects < expected_objects
            ):
                count_conflict = (
                    f"Phase 4 summary: {int(present_objects)} of "
                    f"{int(expected_objects)} configured objects present"
                )
            elif present_objects is not None and int(present_objects) != len(objects):
                count_conflict = (
                    f"Phase 4 summary says {int(present_objects)} objects present, "
                    f"folder holds {len(objects)}"
                )
            if not segmentation_dir.is_dir():
                checks.append(Check("segmentation", FAIL, "segmentation/ folder missing on a --segment run"))
            elif not objects:
                checks.append(Check("segmentation", FAIL, "segmentation enabled but no object_*.ply in segmentation/"))
            elif missing_listed:
                checks.append(
                    Check("segmentation", FAIL, f"configured segmentation outputs missing: {', '.join(missing_listed)}")
                )
            elif count_conflict:
                checks.append(Check("segmentation", FAIL, count_conflict))
            elif not summary_file.is_file():
                checks.append(Check("segmentation", FAIL, "segmentation enabled but lerf_ovs_summary.csv missing"))
            else:
                checks.append(
                    Check("segmentation", PASS, f"{len(objects)} configured object PLY file(s), lerf_ovs_summary.csv present")
                )
    elif not segmentation_dir.is_dir():
        checks.append(Check("segmentation", FAIL, "segmentation/ folder missing"))
    else:
        objects = list(segmentation_dir.glob("*.ply"))
        if objects:
            checks.append(Check("segmentation", PASS, f"{len(objects)} per object PLY file(s)"))
        else:
            checks.append(Check("segmentation", WARN, "segmentation/ exists but is empty (expected before Phase 3)"))

    # 10. Peak VRAM (Phase 2 field, optional until Phase 2 lands).
    vram, vram_reason = get_vram_info(metadata) if metadata else (None, None)
    if vram is None and vram_reason is not None:
        checks.append(
            Check("vram_peak", WARN, f"VRAM monitoring unavailable, not a pipeline failure: {vram_reason}")
        )
    elif vram is None:
        checks.append(Check("vram_peak", WARN, "no peak VRAM in metadata yet (Phase 2 field)"))
    elif vram > VRAM_CARD_MIB:
        checks.append(Check("vram_peak", FAIL, f"peak VRAM {vram:.0f} MiB over the 16 GB card ({VRAM_CARD_MIB} MiB)"))
    elif vram > VRAM_PASS_MIB:
        checks.append(Check("vram_peak", WARN, f"peak VRAM {vram:.0f} MiB (pass is {VRAM_PASS_MIB} MiB or less)"))
    else:
        checks.append(Check("vram_peak", PASS, f"peak VRAM {vram:.0f} MiB (vram.peak_mib, fastergs_train)"))

    # 11. Phase 4 quality gate (exact layout, branch phase4-quality,
    # commits 30a6ad2 and 8d568a1, verified against its orchestrator.py).
    # quality_checks is the in pipeline minimum floor: the pipeline
    # writes it to metadata BEFORE raising on a failed check, so a
    # failed run still carries the record. Acceptance rule here: a
    # run Phase 4 itself failed cannot be accepted, whatever the
    # file based checks above say on their own.
    quality = metadata.get("quality_checks") if metadata else None
    if not isinstance(quality, dict):
        checks.append(
            Check("quality_checks_gate", WARN, "no quality_checks in metadata (pre Phase 4 run)")
        )
    elif quality.get("skipped") is True:
        checks.append(
            Check(
                "quality_checks_gate",
                WARN,
                f"quality checks skipped: {quality.get('reason')}",
            )
        )
    elif quality.get("passed") is True:
        entries = quality.get("checks")
        if isinstance(entries, list):
            # Per check "skipped" (Phase 4 commit 8d568a1): an entry
            # with passed null and skipped true, today only
            # segmentation_outputs when segmentation was not enabled,
            # is not applicable. It counts toward neither pass nor
            # fail and is never named as a failure.
            ran = [
                entry
                for entry in entries
                if not (isinstance(entry, dict) and entry.get("skipped") is True)
            ]
            skipped_count = len(entries) - len(ran)
            detail = f"Phase 4 quality_checks passed ({len(ran)} checks"
            if skipped_count:
                detail += f", {skipped_count} skipped as not applicable"
            detail += ")"
        else:
            detail = "Phase 4 quality_checks passed"
        checks.append(Check("quality_checks_gate", PASS, detail))
    elif quality.get("passed") is False:
        failed_names = []
        entries = quality.get("checks")
        if isinstance(entries, list):
            failed_names = [
                str(entry.get("name"))
                for entry in entries
                if isinstance(entry, dict) and entry.get("passed") is False
            ]
        detail = "Phase 4 quality_checks failed"
        if failed_names:
            detail += f": {', '.join(failed_names)}"
        if quality.get("reason"):
            detail += f" (reason: {quality.get('reason')})"
        checks.append(Check("quality_checks_gate", FAIL, detail))
    else:
        checks.append(
            Check("quality_checks_gate", WARN, "quality_checks present but passed is neither true, false, nor skipped")
        )

    # 12. Phase 6 primary mesh GLB (contract fixed by the Phase 6
    # chat, branch phase6-glb): geometry/high_quality_mesh.glb is
    # the primary faithful mesh, converted losslessly from the
    # retained PLY by the mesh_to_glb stage. outputs gains
    # high_quality_mesh_glb and high_quality_mesh_ply, and
    # outputs.high_quality_mesh points at the GLB. A run is Phase 6
    # indicated when its metadata carries the GLB output key or the
    # mesh_to_glb stage timing; on such a run a missing or invalid
    # GLB fails. A pre Phase 6 run without the GLB only warns.
    outputs_meta = metadata.get("outputs") if metadata else None
    durations_meta = metadata.get("stage_durations_seconds") if metadata else None
    phase6_indicated = (
        isinstance(outputs_meta, dict) and "high_quality_mesh_glb" in outputs_meta
    ) or (isinstance(durations_meta, dict) and "mesh_to_glb" in durations_meta)
    if not glb_file.is_file():
        if phase6_indicated:
            checks.append(
                Check("mesh_glb", FAIL, "geometry/high_quality_mesh.glb missing on a Phase 6 indicated run")
            )
        else:
            checks.append(
                Check("mesh_glb", WARN, "geometry/high_quality_mesh.glb missing (pre Phase 6 run)")
            )
    else:
        glb_counts = parse_glb_mesh_counts(glb_file)
        if glb_counts is None:
            checks.append(
                Check("mesh_glb", FAIL, "high_quality_mesh.glb is not a structurally valid binary glTF version 2 file")
            )
        else:
            g_vertices, g_faces = glb_counts["vertices"], glb_counts["faces"]
            detail = f"{g_vertices} vertices, {g_faces} faces (GLB accessors)"
            ply_header = parse_ply_header(mesh_file) if mesh_file.is_file() else None
            parity_bad = False
            if ply_header is not None:
                if ply_header["vertex"] != g_vertices:
                    # Vertices are never welded or reordered by the
                    # converter, so a vertex mismatch is always broken.
                    parity_bad = True
                elif ply_header["face"] != g_faces:
                    # Face counts may legitimately differ when the PLY
                    # holds non-triangle faces, fan-triangulated by
                    # the converter (Phase 6 decision, point 3).
                    expected = ply_expected_triangle_count(mesh_file, ply_header)
                    if expected is not None and expected == g_faces:
                        detail += " (PLY faces fan-triangulated, expected triangle count matches)"
                    else:
                        parity_bad = True
            if parity_bad:
                detail += (
                    f" (PLY says {ply_header['vertex']} vertices, "
                    f"{ply_header['face']} faces: conversion parity broken)"
                )
                checks.append(Check("mesh_glb", FAIL, detail))
            else:
                # Cross-check against Phase 4's GLB summary (commit
                # fa51db4): mesh_glb_vertex_count and
                # mesh_glb_triangle_count under quality_checks.summary,
                # plus their mesh_counts_match verdict. Two records of
                # the same file that disagree warn, never silently pass.
                p4_vertices = summary_number(metadata, "mesh_glb_vertex_count")
                if p4_vertices is None:
                    p4_vertices = find_number(metadata, ("mesh_glb_vertex_count",))
                p4_triangles = summary_number(metadata, "mesh_glb_triangle_count")
                if p4_triangles is None:
                    p4_triangles = find_number(metadata, ("mesh_glb_triangle_count",))
                records_disagree = (
                    (p4_vertices is not None and int(p4_vertices) != g_vertices)
                    or (p4_triangles is not None and int(p4_triangles) != g_faces)
                )
                quality_obj = metadata.get("quality_checks") if metadata else None
                p4_match = None
                if isinstance(quality_obj, dict) and isinstance(quality_obj.get("summary"), dict):
                    p4_match = quality_obj["summary"].get("mesh_counts_match")
                if p4_match is False:
                    records_disagree = True
                    detail += " (Phase 4 mesh_counts_match is false)"
                elif records_disagree:
                    detail += (
                        f" (Phase 4 summary says {p4_vertices} vertices, "
                        f"{p4_triangles} triangles: mismatch)"
                    )
                if g_vertices >= MESH_VERTICES_PASS and g_faces >= MESH_FACES_PASS:
                    checks.append(Check("mesh_glb", WARN if records_disagree else PASS, detail))
                elif g_vertices >= MESH_VERTICES_WARN and g_faces >= MESH_FACES_WARN:
                    checks.append(Check("mesh_glb", WARN, f"{detail} (pass is {MESH_VERTICES_PASS}+ vertices, {MESH_FACES_PASS}+ faces)"))
                else:
                    checks.append(Check("mesh_glb", FAIL, f"{detail} (fail is under {MESH_VERTICES_WARN} vertices or {MESH_FACES_WARN} faces)"))

    return report


# ---------------------------------------------------------------------------
# Reporting and command line
# ---------------------------------------------------------------------------


def format_report(report: Report) -> str:
    lines = [
        "splat2world validation verdict",
        f"output folder: {report.output_dir}",
        "-" * 72,
    ]
    for check in report.checks:
        lines.append(f"[{check.status}] {check.name}: {check.detail}")
    counts = {
        status: sum(1 for check in report.checks if check.status == status)
        for status in (PASS, WARN, FAIL)
    }
    lines.append("-" * 72)
    lines.append(
        f"overall: {report.verdict} "
        f"({counts[PASS]} pass, {counts[WARN]} warn, {counts[FAIL]} fail)"
    )
    lines.append("Criteria: VALIDATION.md. Human visual checks are still required.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="validate",
        description="splat2world Phase 5: validate a finished run against VALIDATION.md.",
    )
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="print the verdict as JSON")
    args = parser.parse_args(argv)

    if not args.output_dir.is_dir():
        print(f"error: output folder not found: {args.output_dir}", file=sys.stderr)
        return 2

    report = validate_run(args.output_dir, work_dir=args.work_dir)
    if args.json:
        payload = {
            "output_dir": report.output_dir,
            "verdict": report.verdict,
            "checks": [
                {"name": check.name, "status": check.status, "detail": check.detail}
                for check in report.checks
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_report(report))
    return report.exit_code()


if __name__ == "__main__":
    raise SystemExit(main())

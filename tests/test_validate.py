"""Unit tests for the splat2world Phase 5 validation harness.

Standard library ``unittest`` only. Fixture folders built here are
structural only: PLY and GLB headers and a metadata file, with padded
bodies and no scene imagery. They prove the checker applies
VALIDATION.md correctly. They are not pipeline validation evidence;
acceptance evidence must come from a real capture or a known published
dataset (see VALIDATION.md).

Run from the repo root with:  python -m unittest discover -s tests
"""

import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from validate import (  # noqa: E402
    FAIL,
    PASS,
    WARN,
    count_colmap_registered_images,
    main,
    parse_glb_header,
    parse_ply_header,
    validate_run,
)


def write_ply(path: Path, vertices: int, faces: int = 0, total_bytes: int = 2048) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {vertices}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"element face {faces}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    body = b"\x00" * max(0, total_bytes - len(header))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + body)


def write_glb(path: Path, total_bytes: int = 4096, version: int = 2) -> None:
    header = b"glTF" + struct.pack("<II", version, total_bytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"\x00" * (total_bytes - len(header)))


def write_mesh_glb(path: Path, vertex_count: int, face_count: int) -> None:
    """A minimal structurally valid mesh GLB (Phase 6 contract shape).

    Accessor counts declare the mesh size; the BIN chunk is a stub.
    Structural only, like the PLY fixtures: not scene data.
    """
    document = {
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [{"count": vertex_count}, {"count": face_count * 3}],
    }
    json_chunk = json.dumps(document).encode("utf-8")
    json_chunk += b" " * (-len(json_chunk) % 4)
    bin_chunk = b"\x00" * 4
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    data = b"".join(
        [
            b"glTF",
            struct.pack("<II", 2, total),
            struct.pack("<I", len(json_chunk)),
            b"JSON",
            json_chunk,
            struct.pack("<I", len(bin_chunk)),
            b"BIN\x00",
            bin_chunk,
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def good_metadata(**overrides) -> dict:
    metadata = {
        "input": "capture.mp4",
        "dry_run": False,
        "iterations": 30000,
        "resolution": 2,
        "seed_pos": "0,1.6,0",
        "voxel_size": 0.05,
        "collision_mesh": "smooth",
        "matcher": "sequential",
        "stage_durations_seconds": {
            "frame_extract": 10.0,
            "colmap_feature_extractor": 60.0,
            "colmap_sequential_matcher": 60.0,
            "colmap_mapper": 120.0,
            "colmap_image_undistorter": 45.0,
            "fastergs_train": 3600.0,
            "tsdf_mesh": 300.0,
            "collision": 60.0,
        },
        "outputs": {
            "high_quality_mesh": "geometry/high_quality_mesh.glb",
            "high_quality_mesh_glb": "geometry/high_quality_mesh.glb",
            "high_quality_mesh_ply": "geometry/high_quality_mesh.ply",
        },
        "output_dir": "output",
        # Phase 7's exact shape (phase7-cleanup, commit 086bfb3):
        # cleanup ran, after counts equal the fixture mesh counts.
        "mesh_cleanup": {
            "enabled": True,
            "skipped": False,
            "reason": None,
            "vertices_before": 52000,
            "faces_before": 93000,
            "vertices_after": 50000,
            "faces_after": 90000,
            "outlier_vertices_removed": 1500,
            "outlier_faces_removed": 2500,
            "small_component_vertices_removed": 500,
            "small_component_faces_removed": 500,
            "components_before": 12,
            "components_after": 3,
            "components_dropped_outlier": 4,
            "components_dropped_small": 5,
            "thresholds": {
                "outlier_sigma": 5.0,
                "min_component_vertices": 10,
                "min_component_fraction": 0.01,
            },
        },
        # Phase 3's exact shape (phase3-vcar, commit 641f760): a
        # --segment run with one configured object.
        "segmentation": {
            "enabled": True,
            "config": "prompts.csv",
            "data_root": "data",
            "api_url": "http://localhost:8000",
            "outputs": [],
            "summary": "segmentation/lerf_ovs_summary.csv",
        },
        # Phase 4's exact layout (phase4-quality, commit 30a6ad2),
        # matching the fixture files built by build_run below.
        "quality_checks": {
            "passed": True,
            "skipped": False,
            "reason": None,
            "thresholds": {
                "quality_min_registered_fraction": 0.5,
                "quality_min_mesh_vertices": 1000,
                "quality_min_mesh_faces": 1000,
                "quality_min_gaussians": 10000,
                "quality_min_collision_mesh_bytes": 1024,
                "quality_min_segment_gaussians": 1,
            },
            "checks": [
                {"name": "colmap_registered_fraction", "passed": True, "skipped": False,
                 "measured": 0.95, "thresholds": {}, "detail": "ok"},
                {"name": "high_quality_mesh_ply", "passed": True, "skipped": False,
                 "measured": {}, "thresholds": {}, "detail": "ok"},
                {"name": "high_quality_mesh_glb", "passed": True, "skipped": False,
                 "measured": {}, "thresholds": {}, "detail": "ok"},
                {"name": "splat_gaussian_count", "passed": True, "skipped": False,
                 "measured": 120000, "thresholds": {}, "detail": "ok"},
                {"name": "collision_mesh_glb", "passed": True, "skipped": False,
                 "measured": 4096, "thresholds": {}, "detail": "ok"},
                {"name": "segmentation_outputs", "passed": True, "skipped": False,
                 "measured": {}, "thresholds": {}, "detail": "ok"},
            ],
            "summary": {
                "colmap_extracted_images": 60,
                "colmap_registered_images": 57,
                "colmap_registered_fraction": 0.95,
                "mesh_vertex_count": 50000,
                "mesh_face_count": 90000,
                "mesh_size_bytes": 2048,
                "gaussian_count": 120000,
                "splat_size_bytes": 2048,
                "collision_mesh_size_bytes": 4096,
                "segmentation_enabled": True,
                "segmentation_expected_objects": 1,
                "segmentation_present_objects": 1,
                "mesh_glb_vertex_count": 50000,
                "mesh_glb_triangle_count": 90000,
                "mesh_glb_size_bytes": 2048,
                "mesh_counts_match": True,
                "mesh_cleanup_counts_match": True,
            },
        },
    }
    metadata.update(overrides)
    return metadata


def build_run(root: Path, metadata=None, with_work: bool = True) -> tuple[Path, Path]:
    """A passing fixture run under root. Returns (output_dir, work_dir)."""
    output_dir = root / "output"
    work_dir = root / "output-work"
    (output_dir / "geometry").mkdir(parents=True)
    (output_dir / "visuals").mkdir(parents=True)
    (output_dir / "segmentation").mkdir(parents=True)
    (output_dir / "segmentation" / "object_1.ply").write_bytes(b"ply\nend_header\n")
    (output_dir / "segmentation" / "lerf_ovs_summary.csv").write_text(
        "scene,object,mIoU,mAcc\nscene,1,0.5,0.6\n"
    )
    write_ply(output_dir / "visuals" / "scene.ply", vertices=120000)
    write_ply(output_dir / "geometry" / "high_quality_mesh.ply", vertices=50000, faces=90000)
    write_mesh_glb(output_dir / "geometry" / "high_quality_mesh.glb", 50000, 90000)
    write_glb(output_dir / "geometry" / "collision_mesh.glb")
    (output_dir / "geometry" / "scene.voxel.json").write_text('{"voxels": []}')
    (output_dir / "metadata.json").write_text(json.dumps(metadata or good_metadata()))
    if with_work:
        images = work_dir / "scene" / "images"
        images.mkdir(parents=True)
        for index in range(60):
            (images / f"frame_{index:06d}.jpg").write_bytes(b"\xff\xd8\xff")
        sparse = work_dir / "scene" / "sparse" / "0"
        sparse.mkdir(parents=True)
        lines = ["# COLMAP text model fixture"]
        for index in range(57):  # 57 of 60 registered = 95 percent
            lines.append(f"{index + 1} 1 0 0 0 0 0 0 1 frame_{index:06d}.jpg")
            lines.append("")
        (sparse / "images.txt").write_text("\n".join(lines))
    return output_dir, work_dir


def check_status(report, name: str) -> str:
    for check in report.checks:
        if check.name == name:
            return check.status
    raise AssertionError(f"no check named {name}")


class ParserTests(unittest.TestCase):
    def test_parse_ply_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.ply"
            write_ply(path, vertices=1234, faces=567)
            header = parse_ply_header(path)
            self.assertEqual(header["vertex"], 1234)
            self.assertEqual(header["face"], 567)
            self.assertEqual(header["format"], "binary_little_endian")

    def test_parse_ply_header_rejects_non_ply(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.ply"
            path.write_bytes(b"not a ply file at all")
            self.assertIsNone(parse_ply_header(path))

    def test_parse_glb_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.glb"
            write_glb(path, total_bytes=2048)
            header = parse_glb_header(path)
            self.assertEqual(header["version"], 2)
            self.assertEqual(header["length"], 2048)

    def test_count_colmap_registered_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.txt"
            path.write_text("# comment\n1 1 0 0 0 0 0 0 1 a.jpg\n\n2 1 0 0 0 0 0 0 1 b.jpg\n0.1 0.2 3\n")
            self.assertEqual(count_colmap_registered_images(path), 2)


class PassingFixtureTests(unittest.TestCase):
    def test_passing_fixture_has_no_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertNotEqual(report.verdict, FAIL)
            self.assertEqual(report.exit_code(), 0)
            self.assertEqual(check_status(report, "metadata"), PASS)
            self.assertEqual(check_status(report, "frames_extracted"), PASS)
            self.assertEqual(check_status(report, "colmap_registration"), PASS)
            self.assertEqual(check_status(report, "training_completion"), PASS)
            self.assertEqual(check_status(report, "splat_sanity"), PASS)
            self.assertEqual(check_status(report, "mesh_sanity"), PASS)
            self.assertEqual(check_status(report, "collision_mesh"), PASS)
            self.assertEqual(check_status(report, "segmentation"), PASS)
            # No Phase 2 VRAM field in a Phase 1 style metadata: warn only.
            self.assertEqual(check_status(report, "vram_peak"), WARN)
            self.assertEqual(report.verdict, WARN)

    def test_full_pass_with_vram_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(vram_peak_mb=12000)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(report.verdict, PASS)
            self.assertEqual(report.exit_code(), 0)

    def test_segmentation_disabled_passes_as_not_applicable(self):
        """No --segment: enabled=false, empty folder is by design."""
        seg = {
            "enabled": False,
            "config": None,
            "data_root": None,
            "api_url": "http://localhost:8000",
            "outputs": [],
            "summary": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(segmentation=seg)
            )
            for entry in (output_dir / "segmentation").iterdir():
                entry.unlink()
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "segmentation"), PASS)
            self.assertNotEqual(report.verdict, FAIL)

    def test_segmentation_legacy_metadata_empty_folder_warns(self):
        """Pre Phase 3 metadata (no segmentation key): empty warns."""
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(segmentation=None)
            )
            for entry in (output_dir / "segmentation").iterdir():
                entry.unlink()
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "segmentation"), WARN)

    def test_full_pass_with_phase2_vram_object(self):
        """Phase 2's exact shape: top level vram object, peak_mib."""
        vram = {
            "stage": "fastergs_train",
            "available": True,
            "peak_mib": 12000,
            "samples": 3600,
            "nvidia_smi_bin": "nvidia-smi",
            "poll_interval_seconds": 1.0,
            "unavailable_reason": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(vram=vram)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "vram_peak"), PASS)
            self.assertEqual(report.verdict, PASS)

    def test_phase2_vram_unavailable_warns_not_fails(self):
        """available=false is monitoring unavailable, not a pipeline fail."""
        vram = {
            "stage": "fastergs_train",
            "available": False,
            "peak_mib": None,
            "samples": 0,
            "nvidia_smi_bin": "nvidia-smi",
            "poll_interval_seconds": 1.0,
            "unavailable_reason": "dry_run: monitoring not run",
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(vram=vram)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "vram_peak"), WARN)
            self.assertNotEqual(report.verdict, FAIL)

    def test_no_work_folder_warns_on_frames_and_registration(self):
        """No work folder and no Phase 4 summary: both warn, not fail."""
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, _work = build_run(
                Path(tmp),
                metadata=good_metadata(quality_checks=None),
                with_work=False,
            )
            report = validate_run(output_dir, work_dir=Path(tmp) / "nope")
            self.assertEqual(check_status(report, "frames_extracted"), WARN)
            self.assertEqual(check_status(report, "colmap_registration"), WARN)
            self.assertEqual(check_status(report, "quality_checks_gate"), WARN)
            self.assertNotEqual(report.verdict, FAIL)

    def test_phase4_summary_supplies_frames_and_registration(self):
        """With a Phase 4 summary, no work folder is needed for 2 and 3."""
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, _work = build_run(Path(tmp), with_work=False)
            report = validate_run(output_dir, work_dir=Path(tmp) / "nope")
            self.assertEqual(check_status(report, "frames_extracted"), PASS)
            self.assertEqual(check_status(report, "colmap_registration"), PASS)
            self.assertEqual(check_status(report, "quality_checks_gate"), PASS)

    def test_phase4_gate_failure_fails_verdict(self):
        """A run Phase 4 itself failed cannot be accepted."""
        quality = good_metadata()["quality_checks"]
        quality = dict(quality, passed=False)
        quality["checks"] = [
            dict(entry, passed=False) if entry["name"] == "splat_gaussian_count" else entry
            for entry in quality["checks"]
        ]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(quality_checks=quality)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "quality_checks_gate"), FAIL)
            gate = [c for c in report.checks if c.name == "quality_checks_gate"][0]
            self.assertIn("splat_gaussian_count", gate.detail)
            self.assertEqual(report.verdict, FAIL)
            self.assertEqual(report.exit_code(), 1)

    def test_gate_counts_skipped_check_as_not_applicable(self):
        """segmentation_outputs skipped (passed null) never fails the gate."""
        quality = good_metadata()["quality_checks"]
        checks = [
            dict(entry, passed=None, skipped=True)
            if entry["name"] == "segmentation_outputs" else entry
            for entry in quality["checks"]
        ]
        quality = dict(quality, checks=checks)
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(quality_checks=quality)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "quality_checks_gate"), PASS)
            gate = [c for c in report.checks if c.name == "quality_checks_gate"][0]
            self.assertIn("1 skipped", gate.detail)

    def test_mesh_cleanup_after_counts_mismatch_warns(self):
        cleanup = dict(good_metadata()["mesh_cleanup"], vertices_after=49000)
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(mesh_cleanup=cleanup)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_sanity"), WARN)
            self.assertNotEqual(report.verdict, FAIL)

    def test_phase4_cleanup_match_false_warns_mesh(self):
        quality = good_metadata()["quality_checks"]
        summary = dict(quality["summary"], mesh_cleanup_counts_match=False)
        quality = dict(quality, summary=summary)
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(quality_checks=quality)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_sanity"), WARN)

    def test_mesh_cleanup_skipped_record_grades_nothing(self):
        cleanup = dict(
            good_metadata()["mesh_cleanup"],
            skipped=True,
            reason="dry_run: cleanup not run",
            vertices_after=None,
            faces_after=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(mesh_cleanup=cleanup)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_sanity"), PASS)

    def test_mesh_glb_passes_with_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_glb"), PASS)

    def test_mesh_glb_phase4_summary_disagreement_warns(self):
        quality = good_metadata()["quality_checks"]
        summary = dict(quality["summary"], mesh_counts_match=False)
        quality = dict(quality, summary=summary)
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(quality_checks=quality)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_glb"), WARN)
            self.assertNotEqual(report.verdict, FAIL)

    def test_mesh_glb_fan_triangulated_faces_pass_parity(self):
        """Non-triangle PLY faces: GLB triangles = sum(face size - 2)."""
        quality = good_metadata()["quality_checks"]
        summary = dict(quality["summary"], mesh_glb_triangle_count=60000)
        quality = dict(quality, summary=summary)
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(quality_checks=quality)
            )
            header = (
                "ply\nformat ascii 1.0\n"
                "element vertex 50000\n"
                "property float x\nproperty float y\nproperty float z\n"
                "element face 30000\n"
                "property list uchar int vertex_indices\n"
                "end_header\n"
            )
            body = "4 0 1 2 3\n" * 30000
            (output_dir / "geometry" / "high_quality_mesh.ply").write_text(header + body)
            write_mesh_glb(output_dir / "geometry" / "high_quality_mesh.glb", 50000, 60000)
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_glb"), PASS)
            glb_check = [c for c in report.checks if c.name == "mesh_glb"][0]
            self.assertIn("fan-triangulated", glb_check.detail)

    def test_mesh_glb_parity_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            write_mesh_glb(output_dir / "geometry" / "high_quality_mesh.glb", 40000, 90000)
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_glb"), FAIL)

    def test_mesh_glb_missing_on_phase6_run_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            (output_dir / "geometry" / "high_quality_mesh.glb").unlink()
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_glb"), FAIL)

    def test_mesh_glb_missing_pre_phase6_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(outputs={})
            )
            (output_dir / "geometry" / "high_quality_mesh.glb").unlink()
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_glb"), WARN)
            self.assertNotEqual(report.verdict, FAIL)

    def test_gate_fail_names_only_passed_false_entries(self):
        """A skipped entry (passed null) is never named as failed.

        The exact Phase 4 scenario: a non segmented run that failed
        another check must not list segmentation_outputs as failed.
        """
        quality = good_metadata()["quality_checks"]
        checks = []
        for entry in quality["checks"]:
            if entry["name"] == "splat_gaussian_count":
                checks.append(dict(entry, passed=False))
            elif entry["name"] == "segmentation_outputs":
                checks.append(dict(entry, passed=None, skipped=True))
            else:
                checks.append(entry)
        quality = dict(quality, passed=False, checks=checks)
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(quality_checks=quality)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            gate = [c for c in report.checks if c.name == "quality_checks_gate"][0]
            self.assertEqual(gate.status, FAIL)
            self.assertIn("splat_gaussian_count", gate.detail)
            self.assertNotIn("segmentation_outputs", gate.detail)
            self.assertEqual(report.verdict, FAIL)

    def test_segmentation_phase4_count_conflict_fails(self):
        """Phase 4 summary present < expected fails check 9."""
        quality = good_metadata()["quality_checks"]
        summary = dict(
            quality["summary"],
            segmentation_expected_objects=2,
            segmentation_present_objects=1,
        )
        quality = dict(quality, summary=summary)
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(quality_checks=quality)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "segmentation"), FAIL)

    def test_segmentation_enabled_but_summary_missing_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            (output_dir / "segmentation" / "lerf_ovs_summary.csv").unlink()
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "segmentation"), FAIL)

    def test_segmentation_enabled_but_listed_output_missing_fails(self):
        seg = dict(
            good_metadata()["segmentation"],
            outputs=["segmentation/object_ghost.ply"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(segmentation=seg)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "segmentation"), FAIL)

    def test_phase4_mesh_summary_mismatch_warns(self):
        """Summary mesh counts that disagree with the PLY header warn."""
        quality = good_metadata()["quality_checks"]
        summary = dict(quality["summary"], mesh_vertex_count=999)
        quality = dict(quality, summary=summary)
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(quality_checks=quality)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_sanity"), WARN)
            self.assertNotEqual(report.verdict, FAIL)

    def test_phase4_skipped_warns(self):
        quality = {
            "passed": None,
            "skipped": True,
            "reason": "dry run",
            "thresholds": {},
            "checks": [],
            "summary": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(quality_checks=quality)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "quality_checks_gate"), WARN)
            self.assertNotEqual(report.verdict, FAIL)


class FailingFixtureTests(unittest.TestCase):
    def test_failing_fixture(self):
        """Missing collision mesh, tiny splat and mesh, dry run metadata."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_dir = root / "output"
            (output_dir / "geometry").mkdir(parents=True)
            (output_dir / "visuals").mkdir(parents=True)
            (output_dir / "segmentation").mkdir(parents=True)
            write_ply(output_dir / "visuals" / "scene.ply", vertices=100)
            write_ply(output_dir / "geometry" / "high_quality_mesh.ply", vertices=10, faces=5)
            (output_dir / "metadata.json").write_text(
                json.dumps(good_metadata(dry_run=True))
            )
            report = validate_run(output_dir, work_dir=root / "no-work")
            self.assertEqual(report.verdict, FAIL)
            self.assertEqual(report.exit_code(), 1)
            self.assertEqual(check_status(report, "metadata"), FAIL)
            self.assertEqual(check_status(report, "splat_sanity"), FAIL)
            self.assertEqual(check_status(report, "mesh_sanity"), FAIL)
            self.assertEqual(check_status(report, "collision_mesh"), FAIL)

    def test_missing_metadata_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "output"
            output_dir.mkdir()
            report = validate_run(output_dir)
            self.assertEqual(check_status(report, "metadata"), FAIL)
            self.assertEqual(report.verdict, FAIL)

    def test_missing_stage_timing_fails_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            durations = good_metadata()["stage_durations_seconds"]
            del durations["fastergs_train"]
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(stage_durations_seconds=durations)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "training_completion"), FAIL)

    def test_low_registration_rate_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            sparse = work_dir / "scene" / "sparse" / "0" / "images.txt"
            lines = ["# fixture"]
            for index in range(30):  # 30 of 60 = 50 percent
                lines.append(f"{index + 1} 1 0 0 0 0 0 0 1 frame_{index:06d}.jpg")
                lines.append("")
            sparse.write_text("\n".join(lines))
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "colmap_registration"), FAIL)

    def test_vram_over_card_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(vram_peak_mb=20000)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "vram_peak"), FAIL)
            self.assertEqual(report.verdict, FAIL)

    def test_phase2_vram_peak_over_card_fails(self):
        vram = {
            "stage": "fastergs_train",
            "available": True,
            "peak_mib": 20000,
            "samples": 10,
            "nvidia_smi_bin": "nvidia-smi",
            "poll_interval_seconds": 1.0,
            "unavailable_reason": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(vram=vram)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "vram_peak"), FAIL)
            self.assertEqual(report.verdict, FAIL)

    def test_bad_glb_header_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            write_glb(output_dir / "geometry" / "collision_mesh.glb", version=1)
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "collision_mesh"), FAIL)


class CliTests(unittest.TestCase):
    def test_main_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main([str(output_dir), "--work-dir", str(work_dir)]), 0
                )
            (output_dir / "geometry" / "collision_mesh.glb").unlink()
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main([str(output_dir), "--work-dir", str(work_dir)]), 1
                )

    def test_main_missing_folder_is_code_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(main([str(Path(tmp) / "nope")]), 2)

    def test_main_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = main([str(output_dir), "--work-dir", str(work_dir), "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(buffer.getvalue())
            self.assertIn(payload["verdict"], (PASS, WARN))
            self.assertTrue(payload["checks"])




class ReviewRemediationP2Tests(unittest.TestCase):
    """Regression tests for the 2026-11-30 code review, Priority 2."""

    def test_images_bin_count_reads_first_u64(self):
        import validate as v
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.bin"
            path.write_bytes(struct.pack("<Q", 57) + b"\x00" * 100)
            self.assertEqual(v.count_colmap_registered_images_bin(path), 57)
            path.write_bytes(b"\x01\x02")
            self.assertIsNone(v.count_colmap_registered_images_bin(path))
            self.assertIsNone(
                v.count_colmap_registered_images_bin(Path(tmp) / "nope.bin"))

    def test_registration_rate_from_images_bin_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp))
            sparse = work_dir / "scene" / "sparse" / "0"
            (sparse / "images.txt").unlink()
            (sparse / "images.bin").write_bytes(struct.pack("<Q", 57))
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "colmap_registration"), PASS)

    def test_find_number_rejects_bool(self):
        import validate as v
        self.assertIsNone(v.find_number({"mesh_vertex_count": True},
                                        ("mesh_vertex_count",)))
        self.assertEqual(
            v.find_number({"mesh_vertex_count": 50000},
                          ("mesh_vertex_count",)), 50000.0)

    def test_summary_number_reads_only_the_summary(self):
        import validate as v
        metadata = {
            "mesh_vertex_count": 111,
            "quality_checks": {"summary": {"mesh_vertex_count": 50000}},
        }
        self.assertEqual(v.summary_number(metadata, "mesh_vertex_count"),
                         50000.0)
        self.assertIsNone(v.summary_number({}, "mesh_vertex_count"))
        self.assertIsNone(v.summary_number(
            {"quality_checks": {"summary": {"mesh_vertex_count": True}}},
            "mesh_vertex_count"))

    def test_top_level_mesh_count_divergence_warns(self):
        # Summary agrees with the PLY (50000) but the top-level count
        # says 111: the two records disagree and that must warn, where
        # the old find_number shadowing read only one of them.
        metadata = good_metadata()
        metadata["mesh_vertex_count"] = 111
        metadata["mesh_face_count"] = 90000
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp), metadata=metadata)
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "mesh_sanity"), WARN)

    def test_required_stages_include_image_undistorter(self):
        import validate as v
        self.assertIn("colmap_image_undistorter", v.REQUIRED_STAGES)
        metadata = good_metadata()
        del metadata["stage_durations_seconds"]["colmap_image_undistorter"]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp), metadata=metadata)
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(
                check_status(report, "training_completion"), FAIL)

    def test_segmentation_absolute_output_resolved_portably(self):
        metadata = good_metadata()
        metadata["segmentation"] = dict(
            metadata["segmentation"],
            outputs=["/old/machine/output/segmentation/object_1.ply"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp), metadata=metadata)
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "segmentation"), PASS)

    def test_dvlt_refined_run_does_not_require_colmap_mapper(self):
        # Finding 5: the default pose_source is dvlt-refined, which
        # never runs colmap_mapper; check 4 must grade the DVLT stage
        # set for such a run instead of failing it unconditionally.
        metadata = good_metadata()
        metadata["pose_source"] = "dvlt-refined"
        metadata["stage_durations_seconds"] = {
            "frame_extract": 10.0,
            "dvlt_infer": 60.0,
            "dvlt_build_input": 5.0,
            "dvlt_refine": 240.0,
            "colmap_image_undistorter": 45.0,
            "fastergs_train": 3600.0,
            "tsdf_mesh": 300.0,
            "collision": 60.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp), metadata=metadata)
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(
                check_status(report, "training_completion"), PASS)

    def test_dvlt_refined_run_missing_dvlt_stage_fails(self):
        metadata = good_metadata()
        metadata["pose_source"] = "dvlt-refined"
        metadata["stage_durations_seconds"] = {
            "dvlt_infer": 60.0,
            "colmap_image_undistorter": 45.0,
            "fastergs_train": 3600.0,
            "tsdf_mesh": 300.0,
            "collision": 60.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(Path(tmp), metadata=metadata)
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(
                check_status(report, "training_completion"), FAIL)

    def test_parse_ply_header_with_end_header_in_comment(self):
        # A comment line mentioning end_header must not truncate
        # header parsing (shared_parsers.ply_header_info).
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.ply"
            header = (
                "ply\n"
                "format binary_little_endian 1.0\n"
                "comment the end_header line ends the header\n"
                "element vertex 42\n"
                "property float x\n"
                "element face 7\n"
                "property list uchar int vertex_indices\n"
                "end_header\n"
            ).encode("ascii")
            path.write_bytes(header + b"\x00" * 64)
            parsed = parse_ply_header(path)
            self.assertEqual(parsed["vertex"], 42)
            self.assertEqual(parsed["face"], 7)


class AuditRound2Tests(unittest.TestCase):
    """Confinement and finite-number checks (audit round 2, finding 3)."""

    def test_segmentation_outputs_absolute_out_of_root_fails(self):
        """An absolute segmentation output outside the run folder that
        happens to exist on this machine must not produce a pass: the
        recorded file is not in this run."""
        seg = dict(good_metadata()["segmentation"])
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "elsewhere.ply"
            outside.write_bytes(b"ply\nend_header\n")
            seg["outputs"] = [str(outside)]
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(segmentation=seg)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "segmentation"), FAIL)

    def test_segmentation_outputs_relative_escape_fails(self):
        """A ../ relative output resolves outside the run folder and
        counts as missing even when the file exists there."""
        seg = dict(good_metadata()["segmentation"])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "escaped.ply").write_bytes(b"ply\nend_header\n")
            seg["outputs"] = ["../escaped.ply"]
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(segmentation=seg)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertEqual(check_status(report, "segmentation"), FAIL)

    def test_vram_peak_nan_does_not_pass(self):
        """NaN is not a number: a NaN peak must not satisfy vram_peak
        (NaN comparisons are all False, so it slipped through)."""
        vram = {
            "stage": "fastergs_train",
            "available": True,
            "peak_mib": float("nan"),
            "samples": 3600,
            "nvidia_smi_bin": "nvidia-smi",
            "poll_interval_seconds": 1.0,
            "unavailable_reason": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, work_dir = build_run(
                Path(tmp), metadata=good_metadata(vram=vram)
            )
            report = validate_run(output_dir, work_dir=work_dir)
            self.assertNotEqual(check_status(report, "vram_peak"), PASS)

    def test_validate_run_auto_work_dir_can_be_disabled(self):
        """auto_work_dir=False keeps the sibling <name>-work folder out
        of the run even when it exists (the API confinement gate)."""
        with tempfile.TemporaryDirectory() as tmp:
            output_dir, _work_dir = build_run(
                Path(tmp),
                metadata=good_metadata(quality_checks=None),
                with_work=True,
            )
            auto = validate_run(output_dir)
            self.assertEqual(check_status(auto, "frames_extracted"), PASS)
            gated = validate_run(output_dir, auto_work_dir=False)
            self.assertEqual(check_status(gated, "frames_extracted"), WARN)


if __name__ == "__main__":
    unittest.main()

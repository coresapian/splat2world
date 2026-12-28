"""Unit tests for the splat2world orchestrator (Phase 1 + Phase 3 VCAR).

Standard library ``unittest`` only. These tests pin the command-building
interface and the dry-run behaviour of ``orchestrator``; they never run
COLMAP, the NeRFICG framework, ffmpeg, or splat-transform for real.

Run from the repo root with:  python -m unittest discover -s tests
"""

import json
import sys
from unittest import mock
import tempfile
import unittest
import unittest.mock
from pathlib import Path

# Make ``orchestrator`` importable both when this file lives in tests/
# (module is in the repo root, the parent directory) and when it sits
# next to the module itself (staging layout).
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import orchestrator  # noqa: E402
from orchestrator import (  # noqa: E402
    Config,
    VramMonitor,
    build_collision_command,
    build_colmap_commands,
    build_frame_extract_command,
    build_train_command,
    build_tsdf_command,
    build_undistort_command,
    fastergs_config_text,
    fastergs_config_path,
    undistorted_dir,
    build_nvidia_smi_command,
    build_vcar_command,
    build_instance_recon_command,
    instance_recon_record_path,
    read_instance_recon_record,
    build_completion_command,
    completed_out_dir,
    completion_record_path,
    read_completion_record,
    check_tools,
    copy_segmentation_outputs,
    expected_segmentation_outputs,
    tsdf_mesh_path,
    model_dir,
    parse_nvidia_smi_memory_used,
    read_vcar_targets,
    run_pipeline,
    scene_dir,
    segmentation_out_dir,
    splat_path,
    vcar_staging_dir,
    collision_out_path,
    configured_segmentation_objects,
    count_colmap_registered_images,
    select_largest_colmap_model,
    sparse_dir,
    ensure_quality_passed,
    images_dir,
    mesh_glb_out_path,
    mesh_out_path,
    parse_glb_mesh_counts,
    parse_ply_header,
    run_quality_checks,
    segmentation_summary_out_path,
    sparse_model_dir,
    splat_out_path,
    convert_ply_to_glb,
    output_paths,
    PlyMesh,
    clean_mesh,
    clean_mesh_file,
    read_ply_mesh,
    write_ply_mesh,
    _base_metadata,
    read_ply_counts,
    build_dvlt_commands,
    dvlt_input_model_dir,
    dvlt_output_path,
    _planned_stages,
)
import struct


def make_cfg(root: Path, **overrides) -> Config:
    """Build a Config rooted entirely inside one temp directory."""
    values = dict(
        input_path=root / "input",
        output_dir=root / "output",
        work_dir=root / "work",
        nerficg_dir=root / "nerficg",
    )
    values.update(overrides)
    return Config(**values)


def arg_value(command, flag):
    """Return the element immediately after ``flag`` in a command list."""
    return command[command.index(flag) + 1]


class ConfigTests(unittest.TestCase):
    def test_config_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            self.assertEqual(cfg.python_bin, "python")
            self.assertEqual(cfg.colmap_bin, "colmap")
            self.assertEqual(cfg.ffmpeg_bin, "ffmpeg")
            self.assertEqual(cfg.splat_transform_bin, "splat-transform")
            self.assertEqual(cfg.iterations, 30000)
            self.assertEqual(cfg.image_scale_factor, 0.5)
            self.assertEqual(cfg.depth_opacity_threshold, 0.5)
            self.assertEqual(cfg.tsdf_voxel_length, 0.0)
            self.assertEqual(cfg.fps, 2.0)
            self.assertEqual(cfg.seed_pos, "0,1.6,0")
            self.assertEqual(cfg.voxel_size, 0.05)
            self.assertEqual(cfg.collision_mesh, "smooth")
            self.assertEqual(cfg.matcher, "sequential")
            self.assertEqual(cfg.nvidia_smi_bin, "nvidia-smi")
            self.assertEqual(cfg.vram_poll_interval_seconds, 1.0)
            self.assertEqual(cfg.cleanup_enabled, True)
            self.assertEqual(cfg.cleanup_outlier_sigma, 5.0)
            self.assertEqual(cfg.cleanup_min_component_vertices, 10)
            self.assertEqual(cfg.cleanup_min_component_fraction, 0.01)

    def test_config_rejects_non_positive_vram_poll_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                make_cfg(Path(tmp), vram_poll_interval_seconds=0)


class FrameExtractCommandTests(unittest.TestCase):
    def test_frame_extract_command_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), input_path=Path(tmp) / "clip.mp4")
            command = build_frame_extract_command(cfg)
            self.assertEqual(command[0], cfg.ffmpeg_bin)
            self.assertIn("-i", command)
            self.assertEqual(arg_value(command, "-i"), str(cfg.input_path))
            output_pattern = command[-1]
            self.assertTrue(output_pattern.endswith("frame_%06d.jpg"))
            self.assertTrue(output_pattern.startswith(str(scene_dir(cfg))))
            self.assertIn("images", Path(output_pattern).parts)

    def test_frame_extract_uses_configured_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), input_path=Path(tmp) / "clip.mp4", fps=3.5)
            command = build_frame_extract_command(cfg)
            fps_args = [part for part in command if "fps" in part]
            self.assertTrue(fps_args, "no fps filter found in ffmpeg command")
            self.assertTrue(any("3.5" in part for part in fps_args))


class ColmapCommandTests(unittest.TestCase):
    def test_colmap_returns_exactly_three_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            commands = build_colmap_commands(cfg)
            self.assertEqual(len(commands), 3)
            for command in commands:
                self.assertEqual(command[0], cfg.colmap_bin)

    def test_colmap_feature_extractor_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            feature_extractor = build_colmap_commands(cfg)[0]
            self.assertIn("feature_extractor", feature_extractor)
            self.assertIn("--database_path", feature_extractor)
            self.assertTrue(arg_value(feature_extractor, "--database_path"))
            self.assertIn("--image_path", feature_extractor)
            self.assertTrue(arg_value(feature_extractor, "--image_path"))

    def test_colmap_sequential_matcher_is_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), matcher="sequential")
            matcher_command = build_colmap_commands(cfg)[1]
            self.assertIn("sequential_matcher", matcher_command)
            self.assertNotIn("exhaustive_matcher", matcher_command)

    def test_colmap_exhaustive_matcher_when_configured(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), matcher="exhaustive")
            matcher_command = build_colmap_commands(cfg)[1]
            self.assertIn("exhaustive_matcher", matcher_command)
            self.assertNotIn("sequential_matcher", matcher_command)

    def test_colmap_mapper_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            mapper = build_colmap_commands(cfg)[2]
            self.assertIn("mapper", mapper)
            self.assertIn("--output_path", mapper)
            self.assertTrue(arg_value(mapper, "--output_path"))


class TrainerCommandTests(unittest.TestCase):
    def test_undistort_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            command = build_undistort_command(cfg)
            self.assertEqual(command[0], cfg.colmap_bin)
            self.assertIn("image_undistorter", command)
            self.assertEqual(
                arg_value(command, "--output_path"), str(undistorted_dir(cfg))
            )
            self.assertEqual(arg_value(command, "--output_type"), "COLMAP")

    def test_train_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            train = build_train_command(cfg)
            self.assertTrue(any(part.endswith("train.py") for part in train))
            self.assertEqual(
                arg_value(train, "--config"), str(fastergs_config_path(cfg))
            )

    def test_fastergs_config_text_records_the_live_run_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            text = fastergs_config_text(cfg)
            self.assertIn("TYPE: Colmap", text)
            self.assertIn(f"PATH: {undistorted_dir(cfg)}", text)
            self.assertIn("IMAGE_SCALE_FACTOR: 0.5", text)
            self.assertIn("TYPE: FasterGS", text)
            self.assertIn("ITERATIONS: 30000", text)
            self.assertIn("APPLY_PCA: false", text)
            self.assertIn("SAVE_FINAL_CHECKPOINT: true", text)
            self.assertIn("SAVE_TRAINING_STATE: true", text)
            self.assertIn(f"PATH: {model_dir(cfg)}", text)

    def test_tsdf_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            command = build_tsdf_command(cfg)
            self.assertTrue(any(part.endswith("tsdf_mesh.py") for part in command))
            self.assertEqual(arg_value(command, "--splat"), str(splat_path(cfg)))
            self.assertEqual(
                arg_value(command, "--scene"), str(undistorted_dir(cfg))
            )
            self.assertEqual(
                arg_value(command, "--output"), str(tsdf_mesh_path(cfg))
            )
            self.assertEqual(arg_value(command, "--opacity-threshold"), "0.5")
            self.assertEqual(arg_value(command, "--image-scale-factor"), "0.5")


class CollisionCommandTests(unittest.TestCase):
    def test_collision_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            command = build_collision_command(cfg)
            self.assertEqual(command[0], cfg.splat_transform_bin)
            scene_ply = str(cfg.output_dir / "visuals" / "scene.ply")
            self.assertIn(scene_ply, command)
            self.assertIn("--filter-cluster", command)
            self.assertEqual(arg_value(command, "--seed-pos"), cfg.seed_pos)
            self.assertIn("--voxel-external-fill", command)
            self.assertIn("--voxel-carve", command)
            self.assertEqual(
                arg_value(command, "--collision-mesh"), cfg.collision_mesh
            )
            self.assertTrue(command[-1].endswith("scene.voxel.json"))

    def test_collision_command_uses_configured_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(
                Path(tmp),
                splat_transform_bin="custom-splat-transform",
                seed_pos="1,2,3",
                collision_mesh="faces",
            )
            command = build_collision_command(cfg)
            self.assertEqual(command[0], "custom-splat-transform")
            self.assertEqual(arg_value(command, "--seed-pos"), "1,2,3")
            self.assertEqual(arg_value(command, "--collision-mesh"), "faces")
            self.assertTrue(command[-1].endswith("scene.voxel.json"))


class PathHelperTests(unittest.TestCase):
    def test_path_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            self.assertIsInstance(scene_dir(cfg), Path)
            self.assertIsInstance(model_dir(cfg), Path)
            self.assertNotEqual(scene_dir(cfg), model_dir(cfg))

            mesh_path = tsdf_mesh_path(cfg)
            self.assertTrue(str(mesh_path).endswith("tsdf/mesh.ply"))
            self.assertTrue(str(mesh_path).startswith(str(model_dir(cfg))))

            point_cloud = splat_path(cfg)
            self.assertTrue(str(point_cloud).endswith("final.ply"))
            self.assertTrue(str(point_cloud).startswith(str(model_dir(cfg))))


class VramParsingTests(unittest.TestCase):
    def test_nvidia_smi_command_structure(self):
        command = build_nvidia_smi_command("nvidia-smi")
        self.assertEqual(command[0], "nvidia-smi")
        self.assertIn("--query-gpu=memory.used", command)
        self.assertIn("--format=csv,noheader,nounits", command)

    def test_parse_single_gpu(self):
        self.assertEqual(parse_nvidia_smi_memory_used("1234\n"), [1234])

    def test_parse_multiple_gpus_and_whitespace(self):
        self.assertEqual(
            parse_nvidia_smi_memory_used(" 100 \n2500\n\n"), [100, 2500]
        )

    def test_parse_extra_fields_ignored(self):
        self.assertEqual(parse_nvidia_smi_memory_used("4096, 16384\n"), [4096])

    def test_parse_empty_output(self):
        self.assertEqual(parse_nvidia_smi_memory_used(""), [])
        self.assertEqual(parse_nvidia_smi_memory_used("\n  \n"), [])

    def test_parse_garbage_raises(self):
        with self.assertRaises(ValueError):
            parse_nvidia_smi_memory_used("not-a-number\n")


class VramMonitorTests(unittest.TestCase):
    def test_peak_tracking_with_fake_sampler(self):
        samples = iter([100, 900, 400, 900])
        monitor = VramMonitor(sampler=lambda: next(samples))
        for _ in range(4):
            monitor.sample_once()
        self.assertTrue(monitor.available)
        self.assertEqual(monitor.peak_mib, 900)
        self.assertEqual(monitor.sample_count, 4)
        data = monitor.to_dict()
        self.assertEqual(data["stage"], "fastergs_train")
        self.assertEqual(data["peak_mib"], 900)
        self.assertEqual(data["samples"], 4)
        self.assertIs(data["available"], True)
        self.assertIsNone(data["unavailable_reason"])

    def test_missing_nvidia_smi_is_recorded_not_raised(self):
        def missing():
            raise FileNotFoundError("nvidia-smi not found (looked for 'nvidia-smi' on PATH)")

        monitor = VramMonitor(sampler=missing)
        self.assertIsNone(monitor.sample_once())
        self.assertFalse(monitor.available)
        self.assertIsNone(monitor.peak_mib)
        self.assertEqual(monitor.sample_count, 0)
        self.assertIn("nvidia-smi not found", monitor.unavailable_reason)

    def test_sampler_error_is_recorded_not_raised(self):
        def boom():
            raise RuntimeError("nvidia-smi failed with exit code 9")

        monitor = VramMonitor(sampler=boom)
        self.assertIsNone(monitor.sample_once())
        self.assertFalse(monitor.available)
        self.assertIn("RuntimeError", monitor.unavailable_reason)

    def test_threaded_monitor_records_peak_and_stops(self):
        import time as _time

        values = [10, 700, 20]
        state = {"i": 0}

        def sampler():
            value = values[min(state["i"], len(values) - 1)]
            state["i"] += 1
            return value

        monitor = VramMonitor(poll_interval_seconds=0.01, sampler=sampler)
        monitor.start()
        _time.sleep(0.08)
        monitor.stop()
        self.assertTrue(monitor.available)
        self.assertEqual(monitor.peak_mib, 700)
        self.assertGreaterEqual(monitor.sample_count, 2)

    def test_monitor_rejects_non_positive_interval(self):
        with self.assertRaises(ValueError):
            VramMonitor(poll_interval_seconds=0)


class RunPipelineTests(unittest.TestCase):
    def _cfg_with_image_input(self, root: Path, **overrides) -> Config:
        input_dir = root / "input"
        input_dir.mkdir(parents=True)
        (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
        return make_cfg(root, input_path=input_dir, **overrides)

    def test_run_pipeline_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._cfg_with_image_input(root)
            cfg.nerficg_dir.mkdir(parents=True)

            result = run_pipeline(cfg, dry_run=True)

            self.assertIsInstance(result, dict)
            self.assertIs(result["dry_run"], True)
            for name in ("geometry", "visuals", "segmentation"):
                self.assertTrue((cfg.output_dir / name).is_dir(), name)

            metadata_file = cfg.output_dir / "metadata.json"
            self.assertTrue(metadata_file.is_file())
            metadata = json.loads(metadata_file.read_text())
            self.assertEqual(metadata["iterations"], 30000)
            self.assertEqual(metadata["seed_pos"], cfg.seed_pos)
            # Phase 2 part 1: dry runs record VRAM monitoring as
            # unavailable (not run), with no peak, and never fail.
            self.assertIn("vram", metadata)
            self.assertIs(metadata["vram"]["available"], False)
            self.assertIsNone(metadata["vram"]["peak_mib"])
            self.assertEqual(metadata["vram"]["samples"], 0)
            self.assertEqual(metadata["vram"]["stage"], "fastergs_train")
            self.assertIn("dry_run", metadata["vram"]["unavailable_reason"])
            self.assertEqual(result["vram"], metadata["vram"])

            # A dry run must not touch the tools or produce stage outputs.
            self.assertEqual(list(cfg.nerficg_dir.iterdir()), [])

    def test_run_pipeline_missing_input_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_cfg(root, input_path=root / "does-not-exist")
            with self.assertRaises((ValueError, FileNotFoundError)):
                run_pipeline(cfg, dry_run=True)

    def test_run_pipeline_missing_trainer_tools_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._cfg_with_image_input(root)
            cfg.nerficg_dir.mkdir(parents=True)  # empty: no train.py inside
            with self.assertRaises(FileNotFoundError):
                run_pipeline(cfg, dry_run=False)


VCAR_CONFIG_TEXT = (
    "scene_name,object_name,prompt_text,first_frame_idx\n"
    "room,chair,chair,0\n"
    "room,table,table,0\n"
)


def make_vcar_cfg(root: Path, **overrides) -> Config:
    """A Config with segmentation on and all VCAR inputs under root."""
    vcar_dir = root / "vcar"
    config_path = root / "vcar-config.csv"
    config_path.write_text(VCAR_CONFIG_TEXT)
    values = dict(
        segment=True,
        vcar_dir=vcar_dir,
        vcar_config=config_path,
        vcar_data_root=root / "vcar-data",
    )
    values.update(overrides)
    return make_cfg(root, **values)


class VcarConfigTests(unittest.TestCase):
    def test_vcar_defaults_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            self.assertIs(cfg.segment, False)
            self.assertIsNone(cfg.vcar_dir)
            self.assertIsNone(cfg.vcar_config)
            self.assertIsNone(cfg.vcar_data_root)
            self.assertEqual(cfg.vcar_api_url, "http://localhost:8000")


class VcarCommandTests(unittest.TestCase):
    def test_vcar_command_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_vcar_cfg(root)
            command = build_vcar_command(cfg)
            self.assertEqual(command[0], cfg.python_bin)
            self.assertIn("eval_utils/run_lerf_ovs.py", command)
            self.assertEqual(arg_value(command, "--config"), str(cfg.vcar_config))
            self.assertEqual(
                arg_value(command, "--data-root"), str(cfg.vcar_data_root)
            )
            self.assertEqual(
                arg_value(command, "--output"), str(vcar_staging_dir(cfg))
            )
            self.assertEqual(
                arg_value(command, "--api-url"), "http://localhost:8000"
            )

    def test_vcar_command_uses_configured_api_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_vcar_cfg(Path(tmp), vcar_api_url="http://localhost:9999")
            command = build_vcar_command(cfg)
            self.assertEqual(arg_value(command, "--api-url"), "http://localhost:9999")

    def test_vcar_command_missing_settings_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), segment=True)
            with self.assertRaises(ValueError) as caught:
                build_vcar_command(cfg)
            self.assertIn("--vcar-dir", str(caught.exception))


class VcarTargetTests(unittest.TestCase):
    def test_read_vcar_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_vcar_cfg(Path(tmp))
            self.assertEqual(
                read_vcar_targets(cfg), [("room", "chair"), ("room", "table")]
            )

    def test_read_vcar_targets_missing_name_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_vcar_cfg(root)
            cfg.vcar_config.write_text("scene_name,object_name\nroom,\n")
            with self.assertRaises(ValueError):
                read_vcar_targets(cfg)

    def test_expected_segmentation_outputs_land_in_segmentation_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_vcar_cfg(Path(tmp))
            pairs = expected_segmentation_outputs(cfg)
            self.assertEqual(len(pairs), 2)
            for source, target in pairs:
                self.assertTrue(str(source).startswith(str(vcar_staging_dir(cfg))))
                self.assertTrue(str(source).endswith("segment.ply"))
                self.assertEqual(target.parent, segmentation_out_dir(cfg))
            self.assertEqual(
                [target.name for _source, target in pairs],
                ["object_chair.ply", "object_table.ply"],
            )


class VcarCopyTests(unittest.TestCase):
    def _stage_fake_runner_output(self, cfg, objects=("chair", "table")):
        for obj in objects:
            segment = vcar_staging_dir(cfg) / "room" / obj / "segment.ply"
            segment.parent.mkdir(parents=True, exist_ok=True)
            segment.write_bytes(b"fake-segment-" + obj.encode())
        summary = vcar_staging_dir(cfg) / "lerf_ovs_summary.csv"
        summary.write_text("scene_name,object_name,status\n")

    def test_copy_segmentation_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_vcar_cfg(Path(tmp))
            self._stage_fake_runner_output(cfg)
            outputs = copy_segmentation_outputs(cfg)
            self.assertEqual(
                outputs,
                [
                    str(segmentation_out_dir(cfg) / "object_chair.ply"),
                    str(segmentation_out_dir(cfg) / "object_table.ply"),
                ],
            )
            self.assertEqual(
                (segmentation_out_dir(cfg) / "object_chair.ply").read_bytes(),
                b"fake-segment-chair",
            )
            self.assertTrue(
                (segmentation_out_dir(cfg) / "lerf_ovs_summary.csv").is_file()
            )

    def test_copy_segmentation_outputs_missing_segment_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_vcar_cfg(Path(tmp))
            self._stage_fake_runner_output(cfg, objects=("chair",))
            with self.assertRaises(RuntimeError):
                copy_segmentation_outputs(cfg)


class VcarCheckToolsTests(unittest.TestCase):
    def _cfg_with_trainer(self, root: Path) -> Config:
        cfg = make_vcar_cfg(root)
        cfg.nerficg_dir.mkdir(parents=True, exist_ok=True)
        (cfg.nerficg_dir / "train.py").write_text("")
        fastergs_method = cfg.nerficg_dir / "src" / "Methods" / "FasterGS"
        fastergs_method.mkdir(parents=True, exist_ok=True)
        return cfg

    def test_check_tools_missing_vcar_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg_with_trainer(Path(tmp))
            cfg.vcar_dir.mkdir(parents=True)  # empty: no VCAR scripts inside
            with mock.patch.object(
                orchestrator.shutil, "which", return_value="/usr/bin/tool"
            ):
                with self.assertRaises(FileNotFoundError) as caught:
                    check_tools(cfg, "images")
            self.assertIn("VCAR", str(caught.exception))

    def test_check_tools_missing_vcar_config_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg_with_trainer(Path(tmp))
            runner = cfg.vcar_dir / "eval_utils" / "run_lerf_ovs.py"
            runner.parent.mkdir(parents=True)
            runner.write_text("")
            (cfg.vcar_dir / "sam3_segment_api.py").write_text("")
            cfg.vcar_data_root.mkdir(parents=True)
            cfg.vcar_config.unlink()
            with mock.patch.object(
                orchestrator.shutil, "which", return_value="/usr/bin/tool"
            ):
                with self.assertRaises(FileNotFoundError) as caught:
                    check_tools(cfg, "images")
            self.assertIn("VCAR configuration", str(caught.exception))


class VcarDryRunTests(unittest.TestCase):
    def test_dry_run_with_segmentation_plans_stage_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_vcar_cfg(root, input_path=input_dir)

            result = run_pipeline(cfg, dry_run=True)

            self.assertIs(result["segmentation"]["enabled"], True)
            self.assertEqual(
                result["segmentation"]["outputs"],
                [
                    str(segmentation_out_dir(cfg) / "object_chair.ply"),
                    str(segmentation_out_dir(cfg) / "object_table.ply"),
                ],
            )
            stages = list(result["stage_durations_seconds"])
            self.assertIn("vcar_segmentation", stages)
            self.assertLess(
                stages.index("tsdf_mesh"), stages.index("vcar_segmentation")
            )
            self.assertLess(stages.index("vcar_segmentation"), stages.index("collision"))
            # A dry run runs nothing: no VCAR staging output is produced.
            self.assertFalse(vcar_staging_dir(cfg).exists())

    def test_dry_run_without_segmentation_has_no_vcar_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_cfg(root, input_path=input_dir)

            result = run_pipeline(cfg, dry_run=True)

            self.assertIs(result["segmentation"]["enabled"], False)
            self.assertNotIn(
                "vcar_segmentation", result["stage_durations_seconds"]
            )


# ---------------------------------------------------------------------------
# InstanceRecon tests
# ---------------------------------------------------------------------------


def make_instance_recon_cfg(root: Path, **overrides) -> Config:
    """A Config with instance reconstruction on, inputs under root."""
    checkpoint = root / "sam_vit_h.pth"
    checkpoint.write_bytes(b"fixture-checkpoint")
    script = root / "instance_recon.py"
    script.write_text("# fixture stage script\n")
    values = dict(
        instance_recon=True,
        sam_checkpoint=checkpoint,
        instance_recon_script=script,
    )
    values.update(overrides)
    return make_cfg(root, **values)


class InstanceReconConfigTests(unittest.TestCase):
    def test_instance_recon_defaults_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            self.assertIs(cfg.instance_recon, False)
            self.assertIsNone(cfg.sam_checkpoint)
            self.assertEqual(cfg.sam_model_type, "vit_h")
            self.assertEqual(cfg.instance_recon_num_volumes, 4)
            self.assertEqual(cfg.instance_recon_proximity_distance, 0.0)
            self.assertEqual(cfg.instance_recon_min_object_vertices, 100)
            self.assertEqual(
                cfg.instance_recon_script.name, "instance_recon.py"
            )

    def test_instance_recon_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                make_cfg(root, instance_recon_num_volumes=1)
            with self.assertRaises(ValueError):
                make_cfg(root, instance_recon_proximity_distance=-1.0)
            with self.assertRaises(ValueError):
                make_cfg(root, instance_recon_min_object_vertices=0)

    def test_segment_and_instance_recon_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as caught:
                make_cfg(Path(tmp), segment=True, instance_recon=True)
            self.assertIn("cannot both be enabled", str(caught.exception))


class InstanceReconCommandTests(unittest.TestCase):
    def test_instance_recon_command_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_instance_recon_cfg(root)
            command = build_instance_recon_command(cfg)
            self.assertEqual(command[0], cfg.python_bin)
            self.assertEqual(command[1], str(cfg.instance_recon_script))
            self.assertEqual(arg_value(command, "--splat"), str(splat_path(cfg)))
            self.assertEqual(
                arg_value(command, "--scene"), str(undistorted_dir(cfg))
            )
            self.assertEqual(
                arg_value(command, "--output-dir"),
                str(segmentation_out_dir(cfg)),
            )
            self.assertEqual(
                arg_value(command, "--sam-checkpoint"), str(cfg.sam_checkpoint)
            )
            self.assertEqual(arg_value(command, "--sam-model-type"), "vit_h")
            self.assertEqual(arg_value(command, "--num-volumes"), "4")
            self.assertEqual(
                arg_value(command, "--min-object-vertices"), "100"
            )

    def test_instance_recon_command_missing_checkpoint_setting_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), instance_recon=True)
            with self.assertRaises(ValueError) as caught:
                build_instance_recon_command(cfg)
            self.assertIn("--sam-checkpoint", str(caught.exception))

    def test_check_tools_missing_sam_checkpoint_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_instance_recon_cfg(root)
            cfg.sam_checkpoint.unlink()
            cfg.nerficg_dir.mkdir(parents=True, exist_ok=True)
            (cfg.nerficg_dir / "train.py").write_text("")
            method = cfg.nerficg_dir / "src" / "Methods" / "FasterGS"
            method.mkdir(parents=True, exist_ok=True)
            cfg.instance_recon_script.write_text("")
            with mock.patch.object(
                orchestrator.shutil, "which", return_value="/usr/bin/tool"
            ):
                with self.assertRaises(FileNotFoundError) as caught:
                    check_tools(cfg, "images")
            self.assertIn("Segment Anything checkpoint", str(caught.exception))


class InstanceReconDryRunTests(unittest.TestCase):
    def test_dry_run_plans_stage_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_instance_recon_cfg(root, input_path=input_dir)

            result = run_pipeline(cfg, dry_run=True)

            self.assertIs(result["instance_recon"]["enabled"], True)
            self.assertIs(result["instance_recon"]["ran"], False)
            self.assertIn("dry_run", result["instance_recon"]["reason"])
            stages = list(result["stage_durations_seconds"])
            self.assertIn("instance_recon", stages)
            self.assertLess(
                stages.index("tsdf_mesh"), stages.index("instance_recon")
            )
            self.assertLess(
                stages.index("instance_recon"), stages.index("collision")
            )

    def test_dry_run_without_instance_recon_has_no_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_cfg(root, input_path=input_dir)

            result = run_pipeline(cfg, dry_run=True)

            self.assertIs(result["instance_recon"]["enabled"], False)
            self.assertNotIn(
                "instance_recon", result["stage_durations_seconds"]
            )


class InstanceReconRecordTests(unittest.TestCase):
    def test_read_instance_recon_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_instance_recon_cfg(root)
            record = {
                "method": "fixture method",
                "completion_method": "fixture completion",
                "global_instances": 3,
                "coloring_conflicts": [],
                "objects": [
                    {"file": "object_000.ply", "vertex_count": 500},
                    {"file": "object_001.ply", "vertex_count": 300},
                ],
            }
            path = instance_recon_record_path(cfg)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))

            result = read_instance_recon_record(cfg)

            self.assertIs(result["ran"], True)
            self.assertEqual(result["object_count"], 2)
            self.assertEqual(result["global_instances"], 3)
            self.assertEqual(result["record"], str(path))

    def test_read_instance_recon_record_missing_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_instance_recon_cfg(Path(tmp))
            with self.assertRaises(RuntimeError):
                read_instance_recon_record(cfg)


class InstanceReconQualityCheckTests(unittest.TestCase):
    def test_check_skipped_when_not_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "instance_recon_outputs")
            self.assertIsNone(entry["passed"])
            self.assertTrue(entry["skipped"])
            self.assertTrue(quality["passed"])

    def test_check_passes_with_record_and_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_instance_recon_cfg(root)
            make_good_outputs(cfg)
            write_ply_fixture(
                segmentation_out_dir(cfg) / "object_000.ply", 500, 400,
                ply_format="binary_little_endian",
            )
            record = {
                "objects": [
                    {"file": "object_000.ply", "vertex_count": 500}
                ]
            }
            path = instance_recon_record_path(cfg)
            path.write_text(json.dumps(record))
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "instance_recon_outputs")
            self.assertIs(entry["passed"], True)
            self.assertEqual(quality["summary"]["instance_recon_objects"], 1)

    def test_check_fails_when_record_names_missing_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_instance_recon_cfg(root)
            make_good_outputs(cfg)
            record = {
                "objects": [
                    {"file": "object_009.ply", "vertex_count": 500}
                ]
            }
            record_path = instance_recon_record_path(cfg)
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(record))
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "instance_recon_outputs")
            self.assertIs(entry["passed"], False)
            self.assertFalse(quality["passed"])


class InstanceReconColoringTests(unittest.TestCase):
    """The stage script's pure helpers, tested without a GPU."""

    def test_coloring_separates_touching_instances(self):
        import instance_recon

        edges = [
            {"a": 0, "b": 1, "distance": 0.1, "weight": 0.9},
            {"a": 1, "b": 2, "distance": 0.2, "weight": 0.8},
        ]
        volumes, conflicts = instance_recon.color_instances(
            3, edges, num_volumes=4, background_index=0
        )
        self.assertEqual(volumes[0], 0)
        self.assertNotEqual(volumes[1], 0)
        self.assertNotEqual(volumes[2], volumes[1])
        self.assertEqual(conflicts, [])

    def test_robust_extent_ignores_a_floater_gaussian(self):
        import random

        import numpy

        import instance_recon

        if getattr(numpy, "array", None) is None:
            # The Mac's numpy is a broken namespace package (no
            # array attribute); the helper needs a working numpy.
            # The same test runs for real on ai-gpu.
            self.skipTest("numpy is broken in this environment")

        # Plain lists in and floats out: robust_extent converts
        # internally, and this test must not depend on the test
        # runner's own numpy being healthy.
        centres = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
        rng = random.Random(7)
        means = [
            [rng.uniform(0.0, 10.0), rng.uniform(0.0, 10.0),
             rng.uniform(0.0, 10.0)]
            for _ in range(500)
        ]
        robust, raw = instance_recon.robust_extent(centres, means)
        self.assertLess(robust, 11.0)
        self.assertGreater(raw, 9.0)
        self.assertLess(raw, 11.0)
        floater = means + [[1000.0, 0.0, 0.0]]
        robust2, raw2 = instance_recon.robust_extent(centres, floater)
        self.assertEqual(raw2, 1000.0)
        # One floater in 501 means sits outside the 1st-99th
        # percentile range, so the robust extent barely moves.
        self.assertLess(robust2, robust + 1.0)

    def test_capped_list_keeps_first_items_and_true_count(self):
        import instance_recon

        kept, total = instance_recon.capped_list(range(2500), 1000)
        self.assertEqual(total, 2500)
        self.assertEqual(len(kept), 1000)
        self.assertEqual(kept[0], 0)
        self.assertEqual(kept[-1], 999)
        kept, total = instance_recon.capped_list([1, 2], 1000)
        self.assertEqual((kept, total), ([1, 2], 2))

    def test_proximity_edges_find_closest_pairs_only(self):
        import numpy

        import instance_recon

        if getattr(numpy, "array", None) is None:
            self.skipTest("numpy is broken in this environment")
        instances = [
            {"points": numpy.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])},
            {"points": numpy.array([[1.5, 0.0, 0.0]])},
            {"points": numpy.array([[50.0, 0.0, 0.0]])},
        ]
        edges = instance_recon.proximity_edges(instances, 2.0)
        self.assertEqual(len(edges), 1)
        self.assertEqual((edges[0]["a"], edges[0]["b"]), (0, 1))
        self.assertAlmostEqual(edges[0]["distance"], 0.5)
        self.assertAlmostEqual(edges[0]["weight"], 1.0 / 1.5)

    def test_association_merges_same_object_across_views(self):
        import instance_recon

        # Records 0 and 1 are the same object in views 0 and 1;
        # records 2 and 3 are another object in views 0 and 1.
        groups = instance_recon.greedy_view_disjoint_groups(
            [0, 1, 0, 1],
            [(0.9, 0, 1), (0.8, 2, 3)],
        )
        self.assertEqual(groups, [[0, 1], [2, 3]])

    def test_association_refuses_a_second_mask_from_the_same_view(self):
        import instance_recon

        # Pair (1, 2) scores lower than (0, 1) and would put two
        # view-0 masks (0 and 2) in one group through record 1;
        # the view-disjoint rule refuses it, so record 2 instead
        # merges with its own match in view 1 (record 3).
        groups = instance_recon.greedy_view_disjoint_groups(
            [0, 1, 0, 1],
            [(0.9, 0, 1), (0.85, 1, 2), (0.8, 2, 3)],
        )
        self.assertEqual(groups, [[0, 1], [2, 3]])

    def test_association_takes_the_best_scoring_pair_first(self):
        import instance_recon

        # Record 1 can merge with record 0 (score 0.5) or record 2
        # (score 0.9); the better pair wins, and record 0 is then
        # blocked from joining by the shared view 1... record 0 is
        # in view 0 and the group {1, 2} holds views {1, 0}, so the
        # (0, 1) merge is refused and 0 stays alone.
        groups = instance_recon.greedy_view_disjoint_groups(
            [0, 1, 0],
            [(0.5, 0, 1), (0.9, 1, 2)],
        )
        self.assertEqual(groups, [[0], [1, 2]])

    def test_coloring_records_soft_conflict_when_volumes_run_out(self):
        import instance_recon

        # A triangle of touching instances with only 2 volumes cannot
        # be colored without one shared volume.
        edges = [
            {"a": 0, "b": 1, "distance": 0.1, "weight": 0.9},
            {"a": 0, "b": 2, "distance": 0.1, "weight": 0.9},
            {"a": 1, "b": 2, "distance": 0.1, "weight": 0.9},
        ]
        volumes, conflicts = instance_recon.color_instances(
            3, edges, num_volumes=2, background_index=0
        )
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(volumes[conflicts[0]["a"]], volumes[conflicts[0]["b"]])


# ---------------------------------------------------------------------------
# TRELLIS.2 completion tests
# ---------------------------------------------------------------------------


def make_completion_cfg(root: Path, **overrides) -> Config:
    """An instance-recon Config with completion on and fixtures."""
    repo = root / "TRELLIS.2"
    (repo / "trellis2").mkdir(parents=True, exist_ok=True)
    script = root / "trellis2_completion.py"
    script.write_text("# fixture completion script\n")
    values = dict(
        complete_objects=True,
        trellis2_repo=repo,
        completion_script=script,
    )
    values.update(overrides)
    return make_instance_recon_cfg(root, **values)


class CompletionConfigTests(unittest.TestCase):
    def test_completion_defaults_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            self.assertIs(cfg.complete_objects, False)
            self.assertIsNone(cfg.trellis2_repo)
            self.assertEqual(cfg.trellis2_model, "microsoft/TRELLIS.2-4B")
            self.assertEqual(cfg.completion_pipeline_tier, "512")
            self.assertEqual(cfg.completion_min_measured_vertices, 1000)
            self.assertEqual(cfg.completion_max_objects, 0)
            self.assertEqual(
                cfg.completion_script.name, "trellis2_completion.py"
            )

    def test_completion_requires_instance_recon(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as caught:
                make_cfg(Path(tmp), complete_objects=True)
            self.assertIn("requires", str(caught.exception))

    def test_completion_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                make_completion_cfg(root, completion_pipeline_tier="256")
            with self.assertRaises(ValueError):
                make_completion_cfg(
                    root, completion_min_measured_vertices=0)
            with self.assertRaises(ValueError):
                make_completion_cfg(root, completion_max_objects=-1)


class CompletionCommandTests(unittest.TestCase):
    def test_completion_command_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_completion_cfg(
                root, completion_python_bin="/envs/trellis2/bin/python")
            command = build_completion_command(cfg)
            self.assertEqual(command[0], "/envs/trellis2/bin/python")
            self.assertEqual(command[1], str(cfg.completion_script))
            self.assertEqual(
                arg_value(command, "--segmentation-dir"),
                str(segmentation_out_dir(cfg)),
            )
            self.assertEqual(
                arg_value(command, "--output-dir"),
                str(completed_out_dir(cfg)),
            )
            self.assertEqual(
                arg_value(command, "--trellis2-repo"),
                str(cfg.trellis2_repo),
            )
            self.assertEqual(arg_value(command, "--pipeline-tier"), "512")
            self.assertEqual(
                arg_value(command, "--min-measured-vertices"), "1000")

    def test_completion_command_missing_repo_setting_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_instance_recon_cfg(
                Path(tmp), complete_objects=True)
            with self.assertRaises(ValueError) as caught:
                build_completion_command(cfg)
            self.assertIn("--trellis2-repo", str(caught.exception))

    def test_check_tools_missing_trellis2_checkout_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_completion_cfg(root)
            (cfg.trellis2_repo / "trellis2").rmdir()
            cfg.nerficg_dir.mkdir(parents=True, exist_ok=True)
            (cfg.nerficg_dir / "train.py").write_text("")
            method = cfg.nerficg_dir / "src" / "Methods" / "FasterGS"
            method.mkdir(parents=True, exist_ok=True)
            with mock.patch.object(
                orchestrator.shutil, "which", return_value="/usr/bin/tool"
            ):
                with self.assertRaises(FileNotFoundError) as caught:
                    check_tools(cfg, "images")
            self.assertIn("TRELLIS.2 checkout", str(caught.exception))


class CompletionDryRunTests(unittest.TestCase):
    def test_dry_run_plans_stage_after_instance_recon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_completion_cfg(root, input_path=input_dir)

            result = run_pipeline(cfg, dry_run=True)

            self.assertIs(result["object_completion"]["enabled"], True)
            self.assertIs(result["object_completion"]["ran"], False)
            self.assertIn(
                "dry_run", result["object_completion"]["reason"])
            stages = list(result["stage_durations_seconds"])
            self.assertLess(
                stages.index("instance_recon"),
                stages.index("trellis2_completion"),
            )
            self.assertLess(
                stages.index("trellis2_completion"),
                stages.index("collision"),
            )


class CompletionRecordTests(unittest.TestCase):
    def test_read_completion_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_completion_cfg(root)
            record = {
                "method": "fixture method",
                "generation_honesty": "fixture honesty",
                "completed_count": 1,
                "failed_count": 0,
                "objects": [
                    {"instance": 7, "status": "completed",
                     "completed_file": "object_007_completed.ply"},
                ],
            }
            path = completion_record_path(cfg)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))

            result = read_completion_record(cfg)

            self.assertIs(result["ran"], True)
            self.assertEqual(result["completed_count"], 1)
            self.assertEqual(result["record"], str(path))

    def test_read_completion_record_missing_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_completion_cfg(Path(tmp))
            with self.assertRaises(RuntimeError):
                read_completion_record(cfg)


class CompletionQualityCheckTests(unittest.TestCase):
    def _write_records(self, cfg, *, measured_exists=True):
        make_good_outputs(cfg)
        write_ply_fixture(
            segmentation_out_dir(cfg) / "object_000.ply", 500, 400,
            ply_format="binary_little_endian",
        )
        completed_dir = completed_out_dir(cfg)
        completed_dir.mkdir(parents=True, exist_ok=True)
        write_ply_fixture(
            completed_dir / "object_000_completed.ply", 600, 500,
            ply_format="binary_little_endian",
        )
        record = {
            "objects": [
                {"instance": 0, "status": "completed",
                 "measured_file": "object_000.ply",
                 "completed_file": "object_000_completed.ply"},
                {"instance": 1, "status": "failed",
                 "measured_file": "object_001.ply",
                 "completed_file": None},
            ]
        }
        path = completion_record_path(cfg)
        path.write_text(json.dumps(record))
        if not measured_exists:
            (segmentation_out_dir(cfg) / "object_000.ply").unlink()

    def test_check_skipped_when_not_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "completion_outputs")
            self.assertIsNone(entry["passed"])
            self.assertTrue(entry["skipped"])
            self.assertTrue(quality["passed"])

    def test_check_passes_with_record_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_completion_cfg(Path(tmp))
            self._write_records(cfg)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "completion_outputs")
            self.assertIs(entry["passed"], True)
            self.assertEqual(quality["summary"]["completion_objects"], 1)

    def test_check_fails_when_measured_mesh_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_completion_cfg(Path(tmp))
            self._write_records(cfg, measured_exists=False)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "completion_outputs")
            self.assertIs(entry["passed"], False)
            self.assertFalse(quality["passed"])


class CompletionHelperTests(unittest.TestCase):
    """The completion stage script's pure helpers, no GPU needed."""

    def test_axis_rotation_matrices_are_the_24_proper_rotations(self):
        import trellis2_completion

        rotations = trellis2_completion.axis_rotation_matrices()
        self.assertEqual(len(rotations), 24)
        for matrix in rotations:
            flat = [abs(v) for row in matrix for v in row]
            self.assertEqual(sorted(flat), [0] * 6 + [1] * 3)

    def test_bbox_similarity_maps_centre_and_scale(self):
        import trellis2_completion

        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        scale, _rotation, translation = \
            trellis2_completion.bbox_similarity(
                [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5],
                [10.0, 20.0, 30.0], [14.0, 24.0, 34.0],
                identity,
            )
        self.assertAlmostEqual(scale, 4.0)
        self.assertEqual(translation, [12.0, 22.0, 32.0])

    def test_eligible_instances_group_floor_and_order(self):
        import trellis2_completion

        record = {
            "objects": [
                {"instance": 3, "file": "object_003.ply",
                 "vertex_count": 500, "face_count": 600,
                 "watertight": False, "views_seen": ["a.jpg"]},
                {"instance": 3, "file": "object_003_part2.ply",
                 "vertex_count": 1500, "face_count": 1600,
                 "watertight": False, "views_seen": ["a.jpg"]},
                {"instance": 5, "file": "object_005.ply",
                 "vertex_count": 300, "face_count": 300,
                 "watertight": False, "views_seen": []},
                {"instance": 9, "file": "object_009.ply",
                 "vertex_count": 4000, "face_count": 4000,
                 "watertight": False, "views_seen": ["b.jpg"]},
            ]
        }
        eligible, skipped = trellis2_completion.eligible_instances(
            record, 1000)
        self.assertEqual(
            [entry["instance"] for entry in eligible], [9, 3])
        self.assertEqual(
            eligible[1]["measured_file"], "object_003_part2.ply")
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["instance"], 5)
        self.assertIn("under the completion floor", skipped[0]["reason"])

    def test_completed_file_name(self):
        import trellis2_completion

        self.assertEqual(
            trellis2_completion.completed_file_name("object_027.ply"),
            "object_027_completed.ply")
        self.assertEqual(
            trellis2_completion.completed_file_name(
                "object_027_part2.ply"),
            "object_027_completed.ply")

    def test_resolve_views_accepts_indices_and_names(self):
        import trellis2_completion

        views = [{"name": "a.jpg"}, {"name": "b.jpg"}, {"name": "c.jpg"}]
        by_index = trellis2_completion._resolve_views([2, 0], views)
        self.assertEqual(
            [v["name"] for v in by_index], ["c.jpg", "a.jpg"])
        by_name = trellis2_completion._resolve_views(["b.jpg"], views)
        self.assertEqual([v["name"] for v in by_name], ["b.jpg"])
        missing = trellis2_completion._resolve_views([9, "z.jpg"], views)
        self.assertEqual(missing, [])

    def test_depth_agreement(self):
        import numpy

        import trellis2_completion

        if getattr(numpy, "array", None) is None:
            self.skipTest("numpy is broken in this environment")
        measured = numpy.array([[10.0, 0.0], [10.0, 12.0]])
        completed = numpy.array([[10.5, 9.0], [0.0, 12.25]])
        result = trellis2_completion.depth_agreement(
            measured, completed, tolerance=0.3)
        self.assertEqual(result["pixels"], 2)
        self.assertAlmostEqual(result["median_abs_diff"], 0.375)
        self.assertAlmostEqual(
            result["within_tolerance_fraction"], 0.5)
        self.assertIsNone(trellis2_completion.depth_agreement(
            numpy.zeros((2, 2)), numpy.zeros((2, 2)), 0.3))


    def test_generate_with_fallback_uses_first_working_crop(self):
        import trellis2_completion

        empty = ValueError(
            "zero-size array to reduction operation minimum which "
            "has no identity")
        calls = []

        def generate(crop):
            calls.append(crop)
            if crop == "edge-sliver":
                raise empty
            return (f"vertices-{crop}", f"faces-{crop}")

        index, vertices, faces, attempts = \
            trellis2_completion._generate_with_fallback(
                generate, ["edge-sliver", "full-view", "unused"])
        self.assertEqual(index, 1)
        self.assertEqual(vertices, "vertices-full-view")
        self.assertEqual(faces, "faces-full-view")
        self.assertEqual(calls, ["edge-sliver", "full-view"])
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]["crop_index"], 0)
        self.assertIn("zero-size array", attempts[0]["error"])

    def test_generate_with_fallback_propagates_other_errors(self):
        import trellis2_completion

        def generate(crop):
            raise RuntimeError("out of memory")

        with self.assertRaises(RuntimeError):
            trellis2_completion._generate_with_fallback(
                generate, ["a", "b"])

    def test_generate_with_fallback_all_crops_empty(self):
        import trellis2_completion

        def generate(crop):
            raise ValueError(
                "zero-size array to reduction operation minimum "
                "which has no identity")

        with self.assertRaises(ValueError) as caught:
            trellis2_completion._generate_with_fallback(
                generate, ["a", "b"])
        self.assertIn("no foreground in any of the 2",
                      str(caught.exception))


# ---------------------------------------------------------------------------
# Phase 4 tests (added by the union merge with the phase4-quality branch)
# ---------------------------------------------------------------------------


def write_ply_fixture(path: Path, vertex_count: int, face_count: int = 0,
                      ply_format: str = "ascii") -> None:
    """Write a small PLY fixture: a real header, a token body.

    The quality checks read headers and counts only, so the body is a
    placeholder line. This is a unit test fixture, not pipeline data.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ply",
        f"format {ply_format} 1.0",
        f"element vertex {vertex_count}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if face_count:
        lines += [
            f"element face {face_count}",
            "property list uchar int vertex_indices",
        ]
    lines.append("end_header")
    path.write_bytes(("\n".join(lines) + "\n").encode("ascii") + b"fixture body\n")


def write_glb_fixture(path: Path, total_bytes: int = 2048,
                      magic: bytes = b"glTF", version: int = 2,
                      declared_length: int | None = None) -> None:
    """Write a GLB fixture: a valid 12 byte header plus zero padding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    declared = total_bytes if declared_length is None else declared_length
    header = struct.pack("<4sII", magic, version, declared)
    path.write_bytes(header + b"\x00" * max(0, total_bytes - len(header)))


def write_glb_mesh_fixture(path: Path, vertex_count: int,
                           triangle_count: int) -> None:
    """Write a GLB mesh fixture in the Phase 6 converter's layout.

    Header, one JSON chunk whose first mesh primitive has a POSITION
    accessor and an index accessor, then an empty binary chunk. The
    quality check reads counts from the accessors only, so the binary
    chunk carries no real geometry. Unit test fixture, not pipeline data.
    """
    import json as _json

    gltf = {
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0},
            "indices": 1,
            "mode": 4,
        }]}],
        "accessors": [
            {"count": vertex_count},
            {"count": triangle_count * 3},
        ],
    }
    json_bytes = _json.dumps(gltf).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    total = 12 + 8 + len(json_bytes) + 8
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<4sII", b"glTF", 2, total))
        handle.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        handle.write(json_bytes)
        handle.write(struct.pack("<I4s", 0, b"BIN\x00"))


def make_good_outputs(cfg: Config, extracted: int = 10, registered: int = 9,
                      mesh_vertices: int = 5000, mesh_faces: int = 4000,
                      gaussians: int = 20000, glb_bytes: int = 2048) -> None:
    """Create a complete, passing set of fake pipeline outputs for cfg."""
    folder = images_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(extracted):
        (folder / f"frame_{index:06d}.jpg").write_bytes(b"placeholder")
    model = sparse_model_dir(cfg)
    model.mkdir(parents=True, exist_ok=True)
    (model / "images.bin").write_bytes(struct.pack("<Q", registered))
    write_ply_fixture(mesh_out_path(cfg), mesh_vertices, mesh_faces,
                      ply_format="binary_little_endian")
    write_glb_mesh_fixture(mesh_glb_out_path(cfg), mesh_vertices, mesh_faces)
    write_ply_fixture(splat_out_path(cfg), gaussians,
                      ply_format="binary_little_endian")
    write_glb_fixture(collision_out_path(cfg), glb_bytes)


def check_by_name(quality: dict, name: str) -> dict:
    for entry in quality["checks"]:
        if entry["name"] == name:
            return entry
    raise AssertionError(f"no quality check named {name!r}")


class QualityConfigTests(unittest.TestCase):
    def test_quality_threshold_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            self.assertEqual(cfg.quality_min_registered_fraction, 0.5)
            self.assertEqual(cfg.quality_min_mesh_vertices, 1000)
            self.assertEqual(cfg.quality_min_mesh_faces, 1000)
            self.assertEqual(cfg.quality_min_gaussians, 10000)
            self.assertEqual(cfg.quality_min_collision_mesh_bytes, 1024)
            self.assertEqual(cfg.quality_min_segment_gaussians, 1)
            self.assertIs(cfg.segment, False)
            self.assertIsNone(cfg.vcar_config)

    def test_quality_threshold_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                make_cfg(root, quality_min_registered_fraction=0.0)
            with self.assertRaises(ValueError):
                make_cfg(root, quality_min_registered_fraction=1.5)
            with self.assertRaises(ValueError):
                make_cfg(root, quality_min_gaussians=0)
            with self.assertRaises(ValueError):
                make_cfg(root, quality_min_mesh_vertices=-1)


class ParsePlyHeaderTests(unittest.TestCase):
    def test_parse_ascii_ply_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.ply"
            write_ply_fixture(path, 123, 45)
            header = parse_ply_header(path)
            self.assertEqual(header["format"], "ascii")
            self.assertEqual(header["vertex_count"], 123)
            self.assertEqual(header["face_count"], 45)

    def test_parse_binary_ply_header_without_faces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            write_ply_fixture(path, 999, ply_format="binary_little_endian")
            header = parse_ply_header(path)
            self.assertEqual(header["vertex_count"], 999)
            self.assertEqual(header["face_count"], 0)

    def test_parse_binary_ply_header_with_binary_body(self):
        # A real binary PLY has non-ASCII body bytes immediately after
        # end_header, inside the reader's first chunk; the header parse
        # must stop at end_header instead of decoding the body.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            header_bytes = (
                b"ply\nformat binary_little_endian 1.0\n"
                b"element vertex 7\nelement face 3\nend_header\n"
            )
            path.write_bytes(header_bytes + bytes(range(256)) * 40)
            header = parse_ply_header(path)
            self.assertEqual(header["format"], "binary_little_endian")
            self.assertEqual(header["vertex_count"], 7)
            self.assertEqual(header["face_count"], 3)

    def test_parse_ply_header_rejects_non_ply(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.ply"
            path.write_bytes(b"not a ply file\n")
            with self.assertRaises(ValueError):
                parse_ply_header(path)

    def test_parse_ply_header_rejects_missing_end_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.ply"
            path.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 3\n")
            with self.assertRaises(ValueError):
                parse_ply_header(path)

    def test_parse_ply_header_rejects_missing_vertex_element(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.ply"
            path.write_bytes(b"ply\nformat ascii 1.0\nelement face 3\nend_header\n")
            with self.assertRaises(ValueError):
                parse_ply_header(path)


class ColmapRegisteredCountTests(unittest.TestCase):
    def test_count_from_images_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "images.bin").write_bytes(struct.pack("<Q", 42) + b"rest")
            self.assertEqual(count_colmap_registered_images(model), 42)

    def test_count_from_images_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "images.txt").write_text(
                "# Image list with two lines of data per image:\n"
                "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                "# Number of images: 7, mean observations per image: 12.0\n"
            )
            self.assertEqual(count_colmap_registered_images(model), 7)

    def test_count_missing_model_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                count_colmap_registered_images(Path(tmp))


def write_model_fixture(cfg, name: str, registered: int) -> Path:
    """A fake mapper model under sparse/<name> with a marker file.

    The images.bin header carries the registered count, exactly what
    count_colmap_registered_images reads; the marker file's content
    identifies which physical model a folder holds, so tests can prove a
    swap moved contents rather than rewriting them.
    """
    model = sparse_dir(cfg) / name
    model.mkdir(parents=True, exist_ok=True)
    (model / "images.bin").write_bytes(struct.pack("<Q", registered))
    (model / "marker.txt").write_text(f"model-{name}", encoding="utf-8")
    return model


class ColmapModelSelectionTests(unittest.TestCase):
    def test_single_model_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            write_model_fixture(cfg, "0", 12)
            result = select_largest_colmap_model(cfg)
            self.assertEqual(result["selected_model"], "0")
            self.assertEqual(result["registered_images"], 12)
            self.assertFalse(result["swapped"])
            model = sparse_model_dir(cfg)
            self.assertEqual(count_colmap_registered_images(model), 12)
            self.assertEqual(
                (model / "marker.txt").read_text(encoding="utf-8"), "model-0"
            )

    def test_largest_model_not_zero_is_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            write_model_fixture(cfg, "0", 2)
            write_model_fixture(cfg, "1", 68)
            write_model_fixture(cfg, "2", 10)
            result = select_largest_colmap_model(cfg)
            self.assertEqual(result["selected_model"], "1")
            self.assertEqual(result["registered_images"], 68)
            self.assertTrue(result["swapped"])
            # sparse/0 now holds model 1's contents.
            model0 = sparse_model_dir(cfg)
            self.assertEqual(count_colmap_registered_images(model0), 68)
            self.assertEqual(
                (model0 / "marker.txt").read_text(encoding="utf-8"), "model-1"
            )
            # The passed-over fragment is preserved untouched under the
            # selected model's old number, and model 2 is untouched.
            fragment = sparse_dir(cfg) / "1"
            self.assertEqual(count_colmap_registered_images(fragment), 2)
            self.assertEqual(
                (fragment / "marker.txt").read_text(encoding="utf-8"), "model-0"
            )
            other = sparse_dir(cfg) / "2"
            self.assertEqual(count_colmap_registered_images(other), 10)
            self.assertEqual(
                (other / "marker.txt").read_text(encoding="utf-8"), "model-2"
            )

    def test_largest_model_zero_is_a_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            write_model_fixture(cfg, "0", 68)
            write_model_fixture(cfg, "1", 2)
            result = select_largest_colmap_model(cfg)
            self.assertEqual(result["selected_model"], "0")
            self.assertFalse(result["swapped"])
            self.assertEqual(
                (sparse_model_dir(cfg) / "marker.txt").read_text(encoding="utf-8"),
                "model-0",
            )
            self.assertEqual(
                (sparse_dir(cfg) / "1" / "marker.txt").read_text(encoding="utf-8"),
                "model-1",
            )

    def test_zero_image_model_is_never_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            write_model_fixture(cfg, "0", 0)
            write_model_fixture(cfg, "1", 5)
            result = select_largest_colmap_model(cfg)
            self.assertEqual(result["selected_model"], "1")
            self.assertEqual(count_colmap_registered_images(sparse_model_dir(cfg)), 5)

    def test_all_models_empty_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            write_model_fixture(cfg, "0", 0)
            write_model_fixture(cfg, "1", 0)
            with self.assertRaises(RuntimeError):
                select_largest_colmap_model(cfg)


class QualityCheckTests(unittest.TestCase):
    def test_all_checks_pass_on_good_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            quality = run_quality_checks(cfg)
            self.assertIs(quality["passed"], True)
            self.assertIs(quality["skipped"], False)
            self.assertEqual(
                [entry["name"] for entry in quality["checks"]],
                [
                    "colmap_registered_fraction",
                    "high_quality_mesh_ply",
                    "high_quality_mesh_glb",
                    "splat_gaussian_count",
                    "collision_mesh_glb",
                    "segmentation_outputs",
                    "instance_recon_outputs",
                    "completion_outputs",
                ],
            )
            for entry in quality["checks"]:
                if entry["name"] in (
                    "segmentation_outputs",
                    "instance_recon_outputs",
                    "completion_outputs",
                ):
                    # No opt-in stage ran: skipped, not passed.
                    self.assertIsNone(entry["passed"], entry)
                    self.assertIs(entry["skipped"], True, entry)
                else:
                    self.assertIs(entry["passed"], True, entry)
                self.assertIn("measured", entry)
                self.assertIn("thresholds", entry)
            self.assertEqual(quality["summary"]["gaussian_count"], 20000)
            self.assertEqual(quality["summary"]["mesh_vertex_count"], 5000)
            self.assertEqual(quality["summary"]["mesh_face_count"], 4000)
            self.assertEqual(quality["summary"]["colmap_registered_images"], 9)
            self.assertEqual(quality["summary"]["colmap_extracted_images"], 10)
            self.assertEqual(quality["thresholds"]["quality_min_gaussians"], 10000)
            ensure_quality_passed(quality)  # must not raise

    def test_registered_fraction_too_low_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg, registered=2)  # 2 of 10 = 0.2, under 0.5
            quality = run_quality_checks(cfg)
            self.assertIs(quality["passed"], False)
            entry = check_by_name(quality, "colmap_registered_fraction")
            self.assertIs(entry["passed"], False)
            self.assertEqual(entry["measured"]["registered_images"], 2)
            self.assertAlmostEqual(entry["measured"]["registered_fraction"], 0.2)

    def test_registered_count_missing_model_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            (sparse_model_dir(cfg) / "images.bin").unlink()
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "colmap_registered_fraction")
            self.assertIs(entry["passed"], False)
            self.assertIsNone(entry["measured"]["registered_images"])

    def test_mesh_missing_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            mesh_out_path(cfg).unlink()
            quality = run_quality_checks(cfg)
            self.assertIs(check_by_name(quality, "high_quality_mesh_ply")["passed"], False)

    def test_mesh_empty_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            mesh_out_path(cfg).write_bytes(b"")
            quality = run_quality_checks(cfg)
            self.assertIs(check_by_name(quality, "high_quality_mesh_ply")["passed"], False)

    def test_mesh_malformed_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            mesh_out_path(cfg).write_bytes(b"this is not a ply file at all\n")
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "high_quality_mesh_ply")
            self.assertIs(entry["passed"], False)
            self.assertIsNotNone(entry["measured"]["error"])

    def test_mesh_too_few_vertices_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg, mesh_vertices=10)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "high_quality_mesh_ply")
            self.assertIs(entry["passed"], False)
            self.assertEqual(entry["measured"]["vertex_count"], 10)

    def test_mesh_too_few_faces_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg, mesh_faces=5)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "high_quality_mesh_ply")
            self.assertIs(entry["passed"], False)
            self.assertEqual(entry["measured"]["face_count"], 5)

    def test_splat_missing_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            splat_out_path(cfg).unlink()
            quality = run_quality_checks(cfg)
            self.assertIs(check_by_name(quality, "splat_gaussian_count")["passed"], False)

    def test_splat_too_few_gaussians_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg, gaussians=100)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "splat_gaussian_count")
            self.assertIs(entry["passed"], False)
            self.assertEqual(entry["measured"]["gaussian_count"], 100)

    def test_splat_malformed_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            splat_out_path(cfg).write_bytes(b"garbage\n")
            quality = run_quality_checks(cfg)
            self.assertIs(check_by_name(quality, "splat_gaussian_count")["passed"], False)

    def test_collision_missing_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            collision_out_path(cfg).unlink()
            quality = run_quality_checks(cfg)
            self.assertIs(check_by_name(quality, "collision_mesh_glb")["passed"], False)

    def test_collision_empty_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            collision_out_path(cfg).write_bytes(b"")
            quality = run_quality_checks(cfg)
            self.assertIs(check_by_name(quality, "collision_mesh_glb")["passed"], False)

    def test_collision_too_small_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg, glb_bytes=512)  # valid GLB, under 1024 floor
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "collision_mesh_glb")
            self.assertIs(entry["passed"], False)
            self.assertEqual(entry["measured"]["size_bytes"], 512)

    def test_collision_bad_magic_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            write_glb_fixture(collision_out_path(cfg), 2048, magic=b"XXXX")
            quality = run_quality_checks(cfg)
            self.assertIs(check_by_name(quality, "collision_mesh_glb")["passed"], False)

    def test_collision_declared_length_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            write_glb_fixture(collision_out_path(cfg), 2048, declared_length=9999)
            quality = run_quality_checks(cfg)
            self.assertIs(check_by_name(quality, "collision_mesh_glb")["passed"], False)

    def test_ensure_quality_passed_raises_naming_failed_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg, registered=1, gaussians=3)
            quality = run_quality_checks(cfg)
            with self.assertRaises(RuntimeError) as caught:
                ensure_quality_passed(quality)
            message = str(caught.exception)
            self.assertIn("colmap_registered_fraction", message)
            self.assertIn("splat_gaussian_count", message)

    def test_dry_run_metadata_records_quality_checks_as_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_cfg(root, input_path=input_dir)
            cfg.nerficg_dir.mkdir(parents=True)
            result = run_pipeline(cfg, dry_run=True)
            quality = result["quality_checks"]
            self.assertIs(quality["skipped"], True)
            self.assertIsNone(quality["passed"])
            self.assertEqual(quality["checks"], [])
            self.assertIn("quality_min_gaussians", quality["thresholds"])
            on_disk = json.loads((cfg.output_dir / "metadata.json").read_text())
            self.assertEqual(on_disk["quality_checks"], quality)


def write_vcar_config_fixture(path: Path, objects) -> None:
    """Write a VCAR prompt configuration fixture in VCAR's own format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["scene_name,object_name,prompt"]
    for obj in objects:
        lines.append(f"room,{obj},a {obj}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_segmented_outputs(cfg: Config, objects=("chair", "table"),
                           summary: bool = True) -> None:
    """Add a passing segmentation output set for cfg on top of good outputs."""
    for obj in objects:
        write_ply_fixture(
            segmentation_out_dir(cfg) / f"object_{obj}.ply", 250,
            ply_format="binary_little_endian",
        )
    if summary:
        segmentation_summary_out_path(cfg).parent.mkdir(parents=True, exist_ok=True)
        segmentation_summary_out_path(cfg).write_text(
            "scene,object,score\nroom,chair,0.9\n", encoding="utf-8"
        )


class GlbMeshCheckTests(unittest.TestCase):
    def test_parse_glb_mesh_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.glb"
            write_glb_mesh_fixture(path, 1234, 567)
            counts = parse_glb_mesh_counts(path)
            self.assertEqual(counts["vertex_count"], 1234)
            self.assertEqual(counts["triangle_count"], 567)

    def test_parse_glb_bad_magic_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.glb"
            write_glb_fixture(path, 2048, magic=b"junk")
            with self.assertRaises(ValueError):
                parse_glb_mesh_counts(path)

    def test_parse_glb_declared_length_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.glb"
            write_glb_fixture(path, 2048, declared_length=9999)
            with self.assertRaises(ValueError):
                parse_glb_mesh_counts(path)

    def test_glb_check_passes_and_matches_ply(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "high_quality_mesh_glb")
            self.assertIs(entry["passed"], True, entry)
            self.assertIs(entry["measured"]["counts_match"], True)
            self.assertEqual(quality["summary"]["mesh_glb_vertex_count"], 5000)
            self.assertEqual(quality["summary"]["mesh_glb_triangle_count"], 4000)
            self.assertIs(quality["summary"]["mesh_counts_match"], True)

    def test_glb_missing_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            mesh_glb_out_path(cfg).unlink()
            quality = run_quality_checks(cfg)
            self.assertIs(
                check_by_name(quality, "high_quality_mesh_glb")["passed"], False
            )
            self.assertIs(quality["passed"], False)

    def test_glb_vertex_mismatch_with_ply_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            write_glb_mesh_fixture(mesh_glb_out_path(cfg), 4999, 4000)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "high_quality_mesh_glb")
            self.assertIs(entry["passed"], False)
            self.assertIs(entry["measured"]["counts_match"], False)
            self.assertIn("DO NOT match", entry["detail"])

    def test_glb_triangle_mismatch_with_ply_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            write_glb_mesh_fixture(mesh_glb_out_path(cfg), 5000, 3999)
            quality = run_quality_checks(cfg)
            self.assertIs(
                check_by_name(quality, "high_quality_mesh_glb")["passed"], False
            )

    def test_glb_under_floor_fails_even_when_counts_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg, mesh_vertices=500, mesh_faces=400)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "high_quality_mesh_glb")
            self.assertIs(entry["passed"], False)
            self.assertIs(entry["measured"]["counts_match"], True)

    def test_glb_malformed_json_chunk_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            mesh_glb_out_path(cfg).write_bytes(b"glTF" + b"\x00" * 64)
            quality = run_quality_checks(cfg)
            self.assertIs(
                check_by_name(quality, "high_quality_mesh_glb")["passed"], False
            )


def cleanup_result_fixture(vertices_after=5000, faces_after=4000,
                           enabled=True, skipped=False):
    """A Phase 7 mesh_cleanup result dict, in the shipped shape."""
    return {
        "enabled": enabled,
        "skipped": skipped,
        "reason": None if not skipped else "cleanup disabled",
        "vertices_before": 6000,
        "faces_before": 5000,
        "vertices_after": vertices_after if not skipped else None,
        "faces_after": faces_after if not skipped else None,
        "thresholds": {
            "outlier_sigma": 5.0,
            "min_component_vertices": 10,
            "min_component_fraction": 0.01,
        },
    }


class CleanupCrossCheckTests(unittest.TestCase):
    def test_cross_check_match_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)  # mesh PLY is 5000 vertices, 4000 faces
            quality = run_quality_checks(cfg, mesh_cleanup=cleanup_result_fixture())
            entry = check_by_name(quality, "high_quality_mesh_ply")
            self.assertIs(entry["passed"], True, entry)
            self.assertEqual(entry["measured"]["cleanup_cross_check"], "match")
            self.assertIs(quality["summary"]["mesh_cleanup_counts_match"], True)

    def test_cross_check_mismatch_fails_mesh_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            quality = run_quality_checks(
                cfg, mesh_cleanup=cleanup_result_fixture(vertices_after=4999)
            )
            entry = check_by_name(quality, "high_quality_mesh_ply")
            self.assertIs(entry["passed"], False)
            self.assertEqual(entry["measured"]["cleanup_cross_check"], "mismatch")
            self.assertIs(quality["summary"]["mesh_cleanup_counts_match"], False)
            self.assertIs(quality["passed"], False)
            with self.assertRaises(RuntimeError) as caught:
                ensure_quality_passed(quality)
            self.assertIn("high_quality_mesh_ply", str(caught.exception))

    def test_cross_check_skipped_when_cleanup_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            quality = run_quality_checks(
                cfg, mesh_cleanup=cleanup_result_fixture(skipped=True)
            )
            entry = check_by_name(quality, "high_quality_mesh_ply")
            self.assertIs(entry["passed"], True, entry)
            self.assertEqual(entry["measured"]["cleanup_cross_check"], "skipped")
            self.assertIsNone(quality["summary"]["mesh_cleanup_counts_match"])

    def test_cross_check_skipped_when_cleanup_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            quality = run_quality_checks(
                cfg,
                mesh_cleanup=cleanup_result_fixture(enabled=False, skipped=True),
            )
            entry = check_by_name(quality, "high_quality_mesh_ply")
            self.assertIs(entry["passed"], True, entry)
            self.assertEqual(entry["measured"]["cleanup_cross_check"], "skipped")

    def test_cross_check_not_run_without_cleanup_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "high_quality_mesh_ply")
            self.assertIs(entry["passed"], True, entry)
            self.assertEqual(entry["measured"]["cleanup_cross_check"], "not_run")
            self.assertIsNone(quality["summary"]["mesh_cleanup_counts_match"])


class SegmentationCheckTests(unittest.TestCase):
    def _segmented_cfg(self, root: Path, objects=("chair", "table")) -> Config:
        config_path = root / "vcar_config.csv"
        write_vcar_config_fixture(config_path, objects)
        return make_cfg(root, segment=True, vcar_config=config_path)

    def test_configured_objects_read_in_config_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._segmented_cfg(Path(tmp), objects=("lamp", "chair"))
            self.assertEqual(configured_segmentation_objects(cfg), ["lamp", "chair"])

    def test_configured_objects_missing_config_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), segment=True, vcar_config=Path(tmp) / "no.csv")
            with self.assertRaises(ValueError):
                configured_segmentation_objects(cfg)

    def test_segmentation_skipped_when_not_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            make_good_outputs(cfg)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "segmentation_outputs")
            self.assertIsNone(entry["passed"])
            self.assertIs(entry["skipped"], True)
            self.assertIs(quality["passed"], True)  # a skip is not a failure
            self.assertEqual(quality["summary"]["segmentation_enabled"], False)
            ensure_quality_passed(quality)  # must not raise

    def test_segmentation_passes_on_complete_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._segmented_cfg(root)
            make_good_outputs(cfg)
            make_segmented_outputs(cfg)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "segmentation_outputs")
            self.assertIs(entry["passed"], True, entry)
            self.assertIs(quality["passed"], True)
            self.assertEqual(quality["summary"]["segmentation_expected_objects"], 2)
            self.assertEqual(quality["summary"]["segmentation_present_objects"], 2)

    def test_segmentation_missing_object_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._segmented_cfg(root)
            make_good_outputs(cfg)
            make_segmented_outputs(cfg, objects=("chair",))  # table missing
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "segmentation_outputs")
            self.assertIs(entry["passed"], False)
            self.assertIs(quality["passed"], False)
            with self.assertRaises(RuntimeError) as caught:
                ensure_quality_passed(quality)
            self.assertIn("segmentation_outputs", str(caught.exception))

    def test_segmentation_empty_object_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._segmented_cfg(root)
            make_good_outputs(cfg)
            make_segmented_outputs(cfg)
            (segmentation_out_dir(cfg) / "object_table.ply").write_bytes(b"")
            quality = run_quality_checks(cfg)
            self.assertIs(
                check_by_name(quality, "segmentation_outputs")["passed"], False
            )

    def test_segmentation_zero_gaussian_object_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._segmented_cfg(root)
            make_good_outputs(cfg)
            make_segmented_outputs(cfg)
            write_ply_fixture(segmentation_out_dir(cfg) / "object_table.ply", 0)
            quality = run_quality_checks(cfg)
            self.assertIs(
                check_by_name(quality, "segmentation_outputs")["passed"], False
            )

    def test_segmentation_malformed_object_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._segmented_cfg(root)
            make_good_outputs(cfg)
            make_segmented_outputs(cfg)
            (segmentation_out_dir(cfg) / "object_chair.ply").write_bytes(b"junk\n")
            quality = run_quality_checks(cfg)
            self.assertIs(
                check_by_name(quality, "segmentation_outputs")["passed"], False
            )

    def test_segmentation_missing_summary_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._segmented_cfg(root)
            make_good_outputs(cfg)
            make_segmented_outputs(cfg, summary=False)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "segmentation_outputs")
            self.assertIs(entry["passed"], False)
            self.assertIsNotNone(entry["measured"]["summary_file"]["error"])

    def test_segmentation_missing_config_file_fails_check_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_cfg(root, segment=True, vcar_config=root / "gone.csv")
            make_good_outputs(cfg)
            quality = run_quality_checks(cfg)
            entry = check_by_name(quality, "segmentation_outputs")
            self.assertIs(entry["passed"], False)
            self.assertIsNotNone(entry["measured"]["error"])


# ---------------------------------------------------------------------------
# Phase 6 tests (added by the union merge with the phase6-glb branch)
# ---------------------------------------------------------------------------


def write_ascii_tetrahedron_ply(path: Path) -> None:
    """A 4-vertex, 4-face ASCII PLY test fixture (a tetrahedron)."""
    path.write_text(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 4\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "element face 4\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
        "0 0 0 0 0 1\n"
        "1 0 0 0 0 1\n"
        "0 1 0 0 0 1\n"
        "0 0 1 0 0 1\n"
        "3 0 2 1\n"
        "3 0 1 3\n"
        "3 1 2 3\n"
        "3 2 0 3\n",
        encoding="ascii",
    )


def write_binary_cube_ply(path: Path) -> None:
    """An 8-vertex, 6-quad-face binary little-endian PLY fixture.

    No normals in the file, so conversion must compute them. The quad
    faces must fan-triangulate to 12 triangles with no vertex added.
    """
    vertices = [
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (1.0, 1.0, 0.0),
    ]
    faces = [
        (0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0),
    ]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "element vertex 8\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "element face 6\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    body = bytearray()
    for vertex in vertices:
        body.extend(struct.pack("<fff", *vertex))
    for face in faces:
        body.extend(struct.pack("<B", len(face)))
        body.extend(struct.pack("<" + "i" * len(face), *face))
    path.write_bytes(header + bytes(body))


def parse_glb(path: Path):
    """Parse a GLB container. Returns (header, gltf_json, bin_chunk)."""
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    header = {"magic": magic, "version": version, "length": length, "file_size": len(data)}
    json_length, json_type = struct.unpack_from("<I4s", data, 12)
    gltf = json.loads(data[20:20 + json_length])
    bin_offset = 20 + json_length
    bin_length, bin_type = struct.unpack_from("<I4s", data, bin_offset)
    bin_chunk = data[bin_offset + 8:bin_offset + 8 + bin_length]
    return header, gltf, bin_chunk, json_type, bin_type


class MeshToGlbTests(unittest.TestCase):
    def test_glb_output_paths_match_plan_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            self.assertEqual(mesh_glb_out_path(cfg).name, "high_quality_mesh.glb")
            self.assertEqual(mesh_glb_out_path(cfg).parent.name, "geometry")
            # The PLY is retained beside the GLB under its Phase 1 name.
            self.assertEqual(mesh_out_path(cfg).name, "high_quality_mesh.ply")
            paths = output_paths(cfg)
            self.assertTrue(paths["high_quality_mesh"].endswith("high_quality_mesh.glb"))
            self.assertTrue(paths["high_quality_mesh_glb"].endswith("high_quality_mesh.glb"))
            self.assertTrue(paths["high_quality_mesh_ply"].endswith("high_quality_mesh.ply"))

    def test_convert_ascii_ply_produces_valid_glb_and_preserves_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "mesh.ply"
            target = root / "mesh.glb"
            write_ascii_tetrahedron_ply(source)

            vertex_count, face_count, triangle_count = convert_ply_to_glb(source, target)

            self.assertEqual((vertex_count, face_count, triangle_count), (4, 4, 4))
            header, gltf, bin_chunk, json_type, bin_type = parse_glb(target)
            # Valid GLB container: magic, version, declared length.
            self.assertEqual(header["magic"], b"glTF")
            self.assertEqual(header["version"], 2)
            self.assertEqual(header["length"], header["file_size"])
            # First chunk is JSON, second is BIN, lengths line up.
            self.assertEqual(json_type, b"JSON")
            self.assertEqual(bin_type, b"BIN\x00")
            self.assertEqual(gltf["asset"]["version"], "2.0")
            self.assertEqual(gltf["buffers"][0]["byteLength"], len(bin_chunk))
            # Counts survive in the accessors: 4 positions, 4 normals,
            # 4 triangles times 3 indices.
            accessors = gltf["accessors"]
            position_accessor = accessors[gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
            self.assertEqual(position_accessor["count"], 4)
            self.assertEqual(position_accessor["type"], "VEC3")
            normal_accessor = accessors[gltf["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]]
            self.assertEqual(normal_accessor["count"], 4)
            index_accessor = accessors[gltf["meshes"][0]["primitives"][0]["indices"]]
            self.assertEqual(index_accessor["count"], 12)
            # Positions survive exactly, in order.
            view = gltf["bufferViews"][position_accessor["bufferView"]]
            positions = struct.unpack_from("<12f", bin_chunk, view["byteOffset"])
            self.assertEqual(positions, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    def test_convert_binary_ply_preserves_vertices_and_triangulates_faces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "mesh.ply"
            target = root / "mesh.glb"
            write_binary_cube_ply(source)

            vertex_count, face_count, triangle_count = convert_ply_to_glb(source, target)

            # 6 quad faces fan-triangulate to 12 triangles; no vertex
            # is added, removed, or reordered.
            self.assertEqual((vertex_count, face_count, triangle_count), (8, 6, 12))
            header, gltf, _bin, _jt, _bt = parse_glb(target)
            self.assertEqual(header["length"], header["file_size"])
            primitive = gltf["meshes"][0]["primitives"][0]
            self.assertEqual(gltf["accessors"][primitive["attributes"]["POSITION"]]["count"], 8)
            # The source carried no normals, so the converter computed
            # one normal per vertex.
            self.assertEqual(gltf["accessors"][primitive["attributes"]["NORMAL"]]["count"], 8)
            self.assertEqual(gltf["accessors"][primitive["indices"]]["count"], 36)

    def test_convert_missing_ply_raises_file_not_found_naming_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "no-such-mesh.ply"
            with self.assertRaises(FileNotFoundError) as raised:
                convert_ply_to_glb(missing, root / "out.glb")
            self.assertIn("no-such-mesh.ply", str(raised.exception))

    def test_convert_non_ply_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "mesh.ply"
            source.write_bytes(b"this is not a ply file\n")
            with self.assertRaises(ValueError):
                convert_ply_to_glb(source, root / "out.glb")


# ---------------------------------------------------------------------------
# Phase 7 tests (added by the union merge with the phase7-cleanup branch)
# ---------------------------------------------------------------------------


def grid_mesh(origin=(0.0, 0.0, 0.0), size=5, spacing=1.0):
    """A triangulated square grid fixture, built by this test code.

    Returns (positions, faces) with size*size vertices. This is a
    synthetic unit-test fixture, not a real capture.
    """
    ox, oy, oz = origin
    positions = []
    for row in range(size):
        for col in range(size):
            positions.append((ox + col * spacing, oy + row * spacing, oz))
    faces = []
    for row in range(size - 1):
        for col in range(size - 1):
            a = row * size + col
            b, c, d = a + 1, a + size, a + size + 1
            faces.append((a, b, d))
            faces.append((a, d, c))
    return positions, faces


def write_ascii_ply(path, positions, faces):
    """Write a minimal ascii PLY fixture mesh."""
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(positions)}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for x, y, z in positions:
        lines.append(f"{x} {y} {z}")
    for face in faces:
        lines.append("3 " + " ".join(str(v) for v in face))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def combine(*meshes):
    positions, faces = [], []
    for pos, fac in meshes:
        offset = len(positions)
        positions.extend(pos)
        faces.extend(tuple(v + offset for v in face) for face in fac)
    return positions, faces


class MeshCleanupTests(unittest.TestCase):
    def test_outliers_removed_main_body_untouched(self):
        # Main body: 5x5 grid at the origin (25 vertices, 32 faces).
        # Outlier: a 4x4 grid (16 vertices, so NOT a small component:
        # the floor is max(10, 1% of 25) = 10) placed 100 units away.
        # Only the outlier rule can drop it.
        main = grid_mesh(size=5)
        far = grid_mesh(origin=(100.0, 100.0, 100.0), size=4)
        positions, faces = combine(main, far)
        keep_v, keep_f, stats = clean_mesh(positions, faces)
        self.assertEqual(stats["vertices_before"], 41)
        self.assertEqual(stats["faces_before"], 50)
        self.assertEqual(stats["outlier_vertices_removed"], 16)
        self.assertEqual(stats["outlier_faces_removed"], 18)
        self.assertEqual(stats["components_dropped_outlier"], 1)
        self.assertEqual(stats["components_dropped_small"], 0)
        self.assertEqual(stats["vertices_after"], 25)
        self.assertEqual(stats["faces_after"], 32)
        # The main body is untouched: exactly its vertices and faces.
        self.assertEqual(keep_v, list(range(25)))
        self.assertEqual(keep_f, list(range(32)))
        self.assertEqual([positions[v] for v in keep_v], list(main[0]))

    def test_small_components_dropped_largest_kept(self):
        # Main body: 5x5 grid. Small component: one triangle (3
        # vertices, below the 10 vertex floor) placed close to the
        # main body, so the outlier rule must NOT drop it; only the
        # small component rule can.
        main = grid_mesh(size=5)
        small_positions = [(0.5, 0.5, 0.1), (1.5, 0.5, 0.1), (0.5, 1.5, 0.1)]
        small_faces = [(0, 1, 2)]
        positions, faces = combine(main, (small_positions, small_faces))
        keep_v, keep_f, stats = clean_mesh(positions, faces)
        self.assertEqual(stats["outlier_vertices_removed"], 0)
        self.assertEqual(stats["small_component_vertices_removed"], 3)
        self.assertEqual(stats["small_component_faces_removed"], 1)
        self.assertEqual(stats["components_dropped_small"], 1)
        self.assertEqual(stats["vertices_after"], 25)
        self.assertEqual(stats["faces_after"], 32)
        self.assertEqual(keep_v, list(range(25)))

    def test_components_after_counts_multiple_dropped_small(self):
        # Main body plus two close small triangles and two isolated
        # vertices (each isolated vertex is its own component). All
        # four extra components are below the size floor and close to
        # the main body, so only the small rule drops them. This pins
        # components_after when several whole components are dropped,
        # which the performance fix derives without a third grouping.
        main = grid_mesh(size=5)
        tri1 = ([(0.5, 0.5, 0.1), (1.5, 0.5, 0.1), (0.5, 1.5, 0.1)],
                [(0, 1, 2)])
        tri2 = ([(2.5, 2.5, 0.1), (3.5, 2.5, 0.1), (2.5, 3.5, 0.1)],
                [(0, 1, 2)])
        positions, faces = combine(main, tri1, tri2)
        positions = positions + [(0.2, 0.2, 0.1), (3.8, 3.8, 0.1)]
        keep_v, keep_f, stats = clean_mesh(positions, faces)
        self.assertEqual(stats["components_before"], 5)
        self.assertEqual(stats["outlier_vertices_removed"], 0)
        self.assertEqual(stats["small_component_vertices_removed"], 8)
        self.assertEqual(stats["components_dropped_small"], 4)
        self.assertEqual(stats["components_after"], 1)
        self.assertEqual(stats["vertices_after"], 25)
        self.assertEqual(stats["faces_after"], 32)
        self.assertEqual(keep_v, list(range(25)))
        self.assertEqual(keep_f, list(range(32)))

    def test_clean_mesh_passes_through_unchanged(self):
        positions, faces = grid_mesh(size=5)
        keep_v, keep_f, stats = clean_mesh(positions, faces)
        self.assertEqual(keep_v, list(range(25)))
        self.assertEqual(keep_f, list(range(32)))
        self.assertEqual(stats["vertices_after"], stats["vertices_before"])
        self.assertEqual(stats["faces_after"], stats["faces_before"])
        self.assertEqual(stats["outlier_vertices_removed"], 0)
        self.assertEqual(stats["small_component_vertices_removed"], 0)
        self.assertEqual(stats["components_before"], 1)
        self.assertEqual(stats["components_after"], 1)

    def test_clean_mesh_file_roundtrip_and_clean_file_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_cfg(root)
            # Dirty file: outlier component is removed on disk and
            # the result parses back with the after counts.
            main = grid_mesh(size=5)
            far = grid_mesh(origin=(100.0, 100.0, 100.0), size=4)
            positions, faces = combine(main, far)
            dirty = root / "dirty.ply"
            write_ascii_ply(dirty, positions, faces)
            result = clean_mesh_file(dirty, cfg)
            self.assertEqual(result["vertices_after"], 25)
            reparsed = read_ply_mesh(dirty)
            self.assertEqual(len(reparsed.vertices), 25)
            self.assertEqual(len(reparsed.faces), 32)
            # Clean file: counts pass through and bytes are unchanged.
            clean = root / "clean.ply"
            write_ascii_ply(clean, main[0], main[1])
            before = clean.read_bytes()
            result = clean_mesh_file(clean, cfg)
            self.assertEqual(result["vertices_after"], 25)
            self.assertEqual(clean.read_bytes(), before)

    def test_binary_ply_cleanup_roundtrip(self):
        # The TSDF stage delivers a binary PLY, so the file path must work in
        # binary_little_endian as well as ascii, preserving the
        # vertex property shape.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_cfg(root)
            main = grid_mesh(size=5)
            far = grid_mesh(origin=(100.0, 100.0, 100.0), size=4)
            positions, faces = combine(main, far)
            mesh = PlyMesh(
                "binary_little_endian", [],
                [("x", ("scalar", "float")), ("y", ("scalar", "float")),
                 ("z", ("scalar", "float"))],
                [("vertex_indices", ("list", "uchar", "int"))],
                [[x, y, z] for x, y, z in positions],
                [[list(face)] for face in faces],
            )
            target = root / "binary.ply"
            write_ply_mesh(target, mesh)
            result = clean_mesh_file(target, cfg)
            self.assertEqual(result["vertices_after"], 25)
            self.assertEqual(result["faces_after"], 32)
            reparsed = read_ply_mesh(target)
            self.assertEqual(reparsed.format, "binary_little_endian")
            self.assertEqual(len(reparsed.vertices), 25)
            self.assertEqual(len(reparsed.faces), 32)

    def test_dry_run_records_skipped_mesh_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_cfg(root, input_path=input_dir)
            result = run_pipeline(cfg, dry_run=True)
            self.assertIn("mesh_cleanup", result)
            self.assertIs(result["mesh_cleanup"]["skipped"], True)
            self.assertEqual(
                result["mesh_cleanup"]["thresholds"]["outlier_sigma"], 5.0)
            self.assertIn("mesh_cleanup", result["stage_durations_seconds"])


# ---------------------------------------------------------------------------
# Phase 8 tests (added by the union merge with the phase8-metadata branch)
# ---------------------------------------------------------------------------


class PlyCountsTests(unittest.TestCase):
    def _write_ply(self, root: Path, name: str, header: str) -> Path:
        path = root / name
        path.write_bytes(header.encode("ascii") + b"\x00\x01\x02\x03")
        return path

    def test_read_ply_counts_vertex_and_face(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_ply(
                Path(tmp),
                "mesh.ply",
                "ply\nformat binary_little_endian 1.0\n"
                "element vertex 123\nproperty float x\n"
                "element face 45\nproperty list uchar int vertex_indices\n"
                "end_header\n",
            )
            self.assertEqual(read_ply_counts(path), (123, 45))

    def test_read_ply_counts_missing_face_counts_as_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_ply(
                Path(tmp),
                "splat.ply",
                "ply\nformat binary_little_endian 1.0\n"
                "element vertex 999\nproperty float x\nend_header\n",
            )
            self.assertEqual(read_ply_counts(path), (999, 0))

    def test_read_ply_counts_rejects_non_ply(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_ply(Path(tmp), "bad.ply", "not a ply file\n")
            with self.assertRaises(ValueError):
                read_ply_counts(path)

    def test_read_ply_counts_rejects_missing_vertex(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_ply(
                Path(tmp),
                "bad.ply",
                "ply\nformat ascii 1.0\nelement face 3\nend_header\n",
            )
            with self.assertRaises(ValueError):
                read_ply_counts(path)


class MetadataContractTests(unittest.TestCase):
    def test_base_metadata_records_fps_total_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), fps=3.5)
            counts = {
                "gaussian_count": 50000,
                "mesh_vertex_count": 20000,
                "mesh_triangle_count": 39000,
                "mesh_face_count": 39000,
            }
            metadata = _base_metadata(
                cfg, False, {"fastergs_train": 10.0, "collision": 2.5}, counts=counts
            )
            self.assertEqual(metadata["trainer"], "FasterGS")
            self.assertIn("TSDF", metadata["mesh_route"])
            self.assertEqual(metadata["image_scale_factor"], 0.5)
            self.assertEqual(metadata["fps"], 3.5)
            self.assertEqual(metadata["total_duration_seconds"], 12.5)
            self.assertEqual(metadata["gaussian_count"], 50000)
            self.assertEqual(metadata["mesh_vertex_count"], 20000)
            self.assertEqual(metadata["mesh_triangle_count"], 39000)
            self.assertEqual(
                metadata["mesh_triangle_count"], metadata["mesh_face_count"]
            )

    def test_base_metadata_counts_default_to_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            metadata = _base_metadata(cfg, True, {"fastergs_train": 0.0})
            for key in (
                "gaussian_count",
                "mesh_vertex_count",
                "mesh_triangle_count",
                "mesh_face_count",
            ):
                self.assertIn(key, metadata)
                self.assertIsNone(metadata[key], key)
            self.assertEqual(metadata["fps"], cfg.fps)
            self.assertEqual(metadata["total_duration_seconds"], 0.0)

    def test_dry_run_metadata_carries_null_counts_and_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_cfg(root, input_path=input_dir)
            result = run_pipeline(cfg, dry_run=True)
            self.assertIsNone(result["gaussian_count"])
            self.assertIsNone(result["mesh_triangle_count"])
            self.assertEqual(result["fps"], cfg.fps)
            self.assertEqual(result["total_duration_seconds"], 0.0)


class MeshCleanupFastPathTests(unittest.TestCase):
    """Fast path (numpy/scipy) must match the pure-Python code exactly."""

    def setUp(self):
        import orchestrator
        self.orch = orchestrator
        if orchestrator._fast_libs() is None:
            self.skipTest("numpy/scipy not installed; fallback only")

    def test_fast_and_pure_agree_on_fixtures(self):
        main = grid_mesh(size=5)
        far = grid_mesh(origin=(100.0, 0.0, 0.0), size=5)
        positions, faces = combine(main, far)
        positions = positions + [(0.2, 0.2, 0.1), (3.8, 3.8, 0.1)]
        for params in ((5.0, 10, 0.01), (1.0, 3, 0.1)):
            pure = self.orch._clean_mesh_pure(
                positions, faces, *params)
            fast = self.orch._clean_mesh_fast(
                positions, faces, *params)
            self.assertIsNotNone(fast)
            self.assertEqual(pure, fast)
            with unittest.mock.patch.dict(
                    "os.environ", {"SPLAT2WORLD_CLEANUP_FAST": "0"}):
                self.assertEqual(pure, self.orch.clean_mesh(
                    positions, faces, *params))

    def test_parallel_connected_components_match_pure(self):
        # 300x300 grid: 356k star edges, above the parallel threshold,
        # plus a separate small grid and isolated vertices.
        size = 300
        positions, faces = grid_mesh(size=size)
        small = grid_mesh(origin=(500.0, 0.0, 0.0), size=4)
        positions, faces = combine((positions, faces), small)
        positions = positions + [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0)]
        libs = self.orch._fast_libs()
        np = libs[0]
        faces_arr = np.asarray(faces, dtype=np.int64)
        labels, workers = self.orch._cc_labels_fast(
            libs, len(positions), faces_arr, 4)
        self.assertGreater(workers, 1)
        groups = {}
        for vertex, label in enumerate(labels.tolist()):
            groups.setdefault(label, []).append(vertex)
        fast_groups = sorted(groups.values())
        pure_groups = sorted(self.orch._connected_components(
            len(positions), faces))
        self.assertEqual(pure_groups, fast_groups)

    def test_binary_file_fast_path_bytes_match_pure(self):
        main = grid_mesh(size=5)
        far = grid_mesh(origin=(100.0, 0.0, 0.0), size=5)
        positions, faces = combine(main, far)
        outputs = []
        for forced_pure in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "mesh.ply"
                mesh = PlyMesh(
                    "binary_little_endian", [],
                    [("x", ("scalar", "float")), ("y", ("scalar", "float")),
                     ("z", ("scalar", "float"))],
                    [("vertex_indices", ("list", "uchar", "int"))],
                    [[x, y, z] for x, y, z in positions],
                    [[list(face)] for face in faces])
                write_ply_mesh(target, mesh)
                cfg = make_cfg(Path(tmp))
                env = {"SPLAT2WORLD_CLEANUP_FAST": "0"} if forced_pure else {}
                with unittest.mock.patch.dict("os.environ", env):
                    result = clean_mesh_file(target, cfg)
                outputs.append((result, target.read_bytes()))
        self.assertEqual(outputs[0], outputs[1])




class ReviewRemediationP1Tests(unittest.TestCase):
    """Regression tests for the 2026-11-30 code review, Priority 1."""

    def test_output_counts_unreadable_ply_records_none_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_cfg(root)
            # Neither exported PLY exists: _output_counts must record
            # None counts, never raise, so metadata.json is written
            # before ensure_quality_passed raises (review 2.1).
            counts = orchestrator._output_counts(cfg)
            self.assertIsNone(counts["gaussian_count"])
            self.assertIsNone(counts["mesh_vertex_count"])
            self.assertIsNone(counts["mesh_face_count"])
            # And with a corrupt splat and a good mesh, only the
            # corrupt side is None.
            mesh_path = orchestrator.mesh_out_path(cfg)
            mesh_path.parent.mkdir(parents=True, exist_ok=True)
            write_binary_cube_ply(mesh_path)
            splat_path = orchestrator.splat_out_path(cfg)
            splat_path.parent.mkdir(parents=True, exist_ok=True)
            splat_path.write_bytes(b"not a ply")
            counts = orchestrator._output_counts(cfg)
            self.assertIsNone(counts["gaussian_count"])
            self.assertEqual(counts["mesh_vertex_count"], 8)

    def test_check_tsdf_python_imports_missing_module_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            failed = unittest.mock.Mock(returncode=1, stderr="ModuleNotFoundError: No module named 'plyfile'", stdout="")
            with unittest.mock.patch.object(orchestrator.subprocess, "run", return_value=failed):
                with self.assertRaises(FileNotFoundError) as caught:
                    orchestrator.check_tsdf_python_imports(cfg)
            self.assertIn("plyfile", str(caught.exception))

    def test_check_tsdf_python_imports_ok_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            ok = unittest.mock.Mock(returncode=0, stderr="", stdout="")
            with unittest.mock.patch.object(orchestrator.subprocess, "run", return_value=ok) as run:
                orchestrator.check_tsdf_python_imports(cfg)
            self.assertIn("plyfile", run.call_args[0][0][2])

    def test_spike_on_main_body_does_not_shield_outlier_component(self):
        # 20x20 main grid, one spike vertex 100 units out attached to
        # it, and a separate 4x4 component 50 units away. The spike
        # must not inflate the component threshold (review 2.4): the
        # separate component is dropped as an outlier.
        main = grid_mesh(size=20)
        positions = list(main[0]) + [(100.0, 10.0, 0.0)]
        faces = list(main[1]) + [(0, 1, len(main[0]))]
        mid = grid_mesh(origin=(50.0, 0.0, 0.0), size=4)
        positions, faces = combine((positions, faces), mid)
        _keep_v, _keep_f, stats = clean_mesh(positions, faces)
        self.assertEqual(stats["components_dropped_outlier"], 1)
        self.assertEqual(stats["outlier_vertices_removed"], 17)




class ReviewRemediationP2Tests(unittest.TestCase):
    """Regression tests for the 2026-11-30 code review, Priority 2."""

    def _vcar_cfg_with_csv(self, root: Path, rows: str):
        cfg = make_vcar_cfg(root)
        cfg.vcar_config.write_text(
            "scene_name,object_name\n" + rows, encoding="utf-8")
        return cfg

    def test_vcar_targets_reject_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._vcar_cfg_with_csv(Path(tmp), "../evil,chair\n")
            with self.assertRaises(ValueError):
                orchestrator.read_vcar_targets(cfg)
            cfg = self._vcar_cfg_with_csv(Path(tmp), "scene,../../evil\n")
            with self.assertRaises(ValueError):
                orchestrator.read_vcar_targets(cfg)
            cfg = self._vcar_cfg_with_csv(Path(tmp), "scene,C:\\evil\n")
            with self.assertRaises(ValueError):
                orchestrator.read_vcar_targets(cfg)

    def test_vcar_targets_accept_plain_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._vcar_cfg_with_csv(Path(tmp), "living_room,chair\n")
            self.assertEqual(
                orchestrator.read_vcar_targets(cfg),
                [("living_room", "chair")])
            self.assertEqual(
                orchestrator.configured_segmentation_objects(cfg), ["chair"])

    def test_write_metadata_is_atomic_and_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_cfg(root)
            metadata = {"probe": 1}
            result = orchestrator._write_metadata(cfg, metadata)
            path = orchestrator.metadata_path(cfg)
            self.assertEqual(json.loads(path.read_text()), metadata)
            self.assertEqual(result, metadata)
            self.assertFalse(
                (path.parent / (path.name + ".tmp")).exists())




class ReviewRemediationP3Tests(unittest.TestCase):
    """Tests added for the 2026-11-30 review, section 7 gaps."""

    def test_run_pipeline_phase4_failure_still_writes_metadata(self):
        # The exact regression from review 2.1, end to end: the
        # exported splat is corrupt, Phase 4 fails, and metadata.json
        # must still be written (with the failure recorded) before
        # the run raises. Stage subprocesses are faked; everything
        # from export onward is the real code.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_cfg(root, input_path=input_dir)
            # Stage outputs the export step will copy: a corrupt
            # splat and a good mesh.
            splat = orchestrator.splat_path(cfg)
            splat.parent.mkdir(parents=True, exist_ok=True)
            splat.write_bytes(b"this is not a ply file")
            mesh = orchestrator.tsdf_mesh_path(cfg)
            mesh.parent.mkdir(parents=True, exist_ok=True)
            write_binary_cube_ply(mesh)

            def fake_run(stage, command, cwd=None, **kwargs):
                produced = orchestrator.collision_glb_path(cfg)
                produced.parent.mkdir(parents=True, exist_ok=True)
                produced.write_bytes(b"glTF fake collision")
                return 0.0

            with unittest.mock.patch.object(
                    orchestrator, "check_tools", return_value=None), \
                 unittest.mock.patch.object(
                    orchestrator, "_planned_stages",
                    return_value=[("collision", ["fake"], None)]), \
                 unittest.mock.patch.object(
                    orchestrator, "_run", side_effect=fake_run):
                with self.assertRaises(Exception):
                    orchestrator.run_pipeline(cfg, dry_run=False)
            metadata_file = orchestrator.metadata_path(cfg)
            self.assertTrue(metadata_file.is_file())
            metadata = json.loads(metadata_file.read_text())
            self.assertFalse(metadata["quality_checks"]["passed"])
            self.assertIsNone(metadata["gaussian_count"])
            self.assertEqual(metadata["mesh_vertex_count"], 8)

    def test_parse_args_defaults_and_overrides(self):
        cfg, dry_run = orchestrator._parse_args([
            "--input", "in.mp4", "--output-dir", "out",
            "--nerficg-dir", "nerficg",
        ])
        self.assertFalse(dry_run)
        self.assertEqual(cfg.iterations, 30000)
        cfg, dry_run = orchestrator._parse_args([
            "--input", "in.mp4", "--output-dir", "out",
            "--nerficg-dir", "nerficg", "--dry-run",
            "--iterations", "7000",
        ])
        self.assertTrue(dry_run)
        self.assertEqual(cfg.iterations, 7000)

    def test_parse_args_missing_required_exits(self):
        with self.assertRaises(SystemExit):
            orchestrator._parse_args(["--input", "in.mp4"])

    def test_convert_large_vertex_count_uses_uint32_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "big.ply"
            target = root / "big.glb"
            vertex_total = 70000  # past the uint16 range
            header = (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {vertex_total}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "element face 1\n"
                "property list uchar int vertex_indices\nend_header\n"
            ).encode("ascii")
            body = bytearray()
            body.extend(struct.pack("<fff", 0.0, 0.0, 0.0) * vertex_total)
            body.extend(struct.pack("<B", 3))
            body.extend(struct.pack("<iii", 0, vertex_total - 1, 1))
            source.write_bytes(header + bytes(body))
            counts = convert_ply_to_glb(source, target)
            self.assertEqual(counts, (vertex_total, 1, 1))
            _header, gltf, bin_chunk, _jt, _bt = parse_glb(target)
            primitive = gltf["meshes"][0]["primitives"][0]
            index_accessor = gltf["accessors"][primitive["indices"]]
            self.assertEqual(index_accessor["componentType"], 5125)
            view = gltf["bufferViews"][index_accessor["bufferView"]]
            indices = struct.unpack_from("<III", bin_chunk, view["byteOffset"])
            self.assertEqual(indices, (0, vertex_total - 1, 1))

    def test_convert_vertex_colours_become_color_accessor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "coloured.ply"
            target = root / "coloured.glb"
            source.write_text(
                "ply\nformat ascii 1.0\n"
                "element vertex 3\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "element face 1\n"
                "property list uchar int vertex_indices\nend_header\n"
                "0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n"
                "3 0 1 2\n",
                encoding="utf-8")
            convert_ply_to_glb(source, target)
            _header, gltf, _bin, _jt, _bt = parse_glb(target)
            primitive = gltf["meshes"][0]["primitives"][0]
            self.assertIn("COLOR_0", primitive["attributes"])
            accessor = gltf["accessors"][primitive["attributes"]["COLOR_0"]]
            self.assertEqual(accessor["count"], 3)

    def test_convert_degenerate_face_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "degenerate.ply"
            source.write_text(
                "ply\nformat ascii 1.0\n"
                "element vertex 3\n"
                "property float x\nproperty float y\nproperty float z\n"
                "element face 1\n"
                "property list uchar int vertex_indices\nend_header\n"
                "0 0 0\n1 0 0\n0 1 0\n"
                "2 0 1\n",
                encoding="utf-8")
            with self.assertRaises(ValueError):
                convert_ply_to_glb(source, root / "out.glb")

    def test_convert_out_of_range_index_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "range.ply"
            source.write_text(
                "ply\nformat ascii 1.0\n"
                "element vertex 3\n"
                "property float x\nproperty float y\nproperty float z\n"
                "element face 1\n"
                "property list uchar int vertex_indices\nend_header\n"
                "0 0 0\n1 0 0\n0 1 0\n"
                "3 0 1 99\n",
                encoding="utf-8")
            with self.assertRaises(ValueError):
                convert_ply_to_glb(source, root / "out.glb")


class DvltPoseSourceTests(unittest.TestCase):
    def test_config_defaults_to_dvlt_refined(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            self.assertEqual(cfg.pose_source, "dvlt-refined")
            self.assertEqual(cfg.dvlt_k, 16)
            self.assertEqual(cfg.dvlt_decode_chunk_size, 16)
            self.assertEqual(cfg.dvlt_python_bin, "python")
            self.assertIsNone(cfg.dvlt_weights)
            self.assertIsNone(cfg.dvlt_src)
            self.assertEqual(cfg.dvlt_script.name, "dvlt_pose.py")

    def test_config_rejects_unknown_pose_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                make_cfg(Path(tmp), pose_source="vggt")

    def test_config_rejects_dvlt_k_outside_checkpoint_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                make_cfg(Path(tmp), dvlt_k=7)
            with self.assertRaises(ValueError):
                make_cfg(Path(tmp), dvlt_k=17)

    def test_config_rejects_non_positive_decode_chunk_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                make_cfg(Path(tmp), dvlt_decode_chunk_size=0)

    def test_dvlt_commands_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_cfg(
                root,
                dvlt_weights=root / "weights",
                dvlt_src=root / "dvlt-checkout",
                matcher="sequential",
            )
            stages = build_dvlt_commands(cfg)
            names = [name for name, _cmd, _cwd in stages]
            self.assertEqual(
                names,
                [
                    "dvlt_infer",
                    "colmap_feature_extractor",
                    "colmap_exhaustive_matcher",
                    "dvlt_build_input",
                    "dvlt_refine",
                ],
            )
            commands = {name: cmd for name, cmd, _cwd in stages}
            infer = commands["dvlt_infer"]
            self.assertEqual(arg_value(infer, "--k"), "16")
            self.assertEqual(arg_value(infer, "--decode-chunk-size"), "16")
            self.assertEqual(
                arg_value(infer, "--weights"), str(root / "weights")
            )
            self.assertEqual(
                arg_value(infer, "--out"), str(dvlt_output_path(cfg))
            )
            self.assertEqual(
                arg_value(infer, "--dvlt-src"),
                str(root / "dvlt-checkout" / "src"),
            )
            # The recipe specifies exhaustive matching even when the
            # COLMAP path would use the sequential matcher.
            self.assertEqual(
                commands["colmap_exhaustive_matcher"][1], "exhaustive_matcher"
            )
            build_input = commands["dvlt_build_input"]
            self.assertEqual(
                arg_value(build_input, "--out"), str(dvlt_input_model_dir(cfg))
            )
            refine = commands["dvlt_refine"]
            self.assertEqual(
                arg_value(refine, "--output-model"), str(sparse_model_dir(cfg))
            )
            self.assertEqual(
                arg_value(refine, "--input-model"),
                str(dvlt_input_model_dir(cfg)),
            )

    def test_planned_stages_dvlt_order_and_no_mapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), dvlt_weights=Path(tmp) / "weights")
            names = [name for name, _cmd, _cwd in _planned_stages(cfg, "images")]
            self.assertEqual(
                names,
                [
                    "dvlt_infer",
                    "colmap_feature_extractor",
                    "colmap_exhaustive_matcher",
                    "dvlt_build_input",
                    "dvlt_refine",
                    "colmap_image_undistorter",
                    "fastergs_train",
                    "tsdf_mesh",
                    "collision",
                ],
            )

    def test_planned_stages_colmap_path_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp), pose_source="colmap")
            names = [name for name, _cmd, _cwd in _planned_stages(cfg, "images")]
            self.assertEqual(
                names,
                [
                    "colmap_feature_extractor",
                    "colmap_sequential_matcher",
                    "colmap_mapper",
                    "colmap_image_undistorter",
                    "fastergs_train",
                    "tsdf_mesh",
                    "collision",
                ],
            )

    def test_check_tools_dvlt_requires_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_cfg(root)  # dvlt-refined, dvlt_weights=None
            cfg.nerficg_dir.mkdir(parents=True, exist_ok=True)
            (cfg.nerficg_dir / "train.py").write_text("")
            (cfg.nerficg_dir / "src" / "Methods" / "FasterGS").mkdir(
                parents=True
            )
            with mock.patch.object(
                orchestrator.shutil, "which", return_value="/usr/bin/tool"
            ):
                with self.assertRaises(FileNotFoundError) as caught:
                    check_tools(cfg, "images")
            self.assertIn("DVLT weights", str(caught.exception))

    def test_dry_run_records_pose_source_and_dvlt_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            input_dir.mkdir(parents=True)
            (input_dir / "frame_000001.jpg").write_bytes(b"placeholder")
            cfg = make_cfg(
                root, input_path=input_dir, dvlt_weights=root / "weights"
            )
            result = run_pipeline(cfg, dry_run=True)
            self.assertEqual(result["pose_source"], "dvlt-refined")
            for stage in ("dvlt_infer", "dvlt_build_input", "dvlt_refine"):
                self.assertIn(stage, result["stage_durations_seconds"])
            self.assertNotIn(
                "colmap_mapper", result["stage_durations_seconds"]
            )


class DvltRescaleIntrinsicsTests(unittest.TestCase):
    """dvlt_pose.rescale_intrinsics: the converter arithmetic, pinned.

    Skipped when numpy is unavailable: dvlt_pose.py's build-input stage
    runs in the framework Python, which always has numpy, but the
    orchestrator's own test suite also runs in minimal environments.
    """

    def test_rescale_matches_phase2_converter_numbers(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")
        if not hasattr(np, "array"):
            # A namespace-package shadow of numpy (a stray numpy/
            # folder on sys.path) imports fine but is not numpy.
            self.skipTest("numpy not available (namespace shadow)")
        import dvlt_pose

        # A 3840x2160 frame: scale 504/3840, resized 504x284, cropped to
        # 504x280 (top offset 2). Intrinsics chosen so the full-res
        # values reproduce the phase-2 converter's medians.
        scale = 504 / 3840
        intr = np.array(
            [[[2802.7 * scale, 0.0, 1916.65 * scale],
              [0.0, 2802.58 * scale, 1080.87 * scale - 2.0],
              [0.0, 0.0, 1.0]]]
        )
        fxs, fys, cxs, cys = dvlt_pose.rescale_intrinsics(intr, 3840, 2160)
        self.assertAlmostEqual(float(fxs[0]), 2802.7, places=4)
        self.assertAlmostEqual(float(fys[0]), 2802.58, places=4)
        self.assertAlmostEqual(float(cxs[0]), 1916.65, places=4)
        self.assertAlmostEqual(float(cys[0]), 1080.87, places=4)


class PublishToSplatLibraryTests(unittest.TestCase):
    """Publish stage: slug, record, PLY never published, failure surface."""

    def _run_dir(self, tmp: Path, vertices: int = 3) -> Path:
        run = tmp / "output-test"
        (run / "visuals").mkdir(parents=True)
        header = (
            "ply\nformat ascii 1.0\n"
            f"element vertex {vertices}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "end_header\n"
        )
        body = "".join("0.0 0.0 0.0\n" for _ in range(vertices))
        (run / "visuals" / "scene.ply").write_text(header + body)
        return run

    def test_publish_slug_sanitizes(self):
        self.assertEqual(
            orchestrator._publish_slug("splat2world-output phase 7!"),
            "splat2world-output-phase-7",
        )
        self.assertEqual(orchestrator._publish_slug("!!!"), "scene")

    def test_publish_record_and_no_ply(self):
        with tempfile.TemporaryDirectory() as td:
            run = self._run_dir(Path(td))
            commands = []
            uploads = []

            def fake_run(command, label):
                commands.append(command)

            def fake_upload(file_path, **kwargs):
                uploads.append((Path(file_path).name, kwargs))

            with mock.patch.object(orchestrator, "_publish_run", fake_run), \
                    mock.patch.object(
                        orchestrator, "_publish_upload", fake_upload
                    ), \
                    mock.patch.dict(
                        "os.environ", {"SPLAT_PUBLISH_TOKEN": "unit-test"}
                    ):
                record = orchestrator.publish_to_splat_library(run)
            self.assertEqual(record["scene_id"], "splat2world-output-test")
            self.assertEqual(record["gaussians"], 3)
            self.assertEqual(
                record["link"],
                "https://splat.coresapian.com/view/splat2world-output-test",
            )
            written = json.loads(
                (run / "visuals" / "published.json").read_text()
            )
            self.assertEqual(written["scene_id"], record["scene_id"])
            names = [name for name, _kwargs in uploads]
            self.assertEqual(names, ["scene.spz"])
            self.assertNotIn("scene.ply", names)
            self.assertTrue(uploads[0][1]["first"])
            self.assertTrue(uploads[0][1]["final"])
            self.assertEqual(uploads[0][1]["token"], "unit-test")

    def test_publish_upload_headers(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "scene.spz"
            f.write_bytes(b"spz-bytes")
            captured = {}

            class _Resp:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def read(self, size=-1):
                    return b"{}"

            class _Opener:
                def open(self, req, timeout=None):
                    captured["req"] = req
                    captured["timeout"] = timeout
                    return _Resp()

            def fake_build_opener(*handlers):
                captured["handlers"] = handlers
                return _Opener()

            with mock.patch.object(
                orchestrator.urllib.request, "build_opener", fake_build_opener
            ):
                orchestrator._publish_upload(
                    f,
                    base_url="https://splat.coresapian.com",
                    token="unit-test",
                    scene_id="scene-x",
                    name="Scene X",
                    gaussians=5,
                    first=True,
                    final=True,
                )
            req = captured["req"]
            self.assertEqual(req.full_url, "https://splat.coresapian.com/api/publish")
            self.assertEqual(req.get_header("User-agent"), "splat2world-publish/1.0")
            self.assertEqual(req.get_header("Authorization"), "Bearer unit-test")
            self.assertEqual(req.get_header("X-scene-id"), "scene-x")
            self.assertEqual(req.get_header("X-final"), "1")
            self.assertEqual(req.get_header("X-first"), "1")

    def test_publish_token_resolution(self):
        with tempfile.TemporaryDirectory() as td:
            token_file = Path(td) / "publish-token"
            token_file.write_text("file-token\n")
            with mock.patch.dict("os.environ", {}, clear=False):
                import os
                os.environ.pop("SPLAT_PUBLISH_TOKEN", None)
                self.assertEqual(
                    orchestrator._publish_token(token_file), "file-token"
                )
            with mock.patch.dict(
                "os.environ", {"SPLAT_PUBLISH_TOKEN": "env-token"}
            ):
                self.assertEqual(
                    orchestrator._publish_token(token_file), "env-token"
                )
            with mock.patch.dict("os.environ", {}, clear=False):
                import os
                os.environ.pop("SPLAT_PUBLISH_TOKEN", None)
                with self.assertRaises(RuntimeError):
                    orchestrator._publish_token(Path(td) / "missing")

    def test_publish_missing_splat_returns_error(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "output-empty"
            (run / "visuals").mkdir(parents=True)
            self.assertEqual(
                orchestrator._parse_publish_args(
                    ["--output-dir", str(run)]
                ),
                1,
            )

class AuditRound2PlyTests(unittest.TestCase):
    """Binary PLY fast paths (audit round 2, finding 2): mixed-polygon
    and malformed files must fall back or raise the real ValueError,
    never UnboundLocalError or BufferError from a dangling mmap view."""

    def _write_mixed_ply(self, path: Path, extra_header: bytes = b"") -> None:
        header = (
            b"ply\nformat binary_little_endian 1.0\n" + extra_header
            + b"element vertex 8\nproperty float x\nproperty float y\n"
              b"property float z\nelement face 2\n"
              b"property list uchar int vertex_indices\nend_header\n"
        )
        body = b""
        for i in range(8):
            body += struct.pack("<fff", float(i), float(i % 3), 0.0)
        body += struct.pack("<Biii", 3, 0, 1, 2)       # one triangle
        body += struct.pack("<Biiii", 4, 3, 4, 5, 6)   # one quad
        path.write_bytes(header + body)

    def test_clean_mesh_file_mixed_polygon_binary_ply(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ply = root / "mixed.ply"
            self._write_mixed_ply(ply, b"obj_info generated by a scanner\n")
            result = orchestrator.clean_mesh_file(ply, make_cfg(root))
            self.assertIsNotNone(result)

    def test_convert_ply_to_glb_mixed_polygon_binary_ply(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ply = root / "mixed.ply"
            self._write_mixed_ply(ply)
            vertices, faces, triangles = orchestrator.convert_ply_to_glb(
                ply, root / "mixed.glb")
            self.assertEqual((vertices, faces, triangles), (8, 2, 3))

    def test_convert_ply_to_glb_out_of_range_index_is_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ply = root / "bad.ply"
            header = (
                b"ply\nformat binary_little_endian 1.0\n"
                b"element vertex 4\nproperty float x\nproperty float y\n"
                b"property float z\nelement face 1\n"
                b"property list uchar int vertex_indices\nend_header\n"
            )
            body = b""
            for i in range(4):
                body += struct.pack("<fff", float(i), 0.0, 0.0)
            body += struct.pack("<Biii", 3, 0, 1, 99)
            ply.write_bytes(header + body)
            with self.assertRaises(ValueError):
                orchestrator.convert_ply_to_glb(ply, root / "bad.glb")

    def test_clean_mesh_fast_path_declines_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ply = root / "empty.ply"
            ply.write_bytes(b"")
            self.assertIsNone(
                orchestrator._clean_mesh_file_binary_fast(ply, make_cfg(root)))


if __name__ == "__main__":
    unittest.main()

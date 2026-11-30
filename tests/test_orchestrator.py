"""Unit tests for the splat2world orchestrator (Phase 1 + Phase 3 VCAR).

Standard library ``unittest`` only. These tests pin the command-building
interface and the dry-run behaviour of ``orchestrator``; they never run
COLMAP, GOF, ffmpeg, or splat-transform for real.

Run from the repo root with:  python -m unittest discover -s tests
"""

import json
import sys
from unittest import mock
import tempfile
import unittest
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
    build_gof_commands,
    build_nvidia_smi_command,
    build_vcar_command,
    check_tools,
    copy_segmentation_outputs,
    expected_segmentation_outputs,
    gof_mesh_path,
    model_dir,
    parse_nvidia_smi_memory_used,
    read_vcar_targets,
    run_pipeline,
    scene_dir,
    segmentation_out_dir,
    splat_path,
    vcar_staging_dir,
)


def make_cfg(root: Path, **overrides) -> Config:
    """Build a Config rooted entirely inside one temp directory."""
    values = dict(
        input_path=root / "input",
        output_dir=root / "output",
        work_dir=root / "work",
        gof_dir=root / "gof",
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
            self.assertEqual(cfg.resolution, 2)
            self.assertEqual(cfg.fps, 2.0)
            self.assertEqual(cfg.seed_pos, "0,1.6,0")
            self.assertEqual(cfg.voxel_size, 0.05)
            self.assertEqual(cfg.collision_mesh, "smooth")
            self.assertEqual(cfg.matcher, "sequential")
            self.assertEqual(cfg.nvidia_smi_bin, "nvidia-smi")
            self.assertEqual(cfg.vram_poll_interval_seconds, 1.0)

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


class GofCommandTests(unittest.TestCase):
    def test_gof_returns_exactly_two_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            commands = build_gof_commands(cfg)
            self.assertEqual(len(commands), 2)

    def test_gof_train_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            train = build_gof_commands(cfg)[0]
            self.assertTrue(any(part.endswith("train.py") for part in train))
            self.assertEqual(arg_value(train, "-s"), str(scene_dir(cfg)))
            self.assertEqual(arg_value(train, "-m"), str(model_dir(cfg)))
            self.assertEqual(arg_value(train, "--iterations"), "30000")

    def test_gof_extract_mesh_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(Path(tmp))
            extract = build_gof_commands(cfg)[1]
            self.assertTrue(any(part.endswith("extract_mesh.py") for part in extract))
            self.assertEqual(arg_value(extract, "--iteration"), "30000")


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

            mesh_path = gof_mesh_path(cfg)
            self.assertTrue(
                str(mesh_path).endswith(
                    "test/ours_30000/fusion/mesh_binary_search_7.ply"
                )
            )
            self.assertTrue(str(mesh_path).startswith(str(model_dir(cfg))))

            point_cloud = splat_path(cfg)
            self.assertTrue(
                str(point_cloud).endswith(
                    "point_cloud/iteration_30000/point_cloud.ply"
                )
            )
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
        self.assertEqual(data["stage"], "gof_train")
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
            cfg.gof_dir.mkdir(parents=True)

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
            self.assertEqual(metadata["vram"]["stage"], "gof_train")
            self.assertIn("dry_run", metadata["vram"]["unavailable_reason"])
            self.assertEqual(result["vram"], metadata["vram"])

            # A dry run must not touch the tools or produce stage outputs.
            self.assertEqual(list(cfg.gof_dir.iterdir()), [])

    def test_run_pipeline_missing_input_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_cfg(root, input_path=root / "does-not-exist")
            with self.assertRaises((ValueError, FileNotFoundError)):
                run_pipeline(cfg, dry_run=True)

    def test_run_pipeline_missing_gof_tools_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._cfg_with_image_input(root)
            cfg.gof_dir.mkdir(parents=True)  # empty: no train.py inside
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
    def _cfg_with_gof(self, root: Path) -> Config:
        cfg = make_vcar_cfg(root)
        cfg.gof_dir.mkdir(parents=True, exist_ok=True)
        (cfg.gof_dir / "train.py").write_text("")
        (cfg.gof_dir / "extract_mesh.py").write_text("")
        return cfg

    def test_check_tools_missing_vcar_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg_with_gof(Path(tmp))
            cfg.vcar_dir.mkdir(parents=True)  # empty: no VCAR scripts inside
            with mock.patch.object(
                orchestrator.shutil, "which", return_value="/usr/bin/tool"
            ):
                with self.assertRaises(FileNotFoundError) as caught:
                    check_tools(cfg, "images")
            self.assertIn("VCAR", str(caught.exception))

    def test_check_tools_missing_vcar_config_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg_with_gof(Path(tmp))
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
                stages.index("gof_extract_mesh"), stages.index("vcar_segmentation")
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


if __name__ == "__main__":
    unittest.main()

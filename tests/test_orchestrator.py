"""Unit tests for the splat2world Phase 1 orchestrator.

Standard library ``unittest`` only. These tests pin the command-building
interface and the dry-run behaviour of ``orchestrator``; they never run
COLMAP, GOF, ffmpeg, or splat-transform for real.

Run from the repo root with:  python -m unittest discover -s tests
"""

import json
import sys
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

from orchestrator import (  # noqa: E402
    Config,
    build_collision_command,
    PlyMesh,
    clean_mesh,
    clean_mesh_file,
    read_ply_mesh,
    write_ply_mesh,
    build_colmap_commands,
    build_frame_extract_command,
    build_gof_commands,
    gof_mesh_path,
    model_dir,
    run_pipeline,
    scene_dir,
    splat_path,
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
            self.assertEqual(cfg.cleanup_enabled, True)
            self.assertEqual(cfg.cleanup_outlier_sigma, 5.0)
            self.assertEqual(cfg.cleanup_min_component_vertices, 10)
            self.assertEqual(cfg.cleanup_min_component_fraction, 0.01)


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
        # GOF delivers a binary PLY, so the file path must work in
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


if __name__ == "__main__":
    unittest.main()

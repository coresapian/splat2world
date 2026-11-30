"""Unit tests for the splat2world Phase 1 orchestrator.

Standard library ``unittest`` only. These tests pin the command-building
interface, the dry-run behaviour of ``orchestrator``, and the PLY to GLB
conversion (valid GLB container, counts preserved exactly); they never
run COLMAP, GOF, ffmpeg, or splat-transform for real.

Run from the repo root with:  python -m unittest discover -s tests
"""

import json
import struct
import sys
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

from orchestrator import (  # noqa: E402
    Config,
    build_collision_command,
    build_colmap_commands,
    build_frame_extract_command,
    build_gof_commands,
    convert_ply_to_glb,
    gof_mesh_path,
    mesh_glb_out_path,
    mesh_out_path,
    model_dir,
    output_paths,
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
            # The GLB conversion is part of the plan even in a dry run:
            # its output is promised in the outputs record and its
            # stage timing is present, at zero, like the other stages.
            self.assertTrue(
                metadata["outputs"]["high_quality_mesh"].endswith("high_quality_mesh.glb")
            )
            self.assertTrue(
                metadata["outputs"]["high_quality_mesh_glb"].endswith("high_quality_mesh.glb")
            )
            self.assertTrue(
                metadata["outputs"]["high_quality_mesh_ply"].endswith("high_quality_mesh.ply")
            )
            self.assertEqual(metadata["stage_durations_seconds"]["mesh_to_glb"], 0.0)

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


if __name__ == "__main__":
    unittest.main()

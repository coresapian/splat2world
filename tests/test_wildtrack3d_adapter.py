"""Tests for the WildTrack3D adapter and its orchestrator integration.

The adapter's model-facing half (the ``track`` subcommand) needs the
WildTrack3D checkpoint and a graphics card, so it is not exercised here;
everything downstream of it is pure NumPy + standard library and is
pinned here: the PNG codec, the COLMAP binary model readers, the mask
warp, the depth-scale estimation, and the Gaussian classification rule.
The orchestrator tests pin the stage wiring: masks reach COLMAP feature
extraction only when the stage is enabled, and the stage order is
track -> poses -> undistort -> warp -> train -> prune.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import orchestrator
import wildtrack3d_adapter as adapter
from orchestrator import Config, _base_metadata, _planned_stages, build_colmap_commands


# ---------------------------------------------------------------------------
# Helpers: COLMAP binary model writers (mirror of the readers' format)
# ---------------------------------------------------------------------------


def write_cameras_bin(path: Path, cameras: dict[int, tuple[str, int, int, list[float]]]) -> None:
    model_ids = {name: mid for mid, (name, _n) in adapter.CAMERA_MODELS.items()}
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(cameras)))
        for camera_id, (name, width, height, params) in cameras.items():
            handle.write(struct.pack("<iiQQ", camera_id, model_ids[name], width, height))
            handle.write(struct.pack(f"<{len(params)}d", *params))


def write_images_bin(path: Path, images: list[dict]) -> None:
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(images)))
        for image in images:
            handle.write(struct.pack("<i", image.get("id", 1)))
            handle.write(struct.pack("<4d", *image["qvec"]))
            handle.write(struct.pack("<3d", *image["tvec"]))
            handle.write(struct.pack("<i", image["camera_id"]))
            handle.write(image["name"].encode("utf-8") + b"\x00")
            points = image.get("points", [])
            handle.write(struct.pack("<Q", len(points)))
            for x, y, pid in points:
                handle.write(struct.pack("<2dq", x, y, pid))


def write_points3d_bin(path: Path, points: list[dict]) -> None:
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(points)))
        for point in points:
            handle.write(struct.pack("<q", point["id"]))
            handle.write(struct.pack("<3d", *point["xyz"]))
            handle.write(struct.pack("<3B", 128, 128, 128))
            handle.write(struct.pack("<d", 0.0))
            track = point["track"]
            handle.write(struct.pack("<Q", len(track)))
            for image_id, point2d_idx in track:
                handle.write(struct.pack("<ii", image_id, point2d_idx))


def pinhole_camera(width=100, height=100, f=100.0):
    return {"model": "PINHOLE", "width": width, "height": height, "params": np.array([f, f, width / 2, height / 2])}


# ---------------------------------------------------------------------------
# PNG codec
# ---------------------------------------------------------------------------


def test_png_roundtrip(tmp_path):
    image = (np.arange(37 * 53, dtype=np.uint32).reshape(37, 53) % 251).astype(np.uint8)
    path = tmp_path / "mask.png"
    adapter.write_png_gray(path, image)
    back = adapter.read_png_gray(path)
    assert back.shape == image.shape
    assert (back == image).all()


# ---------------------------------------------------------------------------
# COLMAP model readers
# ---------------------------------------------------------------------------


def test_colmap_bin_readers_roundtrip(tmp_path):
    write_cameras_bin(tmp_path / "cameras.bin", {1: ("OPENCV", 1920, 1080, [1000.0, 1001.0, 960.0, 540.0, 0.1, -0.05, 0.001, 0.002])})
    write_images_bin(
        tmp_path / "images.bin",
        [
            {
                "id": 7,
                "qvec": (1.0, 0.0, 0.0, 0.0),
                "tvec": (0.5, -0.25, 3.0),
                "camera_id": 1,
                "name": "frame_000001.jpg",
                "points": [(10.0, 20.0, 42), (30.0, 40.0, -1)],
            }
        ],
    )
    write_points3d_bin(
        tmp_path / "points3D.bin",
        [{"id": 42, "xyz": (1.0, 2.0, 3.0), "track": [(7, 0)]}],
    )
    cameras = adapter.read_cameras_bin(tmp_path / "cameras.bin")
    assert cameras[1]["model"] == "OPENCV"
    assert cameras[1]["width"] == 1920
    images = adapter.read_images_bin(tmp_path / "images.bin")
    assert images[0]["name"] == "frame_000001.jpg"
    assert images[0]["tvec"].tolist() == [0.5, -0.25, 3.0]
    images_wp = adapter.read_images_bin_with_points(tmp_path / "images.bin")
    assert images_wp[0]["xys"].tolist() == [[10.0, 20.0], [30.0, 40.0]]
    assert images_wp[0]["point3d_ids"].tolist() == [42, -1]
    points = adapter.read_points3d_bin(tmp_path / "points3D.bin")
    assert points[0]["xyz"].tolist() == [1.0, 2.0, 3.0]
    assert points[0]["track"] == [(7, 0)]


# ---------------------------------------------------------------------------
# Mask warping
# ---------------------------------------------------------------------------


def test_warp_identity_for_same_camera():
    camera = pinhole_camera()
    mask = np.zeros((100, 100), dtype=bool)
    mask[30:40, 60:70] = True
    warped = adapter.warp_mask(mask, camera, camera)
    assert (warped == mask).all()


def test_warp_between_different_canvas_sizes():
    # COLMAP's undistorter expands the canvas slightly; a mask feature
    # at the source principal point must land at the target principal
    # point even when the two images differ in size.
    source = {"model": "PINHOLE", "width": 100, "height": 100,
              "params": np.array([100.0, 100.0, 50.0, 50.0])}
    target = {"model": "PINHOLE", "width": 104, "height": 102,
              "params": np.array([100.0, 100.0, 52.0, 51.0])}
    mask = np.zeros((100, 100), dtype=bool)
    mask[49:52, 49:52] = True
    warped = adapter.warp_mask(mask, source, target)
    assert warped.shape == (102, 104)
    assert warped[51, 52]
    assert warped.sum() >= 9


def test_warp_radial_distortion_moves_offcentre_point_outward():
    source = {"model": "SIMPLE_RADIAL", "width": 100, "height": 100, "params": np.array([100.0, 50.0, 50.0, 0.2])}
    target = pinhole_camera()
    mask = np.zeros((100, 100), dtype=bool)
    mask[48:53, 75:86] = True  # a block right of centre in the distorted (source) image
    warped = adapter.warp_mask(mask, source, target)
    rows, cols = np.nonzero(warped)
    # Positive radial distortion pushes source content outward, so in the
    # undistorted (target) image the same content sits closer to the
    # centre: the block's outer edge moves from column 85 to column 84,
    # its inner edge stays at 75, and it keeps all five rows.
    assert cols.max() == 84
    assert cols.min() == 75
    assert rows.min() == 48 and rows.max() == 52
    assert len(cols) == 50


# ---------------------------------------------------------------------------
# Depth scale estimation
# ---------------------------------------------------------------------------


def test_depth_scale_recovers_known_scale(tmp_path):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    camera = pinhole_camera()
    cameras = {1: camera}
    points = []
    observations = []
    depth = np.zeros((100, 100), dtype=np.float32)
    pid = 0
    for i, xn in enumerate(np.linspace(-0.3, 0.3, 10)):
        for j, yn in enumerate((-0.25, -0.15, -0.05, 0.05, 0.15, 0.25)):
            pid += 1
            model_depth = 2.0 + float((i + j) % 4)
            z_colmap = model_depth * 2.5
            xyz = (xn * z_colmap, yn * z_colmap, z_colmap)
            u = 100.0 * xn + 50.0
            v = 100.0 * yn + 50.0
            depth[int(round(v)), int(round(u))] = model_depth
            points.append({"id": pid, "xyz": xyz, "track": [(1, len(observations))]})
            observations.append((u, v, pid))
    np.save(depth_dir / "frame_000001.npy", depth)
    images = [
        {
            "id": 1,
            "name": "frame_000001.jpg",
            "camera_id": 1,
            "qvec": np.array([1.0, 0.0, 0.0, 0.0]),
            "tvec": np.zeros(3),
            "xys": np.array([[u, v] for u, v, _ in observations]),
            "point3d_ids": np.array([pid for _, _, pid in observations]),
        }
    ]
    stats = adapter.estimate_depth_scale(images, cameras, points, depth_dir)
    assert stats["n_samples"] == len(observations)
    assert stats["scale_colmap_per_metre"] == pytest.approx(2.5)
    assert stats["pearson_correlation"] == pytest.approx(1.0)
    assert stats["fraction_within_25_percent_after_alignment"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Gaussian classification (the prune / isolation rule)
# ---------------------------------------------------------------------------


def _classify_fixture():
    cameras = {1: pinhole_camera()}
    images = [
        {"id": 1, "name": "a.jpg", "camera_id": 1, "qvec": np.array([1.0, 0, 0, 0]), "tvec": np.zeros(3)},
        {"id": 2, "name": "b.jpg", "camera_id": 1, "qvec": np.array([1.0, 0, 0, 0]), "tvec": np.zeros(3)},
    ]
    mask = np.zeros((100, 100), dtype=bool)
    mask[40:61, 40:61] = True
    masks = {0: {"a.jpg": mask, "b.jpg": mask}}
    bands = {0: {"a.jpg": (4.0, 6.0), "b.jpg": (4.0, 6.0)}}
    positions = np.array(
        [
            [0.0, 0.0, 5.0],   # inside mask, inside band -> dynamic
            [0.0, 0.0, 20.0],  # inside mask, behind the band (a wall) -> kept
            [2.0, 0.0, 5.0],   # inside band depth, outside mask -> kept
            [0.0, 0.0, -5.0],  # behind the camera -> kept
        ]
    )
    return positions, images, cameras, masks, bands


def test_classify_gaussians_rule():
    positions, images, cameras, masks, bands = _classify_fixture()
    result = adapter.classify_gaussians(positions, images, cameras, masks, bands, min_views=2, min_fraction=0.6)
    assert result["dynamic"].tolist() == [True, False, False, False]
    assert result["per_object"][0].tolist() == [True, False, False, False]


def test_gaussian_ply_roundtrip(tmp_path):
    properties = [("x", "float"), ("y", "float"), ("z", "float"), ("opacity", "float")]
    dtype = np.dtype([(name, "<f4") for name, _ in properties])
    vertices = np.zeros(3, dtype=dtype)
    vertices["x"] = [1.0, 2.0, 3.0]
    vertices["opacity"] = [0.5, 0.6, 0.7]
    path = tmp_path / "scene.ply"
    adapter.write_gaussian_ply(path, properties, vertices)
    props_back, vertices_back = adapter.read_gaussian_ply(path)
    assert props_back == properties
    assert vertices_back["x"].tolist() == [1.0, 2.0, 3.0]
    assert vertices_back["opacity"].tolist() == pytest.approx([0.5, 0.6, 0.7])


# ---------------------------------------------------------------------------
# Orchestrator wiring
# ---------------------------------------------------------------------------


def make_cfg(root: Path, **overrides) -> Config:
    values = dict(
        input_path=root / "input.mp4",
        output_dir=root / "output",
        work_dir=root / "work",
        nerficg_dir=root / "nerficg",
    )
    values.update(overrides)
    return Config(**values)


def test_wildtrack_disabled_by_default(tmp_path):
    cfg = make_cfg(tmp_path)
    assert cfg.wildtrack_enabled is False
    extractor = build_colmap_commands(cfg)[0]
    assert "--ImageReader.mask_path" not in extractor
    stages = [name for name, _cmd, _cwd in _planned_stages(cfg, "video")]
    assert "wildtrack_track" not in stages
    metadata = _base_metadata(cfg, True, {})
    assert "wildtrack" not in metadata


def test_wildtrack_enabled_wiring(tmp_path):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"weights")
    cfg = make_cfg(
        tmp_path,
        wildtrack_enabled=True,
        wildtrack_checkpoint=checkpoint,
        pose_source="colmap",
    )
    extractor = build_colmap_commands(cfg)[0]
    assert "--ImageReader.mask_path" in extractor
    mask_path = extractor[extractor.index("--ImageReader.mask_path") + 1]
    assert mask_path == str(orchestrator.wildtrack_masks_colmap_dir(cfg))
    stages = [name for name, _cmd, _cwd in _planned_stages(cfg, "video")]
    assert stages.index("wildtrack_track") < stages.index("colmap_feature_extractor")
    assert stages.index("wildtrack_warp_masks") > stages.index("colmap_image_undistorter")
    assert stages.index("wildtrack_warp_masks") < stages.index("fastergs_train")
    prune = orchestrator.build_wildtrack_prune_command(cfg)
    assert prune[2] == "prune"
    assert str(orchestrator.splat_out_path(cfg)) in prune
    metadata = _base_metadata(cfg, True, {})
    assert metadata["wildtrack"] == {"status": "not run"}


def test_wildtrack_validation(tmp_path):
    with pytest.raises(ValueError):
        make_cfg(tmp_path, wildtrack_min_fraction=0.0)
    with pytest.raises(ValueError):
        make_cfg(tmp_path, wildtrack_min_views=0)
    with pytest.raises(ValueError):
        make_cfg(tmp_path, wildtrack_band_margin=-0.1)
    with pytest.raises(ValueError):
        make_cfg(tmp_path, colmap_init_max_forward_motion=0.0)
    with pytest.raises(ValueError):
        make_cfg(tmp_path, colmap_init_max_forward_motion=1.5)
    cfg = make_cfg(tmp_path, wildtrack_enabled=True)
    with pytest.raises(ValueError):
        orchestrator._require_wildtrack_settings(cfg)


def test_forward_motion_mapper_option(tmp_path):
    default_mapper = build_colmap_commands(make_cfg(tmp_path))[2]
    assert "--Mapper.init_max_forward_motion" not in default_mapper
    cfg = make_cfg(tmp_path, colmap_init_max_forward_motion=1.0)
    mapper = build_colmap_commands(cfg)[2]
    value = mapper[mapper.index("--Mapper.init_max_forward_motion") + 1]
    assert float(value) == 1.0


def test_normalize_undistorted_layout(tmp_path):
    cfg = make_cfg(tmp_path)
    sparse_root = orchestrator.undistorted_dir(cfg) / "sparse"
    sparse_root.mkdir(parents=True)
    (sparse_root / "cameras.bin").write_bytes(b"cam")
    (sparse_root / "images.bin").write_bytes(b"img")
    assert orchestrator.normalize_undistorted_sparse_layout(cfg) is True
    target = orchestrator.undistorted_sparse_dir(cfg)
    assert (target / "cameras.bin").read_bytes() == b"cam"
    assert (target / "images.bin").read_bytes() == b"img"
    assert not (sparse_root / "cameras.bin").exists()
    # Already normalized: a second call changes nothing.
    assert orchestrator.normalize_undistorted_sparse_layout(cfg) is False


def test_select_prompt_boxes_score_floor_and_dedup():
    det = {
        "scores": np.array([1.25, 0.54, 0.9, 0.9]),
        "boxes2d": np.array(
            [
                [0.0, 0.0, 100.0, 200.0],   # the worker, score 1.25
                [500.0, 0.0, 600.0, 200.0],  # spurious, score 0.54
                [10.0, 10.0, 95.0, 195.0],  # near-duplicate of the worker
                [300.0, 0.0, 400.0, 200.0],  # a second real object, 0.9
            ]
        ),
        "class_ids": np.array([0, 1, 0, 1]),
        "center": np.zeros((4, 3)),
        "dims": np.ones((4, 3)),
    }
    prompts = ["person", "vehicle"]
    boxes, records = adapter.select_prompt_boxes(det, prompts, max_objects=8)
    assert len(boxes) == 3  # duplicate dropped, everything else kept
    boxes, records = adapter.select_prompt_boxes(det, prompts, max_objects=8, min_box_score=0.6)
    assert len(boxes) == 2
    assert [r["score"] for r in records] == [1.25, 0.9]
    assert records[0]["prompt"] == "person"


def test_min_box_score_wiring(tmp_path):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"weights")
    cfg = make_cfg(
        tmp_path,
        wildtrack_enabled=True,
        wildtrack_checkpoint=checkpoint,
        wildtrack_min_box_score=0.6,
    )
    command = orchestrator.build_wildtrack_track_command(cfg)
    assert command[command.index("--min-box-score") + 1] == "0.6"
    default_cfg = make_cfg(tmp_path)
    default_command = orchestrator.build_wildtrack_track_command(default_cfg)
    assert default_command[default_command.index("--min-box-score") + 1] == "0.6"
    off_cfg = make_cfg(tmp_path, wildtrack_min_box_score=0.0)
    off_command = orchestrator.build_wildtrack_track_command(off_cfg)
    assert off_command[off_command.index("--min-box-score") + 1] == "0.0"
    with pytest.raises(ValueError):
        make_cfg(tmp_path, wildtrack_min_box_score=-0.1)


def test_wildtrack_cli(tmp_path):
    cfg, dry_run = orchestrator._parse_args(
        [
            "--input",
            str(tmp_path / "in.mp4"),
            "--output-dir",
            str(tmp_path / "out"),
            "--nerficg-dir",
            str(tmp_path / "nerficg"),
            "--wildtrack",
            "--wildtrack-checkpoint",
            str(tmp_path / "model.ckpt"),
            "--wildtrack-prompts",
            "person,vehicle",
            "--dry-run",
        ]
    )
    assert dry_run is True
    assert cfg.wildtrack_enabled is True
    assert cfg.wildtrack_prompts == "person,vehicle"
    assert cfg.wildtrack_checkpoint == tmp_path / "model.ckpt"


def _fake_det(scores, boxes, class_ids=None):
    n = len(scores)
    return {
        "scores": np.array(scores, dtype=float),
        "boxes2d": np.array(boxes, dtype=float),
        "class_ids": np.array(class_ids if class_ids is not None else [0] * n),
        "center": np.zeros((n, 3)),
        "dims": np.ones((n, 3)),
    }


def test_detections_above_floor_order_and_shape():
    det = _fake_det([0.5, 1.25, 0.9], [[0, 0, 10, 10], [20, 20, 60, 90], [100, 0, 140, 50]])
    records = adapter._detections_above_floor(det, ["person"], 0.6)
    assert [r["score"] for r in records] == [1.25, 0.9]  # best first, floor applied
    assert records[0]["box_xyxy"] == [20.0, 20.0, 60.0, 90.0]
    assert records[0]["prompt"] == "person"
    assert records[0]["center_m"] == [0.0, 0.0, 0.0]
    assert adapter._detections_above_floor(det, ["person"], 0.0)[0]["score"] == 1.25
    assert len(adapter._detections_above_floor(det, ["person"], 0.0)) == 3


def test_mask_bbox():
    mask = np.zeros((10, 12), dtype=bool)
    mask[2:5, 3:7] = True
    assert adapter._mask_bbox(mask).tolist() == [3.0, 2.0, 7.0, 5.0]
    assert adapter._mask_bbox(np.zeros((4, 4), dtype=bool)) is None


def test_match_detections_matches_refreshes_and_intakes():
    active = {
        0: np.array([100.0, 100.0, 200.0, 300.0]),  # tracked worker
        1: np.array([500.0, 100.0, 560.0, 300.0]),  # tracked post
    }
    detections = [
        {"box_xyxy": [105.0, 98.0, 205.0, 302.0], "score": 1.2},   # the worker again
        {"box_xyxy": [700.0, 100.0, 780.0, 320.0], "score": 0.9},  # someone new
        {"box_xyxy": [102.0, 100.0, 198.0, 300.0], "score": 0.8},  # worker duplicate
    ]
    matched, fresh = adapter.match_detections(detections, active, min_iou=0.3)
    assert matched == {0: 0}        # best detection claims the worker
    assert fresh == [1, 2]          # the newcomer and the unclaimed duplicate
    # An active object with no known box can never match.
    matched2, fresh2 = adapter.match_detections(detections, {0: None}, min_iou=0.3)
    assert matched2 == {} and fresh2 == [0, 1, 2]


def test_union_collapsed():
    history = [1000, 1100, 900, 1000]
    assert adapter.union_collapsed(history, 300, 0.35) is True   # 300 < 0.35 * 1000
    assert adapter.union_collapsed(history, 600, 0.35) is False
    assert adapter.union_collapsed([1000, 900], 10, 0.35) is False  # too little history
    assert adapter.union_collapsed([0, 0, 0, 0], 0, 0.35) is False  # nothing tracked yet


def test_redetect_wiring(tmp_path):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"weights")
    cfg = make_cfg(
        tmp_path,
        wildtrack_enabled=True,
        wildtrack_checkpoint=checkpoint,
        wildtrack_redetect_every=16,
    )
    command = orchestrator.build_wildtrack_track_command(cfg)
    assert command[command.index("--redetect-every") + 1] == "16"
    default_command = orchestrator.build_wildtrack_track_command(make_cfg(tmp_path))
    assert "--redetect-every" not in default_command
    with pytest.raises(ValueError):
        make_cfg(tmp_path, wildtrack_redetect_every=-1)


def test_finite_vec_nulls():
    assert adapter._finite_vec([1.0, 2.0, 3.0], 3) == [1.0, 2.0, 3.0]
    assert adapter._finite_vec(None, 3) is None
    assert adapter._finite_vec([1.0, float("nan"), 3.0], 3) is None
    assert adapter._finite_vec([1.0, 2.0], 3) is None
    assert adapter._finite_vec([float("inf"), 0.0, 0.0], 3) is None


def test_rotation_yaw_pitch_roll_axes():
    assert adapter.rotation_to_yaw_pitch_roll(np.eye(3)) == [0.0, 0.0, 0.0]
    th = np.radians(30.0)
    rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    assert adapter.rotation_to_yaw_pitch_roll(rz) == [30.0, 0.0, 0.0]
    ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    assert adapter.rotation_to_yaw_pitch_roll(ry) == [0.0, 30.0, 0.0]
    rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    assert adapter.rotation_to_yaw_pitch_roll(rx) == [0.0, 0.0, 30.0]
    assert adapter.rotation_to_yaw_pitch_roll(None) is None
    assert adapter.rotation_to_yaw_pitch_roll(np.full((3, 3), np.nan)) is None


def test_tracks_record_is_strict_json():
    import json as _json
    record = {
        "center_m": adapter._finite_vec([float("nan")] * 3, 3),
        "dims_m": adapter._finite_vec([0.5, 1.5, 0.6], 3),
        "rotation": adapter._rotation_or_none(None),
        "yaw_pitch_roll_deg": adapter.rotation_to_yaw_pitch_roll(np.eye(3)),
    }
    text = _json.dumps(record, allow_nan=False)  # must not raise
    assert _json.loads(text)["center_m"] is None


def test_intrinsics_wiring(tmp_path):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"weights")
    cfg = make_cfg(
        tmp_path,
        wildtrack_enabled=True,
        wildtrack_checkpoint=checkpoint,
        wildtrack_intrinsics="1000,1000,960,540",
    )
    command = orchestrator.build_wildtrack_track_command(cfg)
    assert command[command.index("--intrinsics") + 1] == "1000,1000,960,540"
    default_command = orchestrator.build_wildtrack_track_command(make_cfg(tmp_path))
    assert "--intrinsics" not in default_command
    with pytest.raises(ValueError):
        make_cfg(tmp_path, wildtrack_intrinsics="1000,1000,960")
    with pytest.raises(ValueError):
        make_cfg(tmp_path, wildtrack_intrinsics="-5,1000,960,540")


def test_smooth_vectors():
    series = [[0.0, 0.0, 2.0], [0.3, 0.0, 2.1], [0.0, 0.0, 1.9], [3.0, 0.0, 2.0]]
    out = adapter.smooth_vectors(series, 3)
    assert np.allclose(out[1], [0.1, 0.0, 2.0])   # mean of the three neighbours
    assert np.allclose(out[3], [1.5, 0.0, 1.95])  # truncated window at the end
    with_none = [[1.0, 1.0, 1.0], None, [1.2, 1.0, 1.0]]
    out2 = adapter.smooth_vectors(with_none, 3)
    assert out2[1] is None                     # missing stays missing
    assert adapter.smooth_vectors(series, 0) == series   # off = identity
    assert adapter.smooth_vectors(series, 1) == series


def test_depth_band_from_box_corners():
    record = {"center_m": [0.0, 0.0, 2.0], "dims_m": [0.5, 1.5, 0.6],
              "rotation": np.eye(3).tolist()}
    band, method = adapter.depth_band_for_record(record, margin=0.3)
    assert method == "box_corners"
    assert np.allclose(band, [2.0 - 0.3 - 0.3, 2.0 + 0.3 + 0.3])  # z extent is dims[2]=0.6
    # The old rule on the same record is far looser (set by the height).
    old_half = 0.5 * 1.5 + 0.3
    assert band[1] - band[0] < 2 * old_half
    # Rotated 90 degrees about Y: the depth extent becomes the width.
    th = np.pi / 2
    ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    band2, _ = adapter.depth_band_for_record({**record, "rotation": ry.tolist()}, margin=0.0)
    assert np.allclose(band2, [2.0 - 0.25, 2.0 + 0.25])
    # No rotation stored (schema 1): fall back to the original rule.
    band3, method3 = adapter.depth_band_for_record(
        {"center_m": [0.0, 0.0, 2.0], "dims_m": [0.5, 1.5, 0.6]}, margin=0.3)
    assert method3 == "max_dim" and np.allclose(band3, [2.0 - old_half, 2.0 + old_half])
    # Missing centre: no band.
    assert adapter.depth_band_for_record({"center_m": None, "dims_m": [1, 1, 1]}, 0.3) == (None, "none")
    # Smoothed values win when asked for.
    rec = {"center_m": [0.0, 0.0, 9.0], "dims_m": [1.0, 1.0, 1.0],
           "center_m_smoothed": [0.0, 0.0, 2.0], "dims_m_smoothed": [0.5, 1.5, 0.6],
           "rotation": np.eye(3).tolist()}
    band4, _ = adapter.depth_band_for_record(rec, margin=0.0, use_smoothed=True)
    assert np.allclose(band4, [1.7, 2.3])


def test_expected_centroid_colmap():
    image = {"qvec": np.array([1.0, 0.0, 0.0, 0.0]), "tvec": np.array([0.0, 0.0, 0.0])}
    assert np.allclose(adapter.expected_centroid_colmap([0.0, 0.0, 2.0], image, 2.0), [0.0, 0.0, 4.0])
    moved = {"qvec": np.array([1.0, 0.0, 0.0, 0.0]), "tvec": np.array([1.0, 0.0, 0.0])}
    assert np.allclose(adapter.expected_centroid_colmap([0.0, 0.0, 2.0], moved, 2.0), [-1.0, 0.0, 4.0])


def test_run_log_appends_strict_lines(tmp_path):
    log = tmp_path / "run_log.jsonl"
    adapter.append_run_log(log, {"stage": "track", "n_frames": 32})
    adapter.append_run_log(log, {"stage": "prune", "gaussians_dynamic": 10})
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 2
    import json as _json
    first = _json.loads(lines[0])
    assert first["stage"] == "track" and "ts_utc" in first
    adapter.append_run_log(None, {"stage": "x"})  # no file, no error


def test_series_stats_and_jitter():
    stats = adapter.series_stats([2.0, 2.1, 1.9, 2.0])
    assert stats["n"] == 4 and abs(stats["mean"] - 2.0) < 1e-9
    assert stats["cv"] is not None and stats["cv"] < 0.05
    assert adapter.series_stats([])["mean"] is None
    records = [
        {"frame_index": 0, "center_m": [0.0, 0.0, 2.0]},
        {"frame_index": 1, "center_m": [0.3, 0.0, 2.0]},
        {"frame_index": 2, "center_m": [0.3, 0.4, 2.0]},
        {"frame_index": 4, "center_m": [9.0, 9.0, 9.0]},  # gap: not counted
        {"frame_index": 5, "center_m": None},
    ]
    jitter = adapter.centre_jitter(records)
    assert jitter["n_steps"] == 2
    assert abs(jitter["mean_step_m"] - 0.35) < 1e-9
    assert abs(jitter["path_length_m"] - 0.7) < 1e-9


def test_analyse_command(tmp_path):
    import json as _json
    out = tmp_path / "wildtrack"
    (out / "masks_by_object" / "object_0").mkdir(parents=True)
    frames = []
    for i in range(4):
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[5:10, 5 + i:10 + i] = 255
        adapter.write_png_gray(out / "masks_by_object" / "object_0" / f"frame_{i:06d}.jpg.png", mask)
        frames.append({
            "frame_index": i, "image": f"frame_{i:06d}.jpg", "score": 1.0,
            "center_m": [0.1 * i, 0.0, 2.0], "dims_m": [0.5, 1.5, 0.6], "mask_px": int((mask > 0).sum()),
        })
    tracks = {"schema_version": 2, "n_frames": 4, "objects": [
        {"index": 0, "prompt_box": {"prompt": "person"}, "start_frame": 0, "frames": frames}]}
    (out / "tracks.json").write_text(_json.dumps(tracks))
    report_path = tmp_path / "analysis.json"
    assert adapter.main(["analyse", "--tracks", str(out / "tracks.json"), "--report", str(report_path)]) == 0
    report = _json.loads(report_path.read_text())
    obj = report["objects"][0]
    assert obj["presence_fraction"] == 1.0
    assert obj["dims_m"]["height"]["mean"] == 1.5
    assert obj["centre_jitter"]["n_steps"] == 3
    assert 0.0 < obj["neighbour_mask_iou"]["mean"] < 1.0


def test_export_boxes_command(tmp_path):
    import json as _json
    model = tmp_path / "model"
    model.mkdir()
    write_cameras_bin(model / "cameras.bin", {1: ("PINHOLE", 1920, 1080, [1000.0, 1000.0, 960.0, 540.0])})
    write_images_bin(model / "images.bin", [
        {"id": 1, "qvec": (1.0, 0.0, 0.0, 0.0), "tvec": (0.0, 0.0, 0.0), "camera_id": 1,
         "name": "frame_000001.jpg", "points": []},
        {"id": 2, "qvec": (1.0, 0.0, 0.0, 0.0), "tvec": (0.0, 0.0, 0.0), "camera_id": 1,
         "name": "frame_000002.jpg", "points": []},
    ])
    frames = [
        {"frame_index": i, "image": f"frame_{i + 1:06d}.jpg", "score": 1.1,
         "center_m": [0.0, 0.0, 2.0], "dims_m": [0.5, 1.5, 0.6], "rotation": np.eye(3).tolist(),
         "mask_px": 100}
        for i in range(2)
    ]
    tracks = {"n_frames": 2, "objects": [
        {"index": 0, "prompt_box": {"prompt": "person"}, "start_frame": 0, "frames": frames}]}
    tracks_path = tmp_path / "tracks.json"
    tracks_path.write_text(_json.dumps(tracks))
    out = tmp_path / "boxes.json"
    ply = tmp_path / "boxes.ply"
    assert adapter.main(["export-boxes", "--tracks", str(tracks_path), "--model", str(model),
                         "--out", str(out), "--ply", str(ply)]) == 0
    payload = _json.loads(out.read_text())
    assert payload["depth_scale"]["estimated"] is False
    obj = payload["objects"][0]
    # Identity pose, scale 1: centre (0,0,2), corners at centre +- dims/2.
    assert np.allclose(obj["center_world"], [0.0, 0.0, 2.0])
    corners = np.asarray(obj["corners_world"])
    assert np.allclose(corners.min(axis=0), [-0.25, -0.75, 1.7])
    assert np.allclose(corners.max(axis=0), [0.25, 0.75, 2.3])
    assert len(obj["edges"]) == 12
    for a, b in obj["edges"]:  # every edge joins corners differing on one axis
        diff = np.abs(corners[a] - corners[b])
        assert (diff > 1e-9).sum() == 1
    assert "element vertex 8" in ply.read_text()


def test_prune_skips_unregistered_frames(tmp_path):
    # Finding 4: tracks.json holds every extracted frame, but
    # warp-masks only writes masks for frames COLMAP registered.
    # Prune must skip the unregistered frame, not raise on its
    # missing mask, and must not KeyError on the median record.
    import json as _json
    model = tmp_path / "model"
    model.mkdir()
    write_cameras_bin(model / "cameras.bin", {1: ("PINHOLE", 20, 20, [10.0, 10.0, 10.0, 10.0])})
    write_images_bin(model / "images.bin", [
        {"id": 1, "qvec": (1.0, 0.0, 0.0, 0.0), "tvec": (0.0, 0.0, 0.0), "camera_id": 1,
         "name": "frame_000001.jpg", "points": []},
        {"id": 2, "qvec": (1.0, 0.0, 0.0, 0.0), "tvec": (0.0, 0.0, 0.0), "camera_id": 1,
         "name": "frame_000002.jpg", "points": []},
    ])
    masks_dir = tmp_path / "masks_warped"
    (masks_dir / "object_0").mkdir(parents=True)
    for name in ("frame_000001.jpg", "frame_000002.jpg"):
        adapter.write_png_gray(
            masks_dir / "object_0" / f"{name}.png", np.zeros((20, 20), dtype=np.uint8))
    frames = [
        {"frame_index": i, "image": f"frame_{i + 1:06d}.jpg", "score": 1.0,
         "center_m": [0.0, 0.0, 2.0], "dims_m": [0.5, 1.5, 0.6], "mask_px": 0}
        for i in range(3)  # frame_000003.jpg is NOT in the model
    ]
    tracks = {"n_frames": 3, "objects": [
        {"index": 0, "prompt_box": {"prompt": "person"}, "start_frame": 0, "frames": frames}]}
    tracks_path = tmp_path / "tracks.json"
    tracks_path.write_text(_json.dumps(tracks))
    properties = [("x", "float"), ("y", "float"), ("z", "float")]
    dtype = np.dtype([(name, "<f4") for name, _ in properties])
    vertices = np.zeros(2, dtype=dtype)
    vertices["z"] = [2.0, 3.0]
    splat = tmp_path / "scene.ply"
    adapter.write_gaussian_ply(splat, properties, vertices)
    report_path = tmp_path / "report.json"
    assert adapter.main([
        "prune", "--splat", str(splat), "--model", str(model),
        "--masks-dir", str(masks_dir), "--tracks", str(tracks_path),
        "--pruned-out", str(tmp_path / "pruned.ply"),
        "--isolation-dir", str(tmp_path / "isolation"),
        "--report", str(report_path),
        "--min-views", "1", "--min-fraction", "0.6",
    ]) == 0
    report = _json.loads(report_path.read_text())
    assert report["frames_skipped_unregistered"] == 1
    assert report["gaussians_total"] == 2


def test_export_boxes_skips_unregistered_median_frame(tmp_path):
    # Finding 4: when the median finite record's frame was not
    # registered by COLMAP, export-boxes must use a registered
    # frame's pose instead of raising KeyError.
    import json as _json
    model = tmp_path / "model"
    model.mkdir()
    write_cameras_bin(model / "cameras.bin", {1: ("PINHOLE", 1920, 1080, [1000.0, 1000.0, 960.0, 540.0])})
    write_images_bin(model / "images.bin", [
        {"id": 1, "qvec": (1.0, 0.0, 0.0, 0.0), "tvec": (0.0, 0.0, 0.0), "camera_id": 1,
         "name": "frame_000001.jpg", "points": []},
    ])
    frames = [
        {"frame_index": 0, "image": "frame_000009.jpg", "score": 1.0,
         "center_m": [5.0, 5.0, 9.0], "dims_m": [1.0, 1.0, 1.0], "mask_px": 10},
        {"frame_index": 1, "image": "frame_000001.jpg", "score": 1.0,
         "center_m": [0.0, 0.0, 2.0], "dims_m": [0.5, 1.5, 0.6], "mask_px": 10},
        {"frame_index": 2, "image": "frame_000008.jpg", "score": 1.0,
         "center_m": [5.0, 5.0, 9.0], "dims_m": [1.0, 1.0, 1.0], "mask_px": 10},
    ]
    tracks = {"n_frames": 3, "objects": [
        {"index": 0, "prompt_box": {"prompt": "person"}, "start_frame": 0, "frames": frames}]}
    tracks_path = tmp_path / "tracks.json"
    tracks_path.write_text(_json.dumps(tracks))
    out = tmp_path / "boxes.json"
    assert adapter.main(["export-boxes", "--tracks", str(tracks_path),
                         "--model", str(model), "--out", str(out)]) == 0
    payload = _json.loads(out.read_text())
    assert payload["objects"][0]["reference_image"] == "frame_000001.jpg"


# ---------------------------------------------------------------------------
# Regression: PNG filter reconstruction (audit round 2, finding 1).
# Filters 3 (Average) and 4 (Paeth) must reduce every reconstructed
# byte modulo 256 before it becomes the left neighbour of the next
# pixel; accumulating unreduced values silently corrupted most pixels.
# ---------------------------------------------------------------------------

import zlib as _zlib


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    chunk = struct.pack(">I", len(body)) + kind + body
    return chunk + struct.pack(">I", _zlib.crc32(kind + body) & 0xFFFFFFFF)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)


def _encode_png(img: np.ndarray, filt: int) -> bytes:
    """Reference RFC 2083 encoder: one filter type for every row."""
    if img.ndim == 2:
        img = img[:, :, None]
    height, width, channels = img.shape
    raw = bytearray()
    prev = np.zeros((width, channels), dtype=np.uint8)
    for y in range(height):
        raw.append(filt)
        enc = np.zeros((width, channels), dtype=np.uint8)
        for x in range(width):
            for ch in range(channels):
                value = int(img[y, x, ch])
                left = int(img[y, x - 1, ch]) if x >= 1 else 0
                up = int(prev[x, ch])
                up_left = int(prev[x - 1, ch]) if x >= 1 else 0
                if filt == 0:
                    predictor = 0
                elif filt == 1:
                    predictor = left
                elif filt == 2:
                    predictor = up
                elif filt == 3:
                    predictor = (left + up) // 2
                else:
                    predictor = _paeth(left, up, up_left)
                enc[x, ch] = (value - predictor) % 256
        raw.extend(enc.tobytes())
        prev = img[y]
    colour_type = {1: 0, 3: 2}[channels]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, colour_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", _zlib.compress(bytes(raw)))
        + _png_chunk(b"IEND", b"")
    )


@pytest.mark.parametrize("filt", [0, 1, 2, 3, 4])
def test_read_png_gray_filter_types_round_trip(tmp_path: Path, filt: int) -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    path = tmp_path / f"f{filt}.png"
    path.write_bytes(_encode_png(img, filt))
    np.testing.assert_array_equal(adapter.read_png_gray(path), img)


@pytest.mark.parametrize("filt", [3, 4])
def test_read_png_gray_rgb_filter_types_round_trip(tmp_path: Path, filt: int) -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    path = tmp_path / f"rgb{filt}.png"
    path.write_bytes(_encode_png(img, filt))
    np.testing.assert_array_equal(adapter.read_png_gray(path), img[:, :, 0])


def test_read_png_gray_truncated_chunk_raises_value_error(tmp_path: Path) -> None:
    img = np.zeros((8, 8), dtype=np.uint8)
    path = tmp_path / "trunc.png"
    path.write_bytes(_encode_png(img, 0)[:40])
    with pytest.raises(ValueError):
        adapter.read_png_gray(path)


def test_read_png_gray_missing_ihdr_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "noihdr.png"
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IDAT", _zlib.compress(b"\x00" * 9))
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError):
        adapter.read_png_gray(path)

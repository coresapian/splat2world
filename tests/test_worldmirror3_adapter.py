"""Tests for the WorldMirror 3 / Delta3R front-end adapter.

The fixture is a real slice of a WorldMirror 3 Valley output: the
first three cameras, the matching prediction frames cropped to
128x96 with principal points shifted by the crop offset, and the
first 3,000 point cloud vertices. See the fixture README for
provenance and hashes. The point cloud is stored as pointcloud.bin
because the repository ignores *.ply pipeline data; tests copy the
fixture and restore the .ply name.
"""

from __future__ import annotations

import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import worldmirror3_adapter as adapter

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "worldmirror3-valley-slice"
)


def _input_dir(tmp_path: Path) -> Path:
    target = tmp_path / "input"
    shutil.copytree(FIXTURE, target)
    (target / "pointcloud.bin").rename(target / "pointcloud.ply")
    (target / "README.md").unlink(missing_ok=True)
    return target


def test_load_real_slice(tmp_path: Path) -> None:
    data = adapter.load_output_dir(_input_dir(tmp_path))
    assert data["metadata"]["model"] == "worldmirror3"
    assert data["c2w"].shape == (3, 4, 4)
    assert data["images"].shape == (3, 96, 128, 3)
    assert data["xyz"].shape == (3000, 3)
    assert np.all(np.isfinite(data["xyz"]))


def test_convert_writes_colmap_scene(tmp_path: Path) -> None:
    source = _input_dir(tmp_path)
    output = tmp_path / "scene"
    record = adapter.convert(
        source, output, max_points=1000,
        reference_cameras=source / "cameras.npz",
    )
    assert record["frames"] == 3
    assert record["points_total"] == 3000
    assert record["points_kept"] == 1000
    # An explicit cap is labelled diagnostic with the counts.
    diag = record["points_cap_diagnostic"]
    assert diag["max_points"] == 1000
    assert diag["points_dropped"] == 2000
    assert "diagnostic" in diag["label"]
    assert record["front_end"]["scale"].startswith("monocular")
    # Identity reference: residuals at float precision, scale one.
    alignment = record["reference_alignment"]
    assert alignment["scale"] == pytest.approx(1.0, abs=1e-6)
    assert alignment["residual_median"] < 1e-6

    model = output / "sparse" / "0"
    cameras = (model / "cameras.txt").read_text().splitlines()
    assert cameras[-1].startswith("3 PINHOLE 128 96 ")
    images = [
        line for line in (model / "images.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert len(images) == 3
    points = [
        line for line in (model / "points3D.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert len(points) == 1000
    assert len(points[0].split()) == 8
    written = json.loads((output / "front_end.json").read_text())
    assert written["points_kept"] == 1000
    assert sorted(p.name for p in (output / "images").iterdir()) == [
        "image_0000.png", "image_0001.png", "image_0002.png",
    ]
    for label in ("first", "mid", "last"):
        render = output / "renders" / f"camera-{label}.png"
        assert render.is_file()
        assert record["renders"][label]["points_in_view"] > 0


def test_written_pose_inverts_c2w(tmp_path: Path) -> None:
    source = _input_dir(tmp_path)
    output = tmp_path / "scene"
    adapter.convert(source, output, render=False)
    data = adapter.load_output_dir(source)
    lines = [
        line for line in
        (output / "sparse" / "0" / "images.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    for index, line in enumerate(lines):
        parts = line.split()
        qw, qx, qy, qz = (float(value) for value in parts[1:5])
        translation = np.array([float(value) for value in parts[5:8]])
        rotation = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),
             2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz),
             2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw),
             1 - 2 * (qx * qx + qy * qy)],
        ])
        centre = -rotation.T @ translation
        assert centre == pytest.approx(
            data["c2w"][index, :3, 3], abs=1e-6
        )
        assert rotation == pytest.approx(
            data["c2w"][index, :3, :3].T, abs=1e-6
        )


def test_png_header(tmp_path: Path) -> None:
    source = _input_dir(tmp_path)
    output = tmp_path / "scene"
    adapter.convert(source, output, render=False)
    raw = (output / "images" / "image_0000.png").read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", raw[16:24])
    assert (width, height) == (128, 96)


def test_missing_input_raises(tmp_path: Path) -> None:
    source = _input_dir(tmp_path)
    (source / "cameras.npz").unlink()
    with pytest.raises(FileNotFoundError, match="cameras.npz"):
        adapter.convert(source, tmp_path / "scene")


def test_nonempty_output_raises(tmp_path: Path) -> None:
    source = _input_dir(tmp_path)
    output = tmp_path / "scene"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError, match="not empty"):
        adapter.convert(source, output)


def test_alignment_rejects_frame_mismatch(tmp_path: Path) -> None:
    data = adapter.load_output_dir(_input_dir(tmp_path))
    with pytest.raises(ValueError, match="reference has 2 cameras"):
        adapter.align_centres(data["c2w"], data["c2w"][:2])


def test_convert_default_keeps_every_point(tmp_path: Path) -> None:
    # No cap by default (100 percent quality): all 3,000 fixture
    # points land in points3D.txt and no diagnostic thinning is
    # recorded.
    assert adapter.DEFAULT_MAX_POINTS is None
    source = _input_dir(tmp_path)
    output = tmp_path / "scene"
    record = adapter.convert(source, output, render=False)
    assert record["points_total"] == 3000
    assert record["points_kept"] == 3000
    assert record["points_cap_diagnostic"] is None
    points = [
        line for line in
        (output / "sparse" / "0" / "points3D.txt")
        .read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert len(points) == 3000

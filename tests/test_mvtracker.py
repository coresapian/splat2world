"""Tests for the MVTracker adapter and capture ingest audit fixes.

Finding 11: --allow-zero-depth crashed in query sampling, camera
lookup by basename collided across cameras, and a missing depth PNG
crashed with AttributeError. Finding 15: manifest.csv was written by
string join (a comma in a path corrupted it) and negative --offsets
wrapped around the frame list.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mvtracker_adapter as adapter
import mvtracker_capture as capture


def _camera(name: str, offset: float = 0.0) -> dict:
    K = np.array([[100.0, 0.0, 4.0], [0.0, 100.0, 3.0], [0.0, 0.0, 1.0]])
    extr = np.zeros((3, 4))
    extr[:3, :3] = np.eye(3)
    extr[0, 3] = offset
    return {"name": name, "K": K, "extr": extr}


def _write_image(path: Path, value: int = 120) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((6, 8, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


def _write_frame_stub(path: Path) -> None:
    # The capture paths exercised here (explicit offsets, no flash
    # detection) never decode image contents, so a stub file with an
    # image suffix is enough and needs no imaging library.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xd9")


def test_assemble_matches_cameras_by_full_relative_path(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    images = tmp_path / "images"
    depths = tmp_path / "depths"
    depths.mkdir()
    for cam in ("cam0", "cam1"):
        _write_image(images / cam / "0001.jpg")
        np.save(depths / f"{cam}.npy", np.ones((6, 8), dtype=np.float32))
    rows = [
        {"frame": 0, "view": 0, "image": "cam0/0001.jpg", "depth": "cam0.npy"},
        {"frame": 0, "view": 1, "image": "cam1/0001.jpg", "depth": "cam1.npy"},
    ]
    cameras = {
        "cam0/0001.jpg": _camera("cam0/0001.jpg", offset=0.0),
        "cam1/0001.jpg": _camera("cam1/0001.jpg", offset=5.0),
    }
    _rgbs, _d, _i, extrs = adapter.assemble(rows, images, depths, cameras)
    assert extrs[0, 0, 0, 3] == 0.0
    assert extrs[1, 0, 0, 3] == 5.0


def test_assemble_missing_depth_png_raises_value_error(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    images = tmp_path / "images"
    depths = tmp_path / "depths"
    depths.mkdir()
    _write_image(images / "0001.jpg")
    rows = [{"frame": 0, "view": 0, "image": "0001.jpg",
             "depth": "missing.png"}]
    cameras = {"0001.jpg": _camera("0001.jpg")}
    with pytest.raises(ValueError, match="cannot read depth"):
        adapter.assemble(rows, images, depths, cameras)


def test_grid_query_points_shape() -> None:
    intrs = np.zeros((2, 1, 3, 3), dtype=np.float32)
    extrs = np.zeros((2, 1, 3, 4), dtype=np.float32)
    for v in range(2):
        intrs[v, 0] = np.eye(3)
        extrs[v, 0, :3, :3] = np.eye(3)
    qp = adapter.grid_query_points(intrs, extrs, (6, 8), count=16)
    assert qp.shape == (16, 4)
    assert np.isfinite(qp).all()


def test_capture_manifest_quotes_commas_in_paths(tmp_path: Path) -> None:
    feed = tmp_path / "cam,0"
    feed.mkdir()
    for i in range(3):
        _write_frame_stub(feed / f"{i:06d}.jpg")
    out = tmp_path / "out"
    capture.simultaneous([feed], out, offsets=[0], use_flash=False)
    rows = adapter.read_manifest(out / "manifest.csv")
    assert len(rows) == 3
    assert rows[0]["image"].endswith("000000.jpg")
    assert "cam,0" in rows[0]["image"]


def test_capture_negative_offset_rejected(tmp_path: Path) -> None:
    feed = tmp_path / "cam0"
    feed.mkdir()
    for i in range(3):
        _write_frame_stub(feed / f"{i:06d}.jpg")
    with pytest.raises(ValueError, match="zero or positive"):
        capture.simultaneous([feed], tmp_path / "out", offsets=[-1],
                             use_flash=False)


# ---------------------------------------------------------------------------
# Regression: manifest and query-point edge cases (audit round 2, finding 9)
# ---------------------------------------------------------------------------


def test_grid_query_points_count_not_divisible_by_views() -> None:
    intrs = np.zeros((3, 1, 3, 3), dtype=np.float32)
    extrs = np.zeros((3, 1, 3, 4), dtype=np.float32)
    for v in range(3):
        intrs[v, 0] = np.eye(3)
        extrs[v, 0, :3, :3] = np.eye(3)
    qp = adapter.grid_query_points(intrs, extrs, (6, 8), count=5)
    assert qp.shape == (5, 4)


def test_grid_query_points_zero_count_is_empty_grid() -> None:
    intrs = np.zeros((2, 1, 3, 3), dtype=np.float32)
    extrs = np.zeros((2, 1, 3, 4), dtype=np.float32)
    qp = adapter.grid_query_points(intrs, extrs, (6, 8), count=0)
    assert qp.shape == (0, 4)


def test_assemble_absolute_image_paths_match_relative_cameras(tmp_path: Path) -> None:
    """mvtracker_capture writes absolute image paths; assemble must
    still match them to COLMAP cameras keyed by relative path."""
    pytest.importorskip("cv2")
    images = tmp_path / "images"
    depths = tmp_path / "depths"
    depths.mkdir()
    for cam in ("cam0", "cam1"):
        _write_image(images / cam / "0001.jpg")
        np.save(depths / f"{cam}.npy", np.ones((6, 8), dtype=np.float32))
    rows = [
        {"frame": 0, "view": 0, "image": str(images / "cam0" / "0001.jpg"),
         "depth": "cam0.npy"},
        {"frame": 0, "view": 1, "image": str(images / "cam1" / "0001.jpg"),
         "depth": "cam1.npy"},
    ]
    cameras = {
        "cam0/0001.jpg": _camera("cam0/0001.jpg", offset=0.0),
        "cam1/0001.jpg": _camera("cam1/0001.jpg", offset=5.0),
    }
    _rgbs, _d, _i, extrs = adapter.assemble(rows, images, depths, cameras)
    assert extrs[0, 0, 0, 3] == 0.0
    assert extrs[1, 0, 0, 3] == 5.0


def test_assemble_rejects_duplicate_rows(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    images = tmp_path / "images"
    depths = tmp_path / "depths"
    depths.mkdir()
    _write_image(images / "0001.jpg")
    np.save(depths / "d.npy", np.ones((6, 8), dtype=np.float32))
    row = {"frame": 0, "view": 0, "image": "0001.jpg", "depth": "d.npy"}
    cameras = {"0001.jpg": _camera("0001.jpg")}
    with pytest.raises(ValueError, match="duplicate manifest entry"):
        adapter.assemble([row, dict(row)], images, depths, cameras)


def test_assemble_rejects_empty_manifest(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    with pytest.raises(ValueError, match="no rows"):
        adapter.assemble([], tmp_path, tmp_path, {})


def test_validate_bundle_bad_shapes_raise_value_error() -> None:
    """Shape checks are raises, not asserts, so python -O cannot
    strip them."""
    with pytest.raises(ValueError, match="depths shape"):
        adapter.validate_bundle(
            np.zeros((1, 1, 3, 4, 4), dtype=np.uint8),
            np.zeros((9, 9), dtype=np.float32),
            np.zeros((1, 1, 3, 3), dtype=np.float32),
            np.zeros((1, 1, 3, 4), dtype=np.float32),
            np.zeros((2, 4), dtype=np.float32),
        )

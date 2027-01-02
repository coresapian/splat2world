"""Tests for the 4K4World front-end adapter.

The end-to-end test drives the adapter against a fake 4K4World
checkout whose infer.py writes a small real PLY header plus the two
videos, so the adapter's export, counting, SPZ, and metadata behaviour
is pinned without a graphics card or the real model weights.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fourk4world_adapter as adapter


def _write_ply(path: Path, vertices: int) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {vertices}\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    )
    path.write_bytes(header.encode("ascii") + b"\x00" * (vertices * 12))


def _fake_checkout(root: Path, vertices: int = 7) -> Path:
    checkout = root / "4K4World"
    checkout.mkdir()
    script = checkout / "infer.py"
    script.write_text(
        "import sys, pathlib\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        f"(out / 'gaussians.ply').write_bytes({b'placeholder'!r})\n",
        encoding="utf-8",
    )
    # The fake writes a real header via a helper the test installs below.
    return checkout


def _install_fake_infer(checkout: Path, vertices: int) -> None:
    header = (
        "ply\\nformat binary_little_endian 1.0\\n"
        f"element vertex {vertices}\\n"
        "property float x\\nend_header\\n"
    )
    (checkout / "infer.py").write_text(
        "import sys, pathlib\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        f"(out / 'gaussians.ply').write_bytes('{header}'.encode() + b'\\x00' * {vertices * 4})\n"
        "(out / 'interpolation.mp4').write_bytes(b'video-a')\n"
        "(out / 'spiral.mp4').write_bytes(b'video-b')\n",
        encoding="utf-8",
    )


def _images(folder: Path, count: int = 5) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (folder / f"img{i}.jpg").write_bytes(b"\xff\xd8")
    return folder


def test_count_gaussians_reads_header(tmp_path: Path) -> None:
    ply = tmp_path / "a.ply"
    _write_ply(ply, 1347328)
    assert adapter.count_gaussians(ply) == 1347328


def test_count_gaussians_rejects_missing_vertex_line(tmp_path: Path) -> None:
    ply = tmp_path / "bad.ply"
    ply.write_bytes(b"ply\nend_header\n")
    with pytest.raises(RuntimeError):
        adapter.count_gaussians(ply)


def test_list_input_images_enforces_3_to_9(tmp_path: Path) -> None:
    folder = _images(tmp_path / "in", count=2)
    with pytest.raises(RuntimeError):
        adapter.list_input_images(folder)


def test_missing_infer_py_is_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        adapter.run(
            input_dir=_images(tmp_path / "in"),
            output_dir=tmp_path / "out",
            fourk4world_dir=tmp_path / "nope",
            python=Path(sys.executable),
        )


def test_end_to_end_fake_checkout(tmp_path: Path) -> None:
    checkout = _fake_checkout(tmp_path)
    _install_fake_infer(checkout, vertices=7)

    fake_transform = tmp_path / "splat-transform"
    fake_transform.write_text(
        "#!/bin/sh\n"
        "cp \"$2\" \"$3\"\n",
        encoding="utf-8",
    )
    fake_transform.chmod(fake_transform.stat().st_mode | stat.S_IEXEC)

    output = tmp_path / "out"
    metadata = adapter.run(
        input_dir=_images(tmp_path / "in"),
        output_dir=output,
        fourk4world_dir=checkout,
        python=Path(sys.executable),
        splat_transform=fake_transform,
    )

    assert (output / "visuals" / "scene.ply").is_file()
    assert (output / "web" / "scene.distribution.spz").is_file()
    assert (output / "interpolation.mp4").read_bytes() == b"video-a"
    assert (output / "spiral.mp4").read_bytes() == b"video-b"
    assert metadata["front_end"]["gaussians"] == 7
    assert metadata["front_end"]["rad_required"] is False
    on_disk = json.loads((output / "metadata.json").read_text())
    assert on_disk == metadata


def _fake_transform(tmp_path: Path) -> Path:
    fake = tmp_path / "splat-transform"
    fake.write_text("#!/bin/sh\ncp \"$2\" \"$3\"\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return fake


def _fake_rad_builder(tmp_path: Path) -> Path:
    fake = tmp_path / "rad-builder"
    fake.write_text("#!/bin/sh\ncp \"$1\" \"$2\"\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return fake


def test_over_threshold_with_only_splat_transform_raises(tmp_path: Path) -> None:
    # Finding 12: supplying --splat-transform alone used to satisfy
    # the over-threshold check while no RAD copy was ever built.
    checkout = _fake_checkout(tmp_path)
    _install_fake_infer(checkout, vertices=2_000_001)
    with pytest.raises(RuntimeError, match="RAD"):
        adapter.run(
            input_dir=_images(tmp_path / "in"),
            output_dir=tmp_path / "out",
            fourk4world_dir=checkout,
            python=Path(sys.executable),
            splat_transform=_fake_transform(tmp_path),
        )


def test_over_threshold_with_rad_builder_builds_rad(tmp_path: Path) -> None:
    checkout = _fake_checkout(tmp_path)
    _install_fake_infer(checkout, vertices=2_000_001)
    output = tmp_path / "out"
    metadata = adapter.run(
        input_dir=_images(tmp_path / "in"),
        output_dir=output,
        fourk4world_dir=checkout,
        python=Path(sys.executable),
        splat_transform=_fake_transform(tmp_path),
        rad_builder=_fake_rad_builder(tmp_path),
    )
    assert (output / "web" / "scene.distribution.spz").is_file()
    assert (output / "web" / "scene.distribution.rad").is_file()
    assert metadata["front_end"]["rad_required"] is True
    assert metadata["outputs"]["web/scene.distribution.rad"]["bytes"] > 0


def test_spz_is_labelled_distribution_not_master() -> None:
    m = adapter.build_metadata(scene_name="s", input_dir=Path("."), images=[], fov_mode="none", iterations=0, gaussians=1, timings={}, ply_bytes=10, spz_bytes=2, rad_bytes=3)
    assert m["outputs"]["visuals/scene.ply"]["judged_default"] is True
    assert m["outputs"]["visuals/scene.ply"]["lossless"] is True
    for k in ("web/scene.distribution.spz", "web/scene.distribution.rad"):
        assert m["outputs"][k]["lossless"] is False
        assert m["outputs"][k]["judged_default"] is False

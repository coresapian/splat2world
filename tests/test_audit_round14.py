"""Regression tests for the round 14 round-12 residuals: the
weights gate before execution with per-file verification, the
header-first caps, the index byte cap, repeated-reference
caching, the rechecked stem suffix, and the D3 documentation."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

import depthpro2_runner as runner


class FakeAdapter:
    def __init__(self):
        self.calls = []

    def run_image(self, image_path, output_dir, model_name="depthpro2-s",
                  model=None):
        self.calls.append(str(image_path))
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        np.save(output_dir / f"{stem}.depth.npy",
                np.full((6, 8), 5.0, dtype=np.float32))
        np.save(output_dir / f"{stem}.sky.npy", np.zeros((6, 8), dtype=bool))
        return {"depth_file": f"{stem}.depth.npy",
                "sky_file": f"{stem}.sky.npy",
                "focallength_px": 321.0, "stats": {}}


def _torch_cache():
    torch = pytest.importorskip("torch")
    return Path(torch.hub.get_dir()) / "checkpoints"


# --------------------------------------------------------------- weights

def test_weights_gate_fires_before_any_image_runs(tmp_path, monkeypatch):
    cache = _torch_cache()
    if not (cache / runner.MODEL_TIERS["depthpro2-s"]["checkpoint"]).exists():
        pytest.skip("default tier checkpoint not cached")
    monkeypatch.setitem(runner.MODEL_TIERS["depthpro2-s"],
                        "checkpoint_sha256", "0" * 64)
    fake = FakeAdapter()
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="do not match the pinned"):
        runner.run_depth_bundle([image], tmp_path / "out", adapter_module=fake)
    assert fake.calls == []  # the gate fired before execution
    assert not (tmp_path / "out").exists()


def test_focal_checkpoint_is_verified_too(tmp_path, monkeypatch):
    cache = _torch_cache()
    if not (cache / runner.FOV_CHECKPOINT).exists():
        pytest.skip("focal checkpoint not cached")
    monkeypatch.setattr(runner, "FOV_CHECKPOINT_SHA256", "0" * 64)
    info_error = None
    try:
        runner._weights_provenance("depthpro2-s")
    except RuntimeError as exc:
        info_error = exc
    assert info_error is not None
    assert runner.FOV_CHECKPOINT in str(info_error)


def test_provenance_reports_per_file_state():
    cache = _torch_cache()
    info = runner._weights_provenance("depthpro2-s")
    assert info["checkpoint_verified"] == (
        cache / info["checkpoint"]).exists()
    assert info["fov_verified"] == (cache / runner.FOV_CHECKPOINT).exists()
    assert info["verified"] == (info["checkpoint_verified"]
                                and info["fov_verified"])


def test_unverified_weights_warn_loudly(tmp_path, capsys):
    fake = FakeAdapter()
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    index = runner.run_depth_bundle([image], tmp_path / "out",
                                    model_name="depthpro2-b",
                                    adapter_module=fake)
    assert index["weights"]["verified"] is False  # tier b is unpinned
    assert "not fully verified" in capsys.readouterr().err


# --------------------------------------------------------------- caps

def _bundle_with_header_only_array(tmp_path, shape):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    target = bundle / "a.depth.npy"
    # A hand-built .npy v1.0 header declaring `shape`, with no array
    # data behind it: a loader that reads data before checking the
    # header dies on the missing data instead of refusing cleanly.
    header = ("{'descr': '<f4', 'fortran_order': False, 'shape': "
              f"{shape}, }}")
    pad = (64 - (10 + len(header) + 1) % 64) % 64
    header = header + " " * pad + "\n"
    with open(target, "wb") as handle:
        handle.write(b"\x93NUMPY\x01\x00")
        handle.write(len(header).to_bytes(2, "little"))
        handle.write(header.encode("latin-1"))
    np.save(bundle / "a.sky.npy", np.zeros((6, 8), dtype=bool))
    (bundle / "index.json").write_text(json.dumps({
        "views": [{"image": "a.jpg",
                   "files": {"depth": "a.depth.npy", "sky": "a.sky.npy"}}]}))
    return bundle


def test_header_declared_size_refused_before_loading(tmp_path):
    bundle = _bundle_with_header_only_array(tmp_path, (100000, 100000))
    with pytest.raises(ValueError, match="header declares"):
        runner.load_depth_bundle(bundle)


def test_repeated_references_load_once(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    np.save(bundle / "a.depth.npy", np.full((6, 8), 5.0, dtype=np.float32))
    np.save(bundle / "a.sky.npy", np.zeros((6, 8), dtype=bool))
    views = [{"image": f"v{i}.jpg",
              "files": {"depth": "a.depth.npy", "sky": "a.sky.npy"}}
             for i in range(50)]
    (bundle / "index.json").write_text(json.dumps({"views": views}))
    real_load = np.load
    calls = []

    def counting_load(*args, **kwargs):
        calls.append(args[0])
        return real_load(*args, **kwargs)

    import unittest.mock as mock
    with mock.patch.object(runner.np, "load", counting_load):
        loaded = runner.load_depth_bundle(bundle)
    assert len(loaded) == 50
    assert len(calls) == 2  # one depth file, one sky file


def test_index_byte_cap(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    np.save(bundle / "a.depth.npy", np.full((6, 8), 5.0, dtype=np.float32))
    np.save(bundle / "a.sky.npy", np.zeros((6, 8), dtype=bool))
    (bundle / "index.json").write_text(json.dumps({
        "views": [{"image": "a.jpg",
                   "files": {"depth": "a.depth.npy", "sky": "a.sky.npy"}}],
        "padding": "x" * 500}))
    monkeypatch.setattr(runner, "MAX_INDEX_BYTES", 100)
    with pytest.raises(ValueError, match="The bundle index is"):
        runner.load_depth_bundle(bundle)


# --------------------------------------------------------------- stem

def test_stem_suffix_rechecked_until_free(tmp_path):
    """The auditor's counterexample shape: a natural file already
    owns the suffixed name the collision handling would mint."""
    fake = FakeAdapter()
    (tmp_path / "cam").mkdir()
    (tmp_path / "baz").mkdir()
    images = []
    for rel in ("cam_foo_00002.jpg", "cam/foo.jpg", "cam_foo.jpg",
                "baz/foo.jpg"):
        p = tmp_path / rel
        p.write_bytes(b"x")
        images.append(p)
    index = runner.run_depth_bundle(images, tmp_path / "out",
                                    adapter_module=fake)
    files = [v["files"]["depth"] for v in index["views"]]
    assert len(set(files)) == 4
    for name in files:
        assert (tmp_path / "out" / name).exists()


# --------------------------------------------------------------- docs

def test_install_message_and_readme_document_the_real_path():
    message = runner.INSTALL_MESSAGE
    assert "credential helper" in message
    assert "SSH key or token" not in message
    readme = (ROOT / "README.md").read_text()
    assert "depth-pro-2-adapter[upstream]" in readme
    assert "HF_TOKEN" in readme
    assert "SHA-256" in readme

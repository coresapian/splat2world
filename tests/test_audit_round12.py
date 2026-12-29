"""Regression tests for the round 12 Depth Pro 2 delta audit fixes:
D1 bundle containment, allow_pickle and shape validation; D2 tier
allowlist and weights pinning; D3 OpenCV on the depthpro2 install
path; LOW length/empty checks and stem uniqueness."""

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
        self.calls.append((str(image_path), model_name))
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        depth = np.full((6, 8), 5.0, dtype=np.float32)
        sky = np.zeros((6, 8), dtype=bool)
        np.save(output_dir / f"{stem}.depth.npy", depth)
        np.save(output_dir / f"{stem}.sky.npy", sky)
        return {"depth_file": f"{stem}.depth.npy",
                "sky_file": f"{stem}.sky.npy",
                "focallength_px": 321.0, "stats": {}}


def _write_bundle(tmp_path, depth_name="a.depth.npy", sky_name="a.sky.npy",
                  depth_shape=(6, 8), sky_shape=(6, 8), model="depthpro2-s",
                  dirname="bundle"):
    bundle = tmp_path / dirname
    bundle.mkdir()
    np.save(bundle / "a.depth.npy", np.full(depth_shape, 5.0, dtype=np.float32))
    np.save(bundle / "a.sky.npy", np.zeros(sky_shape, dtype=bool))
    (bundle / "index.json").write_text(json.dumps({
        "depth_source": "depth-pro-2", "model": model,
        "views": [{"image": "a.jpg",
                   "files": {"depth": depth_name, "sky": sky_name},
                   "focallength_px": 321.0}]}))
    return bundle


# --------------------------------------------------------------- D1

def test_bundle_index_cannot_escape_the_bundle_folder(tmp_path):
    bundle = _write_bundle(tmp_path, depth_name="../outside.npy")
    np.save(tmp_path / "outside.npy", np.full((6, 8), 5.0, dtype=np.float32))
    with pytest.raises(ValueError, match="escapes"):
        runner.load_depth_bundle(bundle)


def test_bundle_load_refuses_pickled_arrays(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    crafted = np.empty((2, 2), dtype=object)
    crafted[:] = "x"
    np.save(bundle / "a.depth.npy", crafted)  # object arrays pickle
    np.save(bundle / "a.sky.npy", np.zeros((2, 2), dtype=bool))
    (bundle / "index.json").write_text(json.dumps({
        "views": [{"image": "a.jpg",
                   "files": {"depth": "a.depth.npy", "sky": "a.sky.npy"}}]}))
    with pytest.raises((ValueError, Exception)):
        runner.load_depth_bundle(bundle)


def test_bundle_shape_mismatch_and_pixel_cap(tmp_path, monkeypatch):
    bundle = _write_bundle(tmp_path, sky_shape=(6, 9))
    with pytest.raises(ValueError, match="shapes differ"):
        runner.load_depth_bundle(bundle)
    bundle = _write_bundle(tmp_path, dirname="bundle2")
    monkeypatch.setattr(runner, "MAX_BUNDLE_PIXELS", 10)
    with pytest.raises(ValueError, match="implausible size"):
        runner.load_depth_bundle(bundle)


def test_empty_bundle_index_refused(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "index.json").write_text(json.dumps({"views": []}))
    with pytest.raises(ValueError, match="no views"):
        runner.load_depth_bundle(bundle)


# --------------------------------------------------------------- D2

def test_unknown_model_tier_refused_before_any_run(tmp_path):
    fake = FakeAdapter()
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unknown Depth Pro 2 model tier"):
        runner.run_depth_bundle([image], tmp_path / "out",
                                model_name="depthpro2-xl", adapter_module=fake)
    assert fake.calls == []


def test_weights_provenance_recorded_in_index(tmp_path):
    fake = FakeAdapter()
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    index = runner.run_depth_bundle([image], tmp_path / "out",
                                    adapter_module=fake)
    weights = index["weights"]
    assert weights["checkpoint"] == "depthpro2-s-bgcc6f8bg3.pt"
    assert weights["checkpoint_sha256"] == runner.MODEL_TIERS["depthpro2-s"]["checkpoint_sha256"]
    assert weights["fov_checkpoint"] == runner.FOV_CHECKPOINT


def test_weights_hash_mismatch_refuses(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    cached = Path(torch.hub.get_dir()) / "checkpoints" / runner.MODEL_TIERS["depthpro2-s"]["checkpoint"]
    if not cached.exists():
        pytest.skip("default tier checkpoint not in the torch hub cache")
    monkeypatch.setitem(runner.MODEL_TIERS["depthpro2-s"], "checkpoint_sha256", "0" * 64)
    fake = FakeAdapter()
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="do not match the pinned"):
        runner.run_depth_bundle([image], tmp_path / "out", adapter_module=fake)


# --------------------------------------------------------------- D3

def test_depthpro2_extra_carries_opencv_bounded():
    text = (ROOT / "pyproject.toml").read_text()
    section = text.split("depthpro2 = [", 1)[1].split("]", 1)[0]
    assert "opencv-python>=4.8,<5.0" in section
    assert "opencv-python>=4.8,<5.0" in text.split("mesh = [", 1)[1].split("]", 1)[0]
    message = runner.INSTALL_MESSAGE
    assert "upstream" in message and "HF_TOKEN" in message
    assert "coresapian" in message  # the private-repo access note


# --------------------------------------------------------------- LOWs

def test_gate_rejects_empty_and_mismatched_lengths():
    depth = np.full((6, 8), 5.0, dtype=np.float32)
    opacity = np.ones((6, 8), dtype=np.float32)
    view = {"depth": depth, "sky": np.zeros((6, 8), dtype=bool),
            "model": "depthpro2-s"}
    with pytest.raises(ValueError, match="No bundle views"):
        runner.gate_depth_bundle([depth], [opacity], [])
    with pytest.raises(ValueError, match="same length"):
        runner.gate_depth_bundle([depth], [opacity], [view, view])


def test_candidate_arrays_reject_shape_mismatch():
    view = {"depth": np.full((6, 8), 5.0, dtype=np.float32),
            "sky": np.zeros((6, 9), dtype=bool)}
    with pytest.raises(ValueError, match="shapes differ"):
        runner.candidate_arrays([view])


def test_stem_uniqueness_against_folded_collision(tmp_path):
    fake = FakeAdapter()
    (tmp_path / "cam0").mkdir()
    (tmp_path / "cam1").mkdir()
    images = []
    for rel in ("cam0/0001.jpg", "cam1/0001.jpg", "cam0_0001.jpg"):
        p = tmp_path / rel
        p.write_bytes(b"x")
        images.append(p)
    index = runner.run_depth_bundle(images, tmp_path / "out",
                                    adapter_module=fake)
    files = [v["files"]["depth"] for v in index["views"]]
    assert len(set(files)) == 3
    for name in files:
        assert (tmp_path / "out" / name).exists()

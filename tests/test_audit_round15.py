"""Regression tests for round 15 (board update 348): the
aggregate bundle memory cap, the unverified warning recorded in
the bundle index with a loud pre-run notice, and the README pin
drift test."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

import depthpro2_runner as runner


def _bundle(tmp_path, view_count=2):
    bundle = tmp_path / "bundle"
    bundle.mkdir(parents=True)
    views = []
    for i in range(view_count):
        np.save(bundle / f"v{i}.depth.npy",
                np.full((6, 8), 5.0, dtype=np.float32))
        np.save(bundle / f"v{i}.sky.npy", np.zeros((6, 8), dtype=bool))
        views.append({"image": f"v{i}.jpg",
                      "files": {"depth": f"v{i}.depth.npy",
                                "sky": f"v{i}.sky.npy"}})
    (bundle / "index.json").write_text(json.dumps({"views": views}))
    return bundle


# ------------------------------------------------- aggregate cap

def test_aggregate_cap_bounds_a_whole_load(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, view_count=2)
    # One view costs 480 bytes here (raw depth+sky retained, plus
    # the two conversion copies); two views cost 960.
    monkeypatch.setattr(runner, "MAX_BUNDLE_TOTAL_BYTES", 500)
    with pytest.raises(ValueError, match="total over 500 bytes"):
        runner.load_depth_bundle(bundle)


def test_aggregate_cap_admits_what_fits(tmp_path, monkeypatch):
    real_cap = runner.MAX_BUNDLE_TOTAL_BYTES
    bundle = _bundle(tmp_path, view_count=1)
    monkeypatch.setattr(runner, "MAX_BUNDLE_TOTAL_BYTES", 500)
    assert len(runner.load_depth_bundle(bundle)) == 1
    monkeypatch.setattr(runner, "MAX_BUNDLE_TOTAL_BYTES", real_cap)
    bundle2 = _bundle(tmp_path / "two", view_count=2)
    assert len(runner.load_depth_bundle(bundle2)) == 2


# ------------------------------------------------- warning in the record

class FakeAdapter:
    def run_image(self, image_path, output_dir, model_name="depthpro2-s",
                  model=None):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        np.save(output_dir / f"{stem}.depth.npy",
                np.full((6, 8), 5.0, dtype=np.float32))
        np.save(output_dir / f"{stem}.sky.npy", np.zeros((6, 8), dtype=bool))
        return {"depth_file": f"{stem}.depth.npy",
                "sky_file": f"{stem}.sky.npy",
                "focallength_px": 321.0, "stats": {}}


def test_unverified_warning_is_loud_before_and_recorded_in_index(tmp_path, capsys):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    index = runner.run_depth_bundle([image], tmp_path / "out",
                                    model_name="depthpro2-b",
                                    adapter_module=FakeAdapter())
    assert index["weights"]["verified"] is False
    assert index["weights"]["warning"]  # recorded in the bundle itself
    err = capsys.readouterr().err
    assert "before this run" in err       # loud before execution
    assert "not fully verified" in err    # and again after it


def test_verified_run_records_no_warning(tmp_path):
    cache = pytest.importorskip("torch")
    cache_dir = Path(cache.hub.get_dir()) / "checkpoints"
    tier = runner.MODEL_TIERS["depthpro2-s"]
    if not (cache_dir / tier["checkpoint"]).exists() or not (
            cache_dir / runner.FOV_CHECKPOINT).exists():
        pytest.skip("pinned checkpoints not cached here")
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    index = runner.run_depth_bundle([image], tmp_path / "out",
                                    adapter_module=FakeAdapter())
    assert index["weights"]["verified"] is True
    assert index["weights"]["warning"] is None


# ------------------------------------------------- README pin drift

def test_readme_pins_match_the_code():
    readme = (ROOT / "README.md").read_text()
    match = re.search(r"depth-pro-2-adapter@([0-9a-f]{40})", readme)
    assert match, "README install command lost its pinned adapter commit"
    code_pin = re.search(r"@([0-9a-f]{40})", runner.ADAPTER_DEPENDENCY)
    assert code_pin, "ADAPTER_DEPENDENCY lost its pinned commit"
    # Equality, not substring: a README naming a string that merely
    # contains the commit (or the reverse) is drift too.
    assert match.group(1) == code_pin.group(1)
    for tier in runner.MODEL_TIERS:
        assert tier in readme
    assert "apple/DepthPro2" in readme
    assert "apple/DepthPro2" in runner.INSTALL_MESSAGE

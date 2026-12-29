"""Regression tests for round 17 (board update 358): the
aggregate cap refuses before the crossing view is allocated, the
unverified warning is loud before the adapter runs and is in the
written index file, and loading a bundle surfaces the warning
its index recorded."""

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

import depthpro2_runner as runner


def _bundle(tmp_path, view_count=2, weights=None):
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
    record = {"views": views}
    if weights is not None:
        record["weights"] = weights
    (bundle / "index.json").write_text(json.dumps(record))
    return bundle


def test_aggregate_refusal_happens_before_the_crossing_view_loads(
        tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, view_count=2)
    monkeypatch.setattr(runner, "MAX_BUNDLE_TOTAL_BYTES", 500)
    real_load = np.load
    calls = []

    def counting_load(*args, **kwargs):
        calls.append(args[0])
        return real_load(*args, **kwargs)

    import unittest.mock as mock
    with mock.patch.object(runner.np, "load", counting_load):
        with pytest.raises(ValueError, match="refusing before the view"):
            runner.load_depth_bundle(bundle)
    # Only the first view's two files were loaded; the crossing
    # view was refused from its headers, before allocation.
    assert len(calls) == 2


def test_loading_a_bundle_surfaces_its_recorded_warning(tmp_path, capsys):
    bundle = _bundle(tmp_path, view_count=1, weights={
        "verified": False,
        "warning": "weights not fully verified; per-file state recorded"})
    assert len(runner.load_depth_bundle(bundle)) == 1
    assert "not fully verified" in capsys.readouterr().err
    quiet = _bundle(tmp_path / "quiet", view_count=1,
                    weights={"verified": True, "warning": None})
    assert len(runner.load_depth_bundle(quiet)) == 1
    assert capsys.readouterr().err == ""


class SnapshottingAdapter:
    def __init__(self, buffer):
        self.buffer = buffer
        self.at_first_call = None

    def run_image(self, image_path, output_dir, model_name="depthpro2-s",
                  model=None):
        if self.at_first_call is None:
            self.at_first_call = self.buffer.getvalue()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        np.save(output_dir / f"{stem}.depth.npy",
                np.full((6, 8), 5.0, dtype=np.float32))
        np.save(output_dir / f"{stem}.sky.npy", np.zeros((6, 8), dtype=bool))
        return {"depth_file": f"{stem}.depth.npy",
                "sky_file": f"{stem}.sky.npy",
                "focallength_px": 321.0, "stats": {}}


def test_warning_precedes_execution_and_lands_in_the_written_index(tmp_path):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    buffer = io.StringIO()
    adapter = SnapshottingAdapter(buffer)
    with contextlib.redirect_stderr(buffer):
        runner.run_depth_bundle([image], tmp_path / "out",
                                model_name="depthpro2-b",
                                adapter_module=adapter)
    # Timing: the warning was already out before the adapter ran.
    assert adapter.at_first_call is not None
    assert "before this run" in adapter.at_first_call
    # The written file, not only the returned dict, carries it.
    written = json.loads((tmp_path / "out" / "index.json").read_text())
    assert written["weights"]["verified"] is False
    assert written["weights"]["warning"]


def test_readme_states_the_unpinned_tier_disposition():
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert "Only the default tier is pinned today" in readme
    assert "never from a published value" in readme

"""Regression tests for round 19 (board update 367): loading a
bundle with a crafted index neither crashes nor echoes the
crafted text, the projection parses each distinct file header
once, and the README covers the pinned tier's first run."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

import depthpro2_runner as runner


def _bundle(tmp_path, weights, view_count=1):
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
    if weights is not ...:
        record["weights"] = weights
    (bundle / "index.json").write_text(json.dumps(record))
    return bundle


def test_crafted_non_dict_weights_neither_crashes_nor_echoes(
        tmp_path, capsys):
    bundle = _bundle(tmp_path, "CRAFTED-WEIGHTS-TEXT")
    assert len(runner.load_depth_bundle(bundle)) == 1
    assert "CRAFTED-WEIGHTS-TEXT" not in capsys.readouterr().err


def test_crafted_warning_text_is_not_echoed(tmp_path, capsys):
    bundle = _bundle(tmp_path, {"verified": False,
                                 "warning": "CRAFTED-MARKER trust me"})
    assert len(runner.load_depth_bundle(bundle)) == 1
    err = capsys.readouterr().err
    assert "not fully verified" in err       # our fixed wording
    assert "CRAFTED-MARKER" not in err       # never the file's words


def test_projection_parses_each_distinct_header_once(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    np.save(bundle / "depth.npy", np.zeros((4, 4), dtype=np.float32))
    np.save(bundle / "sky.npy", np.zeros((4, 4), dtype=bool))
    views = [{"image": f"{i}.jpg",
              "files": {"depth": "depth.npy", "sky": "sky.npy"}}
             for i in range(50)]
    (bundle / "index.json").write_text(json.dumps({"views": views}))
    real_header = runner._npy_header
    calls = []

    def counting(target):
        calls.append(target)
        return real_header(target)

    monkeypatch.setattr(runner, "_npy_header", counting)
    assert len(runner.load_depth_bundle(bundle)) == 50
    # Two parses for the projection (first view; the other 49 hit
    # the header cache) and two for the actual loads.
    assert len(calls) == 4


def test_readme_covers_the_pinned_tiers_first_run():
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert "the first run downloads them and runs unverified" in readme
    assert "the pin gates every run from the second one on" in readme

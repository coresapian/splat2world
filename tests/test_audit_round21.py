"""Regression tests for round 21 (board update 377): a bundle
index that is not a JSON object is refused clearly, a malformed
weights record is loud in our words rather than silent, and the
rate-limit environment value is validated."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

import api
import depthpro2_runner as runner


def _bundle(tmp_path, record):
    bundle = tmp_path / "bundle"
    bundle.mkdir(parents=True)
    np.save(bundle / "v.depth.npy", np.full((6, 8), 5.0, dtype=np.float32))
    np.save(bundle / "v.sky.npy", np.zeros((6, 8), dtype=bool))
    (bundle / "index.json").write_text(json.dumps(record))
    return bundle


def test_non_dict_index_is_refused_with_a_clear_error(tmp_path):
    bundle = _bundle(tmp_path, ["not", "an", "object"])
    with pytest.raises(ValueError, match="not a JSON object"):
        runner.load_depth_bundle(bundle)


def test_malformed_weights_record_is_loud_in_our_words(tmp_path, capsys):
    bundle = _bundle(tmp_path, {
        "views": [{"image": "v.jpg",
                   "files": {"depth": "v.depth.npy", "sky": "v.sky.npy"}}],
        "weights": "CRAFTED-WEIGHTS-TEXT"})
    assert len(runner.load_depth_bundle(bundle)) == 1
    err = capsys.readouterr().err
    assert "malformed weights" in err
    assert "verification state is unknown" in err
    assert "CRAFTED-WEIGHTS-TEXT" not in err


def test_rate_max_validation(monkeypatch, capsys):
    for raw, expected in (("7", 7), ("120", 120)):
        monkeypatch.setenv("SPLAT2WORLD_API_RATE_MAX_PER_MIN", raw)
        assert api._rate_max() == expected
    for raw in ("abc", "0", "-3", "1.5", ""):
        monkeypatch.setenv("SPLAT2WORLD_API_RATE_MAX_PER_MIN", raw)
        assert api._rate_max() == 120, raw
    assert "not a positive whole number" in capsys.readouterr().err
    assert api._API_RATE_MAX >= 1

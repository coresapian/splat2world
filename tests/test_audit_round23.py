"""Regression tests for round 23 (board update 390): an
explicit null weights record is loud while an absent one stays
silent, and the rate-limit value follows a strict grammar with
a ceiling and a bounded warning echo."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

import api
import depthpro2_runner as runner


def _bundle(tmp_path, name, record):
    bundle = tmp_path / name
    bundle.mkdir(parents=True)
    np.save(bundle / "v.depth.npy", np.full((6, 8), 5.0, dtype=np.float32))
    np.save(bundle / "v.sky.npy", np.zeros((6, 8), dtype=bool))
    (bundle / "index.json").write_text(json.dumps(record))
    return bundle


_VIEWS = [{"image": "v.jpg",
           "files": {"depth": "v.depth.npy", "sky": "v.sky.npy"}}]


def test_explicit_null_weights_is_loud_absent_is_silent(tmp_path, capsys):
    null_bundle = _bundle(tmp_path, "nullb", {"views": _VIEWS, "weights": None})
    assert len(runner.load_depth_bundle(null_bundle)) == 1
    assert "malformed weights" in capsys.readouterr().err
    absent_bundle = _bundle(tmp_path, "absentb", {"views": _VIEWS})
    assert len(runner.load_depth_bundle(absent_bundle)) == 1
    assert "malformed" not in capsys.readouterr().err


def test_rate_grammar_is_ascii_digits_only(monkeypatch, capsys):
    for raw, expected in (("42", 42), (" 42 ", 42), ("100000", 100000)):
        monkeypatch.setenv("SPLAT2WORLD_API_RATE_MAX_PER_MIN", raw)
        assert api._rate_max() == expected, raw
    # The bare integer parser accepts every one of these; the
    # stated grammar does not, and each falls back loudly.
    for raw in ("1_0", "١٢٣", "+5", "-3", "1.5", "abc", "0", ""):
        monkeypatch.setenv("SPLAT2WORLD_API_RATE_MAX_PER_MIN", raw)
        assert api._rate_max() == 120, raw
    assert "not a positive whole number" in capsys.readouterr().err


def test_rate_ceiling_clamps_loudly(monkeypatch, capsys):
    monkeypatch.setenv("SPLAT2WORLD_API_RATE_MAX_PER_MIN", "100001")
    assert api._rate_max() == 100000
    assert "above the ceiling" in capsys.readouterr().err
    monkeypatch.setenv("SPLAT2WORLD_API_RATE_MAX_PER_MIN", "999999999999")
    assert api._rate_max() == 100000


def test_rate_warning_echo_is_bounded(monkeypatch, capsys):
    raw = "x" * 500
    monkeypatch.setenv("SPLAT2WORLD_API_RATE_MAX_PER_MIN", raw)
    assert api._rate_max() == 120
    err = capsys.readouterr().err
    assert raw not in err
    assert "500 characters total" in err

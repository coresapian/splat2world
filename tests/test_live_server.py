"""Tests for the WildTrack3D live server's pure payload builders.

Audit round 2, finding 6: NaN scores, dims and rotations crashed the
strict-JSON (allow_nan=False) writers or the clip_detect sort, and a
frame with zero detections misaligned the live chunk rows. The server
module needs FastAPI and python-multipart at import time; where those
are unavailable (the pure unit-test environment), these tests skip.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SERVER_PATH = (
    Path(__file__).resolve().parent.parent / "wildtrack3d-live" / "server.py"
)


def _load_server():
    if "WT3D_RUNS" not in os.environ:
        runs_dir = tempfile.mkdtemp(prefix="wt3d-live-test-runs-")
        atexit.register(shutil.rmtree, runs_dir, ignore_errors=True)
        os.environ["WT3D_RUNS"] = runs_dir
    spec = importlib.util.spec_from_file_location("wt3d_live_server",
                                                  SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    server = _load_server()
except ImportError:  # FastAPI / python-multipart unavailable here
    server = None
except RuntimeError as error:
    # FastAPI raises RuntimeError (not ImportError) at route registration
    # when python-multipart is missing; any other RuntimeError from the
    # server module is a real bug and must fail loudly, not skip.
    if "python-multipart" not in str(error):
        raise
    server = None

pytestmark = pytest.mark.skipif(
    server is None, reason="live server dependencies not installed")


def _nan_results():
    return [{
        "score": np.array([float("nan"), 0.5]),
        "center": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        "dims": np.array([[float("nan"), 1.0, 1.0], [1.0, 1.0, 1.0]]),
        "R": np.array([np.eye(3), np.eye(3)]),
        "masks": None,
    }]


def test_result_rows_nan_values_become_null_or_omitted():
    rows = server.result_rows(_nan_results(), ["a", "b"])
    # Strict JSON must accept the rows (the writers dump allow_nan=False).
    json.dumps(rows, allow_nan=False)
    assert rows[0]["score"] is None
    assert "dims" not in rows[0]          # NaN dims omitted, not emitted
    assert rows[0]["center"] == [1.0, 2.0, 3.0]
    assert rows[1]["dims"] == [1.0, 1.0, 1.0]


def test_build_tracks_payload_nan_prompt_score_becomes_null():
    payload = server.build_tracks_payload(
        _nan_results(), ["a"], [[0, 0, 10, 10]], np.eye(3), 2.0, "test")
    json.dumps(payload, allow_nan=False)
    assert payload["objects"][0]["prompt_box"]["score"] is None


def test_valid_box_accepts_only_four_finite_numbers():
    assert server._valid_box([1, 2, 3, 4]) == [1.0, 2.0, 3.0, 4.0]
    assert server._valid_box([1, 2, float("nan"), 4]) is None
    assert server._valid_box([1, 2, 3]) is None
    assert server._valid_box("1234") is None
    assert server._valid_box(None) is None


def test_clip_detect_survives_none_scores(monkeypatch, tmp_path):
    class FakeModel:
        def detect(self, frame, K, texts=None, score_threshold=0.3):
            return {
                "boxes2d": np.array([[0.0, 0.0, 5.0, 5.0],
                                     [1.0, 1.0, 6.0, 6.0]]),
                "scores": np.array([float("nan"), 0.75]),
                "center": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                "dims": np.array([[float("nan"), 1.0, 1.0],
                                  [1.0, 1.0, 1.0]]),
            }

    import types
    tracker = types.ModuleType("wilddet3d.tracker")
    tracker.default_intrinsics = lambda h, w: np.eye(3)
    package = types.ModuleType("wilddet3d")
    package.tracker = tracker
    monkeypatch.setitem(sys.modules, "wilddet3d", package)
    monkeypatch.setitem(sys.modules, "wilddet3d.tracker", tracker)
    monkeypatch.setattr(server, "MODEL", FakeModel())
    monkeypatch.setattr(server, "MODEL_LOCK", __import__("threading").Lock())
    monkeypatch.setitem(server.CLIPS, "clipx",
                        {"dir": tmp_path, "n": 1,
                         "fps": 2.0, "w": 8, "h": 6})
    monkeypatch.setattr(
        server, "_clip_frames",
        lambda clip: [np.zeros((6, 8, 3), dtype=np.uint8)])
    out = server.clip_detect("clipx", server.DetectBody(text="object"))
    detections = out["detections"]
    json.dumps(detections, allow_nan=False)
    assert detections[0]["score"] == 0.75   # finite score sorts first
    assert detections[1]["score"] is None   # NaN score last, no TypeError
    assert detections[0]["dims"] == [1.0, 1.0, 1.0]  # finite row keeps dims
    assert "dims" not in detections[1]      # NaN dims stripped from NaN row
    assert "center" in detections[1]        # finite centre kept on NaN row

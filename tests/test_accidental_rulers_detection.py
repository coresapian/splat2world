"""Gated live tests for the optional local detector (iteration 16).

These tests prove ruler_detect / detect_rulers on real capture
frames, against the hand-picked outlines the real-scene tests use.
They skip -- never fake -- unless both are present:

* the LiDAR capture (ACCIDENTAL_RULERS_TEST_CAPTURE, same default
  as the real-scene tests), and
* the separate detector environment (ACCIDENTAL_RULERS_DETECT_DIR,
  default /Volumes/Work-Code/test-envs/rulers-detect on the test
  machine): a Python environment with PyTorch + Transformers and
  the GroundingDINO base weights in its local cache.

The repository's own environment needs neither: detection runs in
the detector environment's interpreter through a subprocess, which
is exactly what these tests exercise.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import accidental_rulers as ar  # noqa: E402

SERVER = os.path.join(REPO_ROOT, "accidental_rulers_mcp.py")
CAPTURE_DIR = os.environ.get(
    "ACCIDENTAL_RULERS_TEST_CAPTURE",
    "/Volumes/Work-Code/NonCode/data/lidar-captures/lidar-1796415700",
)
DETECT_DIR = os.environ.get(
    "ACCIDENTAL_RULERS_DETECT_DIR",
    "/Volumes/Work-Code/test-envs/rulers-detect",
)

# Hand-picked outline bounding boxes (1920 x 1440 RGB), copied from
# tests/test_accidental_rulers_real_scene.py: the laptop base quads
# for frames 250 / 120 and the keyboard quads for 250 / 120 / 420.
GT_BBOX = {
    (250, "laptop"): (403, 294, 877, 1012),
    (120, "laptop"): (450, 355, 872, 1025),
    (250, "keyboard"): (1012, 732, 1766, 1411),
    (120, "keyboard"): (1012, 775, 1757, 1404),
    (420, "keyboard"): (1122, 20, 1783, 1380),
}


def _ready() -> bool:
    return (
        os.path.isdir(os.path.join(CAPTURE_DIR, "rgb"))
        and os.path.isfile(os.path.join(DETECT_DIR, "bin", "python"))
    )


pytestmark = pytest.mark.skipif(
    not _ready(),
    reason="capture or detector environment not present",
)


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def _corner_err(a, b) -> float:
    return max(math.hypot(a[0] - b[0], a[1] - b[1]),
               math.hypot(a[2] - b[2], a[3] - b[3]))


def _best(det: dict, frame: int, label: str):
    gt = GT_BBOX[(frame, label)]
    boxes = det["boxes_xyxy"]
    assert boxes, f"no box for {label} on frame {frame}"
    best = max(boxes, key=lambda b: _iou(b, gt))
    return _iou(best, gt), _corner_err(best, gt)


def _frame(name: int) -> str:
    return os.path.join(CAPTURE_DIR, "rgb", f"frame_{name:06d}.jpg")


@pytest.fixture(autouse=True)
def _detect_env(monkeypatch):
    monkeypatch.setenv("ACCIDENTAL_RULERS_DETECT_DIR", DETECT_DIR)
    ar._detection_check_cache.clear()


def test_detect_rulers_library_frame250():
    out = ar.detect_rulers(_frame(250), ["laptop", "keyboard", "book"])
    assert out["available"], out.get("reason")
    by_label = {d["label"]: d for d in out["detections"]}
    for label in ("laptop", "keyboard"):
        iou, cerr = _best(by_label[label], 250, label)
        assert iou >= 0.7, f"{label}: IoU {iou:.3f}"
        assert cerr < 100.0, f"{label}: corner error {cerr:.1f} px"
        # A detected label flows into the lookup workflow.
        assert by_label[label]["proposals"], label
    status = ar.automatic_detection_status()
    assert status["available"] is True
    assert status["local_detection"]["verified"] is True


def _run_session(store_dir, plan):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def _main():
        params = StdioServerParameters(
            command=sys.executable,
            args=[SERVER],
            env={**os.environ,
                 "ACCIDENTAL_RULERS_DIR": str(store_dir),
                 "ACCIDENTAL_RULERS_DETECT_DIR": DETECT_DIR},
            cwd=REPO_ROOT,
        )
        outcome = {}

        async def _guarded():
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    outcome["value"] = await plan(session)

        try:
            await _guarded()
        except BaseException:
            if "value" not in outcome:
                raise
        return outcome.get("value")

    return asyncio.run(_main())


async def _call(session, name, arguments):
    result = await session.call_tool(name, arguments)
    assert not result.isError, f"{name} failed: {result.content}"
    return json.loads(result.content[0].text)


def test_mcp_ruler_detect_frames_120_and_420(tmp_path):
    async def plan(session):
        out = {}
        for frame in (120, 420):
            out[frame] = await _call(session, "ruler_detect", {
                "image_path": _frame(frame),
                "prompts": ["laptop", "keyboard"],
            })
        return out

    out = _run_session(tmp_path, plan)
    for frame, labels in ((120, ("laptop", "keyboard")),
                          (420, ("keyboard",))):
        assert out[frame]["available"], out[frame].get("reason")
        by_label = {d["label"]: d for d in out[frame]["detections"]}
        for label in labels:
            iou, _ = _best(by_label[label], frame, label)
            assert iou >= 0.7, f"frame {frame} {label}: IoU {iou:.3f}"

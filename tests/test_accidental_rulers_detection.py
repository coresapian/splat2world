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


# ---------------------------------------------------------------------------
# Iteration 17: the automatic detection-to-solve path on real frames.
#
# The complete workflow with no hand-picked corner anywhere:
# ruler_detect's boxes on the frame, box footprint measurements on
# the frame's relative point map, live lookups (the iteration-14
# source pages and target values), candidate arbitration by the
# selection rule, and the gated solve -- checked against the same
# sensor normaliser the hand-picked tests use.  Measured outcome
# (see ACCIDENTAL_RULERS.md, iteration 17): the laptop's true box
# is selected on both proof frames and the solves land within
# about a percent of the reference; the keyboard's box is gated
# out on both frames (its on-plane set merges board and desk),
# so the keyboard contributes no automatic observation -- the
# assertions below pin exactly that, not a tidier story.
# ---------------------------------------------------------------------------

import numpy as np

WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/MacBook_Pro_(Apple_silicon)"
K950_SUPPORT_URL = (
    "https://support.logi.com/hc/en-001/articles/"
    "19189479934999-Specification-K950"
)

AUTO_OBJECTS = [
    {"label": "laptop", "object": "MacBook Pro 14-inch (real scene)",
     "dimensions": [
         {"dimension": "width", "extent": "long",
          "lookup": {"source_url": WIKIPEDIA_URL, "target_m": 0.3127}},
         {"dimension": "depth", "extent": "short",
          "lookup": {"source_url": WIKIPEDIA_URL, "target_m": 0.2212}},
     ]},
    {"label": "keyboard",
     "object": "Logitech Signature Slim K950 (real scene)",
     "dimensions": [
         {"dimension": "depth", "extent": "short",
          "lookup": {"source_url": K950_SUPPORT_URL, "target_m": 0.1348}},
     ]},
]


def _median_point_map(depth, fx, fy, cx, cy, r=2):
    from numpy.lib.stride_tricks import sliding_window_view

    h, w = depth.shape
    padded = np.pad(depth, r, mode="edge")
    win = sliding_window_view(padded, (2 * r + 1, 2 * r + 1))
    flat = win.reshape(h, w, -1)
    flat = np.where((flat > 0.1) & (flat < 5.0), flat, np.nan)
    med = np.nanmedian(flat, axis=-1)
    ys, xs = np.mgrid[0:h, 0:w]
    return np.stack(
        [(xs - cx) * med / fx, (ys - cy) * med / fy, med], axis=-1
    )


def _relative_map(frame_index):
    poses = json.load(open(os.path.join(CAPTURE_DIR, "poses.json")))
    entry = poses[frame_index - 1]
    depth = np.fromfile(
        os.path.join(CAPTURE_DIR, "depth", entry["base"] + ".depth"),
        dtype="<f4",
    ).reshape(192, 256)
    intr = entry["intrinsics"]
    fx = intr["fx"] * 256 / 1920
    fy = intr["fy"] * 192 / 1440
    cx = intr["cx"] * 256 / 1920
    cy = intr["cy"] * 192 / 1440
    metric_map = _median_point_map(depth, fx, fy, cx, cy)
    finite = metric_map[np.all(np.isfinite(metric_map), axis=-1)]
    lo, hi = finite.min(axis=0), finite.max(axis=0)
    normaliser = float(np.linalg.norm(hi - lo))
    return metric_map / normaliser, normaliser


def _assert_auto_report(rep, normaliser, frame):
    assert rep["available"], rep.get("reason")
    rows = {row["label"]: row for row in rep["objects"]}
    laptop = rows["laptop"]
    assert laptop["status"] == "selected", laptop
    selected = next(
        c for c in laptop["candidates"]
        if c["index"] == laptop["selected_candidate"])
    iou = _iou(selected["box_image"], GT_BBOX[(frame, "laptop")])
    assert iou >= 0.7, f"frame {frame}: selected laptop box IoU {iou:.3f}"
    keyboard = rows["keyboard"]
    assert keyboard["selected_candidate"] is None, keyboard
    assert keyboard["status"] == "no usable candidate box"
    assert all(c["gate_reasons"] for c in keyboard["candidates"])
    solve = rep["solve"]
    assert rep["verdict"] == "accepted", solve
    # Measured live (iteration 17): -0.53 / +0.33 percent,
    # inside the ~1 percent band the brief sets; the asserted
    # band is 1.5 percent to leave room for live lookup
    # variation in the source-page distributions.
    assert solve["scale_m_per_unit"] == pytest.approx(
        normaliser, rel=0.015)
    # Measured live: scale errors -0.53 / +0.33 percent and
    # posterior std 0.0306 on both frames (the source-page
    # distributions are wider than the supplied-size ones, and
    # the automatic spans carry a 3 percent uncertainty, against
    # the hand-picked combined solves at 0.0185 / 0.0198).
    assert solve["posterior_std_log"] < 0.035
    assert len(solve["leave_one_out"]) == 2


def test_auto_solve_library_frame250(tmp_path):
    relative_map, normaliser = _relative_map(250)
    det = ar.detect_rulers(_frame(250), ["laptop", "keyboard"])
    rep = ar.auto_solve_rulers(
        relative_map, det, AUTO_OBJECTS,
        evidence_store=str(tmp_path / "evidence"))
    _assert_auto_report(rep, normaliser, 250)


def test_auto_solve_library_frame120(tmp_path):
    relative_map, normaliser = _relative_map(120)
    det = ar.detect_rulers(_frame(120), ["laptop", "keyboard"])
    rep = ar.auto_solve_rulers(
        relative_map, det, AUTO_OBJECTS,
        evidence_store=str(tmp_path / "evidence"))
    _assert_auto_report(rep, normaliser, 120)


def test_mcp_ruler_auto_solve_frame250(tmp_path):
    relative_map, normaliser = _relative_map(250)
    map_path = tmp_path / "relative_point_map.npy"
    np.save(map_path, relative_map)

    async def plan(session):
        return await _call(session, "ruler_auto_solve", {
            "image_path": _frame(250),
            "point_map_path": str(map_path),
            "objects": AUTO_OBJECTS,
        })

    rep = _run_session(tmp_path / "store", plan)
    _assert_auto_report(rep, normaliser, 250)


def test_workflow_auto_spec_frame250(tmp_path, monkeypatch):
    monkeypatch.setenv("ACCIDENTAL_RULERS_DETECT_DIR", DETECT_DIR)
    relative_map, normaliser = _relative_map(250)
    map_path = tmp_path / "relative_point_map.npy"
    np.save(map_path, relative_map)
    spec = {
        "scene": "lidar desk scene, automatic (iteration 17)",
        "input": {"kind": "point_map", "path": str(map_path)},
        "reference_m_per_unit": normaliser,
        "auto": {"image": _frame(250), "objects": AUTO_OBJECTS},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out_dir = tmp_path / "out"
    code = ar.scale_main(
        [str(spec_path), "--out-dir", str(out_dir)])
    assert code == 0
    report = json.loads(
        (out_dir / "scale-report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "accepted"
    assert report["error_vs_reference"] == pytest.approx(0.0, abs=0.015)
    assert report["auto"]["objects"][0]["status"] == "selected"
    assert report["input"]["unchanged"] is True

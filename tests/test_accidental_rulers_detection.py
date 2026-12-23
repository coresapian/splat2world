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
# about a percent of the reference; the keyboard's box was gated
# out on both frames (its on-plane set merges board and desk),
# so the keyboard contributed no automatic observation.
# Iteration 19 changed the keyboard's route, not its outcome:
# its box is now measured by the bounded-rectangle fit, passes
# the measurement gate and is selected, but the fit reads a
# dense core of the board and the solver rejects its observation
# as an outlier -- the assertions below pin the iteration-19
# behaviour, not the tidier story either.
# Iteration 20 changed the outcome: an object whose box route
# contributes nothing to the solve is retried through its
# colour-image edge lines (detect_outline over the candidate
# boxes, arbitrated by implied-scale agreement), and the
# keyboard is now RETAINED on both frames -- combined errors
# -0.20 / +0.21 percent, posterior std 0.0232 on both frames.
# The assertions below pin the iteration-20 behaviour.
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
    # Iteration 20: the keyboard's box route still contributes
    # nothing on its own (frame 250: the bounded-rectangle
    # core read is selected, then discarded by the solver's
    # outlier rejection; frame 120: the true box is gated out
    # at the box stage on coverage support and a full-frame
    # false positive is selected and rejected instead), so the
    # colour-outline fallback runs on the keyboard's candidate
    # boxes and its measurement is what the solve uses.  The
    # assertions below pin the iteration-20 outcome; the
    # iteration-19 behaviour is recorded in the section header
    # above and in ACCIDENTAL_RULERS.md.
    assert keyboard["route"] == "colour-outline", keyboard
    assert keyboard["outline"]["used_candidate"] is not None, (
        keyboard["outline"])
    kobs = [o for o in rep["observations"]
            if "colour outline" in o["name"]]
    assert len(kobs) == 1, rep["observations"]
    # The outline route's keyboard depth span against the true
    # relative extent (measured: 0.0957 / 0.0981 against
    # 0.0960 / 0.0980).
    assert kobs[0]["relative_span"] == pytest.approx(
        TRUE_KBD_SHORT[frame], rel=0.03)
    # The laptop's path is unchanged: box route, no outline
    # attempt.
    assert laptop["route"] == "box", laptop
    assert laptop["outline"] is None, laptop
    solve = rep["solve"]
    rejected_names = [r["name"] for r in solve["rulers_rejected"]]
    assert not any("K950" in name for name in rejected_names), (
        rejected_names)
    assert rep["verdict"] == "accepted", solve
    # Measured live (iteration 20): combined scale errors
    # -0.20 / +0.21 percent against the sensor normaliser --
    # beside the hand-picked combined baselines (+0.02 / +0.07
    # percent) and inside the iteration-17 laptop-only errors
    # (-0.53 / +0.33) -- with the keyboard retained in the
    # solve on both frames.  The asserted band leaves room for
    # live lookup variation in the source-page distributions.
    assert solve["scale_m_per_unit"] == pytest.approx(
        normaliser, rel=0.01)
    # Measured live: posterior std 0.0232 on both frames (the
    # third observation pulls the laptop-only 0.0306 down;
    # the hand-picked combined solves sit at 0.0185 / 0.0198
    # on tighter supplied-size distributions).
    assert solve["posterior_std_log"] <= 0.028
    assert len(solve["leave_one_out"]) == 3
    kbd_loo = next(
        entry for entry in solve["leave_one_out"]
        if "K950" in entry["removed_ruler"])
    assert abs(kbd_loo["change_percent"]) < 1.0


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


# ---------------------------------------------------------------------------
# Iteration 21: frame 420 -- the frame where both objects are
# fully visible -- run through the automatic path, and the
# self-consistency gate it produced.
#
# Measured on this frame (see ACCIDENTAL_RULERS.md, iteration
# 21): the detector returns ONE box for the laptop prompt,
# [1115, 1, 1812, 1396] (score 0.289), and it is the external
# keyboard's box -- it overlaps the hand-picked keyboard box
# (GT_BBOX[(420, "keyboard")]) at IoU 0.93 and the keyboard
# prompt's own first box at IoU 0.99.  No box for the laptop
# itself is returned at all.  That one box's footprint spans
# (long 0.3616, short 0.1651 relative units) are themselves
# contaminated by the neighbouring laptop the board touches:
# against the sensor normaliser the long span reads 0.500 m
# (the board's true width is 0.4338 m) and the short span
# 0.229 m (true depth 0.1348 m).  Before iteration 21 the
# automatic path selected that box for both objects and the
# solver accepted the cross-pairing (laptop width from the
# box's long extent, keyboard depth from its short extent,
# implied scales 0.862 and 0.823) at 0.842 m per unit -- 39
# percent below the frame's 1.3844 normaliser -- a false
# consensus built from one region measured once.
#
# Iteration 21 adds the self-consistency gate (see
# AUTO_MAX_SELF_DISAGREEMENT_LOG): a candidate whose own
# dimensions imply scales spread wider than the ceiling is
# not usable, on the box route and on the colour-outline
# fallback alike.  On this frame the laptop pairing of the
# shared box spreads 0.44 in log space and the keyboard
# pairing 0.38; the outline attempts spread 0.51 (laptop
# pairing) and 0.25 (keyboard pairing -- the LSD quadrilateral
# merges the board with the touching laptop's deck, so its
# short span is not the board's depth).  The automatic verdict
# is now an honest rejection with no observations: frame 420's
# automatic failure is at the detection stage (no distinct
# laptop box) compounded by the touching-object contamination
# the iteration-14 note documents, and the hand-picked
# hugging-outline route in the real-scene tests remains the
# frame-420 route.  The assertions below pin that outcome.
# ---------------------------------------------------------------------------

AUTO_OBJECTS_420 = [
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
         {"dimension": "width", "extent": "long",
          "lookup": {"source_url": K950_SUPPORT_URL, "target_m": 0.4338}},
         {"dimension": "depth", "extent": "short",
          "lookup": {"source_url": K950_SUPPORT_URL, "target_m": 0.1348}},
     ]},
]


def test_auto_solve_library_frame420(tmp_path):
    relative_map, normaliser = _relative_map(420)
    det = ar.detect_rulers(_frame(420), ["laptop", "keyboard"])
    assert det["available"], det.get("reason")
    by_label = {d["label"]: d for d in det["detections"]}
    # The detection-stage failure, pinned: the laptop prompt's
    # only box is the keyboard's box.
    laptop_box = by_label["laptop"]["boxes_xyxy"][0]
    keyboard_box = by_label["keyboard"]["boxes_xyxy"][0]
    assert _iou(laptop_box, GT_BBOX[(420, "keyboard")]) >= 0.85
    assert _iou(laptop_box, keyboard_box) >= 0.9

    rep = ar.auto_solve_rulers(
        relative_map, det, AUTO_OBJECTS_420,
        evidence_store=str(tmp_path / "evidence"))
    assert rep["available"], rep.get("reason")
    rows = {row["label"]: row for row in rep["objects"]}

    laptop = rows["laptop"]
    cand = laptop["candidates"][0]
    assert cand["implied_scale_spread_log"] > 0.35  # measured 0.44
    assert any("own dimensions disagree" in reason
               for reason in cand["gate_reasons"])
    assert laptop["status"] == "no usable candidate box"
    assert laptop["route"] is None
    assert laptop["outline"]["used_candidate"] is None
    assert all(attempt.get("reason")
               for attempt in laptop["outline"]["attempts"])

    keyboard = rows["keyboard"]
    kbd = keyboard["candidates"][0]
    # The keyboard's own box is the right box (IoU above), but
    # its box footprint is contaminated by the touching
    # laptop: both spans read far off the board's true size.
    meas = kbd["measurement"]
    assert meas["span_long"] * normaliser > 0.4338 * 1.10
    assert meas["span_short"] * normaliser > 0.1348 * 1.30
    assert kbd["implied_scale_spread_log"] > 0.30  # measured 0.38
    assert any("own dimensions disagree" in reason
               for reason in kbd["gate_reasons"])
    assert keyboard["status"] == "no usable candidate box"
    assert keyboard["route"] is None
    assert keyboard["outline"]["used_candidate"] is None
    kbd_attempt = next(
        attempt for attempt in keyboard["outline"]["attempts"]
        if attempt["box_candidate"] == 0)
    assert kbd_attempt["implied_scale_spread_log"] > (
        ar.AUTO_MAX_SELF_DISAGREEMENT_LOG)  # measured 0.25

    # No observations, no solve, an honest rejection -- where
    # the pre-gate path accepted a scale 39 percent off.
    assert rep["observations"] == []
    assert rep["solve"] is None
    assert rep["verdict"] == "rejected"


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
    # Iteration 20: the workflow's automatic path carries the
    # colour-outline fallback too -- the keyboard object (second
    # in AUTO_OBJECTS) reports the outline route.
    assert report["auto"]["objects"][1]["route"] == "colour-outline"
    assert report["input"]["unchanged"] is True


# ---------------------------------------------------------------------------
# Iteration 18: the keyboard height-band diagnosis.
#
# Iteration 17 explained the keyboard's automatic failure as a
# merged surface: the board's top sits 15 to 20 mm above the
# desk, comparable to the box route's on-plane tolerance, so the
# on-plane set merges board and desk into one band.  Iteration 18
# tested the obvious fix -- select only the raised height band
# inside the box and measure that -- and measured first whether
# the heights inside the keyboard's detector boxes separate into
# bands at this depth resolution at all.  They do not, and the
# merged-surface explanation is revised (see ACCIDENTAL_RULERS.md,
# iteration 18):
#
# * Relative to the box's own centre-fit plane (which lands on
#   the board top), the board interior is a tight core (median
#   absolute deviation sigma 1.6 to 2.0 mm), but the desk ring
#   just outside the hand-picked board outline has its median
#   only 4.9 to 5.6 mm below the board top -- 2.8 to 3.1 core
#   sigmas, not the physical 15 to 20 mm step -- with a spread
#   (tenth percentile near -30 mm) far wider than the offset.
#   The desk in this depth data is not a second plane; it is a
#   broad smear whose upper tail overlaps the board's band, and
#   55 to 69 percent of the ring falls inside the box route's
#   on-plane tolerance.  The best single height threshold keeps
#   81 to 84 percent of the board while rejecting only 61 to
#   67 percent of the ring.
# * The board's own top is warped at the several-millimetre
#   level (iteration 14: the keycap rows read as a coherent
#   warp), so a thin band around the fitted plane slices a
#   central strip out of the board instead of its footprint:
#   a +/-3 mm band reads a short extent of 0.069 relative units
#   on frame 250 against the true 0.096, and on frame 120 the
#   banded footprint's coverage support stays below the gate
#   floor on both frames.
# * The laptop control shows why the single-plane route
#   survives there: the deck's core is tighter (sigma 1.4 to
#   1.6 mm), the deck fills about half its box region against
#   the board's 0.35, and a -3 mm threshold keeps 98 percent of
#   the deck.
#
# The tests below pin those measured facts on the real frames,
# so the conclusion is reproducible and a future capture at a
# better depth resolution can show different numbers and
# reopen the question.  No banded mode is implemented: the
# data does not support one.
# ---------------------------------------------------------------------------

KBD_QUADS_RGB = {
    250: [(1248, 732), (1012, 922), (1290, 1382), (1766, 1411)],
    120: [(1273, 775), (1012, 950), (1306, 1390), (1757, 1404)],
}
LAP_QUADS_RGB = {
    250: [(403, 439), (739, 294), (877, 917), (474, 1012)],
    120: [(510, 425), (735, 355), (872, 940), (450, 1025)],
}
TRUE_KBD_SHORT = {250: 0.0960, 120: 0.0980}


def _in_quad(coords, quad, scale=1.0):
    quad = [np.array(p, dtype=float) for p in quad]
    centroid = np.mean(quad, axis=0)
    scaled = [centroid + (p - centroid) * scale for p in quad]
    sides = []
    for i in range(4):
        a = scaled[i]
        edge = scaled[(i + 1) % 4] - a
        sides.append(edge[0] * (coords[:, 1] - a[1])
                     - edge[1] * (coords[:, 0] - a[0]))
    stack = np.stack(sides)
    return (stack >= 0).all(axis=0) | (stack <= 0).all(axis=0)


def _box_height_samples(frame, label, quad_rgb):
    """Heights (mm) of a detected box's points off its centre-fit
    plane, split by the hand-picked outline into object interior
    and the desk ring just outside it (evaluation ground truth
    only; nothing in the library uses the hand outlines)."""
    relative_map, normaliser = _relative_map(frame)
    metric_map = relative_map * normaliser
    det = ar.detect_rulers(_frame(frame), ["laptop", "keyboard"])
    entry = {d["label"]: d for d in det["detections"]}[label]
    box_img = max(entry["boxes_xyxy"],
                  key=lambda b: _iou(b, GT_BBOX[(frame, label)]))
    sx, sy = 256 / 1920.0, 192 / 1440.0
    box = [box_img[0] * sx, box_img[1] * sy,
           box_img[2] * sx, box_img[3] * sy]
    quad = [[box[0], box[1]], [box[2], box[1]],
            [box[2], box[3]], [box[0], box[3]]]
    _grid, origin, normal, _resid = ar._box_plane_fit(
        metric_map, quad, 0.30)
    region, coords = ar._box_region(metric_map, quad, 0.05)
    heights = (region - origin) @ normal * 1000.0
    kq = [[x / 7.5, y / 7.5] for x, y in quad_rgb]
    board = _in_quad(coords, kq, 0.96)
    ring = _in_quad(coords, kq, 1.18) & ~_in_quad(coords, kq, 1.02)
    if np.median(heights[ring]) > np.median(heights[board]):
        heights = -heights  # plane-normal sign is arbitrary
    return heights, board, ring, relative_map, box, normaliser


def _mad_sigma(values):
    return float(1.4826 * np.median(
        np.abs(values - np.median(values))))


def test_keyboard_height_bands_not_separable():
    for frame in (250, 120):
        heights, board, ring, _rel, _box, _n = _box_height_samples(
            frame, "keyboard", KBD_QUADS_RGB[frame])
        b, r = heights[board], heights[ring]
        # The board fills only about a third of its box region.
        assert board.mean() < 0.42
        sigma = _mad_sigma(b)
        assert 1.0 < sigma < 3.0, f"frame {frame}: sigma {sigma:.2f}"
        # The local desk level sits only a few millimetres below
        # the board top in the data -- a few core sigmas, not the
        # physical step -- so the bands overlap.
        offset = float(np.median(r) - np.median(b))
        assert -9.0 < offset < -3.0, f"frame {frame}: offset {offset:.1f}"
        assert abs(offset) / sigma < 4.5
        # The best height threshold that keeps most of the board
        # still keeps a large share of the desk ring.
        best_rejection = 0.0
        for t in np.arange(-14.0, 2.1, 0.5):
            if np.mean(b > t) >= 0.78:
                best_rejection = max(best_rejection, float(np.mean(r <= t)))
        assert 0.0 < best_rejection < 0.75, (
            f"frame {frame}: best ring rejection {best_rejection:.2f}")


def test_laptop_height_band_control():
    for frame in (250, 120):
        heights, deck, _ring, _rel, _box, _n = _box_height_samples(
            frame, "laptop", LAP_QUADS_RGB[frame])
        d = heights[deck]
        # The deck fills about half its box region and its core
        # is tighter than the keyboard's -- the single-plane
        # route's on-plane set is dominated by one surface.
        assert deck.mean() >= 0.42
        assert _mad_sigma(d) < 2.5
        mode = float(np.median(d))
        core = float(np.mean(np.abs(heights - mode) < 3.0))
        assert core >= 0.55, f"frame {frame}: core fraction {core:.2f}"


def _banded_box_measurement(relative_map, box, width_mm, normaliser):
    """The iteration-18 band experiment, run with the library's
    own machinery: keep the points within +/- width_mm of the
    box centre-fit plane's top mode, then the usual plane refit,
    principal axes, largest dense cluster and edge-line spans."""
    quad = [[box[0], box[1]], [box[2], box[1]],
            [box[2], box[3]], [box[0], box[3]]]
    _grid, origin, normal, _resid = ar._box_plane_fit(
        relative_map, quad, 0.30)
    region, _coords = ar._box_region(relative_map, quad, 0.05)
    dist = (region - origin) @ normal
    mode = float(np.median(dist[dist > np.percentile(dist, 60)]))
    width = width_mm / 1000.0 / normaliser
    band = region[np.abs(dist - mode) <= width]
    assert len(band) >= 100
    origin2, normal2, _r2 = ar._robust_plane_fit(band)
    rot = ar._pca_projections(band, origin2, normal2)
    kept = band[ar._largest_dense_cluster(rot)]
    rot = ar._pca_projections(kept, origin2, normal2)
    lo = np.quantile(rot, 0.001, axis=0)
    hi = np.quantile(rot, 1 - 0.001, axis=0)
    outline = np.array([[lo[0], lo[1]], [hi[0], lo[1]],
                        [hi[0], hi[1]], [lo[0], hi[1]]])
    edge_line = ar._edge_line_spans(
        rot, outline, [(1.0, 0.0), (0.0, 1.0)], coverage=True)
    spans = sorted((float(hi[i] - lo[i]) for i in range(2)),
                   reverse=True)
    supports = None
    if edge_line is not None:
        spans = sorted((float(s) for s in edge_line["spans"]),
                       reverse=True)
        if edge_line.get("coverage") is not None:
            supports = [c["support"] for c in edge_line["coverage"]]
    return spans, supports


def test_keyboard_height_band_measurement_still_gates_out():
    for frame in (250, 120):
        _h, _b, _r, relative_map, box, normaliser = \
            _box_height_samples(frame, "keyboard", KBD_QUADS_RGB[frame])
        spans, supports = _banded_box_measurement(
            relative_map, box, 3.0, normaliser)
        # Even where a span lands near the truth, the banded
        # footprint is not coverage-supported: the quality gate
        # would still refuse the keyboard on both frames.
        assert supports is not None
        assert min(supports) < ar.AUTO_MIN_COVERAGE_SUPPORT, (
            f"frame {frame}: supports {supports}")
        if frame == 250:
            # And on frame 250 the band slices a strip out of
            # the warped board top: the short extent reads far
            # under the board's true depth extent.
            assert spans[1] < 0.85 * TRUE_KBD_SHORT[frame], spans


# ---------------------------------------------------------------------------
# Iteration 19: the bounded-rectangle fit on the real boxes.
#
# The fit is proven on synthetic fixtures that mirror the
# measured failure (tests/test_accidental_rulers.py: merged
# short extent +48 percent, fit within about 3 percent).  On
# the real frames it reads a dense core of the board instead
# of its bounds -- the board's on-plane density is dominated
# by a coherent core strip (the warped top's near-plane band,
# at the perspective-favoured range), and the density-cliff
# score fits that core on every weighting tried (plane-
# closeness, counts, local area footprint).  These tests pin
# the measured real behaviour: on the keyboard's hand-outlined
# boxes the rectangle is the extent source (the merged
# measurement has no edge-line spans there) and its short
# span reads well under the board's true depth extent; on
# the laptop's boxes the fit stays advisory and the edge-line
# measurement is untouched.
# ---------------------------------------------------------------------------


def test_rectangle_fit_real_keyboard_boxes_read_a_core():
    for frame in (250, 120):
        relative_map, _normaliser = _relative_map(frame)
        b = GT_BBOX[(frame, "keyboard")]
        box = [b[0] * 256 / 1920, b[1] * 192 / 1440,
               b[2] * 256 / 1920, b[3] * 192 / 1440]
        res = ar.box_spans_from_point_map(relative_map, box)
        assert res["rectangle_fit"] is not None
        assert res["rectangle_used"] is True, res["rectangle_reason"]
        assert res["estimator"] == "rectangle-fit"
        # The core read: the short span lands well under the
        # board's true depth extent on both frames (measured
        # 0.064 / 0.073 against 0.096 / 0.098).
        assert res["span_short"] < 0.85 * TRUE_KBD_SHORT[frame], (
            frame, res["span_short"])
        # And well under the merged band's short extent, which
        # is the opposite error.
        assert res["span_short"] < res["span_short_merged"]


def test_rectangle_fit_real_laptop_boxes_stay_advisory():
    for frame in (250, 120):
        relative_map, _normaliser = _relative_map(frame)
        b = GT_BBOX[(frame, "laptop")]
        box = [b[0] * 256 / 1920, b[1] * 192 / 1440,
               b[2] * 256 / 1920, b[3] * 192 / 1440]
        res = ar.box_spans_from_point_map(relative_map, box)
        assert res["rectangle_used"] is False
        assert res["estimator"] == "edge-line"
        assert res["span_long"] == res["span_long_edge_line"]
        assert res["span_short"] == res["span_short_edge_line"]


# ---------------------------------------------------------------------------
# Iteration 20: the colour-image outline route.
#
# The keyboard's remaining untested signal after iterations 18
# (height banding: board and desk do not separate by height)
# and 19 (density rectangle fit: reads a core) was its edge
# lines in the colour image, at 7.5x the depth resolution per
# axis.  The detector environment's runner now finds them:
# LSD segments inside the detector box (OpenCV
# opencv-python-headless 5.1.0.95 / OpenCV 5.1.0 in the
# detector environment), selected into a quadrilateral by
# detection_runner.select_outline_quad.  Measured on the real
# frames with the detector's own keyboard boxes, the found
# corners sit against the hand-picked quads at:
#
# * frame 250: 13.7 / 8.5 / 56.1 / 30.0 px (corners 0-3);
# * frame 120: 33.7 / 8.3 / 49.0 / 39.8 px.
#
# The end-edge corners (0 and 1) are the tight ones; the
# truncated-side corners (2 and 3) run to the detector box's
# bottom edge where the board leaves the frame, below where
# the hand picks stopped, and the footprint's depth span is
# insensitive to placement along the long axis.  Through the
# found outlines the keyboard's depth reads 0.0957 / 0.0981
# relative units against the true 0.0960 / 0.0980, and the
# automatic solves retain it (see _assert_auto_report).
# ---------------------------------------------------------------------------


def _true_keyboard_box(frame):
    det = ar.detect_rulers(_frame(frame), ["keyboard"])
    entry = {d["label"]: d for d in det["detections"]}["keyboard"]
    gt = GT_BBOX[(frame, "keyboard")]
    return max(entry["boxes_xyxy"], key=lambda b: _iou(b, gt))


def _outline_corner_errors(frame):
    box = _true_keyboard_box(frame)
    out = ar.detect_outline(_frame(frame), box=box)
    assert out["available"], out.get("reason")
    assert out["found"], out.get("reason")
    hand = KBD_QUADS_RGB[frame]
    errs = [math.hypot(q[0] - h[0], q[1] - h[1])
            for q, h in zip(out["quad"], hand)]
    return out, errs


def test_detect_outline_keyboard_frame250():
    out, errs = _outline_corner_errors(250)
    assert out["truncated"] is True
    assert max(errs[0], errs[1]) <= 45.0, errs
    assert max(errs[2], errs[3]) <= 65.0, errs


def test_detect_outline_keyboard_frame120():
    out, errs = _outline_corner_errors(120)
    assert out["truncated"] is True
    assert max(errs[0], errs[1]) <= 45.0, errs
    assert max(errs[2], errs[3]) <= 65.0, errs


def test_detect_outline_candidates_mesh_photograph():
    # Iteration 23: candidate generation on the pipeline
    # photograph (frame 246 of the capture) inside the laptop's
    # true detector box.  The incumbent -- the first candidate,
    # and the detect_outline result itself -- is the sliver the
    # iterations 20-22 record (the strip between an interior
    # line and the merged hinge-side edge group, truncated, its
    # corners far from the deck's).  Among the alternatives is
    # the deck's true outline: the candidate pairing the weak
    # true long-edge group (below the incumbent's qualifying
    # floor) with the merged group and a far end group the
    # incumbent rules set aside.  Its corners match the
    # hand-picked quad (the workflow tests' quad, converted
    # from the rendered map's pixels to the photograph's)
    # within the measured 9 to 45 px by position; the set
    # distance asserted here is 55 px.
    hand = [[460 * 1920 / 1934, 990 * 1440 / 1445],
            [402 * 1920 / 1934, 412 * 1440 / 1445],
            [789 * 1920 / 1934, 301 * 1440 / 1445],
            [894 * 1920 / 1934, 942 * 1440 / 1445]]

    def set_error(quad):
        return max(
            max(min(math.hypot(q[0] - c[0], q[1] - c[1])
                    for c in hand) for q in quad),
            max(min(math.hypot(q[0] - c[0], q[1] - c[1])
                    for q in quad) for c in hand))

    out = ar.detect_outline(_frame(246), box=[389, 291, 881, 1022])
    assert out["available"] and out["found"], out.get("reason")
    cands = out["candidates"]
    assert len(cands) >= 5
    assert cands[0]["quad"] == out["quad"]
    assert cands[0]["selection"]["rule"] == "incumbent"
    errors = [set_error(c["quad"]) for c in cands]
    assert errors[0] > 55.0, errors
    assert min(errors[1:]) <= 55.0, errors
    best = cands[1 + int(np.argmin(errors[1:]))]
    assert best["truncated"] is False


def test_mcp_ruler_detect_outline_frame250(tmp_path):
    box = list(GT_BBOX[(250, "keyboard")])

    async def plan(session):
        return await _call(session, "ruler_detect_outline", {
            "image_path": _frame(250), "box": box,
        })

    out = _run_session(tmp_path / "store", plan)
    assert out["available"] and out["found"], out.get("reason")
    hand = KBD_QUADS_RGB[250]
    errs = [math.hypot(q[0] - h[0], q[1] - h[1])
            for q, h in zip(out["quad"], hand)]
    # With the hand outline's own bounding box the end corners
    # land closest (measured 14.5 / 7.6 px).
    assert max(errs[0], errs[1]) <= 30.0, errs
    assert max(errs[2], errs[3]) <= 45.0, errs


def test_detect_outline_synthetic_drawn_image(tmp_path):
    # A drawn fixture through the whole runner path (image ->
    # LSD -> selection), no capture involved: a light skewed
    # rectangle on a dark ground, its far end running off the
    # bottom of the image, with interior lines parallel to its
    # long edges.  The image is written as a binary PPM (P6),
    # which the runner's reader accepts.
    width, height = 1000, 700
    corners = [(640, 110), (450, 150), (530, 830), (720, 790)]
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (30, 30, 30)
    ys, xs = np.mgrid[0:height, 0:width]
    quad = np.array(corners, dtype=float)

    def inside(px, py):
        # even-odd ray casting against the full (unclipped)
        # quad, vectorised over the pixel grid
        result = np.zeros(px.shape, dtype=bool)
        for i in range(4):
            ax, ay = quad[i]
            bx, by = quad[(i + 1) % 4]
            crosses = (ay > py) != (by > py)
            xin = ax + (py - ay) * (bx - ax) / (by - ay)
            result ^= crosses & (px < xin)
        return result

    mask = inside(xs.astype(float), ys.astype(float))
    img[mask] = (200, 200, 200)
    # Interior lines parallel to the long edges, darker than
    # the fill: rasterised as sampled discs along each line.
    for f in (0.3, 0.55, 0.8):
        a = quad[0] + (quad[1] - quad[0]) * f
        b = quad[3] + (quad[2] - quad[3]) * f
        for t in np.linspace(0.0, 1.0, 400):
            cx, cy = a + (b - a) * t
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if dx * dx + dy * dy <= 4:
                        px, py = int(cx) + dx, int(cy) + dy
                        if 0 <= px < width and 0 <= py < height:
                            img[py, px] = (120, 120, 120)
    path = tmp_path / "drawn.ppm"
    with open(path, "wb") as fh:
        fh.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        fh.write(img.tobytes())
    out = ar.detect_outline(str(path), box=[420, 80, 750, 700])
    assert out["available"], out.get("reason")
    assert out["found"], out.get("reason")
    assert out["truncated"] is True
    errs = [math.hypot(q[0] - c[0], q[1] - c[1])
            for q, c in zip(out["quad"][:2], corners[:2])]
    assert max(errs) <= 15.0, (errs, out["quad"])

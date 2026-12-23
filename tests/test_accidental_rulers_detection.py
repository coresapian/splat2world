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
    # Iteration 19: the keyboard's detector box, where the
    # merged measurement has no edge-line spans, is now measured
    # by the bounded-rectangle fit and passes the measurement
    # gate, so a candidate IS selected -- but the fit reads a
    # dense core of the board, not its bounds (frame 250 short
    # span 0.064 relative units against the true 0.096), its
    # implied scale disagrees with the laptop's by about half a
    # log unit, and the solver's outlier rejection discards its
    # observation.  The keyboard still contributes nothing to
    # the solve; the protection moved from the measurement gate
    # to the solver, and these assertions pin exactly that.
    assert keyboard["status"] == "selected", keyboard
    ksel = next(
        c for c in keyboard["candidates"]
        if c["index"] == keyboard["selected_candidate"])
    assert ksel["measurement"]["estimator"] == "rectangle-fit", ksel
    assert not ksel["gate_reasons"], ksel
    solve = rep["solve"]
    rejected_names = [r["name"] for r in solve["rulers_rejected"]]
    assert any("K950" in name for name in rejected_names), (
        rejected_names)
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

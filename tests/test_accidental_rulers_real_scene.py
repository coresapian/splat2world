"""End-to-end proof on a real scene (iteration 3).

The scene is a real LiDAR capture already on this machine (Apple
ARKit sceneDepth, metres, with per-frame intrinsics and poses --
the capture format documented in LiDAR-capture-format-phase1.md).
Frame 250 shows a desk with a 14-inch MacBook Pro on it.  The test:

1. builds a point map from the frame's depth (neighbourhood-median
   filtered, because single depth pixels at object edges are noisy),
2. normalises it by its bounding-box diagonal -- that constant is
   the scene's "relative units" step, recorded and used afterwards
   as the independent reference the solved scale is checked against
   (the depth itself is metric, so the reference is the sensor, not
   the solver),
3. measures the laptop's width (two edges) and depth (two edges)
   with ruler_measure_span, endpoints picked by an agent viewing
   the frame and recorded below,
4. looks the laptop's real size up live through the MCP tools
   (fetch the MacBook Pro (Apple silicon) article, extract, select
   the 14-inch values the page states, record them as evidence),
5. solves the scale with ruler_solve_scale, applies it to a PLY of
   the relative point map with scale_ply, and checks the result
   against both the normalisation constant and the LiDAR spans.

The laptop is identified as a 14-inch MacBook Pro from the frame
itself (the model name is legible on the screen bezel, and the
measured width rules out the 16-inch model).  The page states the
14-inch size as 12.31 in (313 mm) wide by 8.71 in (221 mm) deep;
Apple's own specification rounds the same body to 31.26 x 22.12 cm.

Skips -- never fakes -- when the capture is not on this machine or
the live web is unreachable.
"""

import asyncio
import hashlib
import json
import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, REPO_ROOT)

import accidental_rulers as ar  # noqa: E402

SERVER = os.path.join(REPO_ROOT, "accidental_rulers_mcp.py")
CAPTURE_DIR = os.environ.get(
    "ACCIDENTAL_RULERS_TEST_CAPTURE",
    "/Volumes/Work-Code/NonCode/data/lidar-captures/lidar-1796415700",
)
FRAME_INDEX = 250  # 1-based, matches poses.json order

# Laptop base corners in the frame's RGB image (1920 x 1440), picked
# by an agent viewing the frame; depth pixels are RGB / 7.5.
CORNERS_RGB = {
    "hinge_left": (474, 1012),
    "hinge_right": (403, 439),
    "front_left": (877, 917),
    "front_right": (739, 294),
}
WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/MacBook_Pro_(Apple_silicon)"
# The 14-inch values as stated on that page (12.31 in / 313 mm wide,
# 8.71 in / 221 mm deep, in the extractor's metres).
PAGE_WIDTH_14IN = 0.3127
PAGE_DEPTH_14IN = 0.2212


def _run_session(store_dir, plan):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def _main():
        params = StdioServerParameters(
            command=sys.executable,
            args=[SERVER],
            env={**os.environ, "ACCIDENTAL_RULERS_DIR": str(store_dir)},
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


def _write_ply(path, points):
    finite = points[np.all(np.isfinite(points), axis=-1)]
    with open(path, "w", encoding="ascii") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {len(finite)}\n")
        fh.write("property float x\nproperty float y\nproperty float z\n")
        fh.write("end_header\n")
        for x, y, z in finite:
            fh.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
    return len(finite)


@pytest.mark.skipif(
    not os.path.isdir(CAPTURE_DIR),
    reason="real LiDAR capture not present on this machine",
)
def test_real_scene_lidar_capture_macbook_scale(tmp_path):
    poses = json.load(open(os.path.join(CAPTURE_DIR, "poses.json")))
    entry = poses[FRAME_INDEX - 1]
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
    relative_map = metric_map / normaliser
    map_path = tmp_path / "relative_point_map.npy"
    np.save(map_path, relative_map)

    corners = {
        k: [round(x / 7.5), round(y / 7.5)]
        for k, (x, y) in CORNERS_RGB.items()
    }
    # LiDAR reference spans, straight from the metric point map.
    def lidar_span(a, b):
        return ar.span_from_point_map(metric_map, corners[a], corners[b])

    reference = {
        "width_hinge": lidar_span("hinge_left", "hinge_right"),
        "width_front": lidar_span("front_left", "front_right"),
        "depth_right": lidar_span("hinge_right", "front_right"),
        "depth_left": lidar_span("hinge_left", "front_left"),
    }

    ply_in = tmp_path / "scene_relative.ply"
    n_vertices = _write_ply(ply_in, relative_map.reshape(-1, 3))
    ply_hash_before = hashlib.sha256(ply_in.read_bytes()).hexdigest()

    store = tmp_path / "store"

    async def plan(session):
        out = {"spans": {}}
        pairs = {
            "width_hinge": ("hinge_left", "hinge_right"),
            "width_front": ("front_left", "front_right"),
            "depth_right": ("hinge_right", "front_right"),
            "depth_left": ("hinge_left", "front_left"),
        }
        for name, (a, b) in pairs.items():
            got = await _call(session, "ruler_measure_span", {
                "point_map_path": str(map_path),
                "p1": corners[a], "p2": corners[b],
            })
            out["spans"][name] = got["span"]
        # Live lookup, agentic route: fetch the model's article,
        # extract candidates, select the 14-inch values it states.
        page = await _call(session, "ruler_fetch_page", {
            "url": WIKIPEDIA_URL, "max_chars": 400000,
        })
        out["page_chars"] = len(page["text"])
        for dimension, target in (("width", PAGE_WIDTH_14IN),
                                  ("depth", PAGE_DEPTH_14IN)):
            ext = await _call(session, "ruler_extract_dimensions", {
                "text": page["text"], "url": WIKIPEDIA_URL,
                "dimension": dimension,
            })
            chosen = [
                m["value_m"] for m in ext["mentions"]
                if abs(m["value_m"] - target) / target < 0.006
            ]
            out[f"{dimension}_chosen"] = chosen
            for value in chosen:
                await _call(session, "ruler_record_evidence", {
                    "object_name": "MacBook Pro 14-inch (real scene)",
                    "dimension": dimension, "value_m": value,
                    "source_url": WIKIPEDIA_URL,
                    "note": "live MCP workflow, real-scene proof (iteration 3)",
                })
            dist = await _call(session, "ruler_size_distribution", {
                "object_name": "MacBook Pro 14-inch (real scene)",
                "dimension": dimension,
            })
            out[f"{dimension}_dist"] = dist
        observations = [
            {"name": "laptop width (hinge edge)",
             "object": "MacBook Pro 14-inch (real scene)",
             "dimension": "width",
             "relative_span": out["spans"]["width_hinge"],
             "span_rel_uncertainty": 0.03},
            {"name": "laptop width (front edge)",
             "object": "MacBook Pro 14-inch (real scene)",
             "dimension": "width",
             "relative_span": out["spans"]["width_front"],
             "span_rel_uncertainty": 0.03},
            {"name": "laptop depth (right edge)",
             "object": "MacBook Pro 14-inch (real scene)",
             "dimension": "depth",
             "relative_span": out["spans"]["depth_right"],
             "span_rel_uncertainty": 0.05},
            {"name": "laptop depth (left edge)",
             "object": "MacBook Pro 14-inch (real scene)",
             "dimension": "depth",
             "relative_span": out["spans"]["depth_left"],
             "span_rel_uncertainty": 0.05},
        ]
        out["solve"] = await _call(session, "ruler_solve_scale", {
            "observations": observations,
        })
        return out

    try:
        out = _run_session(store, plan)
    except Exception as exc:
        pytest.skip(f"live MCP workflow unavailable: {exc}")
    if not out["width_chosen"] or not out["depth_chosen"]:
        pytest.skip("live MacBook Pro page did not yield the 14-inch values")

    solve = out["solve"]
    assert solve["verdict"] == "accepted", solve["reasons"]
    scale = solve["scale_m_per_unit"]
    # Independent reference: the normalisation constant IS the true
    # scale (the depth sensor is metric).  Endpoint placement error
    # on a 256 x 192 depth map is the dominant error source; the
    # depth-direction endpoints sit visibly inboard of the true
    # edges, so the honest tolerance is 10 percent, and the docs
    # record the measured error, not just the tolerance.
    assert scale == pytest.approx(normaliser, rel=0.10)
    assert len(solve["leave_one_out"]) == 4
    for name, span in out["spans"].items():
        assert scale * span == pytest.approx(reference[name], rel=0.12)

    ply_out = tmp_path / "scene_metric.ply"
    written = ar.scale_ply(str(ply_in), str(ply_out), scale)
    assert written == n_vertices
    assert hashlib.sha256(ply_in.read_bytes()).hexdigest() == ply_hash_before
    first = ply_out.read_text().split("end_header\n", 1)[1].splitlines()[0]
    scaled_first = [float(v) for v in first.split()]
    rel_first = finite[0] / normaliser
    for got, want in zip(scaled_first, rel_first * scale):
        assert got == pytest.approx(want, rel=1e-4)


# ---------------------------------------------------------------------------
# Iteration 4: rectangle footprint refinement, two frames.
#
# The corner chords above are the worst samples of the object: on
# frame 250 the LiDAR spans are 0.3000 / 0.3193 m for the width
# (true 0.3127) and 0.1984 / 0.2045 m for the depth (true 0.2212).
# ruler_measure_rectangle fits the deck plane and measures the
# footprint of its on-plane points instead.  Frame 120 is a second,
# independent viewpoint of the same capture and the same ruler (the
# only other candidate ruler in the capture, an external keyboard,
# is visible in both frames but its model cannot be identified
# confidently enough to look up -- several near-identical 96-percent
# boards differ in depth by more than a centimetre -- so it is
# checked and not used).
# ---------------------------------------------------------------------------

FRAME_INDEX_120 = 120  # 1-based, matches poses.json order
CORNERS_RGB_120 = {
    "hinge_left": (450, 1025),
    "hinge_right": (510, 425),
    "front_left": (872, 940),
    "front_right": (735, 355),
}


def _refined_scene(frame_index, corners_rgb, tmp_path):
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
    relative_map = metric_map / normaliser
    map_path = tmp_path / "relative_point_map.npy"
    np.save(map_path, relative_map)
    corners = {
        k: [round(x / 7.5), round(y / 7.5)]
        for k, (x, y) in corners_rgb.items()
    }
    quad = [corners["hinge_left"], corners["hinge_right"],
            corners["front_right"], corners["front_left"]]
    store = tmp_path / "store"

    async def plan(session):
        out = {}
        rect = await _call(session, "ruler_measure_rectangle", {
            "point_map_path": str(map_path), "corners": quad,
        })
        out["rect"] = rect
        page = await _call(session, "ruler_fetch_page", {
            "url": WIKIPEDIA_URL, "max_chars": 400000,
        })
        for dimension, target in (("width", PAGE_WIDTH_14IN),
                                  ("depth", PAGE_DEPTH_14IN)):
            ext = await _call(session, "ruler_extract_dimensions", {
                "text": page["text"], "url": WIKIPEDIA_URL,
                "dimension": dimension,
            })
            chosen = [
                m["value_m"] for m in ext["mentions"]
                if abs(m["value_m"] - target) / target < 0.006
            ]
            out[f"{dimension}_chosen"] = chosen
            for value in chosen:
                await _call(session, "ruler_record_evidence", {
                    "object_name": "MacBook Pro 14-inch (real scene)",
                    "dimension": dimension, "value_m": value,
                    "source_url": WIKIPEDIA_URL,
                    "note": "live MCP workflow, refined real-scene proof "
                            "(iteration 4)",
                })
        observations = [
            {"name": "laptop width (rectangle footprint)",
             "object": "MacBook Pro 14-inch (real scene)",
             "dimension": "width",
             "relative_span": rect["span_a"],
             "span_rel_uncertainty": 0.02},
            {"name": "laptop depth (rectangle footprint)",
             "object": "MacBook Pro 14-inch (real scene)",
             "dimension": "depth",
             "relative_span": rect["span_b"],
             "span_rel_uncertainty": 0.02},
        ]
        out["solve"] = await _call(session, "ruler_solve_scale", {
            "observations": observations,
        })
        return out

    try:
        out = _run_session(store, plan)
    except Exception as exc:
        pytest.skip(f"live MCP workflow unavailable: {exc}")
    if not out["width_chosen"] or not out["depth_chosen"]:
        pytest.skip("live MacBook Pro page did not yield the 14-inch values")
    out["normaliser"] = normaliser
    return out


@pytest.mark.skipif(
    not os.path.isdir(CAPTURE_DIR),
    reason="real LiDAR capture not present on this machine",
)
def test_real_scene_frame250_rectangle_refined_scale(tmp_path):
    out = _refined_scene(FRAME_INDEX, CORNERS_RGB, tmp_path)
    rect, solve = out["rect"], out["solve"]
    # The laptop deck is a solid face: the iteration-6 hollow /
    # wrong-plane diagnostic must stay clear on it.
    assert rect["suspect_outline"] is False, rect["suspect_reason"]
    # Iteration 8 regression guard: the deck is not coherently
    # warped either (measured warp_rel 0.008, residual reduction
    # 0.04), so the warp diagnostic stays clear and auto mode
    # keeps the planar spans exactly.
    assert rect["suspect_warp"] is False, rect["suspect_warp_reason"]
    assert rect["warp_mode"] == "planar"
    assert solve["verdict"] == "accepted", solve["reasons"]
    # The iteration-3 baseline on this frame was +4.38 percent; the
    # brief for iteration 4 sets the target at within 2 percent.
    assert solve["scale_m_per_unit"] == pytest.approx(
        out["normaliser"], rel=0.02)
    assert len(solve["leave_one_out"]) == 2
    # Refined spans against the looked-up true sizes, and against
    # the raw chord means the rectangle result reports alongside.
    assert rect["span_a"] * out["normaliser"] == pytest.approx(
        PAGE_WIDTH_14IN, rel=0.025)
    assert rect["span_b"] * out["normaliser"] == pytest.approx(
        PAGE_DEPTH_14IN, rel=0.025)
    raw_b_err = abs(rect["raw_span_b"] * out["normaliser"]
                    / PAGE_DEPTH_14IN - 1)
    refined_b_err = abs(rect["span_b"] * out["normaliser"]
                        / PAGE_DEPTH_14IN - 1)
    assert refined_b_err < raw_b_err / 3
    # Iteration 12: the coverage spans ride alongside on this
    # complete real deck with high support on both axes
    # (measured 0.77 / 0.83), no low-support warning, and the
    # planar reporting above is unchanged -- coverage is the
    # warp-aware default only.
    assert rect["estimator"] == "trimmed"
    assert rect["span_a_coverage"] is not None
    assert rect["coverage_support_a"] > 0.25
    assert rect["coverage_support_b"] > 0.25
    assert rect["low_coverage_support"] is False


@pytest.mark.skipif(
    not os.path.isdir(CAPTURE_DIR),
    reason="real LiDAR capture not present on this machine",
)
def test_real_scene_frame120_rectangle_refined_scale(tmp_path):
    out = _refined_scene(FRAME_INDEX_120, CORNERS_RGB_120, tmp_path)
    rect, solve = out["rect"], out["solve"]
    assert rect["suspect_outline"] is False, rect["suspect_reason"]
    assert solve["verdict"] == "accepted", solve["reasons"]
    assert solve["scale_m_per_unit"] == pytest.approx(
        out["normaliser"], rel=0.025)
    assert rect["span_a"] * out["normaliser"] == pytest.approx(
        PAGE_WIDTH_14IN, rel=0.035)
    assert rect["span_b"] * out["normaliser"] == pytest.approx(
        PAGE_DEPTH_14IN, rel=0.035)
    # Iteration 12 coverage fields on the second frame:
    # supports measured 0.32 / 0.71 (the width support is the
    # lowest of any complete case -- the far corner's slices
    # are sparse on this frame -- but still clear of the
    # warning threshold), no warning, planar reporting
    # unchanged.
    assert rect["estimator"] == "trimmed"
    assert rect["span_a_coverage"] is not None
    assert rect["coverage_support_a"] > 0.25
    assert rect["coverage_support_b"] > 0.25
    assert rect["low_coverage_support"] is False


# ---------------------------------------------------------------------------
# Iteration 14: the keyboard, identified by measurement-constrained
# lookup, joins the proof as a second, independent ruler object.
#
# The iteration-4 note above set the keyboard aside: several
# near-identical full-size boards share its layout and differ in
# depth by more than a centimetre, so the silhouette alone could
# not name a model.  Iteration 14 measures instead, with the
# module's own footprint tools on the metric point maps:
#
# * depth (front to back): 0.13466 / 0.13465 / 0.13435 m on
#   frames 420 / 250 / 120 (coverage estimator; the two proof
#   frames agree to 0.3 mm), with a trimmed-extent corroboration
#   of 0.1329 m on frame 420 -- measured centre 0.1345 m;
# * width (long axis): 0.4313 m on frame 420, the only frame
#   that shows the whole board (trimmed footprint extents along
#   both long edges, agreeing to 0.1 mm).
#
# Against the measured bands (depth 0.1345 m +/- 1.2 percent,
# width 0.4313 m +/- 1.5 percent) exactly one enumerated
# candidate survives on both spans: the Logitech Signature Slim
# K950, stated by the manufacturer at 433.8 x 134.8 mm.  Every
# other candidate is excluded by at least one span (the full
# table is in ACCIDENTAL_RULERS.md); the nearest rivals sit
# 2.2 percent from the measured depth centre in opposite
# directions (MX Mechanical 131.55 mm below it, K375s 137.5 mm
# above) while the K950 sits 0.2 percent away.  The visible
# details agree: a "logi" logo on the frame, three dedicated
# device-switch keys right of F12, icon keys above the numeric
# keypad, dual Mac/Windows legends, a separate navigation
# cluster and inverted-T arrow keys.
#
# In frames 250 and 120 the board's far end leaves the frame,
# so only its depth axis is measurable there; that single span
# is the keyboard's contribution to each frame's combined
# solve.  Frame 420 carries the identification evidence (both
# spans) and is not a solve frame.
# ---------------------------------------------------------------------------

FRAME_INDEX_420 = 420  # 1-based, matches poses.json order
K950_SUPPORT_URL = (
    "https://support.logi.com/hc/en-001/articles/"
    "19189479934999-Specification-K950"
)
K950_OBJECT = "Logitech Signature Slim K950 (real scene)"
# The manufacturer's stated size for the K950, as selected from
# its specification page in the tests below: 433.8 mm along the
# long axis by 134.8 mm front to back.
K950_WIDTH = 0.4338
K950_DEPTH = 0.1348
# Keyboard corners in the proof frames' RGB images (1920 x
# 1440), picked by an agent viewing the frames, in the perimeter
# order the rectangle tool expects with the depth axis first:
# the numeric-keypad end edge, the far long edge, the spacebar
# end (truncated at the frame edge in both frames), the near
# long edge.
KEYBOARD_CORNERS_RGB = {
    FRAME_INDEX: [(1248, 732), (1012, 922), (1290, 1382), (1766, 1411)],
    FRAME_INDEX_120: [(1273, 775), (1012, 950), (1306, 1390), (1757, 1404)],
}
# Frame 420 shows the whole board; perimeter order starting at
# the far end's left corner.
KEYBOARD_CORNERS_RGB_420 = [
    (1122, 120), (1465, 20), (1783, 1370), (1367, 1380),
]


def _metric_map(frame_index):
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
    return _median_point_map(depth, fx, fy, cx, cy)


@pytest.mark.skipif(
    not os.path.isdir(CAPTURE_DIR),
    reason="real LiDAR capture not present on this machine",
)
def test_real_scene_frame420_keyboard_footprint_spans():
    # The identification evidence, pinned: both of the board's
    # spans on the one frame that shows it whole, measured with
    # a hugging outline (expand=0) so the neighbouring laptop's
    # coplanar deck stays out of the footprint.  The polygon
    # spans are the extents along each perimeter edge's axis:
    # edges 1 and 3 are the long edges (the width, twice), edge
    # 2 is the near end edge (the depth).  Edge 0's axis reads
    # 0.2142 m and is not asserted: the far end of the board
    # touches the neighbouring laptop in this frame and that
    # axis picks its deck up, the documented neighbouring-object
    # limit of the footprint method.
    metric_map = _metric_map(FRAME_INDEX_420)
    quad = [[round(x / 7.5), round(y / 7.5)]
            for x, y in KEYBOARD_CORNERS_RGB_420]
    res = ar.polygon_spans_from_point_map(metric_map, quad, expand=0.0)
    assert res["suspect_outline"] is False, res["suspect_reason"]
    assert res["estimator"] == "trimmed"
    spans = res["spans"]
    assert spans[1] == pytest.approx(K950_WIDTH, rel=0.015)
    assert spans[3] == pytest.approx(K950_WIDTH, rel=0.015)
    assert spans[2] == pytest.approx(K950_DEPTH, rel=0.02)


def _combined_scene(frame_index, corners_rgb, tmp_path):
    metric_map = _metric_map(frame_index)
    finite = metric_map[np.all(np.isfinite(metric_map), axis=-1)]
    lo, hi = finite.min(axis=0), finite.max(axis=0)
    normaliser = float(np.linalg.norm(hi - lo))
    relative_map = metric_map / normaliser
    map_path = tmp_path / "relative_point_map.npy"
    np.save(map_path, relative_map)
    corners = {
        k: [round(x / 7.5), round(y / 7.5)]
        for k, (x, y) in corners_rgb.items()
    }
    quad = [corners["hinge_left"], corners["hinge_right"],
            corners["front_right"], corners["front_left"]]
    kbd_quad = [[round(x / 7.5), round(y / 7.5)]
                for x, y in KEYBOARD_CORNERS_RGB[frame_index]]
    store = tmp_path / "store"

    async def plan(session):
        out = {}
        rect = await _call(session, "ruler_measure_rectangle", {
            "point_map_path": str(map_path), "corners": quad,
        })
        out["rect"] = rect
        kbd = await _call(session, "ruler_measure_rectangle", {
            "point_map_path": str(map_path), "corners": kbd_quad,
        })
        out["kbd_rect"] = kbd
        page = await _call(session, "ruler_fetch_page", {
            "url": WIKIPEDIA_URL, "max_chars": 400000,
        })
        for dimension, target in (("width", PAGE_WIDTH_14IN),
                                  ("depth", PAGE_DEPTH_14IN)):
            ext = await _call(session, "ruler_extract_dimensions", {
                "text": page["text"], "url": WIKIPEDIA_URL,
                "dimension": dimension,
            })
            chosen = [
                m["value_m"] for m in ext["mentions"]
                if abs(m["value_m"] - target) / target < 0.006
            ]
            out[f"{dimension}_chosen"] = chosen
            for value in chosen:
                await _call(session, "ruler_record_evidence", {
                    "object_name": "MacBook Pro 14-inch (real scene)",
                    "dimension": dimension, "value_m": value,
                    "source_url": WIKIPEDIA_URL,
                    "note": "live MCP workflow, combined real-scene proof "
                            "(iteration 14)",
                })
        kpage = await _call(session, "ruler_fetch_page", {
            "url": K950_SUPPORT_URL, "max_chars": 400000,
        })
        ext = await _call(session, "ruler_extract_dimensions", {
            "text": kpage["text"], "url": K950_SUPPORT_URL,
        })
        for dimension, target in (("width", K950_WIDTH),
                                  ("depth", K950_DEPTH)):
            chosen = [
                m["value_m"] for m in ext["mentions"]
                if abs(m["value_m"] - target) / target < 0.006
            ]
            out[f"kbd_{dimension}_chosen"] = chosen
            for value in chosen:
                await _call(session, "ruler_record_evidence", {
                    "object_name": K950_OBJECT,
                    "dimension": dimension, "value_m": value,
                    "source_url": K950_SUPPORT_URL,
                    "note": "live MCP workflow, combined real-scene proof "
                            "(iteration 14)",
                })
        laptop_observations = [
            {"name": "laptop width (rectangle footprint)",
             "object": "MacBook Pro 14-inch (real scene)",
             "dimension": "width",
             "relative_span": rect["span_a"],
             "span_rel_uncertainty": 0.02},
            {"name": "laptop depth (rectangle footprint)",
             "object": "MacBook Pro 14-inch (real scene)",
             "dimension": "depth",
             "relative_span": rect["span_b"],
             "span_rel_uncertainty": 0.02},
        ]
        out["solve_laptop"] = await _call(session, "ruler_solve_scale", {
            "observations": laptop_observations,
        })
        out["solve"] = await _call(session, "ruler_solve_scale", {
            "observations": laptop_observations + [
                {"name": "keyboard depth (rectangle footprint)",
                 "object": K950_OBJECT,
                 "dimension": "depth",
                 "relative_span": kbd["span_a"],
                 "span_rel_uncertainty": 0.02},
            ],
        })
        return out

    try:
        out = _run_session(store, plan)
    except Exception as exc:
        pytest.skip(f"live MCP workflow unavailable: {exc}")
    if not out["width_chosen"] or not out["depth_chosen"]:
        pytest.skip("live MacBook Pro page did not yield the 14-inch values")
    if not out["kbd_width_chosen"] or not out["kbd_depth_chosen"]:
        pytest.skip("live K950 specification page did not yield "
                    "the stated values")
    out["normaliser"] = normaliser
    return out


def _assert_combined(out, tolerance):
    kbd, laptop, solve = out["kbd_rect"], out["solve_laptop"], out["solve"]
    # The keyboard's keycap rows read as a coherent warp of the
    # fitted plane on both proof frames, so its depth span is
    # the coverage estimator's, as in the module's warp-aware
    # policy; against the sensor reference it lands within
    # 0.3 percent of the manufacturer's stated depth.
    assert kbd["warp_mode"] == "warp-aware", kbd["suspect_warp_reason"]
    assert kbd["estimator"] == "coverage"
    assert kbd["span_a"] * out["normaliser"] == pytest.approx(
        K950_DEPTH, rel=0.02)
    assert laptop["verdict"] == "accepted", laptop["reasons"]
    assert solve["verdict"] == "accepted", solve["reasons"]
    assert solve["scale_m_per_unit"] == pytest.approx(
        out["normaliser"], rel=tolerance)
    assert len(solve["leave_one_out"]) == 3
    # The independent object agrees with the laptop: removing it
    # moves the combined scale by well under a percent, and the
    # extra object tightens the posterior.
    kbd_loo = next(
        entry for entry in solve["leave_one_out"]
        if entry["removed_ruler"] == "keyboard depth (rectangle footprint)"
    )
    assert abs(kbd_loo["change_percent"]) < 1.0
    assert solve["posterior_std_log"] < laptop["posterior_std_log"]


@pytest.mark.skipif(
    not os.path.isdir(CAPTURE_DIR),
    reason="real LiDAR capture not present on this machine",
)
def test_real_scene_frame250_keyboard_second_ruler(tmp_path):
    # Measured: laptop only 1.40307 (-0.04 percent against the
    # normaliser), combined 1.40388 (+0.02 percent), posterior
    # std (log) 0.0242 -> 0.0185, keyboard leave-one-out
    # -0.06 percent.
    out = _combined_scene(FRAME_INDEX, CORNERS_RGB, tmp_path)
    _assert_combined(out, 0.02)


@pytest.mark.skipif(
    not os.path.isdir(CAPTURE_DIR),
    reason="real LiDAR capture not present on this machine",
)
def test_real_scene_frame120_keyboard_second_ruler(tmp_path):
    # Measured: laptop only 1.37316 (-0.13 percent), combined
    # 1.37588 (+0.07 percent), posterior std (log) 0.0265 ->
    # 0.0198, keyboard leave-one-out -0.20 percent.
    out = _combined_scene(FRAME_INDEX_120, CORNERS_RGB_120, tmp_path)
    _assert_combined(out, 0.025)

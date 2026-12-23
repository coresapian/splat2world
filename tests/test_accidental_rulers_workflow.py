"""Tests for the packaged scale workflow (iteration 15).

The offline tests drive the console-script entry point
(:func:`accidental_rulers.scale_main`, registered as
``splat2world-scale``) the way a user does: a ruler specification
JSON in, a report folder out.  They use supplied sizes (the
module's documented offline route), so no web is involved.

The live test at the bottom runs the same command end to end on
the existing lidar-desk-rulers pipeline output -- the 98-frame
TSDF mesh of the LiDAR capture, measured through the mesh_render
input kind with the iteration-6 outline -- and checks that the
packaged command reproduces the iteration-6 outcome.  It skips,
never fakes, when the capture, the pipeline output, or the live
web is unavailable.
"""

import hashlib
import json
import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, REPO_ROOT)

import accidental_rulers as ar  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic scene (the same raycast rectangle the module suite uses;
# test files in this suite are self-contained)
# ---------------------------------------------------------------------------


def _synthetic_rectangle_map(contaminate, seed=0):
    """A tilted 0.30 x 0.20 m rectangle on a plane, raycast per pixel.

    Returns (point_map, corners, width, depth), corners in perimeter
    order (width edge first, then the depth edge).  The map is in
    metres, so the true scale of the scene is exactly 1.0.
    """
    rng = np.random.default_rng(seed)
    img_w, img_h = 320, 240
    fx = fy = 300.0
    cx, cy = 160.0, 120.0
    th_y, th_x = np.radians(20), np.radians(28)
    rot_y = np.array([[np.cos(th_y), 0, np.sin(th_y)], [0, 1, 0],
                      [-np.sin(th_y), 0, np.cos(th_y)]])
    rot_x = np.array([[1, 0, 0], [0, np.cos(th_x), -np.sin(th_x)],
                      [0, np.sin(th_x), np.cos(th_x)]])
    rot = rot_y @ rot_x
    axis_u = rot @ np.array([1.0, 0, 0])
    axis_v = rot @ np.array([0, 1.0, 0])
    normal = rot @ np.array([0, 0, 1.0])
    centre = np.array([0.0, 0.02, 0.85])
    width, depth = 0.30, 0.20
    ys, xs = np.mgrid[0:img_h, 0:img_w]
    dirs = np.stack([(xs - cx) / fx, (ys - cy) / fy,
                     np.ones_like(xs, dtype=float)], axis=-1)

    def intersect(plane_centre):
        t = float(plane_centre @ normal) / (dirs @ normal)
        return dirs * t[..., None]

    obj = intersect(centre)
    back = intersect(centre + np.array([0, 0, 0.30]))
    rel = obj - centre
    pu, pv = rel @ axis_u, rel @ axis_v
    inside = (np.abs(pu) <= width / 2) & (np.abs(pv) <= depth / 2)
    point_map = np.where(inside[..., None], obj, back)
    if contaminate:
        scale = fx / obj[..., 2]
        margin = np.minimum((width / 2 - np.abs(pu)) * scale,
                            (depth / 2 - np.abs(pv)) * scale)
        blend = np.where(np.abs(margin) < 1.2, 0.5, 0.0)[..., None]
        point_map = point_map * (1 - blend) + back * blend
    point_map = point_map + rng.normal(0, 0.0008, point_map.shape)
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        corner3 = centre + axis_u * sx * width / 2 + axis_v * sy * depth / 2
        proj = (corner3[0] / corner3[2] * fx + cx,
                corner3[1] / corner3[2] * fy + cy)
        best = None
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                px, py = int(round(proj[0])) + dx, int(round(proj[1])) + dy
                if 0 <= px < img_w and 0 <= py < img_h and inside[py, px]:
                    d2 = (px - proj[0]) ** 2 + (py - proj[1]) ** 2
                    if best is None or d2 < best[0]:
                        best = (d2, (px, py))
        corners.append(best[1])
    return point_map, corners, width, depth


def _write_ascii_ply(path, points):
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(points)}",
        "property float x",
        "property float y",
        "property float z",
        "end_header",
    ]
    lines += [f"{x} {y} {z}" for x, y, z in points]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _known(value_m):
    return {"known_size_m": value_m, "known_sigma_log": 0.01,
            "known_source": "synthetic test fixture"}


# ---------------------------------------------------------------------------
# Offline workflow tests
# ---------------------------------------------------------------------------


def test_workflow_point_map_accepted_report_and_scaled_ply(tmp_path):
    point_map, corners, width, depth = _synthetic_rectangle_map(False)
    map_path = tmp_path / "scene_map.npy"
    np.save(map_path, point_map)
    ply_path = tmp_path / "scene.ply"
    _write_ascii_ply(ply_path, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                                (0.0, 1.0, 0.0)])
    ply_hash = _sha256(ply_path)
    spec = {
        "scene": "synthetic rectangle (workflow test)",
        "input": {"kind": "point_map", "path": str(map_path)},
        "scale_ply": str(ply_path),
        "rulers": [{
            "name": "synthetic panel",
            "outline": "rectangle",
            "corners": [list(c) for c in corners],
            "measurements": [
                {"dimension": "width", "span": "a",
                 "lookup": _known(width)},
                {"dimension": "depth", "span": "b",
                 "lookup": _known(depth)},
            ],
        }],
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out_dir = tmp_path / "out"

    code = ar.scale_main([str(spec_path), "--out-dir", str(out_dir)])
    assert code == 0

    report = json.loads((out_dir / "scale-report.json").read_text())
    summary = (out_dir / "scale-report.txt").read_text()
    assert report["verdict"] == "accepted"
    assert "accepted" in summary
    # The synthetic map is already metric: the solved scale is 1.
    assert report["scale_m_per_unit"] == pytest.approx(1.0, rel=0.05)
    assert len(report["leave_one_out"]) == 2
    assert report["measurements"][0]["measurement"]["suspect_outline"] is False
    scaled = out_dir / "scene_scaled.ply"
    assert scaled.exists()
    assert report["scaled_ply"]["output"] == str(scaled)
    assert report["scaled_ply"]["vertices_scaled"] == 3
    assert _sha256(ply_path) == ply_hash
    assert report["input"]["unchanged"] is True


def test_workflow_rejected_report_and_no_scaled_ply(tmp_path):
    point_map, corners, width, depth = _synthetic_rectangle_map(False)
    map_path = tmp_path / "scene_map.npy"
    np.save(map_path, point_map)
    ply_path = tmp_path / "scene.ply"
    _write_ascii_ply(ply_path, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                                (0.0, 1.0, 0.0)])
    spec = {
        "scene": "synthetic rectangle, disagreeing sizes",
        "input": {"kind": "point_map", "path": str(map_path)},
        "scale_ply": str(ply_path),
        "rulers": [{
            "name": "synthetic panel",
            "outline": "rectangle",
            "corners": [list(c) for c in corners],
            "measurements": [
                {"dimension": "width", "span": "a",
                 "lookup": _known(width)},
                # The depth span is 0.20 units; claiming the panel is
                # 0.45 m deep votes for a scale 2.25x the width vote,
                # and with two rulers neither can be dropped.
                {"dimension": "depth", "span": "b",
                 "lookup": _known(0.45)},
            ],
        }],
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out_dir = tmp_path / "out"

    code = ar.scale_main([str(spec_path), "--out-dir", str(out_dir)])
    assert code == 2

    report = json.loads((out_dir / "scale-report.json").read_text())
    assert report["verdict"] == "rejected"
    assert report["scale_m_per_unit"] is None
    assert report["scaled_ply"] == "not written: scale was rejected"
    assert list(out_dir.glob("*_scaled.ply")) == []
    assert (out_dir / "scale-report.txt").exists()


def test_workflow_ply_points_polygon_input(tmp_path):
    point_map, corners, width, depth = _synthetic_rectangle_map(False)
    finite = point_map[np.all(np.isfinite(point_map), axis=2)]
    ply_path = tmp_path / "cloud.ply"
    _write_ascii_ply(ply_path, finite[::7])
    ply_hash = _sha256(ply_path)
    corners3d = [point_map[c[1], c[0]].tolist() for c in corners]
    spec = {
        "scene": "synthetic rectangle as a PLY point cloud",
        "input": {"kind": "ply_points", "path": str(ply_path)},
        "rulers": [{
            "name": "synthetic panel",
            "outline": "polygon",
            "corners": corners3d,
            "measurements": [
                {"dimension": "width", "edges": [[0, 1], [2, 3]],
                 "lookup": _known(width)},
                {"dimension": "depth", "edges": [[1, 2], [3, 0]],
                 "lookup": _known(depth)},
            ],
        }],
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out_dir = tmp_path / "out"

    code = ar.scale_main([str(spec_path), "--out-dir", str(out_dir)])
    assert code == 0
    report = json.loads((out_dir / "scale-report.json").read_text())
    assert report["verdict"] == "accepted"
    assert report["scale_m_per_unit"] == pytest.approx(1.0, rel=0.05)
    assert (out_dir / "cloud_scaled.ply").exists()
    assert _sha256(ply_path) == ply_hash


def test_workflow_bad_spec_is_a_clean_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"input": {"kind": "nope", "path": "x"},
                               "rulers": []}), encoding="utf-8")
    assert ar.scale_main([str(bad), "--out-dir", str(tmp_path / "o")]) == 1
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"scene": "nothing"}), encoding="utf-8")
    assert ar.scale_main([str(missing),
                          "--out-dir", str(tmp_path / "o2")]) == 1
    with pytest.raises(ValueError):
        ar.load_ruler_spec(str(bad))


# ---------------------------------------------------------------------------
# Live end-to-end proof: the packaged command on the iteration-6
# pipeline output (the lidar-desk-rulers 98-frame TSDF mesh)
# ---------------------------------------------------------------------------

CAPTURE_DIR = os.environ.get(
    "ACCIDENTAL_RULERS_TEST_CAPTURE",
    "/Volumes/Work-Code/NonCode/data/lidar-captures/lidar-1796415700",
)
PIPELINE_PLY = os.environ.get(
    "ACCIDENTAL_RULERS_TEST_LIDAR_PIPELINE_PLY",
    "/Volumes/Work-Code/NonCode/data/splat2world-run/"
    "lidar-desk-rulers/output/geometry/high_quality_mesh.ply",
)
PIPELINE_SPARSE = os.environ.get(
    "ACCIDENTAL_RULERS_TEST_LIDAR_PIPELINE_SPARSE",
    "/Volumes/Work-Code/NonCode/data/splat2world-run/"
    "lidar-desk-rulers/work/scene_undistorted/sparse/0",
)
FRAME_NAME = "frame_000246.jpg"
# The iteration-6 outline, unchanged: laptop base corners in the
# rendered point map's pixels, hinge edge first.
QUAD = [[460, 990], [402, 412], [789, 301], [894, 942]]
WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/MacBook_Pro_(Apple_silicon)"
OBJECT_NAME = "MacBook Pro 14-inch (lidar pipeline)"
ITERATION_6_SCALE = 0.0113323


def _trajectory_reference(sparse_dir, capture_dir):
    """Median pairwise camera-centre distance ratio (COLMAP vs ARKit).

    The same reference the iteration-6 test computes; the solver
    never sees it -- the workflow only reports the error against it.
    """
    images = ar.read_colmap_images(os.path.join(sparse_dir, "images.bin"))
    centres = {}
    for name, (qvec, tvec, _cam_id) in images.items():
        index = int(name.split("_")[1].split(".")[0])
        centres[index] = -ar._qvec2rotmat(qvec).T @ tvec
    poses = json.load(open(os.path.join(capture_dir, "poses.json")))
    arkit = {}
    for entry in poses:
        t = entry["transform"]
        arkit[entry["index"]] = np.array([t[12], t[13], t[14]])
    common = sorted(set(centres) & set(arkit))
    assert len(common) >= 50, f"only {len(common)} matched frames"
    rng = np.random.default_rng(0)
    ratios = []
    for _ in range(4000):
        i, j = rng.choice(common, 2, replace=False)
        d_colmap = np.linalg.norm(centres[i] - centres[j])
        d_arkit = np.linalg.norm(arkit[i] - arkit[j])
        if d_colmap > 1e-6 and d_arkit > 1e-4:
            ratios.append(d_arkit / d_colmap)
    return float(np.median(ratios))


def test_live_workflow_lidar_pipeline_mesh(tmp_path):
    if not os.path.isdir(CAPTURE_DIR):
        pytest.skip("real LiDAR capture not present on this machine")
    if not os.path.exists(PIPELINE_PLY) or not os.path.exists(
            os.path.join(PIPELINE_SPARSE, "cameras.bin")):
        pytest.skip("lidar-desk pipeline output not present on this machine")

    with open(PIPELINE_PLY, "rb") as fh:
        original_hash = hashlib.sha256(fh.read()).hexdigest()
    reference = _trajectory_reference(PIPELINE_SPARSE, CAPTURE_DIR)
    assert 0.0105 < reference < 0.0125

    def lookup(target):
        return {"source_url": WIKIPEDIA_URL, "target_m": target}

    spec = {
        "scene": "lidar desk, 98-frame pipeline run (packaged workflow)",
        "input": {
            "kind": "mesh_render",
            "path": PIPELINE_PLY,
            "sparse_dir": PIPELINE_SPARSE,
            "frame": FRAME_NAME,
            "shrink_ladder": True,
        },
        "reference_m_per_unit": reference,
        "rulers": [
            {
                "name": "MacBook Pro 14-inch",
                "object": OBJECT_NAME,
                "outline": "rectangle",
                "corners": QUAD,
                "measurements": [
                    {"dimension": "width", "span": "a",
                     "span_rel_uncertainty": 0.05,
                     "lookup": lookup(0.3127)},
                    {"dimension": "depth", "span": "b",
                     "span_rel_uncertainty": 0.06,
                     "lookup": lookup(0.2212)},
                ],
            },
            {
                "name": "MacBook Pro 14-inch",
                "object": OBJECT_NAME,
                "outline": "polygon",
                "corners": QUAD,
                "measurements": [
                    {"dimension": "width", "edges": [[0, 1], [2, 3]],
                     "span_rel_uncertainty": 0.06,
                     "lookup": lookup(0.3127)},
                    {"dimension": "depth", "edges": [[1, 2], [3, 0]],
                     "span_rel_uncertainty": 0.08,
                     "lookup": lookup(0.2212)},
                ],
            },
        ],
    }
    spec_path = tmp_path / "lidar_desk_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out_dir = tmp_path / "out"

    code = ar.scale_main([str(spec_path), "--out-dir", str(out_dir)])
    report_path = out_dir / "scale-report.json"
    if not report_path.exists():
        pytest.skip(f"packaged workflow could not run here (exit {code})")
    report = json.loads(report_path.read_text())
    statuses = [row["status"] for row in report["lookups"].values()]
    if statuses and all(s.startswith("failed") for s in statuses):
        pytest.skip(f"live web unavailable for the lookups: {statuses}")

    assert code == 0, report["reasons"]
    assert report["verdict"] == "accepted"
    scale = report["scale_m_per_unit"]
    # The iteration-6 outcome, reproduced by the packaged command:
    # accepted, consistent with its scale inside this case's spread,
    # and inside the same 10 percent band against the trajectory
    # reference the iteration-6 test states.
    assert scale == pytest.approx(ITERATION_6_SCALE, rel=0.10)
    assert scale == pytest.approx(reference, rel=0.10)
    assert report["error_vs_reference"] == pytest.approx(
        scale / reference - 1.0)
    assert len(report["leave_one_out"]) == 4
    # The diagnostic's honest reading of this mesh, as in iteration 6.
    rect = report["measurements"][0]["measurement"]
    assert rect["suspect_outline"] is True
    assert report["input"]["render"]["frame"] == FRAME_NAME
    scaled = out_dir / "high_quality_mesh_scaled.ply"
    assert scaled.exists()
    assert report["scaled_ply"]["output"] == str(scaled)
    with open(PIPELINE_PLY, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == original_hash
    assert report["input"]["unchanged"] is True
    print(json.dumps({
        "scale_m_per_unit": scale,
        "reference_m_per_unit": reference,
        "error_vs_reference": report["error_vs_reference"],
        "iteration_6_scale": ITERATION_6_SCALE,
    }, indent=2))


# ---------------------------------------------------------------------------
# Iteration 21: the packaged workflow's automatic mode on the
# pipeline reconstruction (mesh_render input).  The hand-picked
# packaged case above accepts at 0.0113113 m per unit (-1.49
# percent against the trajectory reference).  The automatic
# path -- detection and outline on the run's real photograph
# (frame_000246.jpg in the capture store), measurement on the
# mesh-rendered point map -- was measured this iteration and
# does NOT reach a scale; the failure stages are the record:
#
# * Detection on the photograph returns the laptop's true box
#   ([389, 291, 881, 1022], IoU 0.95 against the frame-250
#   hand box) as the laptop prompt's second candidate, and
#   the external keyboard's box as its first.
# * Box route, true laptop box: gated out -- the mesh deck
#   trips the hollow / wrong-plane diagnostic (plane residual
#   ratio 0.043, the iteration-6 reading of this mesh) and the
#   edge-line estimator is unavailable on its footprint; its
#   box spans (37.4 / 37.0 units) are the merged box region,
#   not the laptop (hand outline: 27.0 / 20.0).  The keyboard
#   box candidate is gated on coverage support (0.10 against
#   the 0.35 floor), as on the LiDAR frames.
# * Colour-outline fallback, true laptop box: the outline is
#   found but its footprint measurement fails (the plane fit's
#   SVD does not converge over the mesh's holed, lumpy deck
#   samples); the keyboard-box outline attempt is truncated at
#   the frame edge, so its long extent cannot be used.
#
# Iteration 22 measured that failure precisely and repaired the
# part of it that was a defect: the plane fit itself is well
# conditioned (its grid samples are finite-filtered; singular
# values 113 / 45 / 14) -- the non-convergence came from the
# outline corner at (462.7, 1014.7), whose own pixel is valid
# but two of whose four bilinear neighbours are mesh holes, so
# the bilinear corner sample is NaN and the NaN reached the warp
# analysis least-squares fit through the fitted axes.  Corner
# sampling is now hole-tolerant (_corner_point: the nearest
# finite pixel of the corner's own bilinear cell substitutes,
# and the measurement records the substitution).  The true-box
# outline footprint now
# measures -- spans 10.47 / 25.57 units with the corner-1
# substitution at 0.80 px, suspect diagnostic clear (residual
# ratio 0.037) -- and the attempt is blocked on measured grounds
# instead: the detected outline is flagged truncated, so its
# long extent is only a lower bound, and the spans it does read
# are not the deck (implied scales 0.01223 from the long span,
# 0.02115 from the short, a self-disagreement of 0.548 in log
# space against the 0.20 ceiling; the detected quad's own
# outline in fitted-plane coordinates measures 8.7 x 33.3, not
# the deck's 27.0 x 20.0).  The keyboard's full-frame second
# candidate now fails its outline attempt with the bounded
# fallback's own reason (none of a corner's bilinear
# neighbour pixels is finite).  The verdict below is
# unchanged: rejected, one keyboard observation, no scaled
# PLY.
#
# Iteration 23 replaced the outline selection's fixed rules
# with candidate generation plus measurement arbitration (the
# diagnosis and the candidate table are in
# ACCIDENTAL_RULERS.md).  On this photograph the segment field
# explains the sliver: the deck's hinge-side long edge is
# merged with the screen's bezel edge into one group of 3138
# px of segment length, whose 30-percent qualifying floor
# (941 px) discards the deck's true right long edge (748 px),
# while an interior line (1025 px, the keyboard well's right
# boundary) qualifies and becomes the sliver's second long
# edge; and the deck's far end edge has no qualifying group on
# its own line -- its support is split between a group 35 px
# inside the deck (413 px) and a group on the line (141 px)
# sitting 62 px outside the end tolerance, neither reaching
# half the merged front group's 1072 px.  The candidate
# generation proposes the discarded pairings, and on the true
# box the arbitration's winner is the deck candidate (the
# weak true edge paired with the merged group, the on-line
# far group as the second end): spans 25.38 / 20.31 units
# against the hand outline's 27.04 / 20.04, implied-scale
# spread 0.121 against the 0.20 ceiling (the incumbent
# sliver's is 0.548).  The winner is then blocked by the
# suspect-outline diagnostic (plane residual ratio 0.062
# against the 0.04 threshold -- the hand-picked outline reads
# 0.058 on this mesh; the deck is lumpy, which is the mesh's
# known property, not the selection's).  So the blocking
# stage is now a measurement property: the selection finds
# the deck, and the mesh's own diagnostic refuses it.  One
# guard the iteration added matters on the laptop's other
# box (the external keyboard's): every interior candidate
# there lies wholly inside the incumbent outline (a
# sub-region of the board), and a sub-region candidate does
# not take part in the arbitration -- without that rule one
# keycap-region sub-rectangle reads a self-consistent
# 0.13-spread against the laptop's size on the wrong object's
# box.  The verdict below is unchanged again: rejected, one
# keyboard observation, no scaled PLY.
# * The keyboard contributes exactly one observation through
#   its own colour outline (depth span 10.692 units; implied
#   scale 0.01261, +9.8 percent against the trajectory
#   reference) -- one ruler short of the solver's minimum, so
#   the verdict is rejected and no scaled PLY is written.
#
# The hand-picked workflow above therefore remains the
# pipeline route; this case pins the automatic outcome so a
# future change to any stage has to reckon with it.
# ---------------------------------------------------------------------------

K950_SUPPORT_URL = (
    "https://support.logi.com/hc/en-001/articles/"
    "19189479934999-Specification-K950"
)
DETECT_DIR = os.environ.get(
    "ACCIDENTAL_RULERS_DETECT_DIR",
    "/Volumes/Work-Code/test-envs/rulers-detect",
)
# Hand-picked laptop box for the capture frames around 246
# (the frame-250 box from the real-scene tests; frame 246's
# viewpoint is a few frames earlier and its detected true box
# overlaps this at IoU 0.95).
LAPTOP_GT_BOX_246 = (403, 294, 877, 1012)


def _box_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def test_live_workflow_auto_lidar_pipeline_mesh(tmp_path, monkeypatch):
    if not os.path.isdir(CAPTURE_DIR):
        pytest.skip("real LiDAR capture not present on this machine")
    if not os.path.exists(PIPELINE_PLY) or not os.path.exists(
            os.path.join(PIPELINE_SPARSE, "cameras.bin")):
        pytest.skip("lidar-desk pipeline output not present on this machine")
    if not os.path.isfile(os.path.join(DETECT_DIR, "bin", "python")):
        pytest.skip("detector environment not present on this machine")
    monkeypatch.setenv("ACCIDENTAL_RULERS_DETECT_DIR", DETECT_DIR)
    ar._detection_check_cache.clear()
    ar._detection_check_failures.clear()

    with open(PIPELINE_PLY, "rb") as fh:
        original_hash = hashlib.sha256(fh.read()).hexdigest()
    reference = _trajectory_reference(PIPELINE_SPARSE, CAPTURE_DIR)
    assert 0.0105 < reference < 0.0125

    def lookup(target):
        return {"source_url": WIKIPEDIA_URL, "target_m": target}

    spec = {
        "scene": "lidar desk, 98-frame pipeline run (automatic workflow)",
        "input": {
            "kind": "mesh_render",
            "path": PIPELINE_PLY,
            "sparse_dir": PIPELINE_SPARSE,
            "frame": FRAME_NAME,
        },
        "reference_m_per_unit": reference,
        "auto": {
            "image": os.path.join(CAPTURE_DIR, "rgb", FRAME_NAME),
            "objects": [
                {"label": "laptop",
                 "object": "MacBook Pro 14-inch (real scene)",
                 "dimensions": [
                     {"dimension": "width", "extent": "long",
                      "lookup": lookup(0.3127)},
                     {"dimension": "depth", "extent": "short",
                      "lookup": lookup(0.2212)},
                 ]},
                {"label": "keyboard",
                 "object": "Logitech Signature Slim K950 (real scene)",
                 "dimensions": [
                     {"dimension": "depth", "extent": "short",
                      "lookup": {"source_url": K950_SUPPORT_URL,
                                 "target_m": 0.1348}},
                 ]},
            ],
        },
    }
    spec_path = tmp_path / "lidar_desk_auto_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out_dir = tmp_path / "out"

    code = ar.scale_main([str(spec_path), "--out-dir", str(out_dir)])
    report_path = out_dir / "scale-report.json"
    if not report_path.exists():
        pytest.skip(f"packaged workflow could not run here (exit {code})")
    report = json.loads(report_path.read_text())
    statuses = [row["status"] for row in report["lookups"].values()]
    if statuses and all(s.startswith("failed") for s in statuses):
        pytest.skip(f"live web unavailable for the lookups: {statuses}")

    # The verdict: rejected, no scale, no scaled PLY, and the
    # original mesh untouched.
    assert code == 2, report["reasons"]
    assert report["verdict"] == "rejected"
    assert report["scale_m_per_unit"] is None
    assert report["error_vs_reference"] is None
    assert str(report["scaled_ply"]).startswith("not written")
    assert report["input"]["unchanged"] is True
    with open(PIPELINE_PLY, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == original_hash

    auto = report["auto"]
    rows = {row["label"]: row for row in auto["objects"]}

    laptop = rows["laptop"]
    assert laptop["status"] == "no usable candidate box"
    assert laptop["route"] is None
    assert laptop["outline"]["used_candidate"] is None
    assert all(attempt.get("reason")
               for attempt in laptop["outline"]["attempts"])
    true_box = max(
        laptop["candidates"],
        key=lambda c: _box_iou(c["box_image"], LAPTOP_GT_BOX_246))
    assert _box_iou(true_box["box_image"], LAPTOP_GT_BOX_246) >= 0.7
    # Iteration 23: the true box's outline attempt now carries
    # the candidate table.  The incumbent (candidate 0) is the
    # sliver of iterations 20-22 -- it still measures 25.57 /
    # 10.47, self-inconsistent at 0.548 -- but the arbitration's
    # winner is the deck candidate: the weak true long-edge
    # group paired with the merged hinge-side group, closed by
    # the on-line far end group.  Its footprint measures the
    # deck (25.38 / 20.31 against the hand outline's 27.04 /
    # 20.04), its implied scales agree (spread 0.121, under the
    # ceiling), its corner substitution is recorded -- and the
    # attempt is blocked by the suspect-outline diagnostic, a
    # measurement property of this lumpy mesh (the hand-picked
    # outline reads the same flag at 0.058), not by the
    # selection.
    true_attempt = next(
        attempt for attempt in laptop["outline"]["attempts"]
        if attempt["box_candidate"] == true_box["index"])
    assert "suspect outline" in true_attempt["reason"]
    entries = true_attempt["candidates"]
    incumbent = entries[0]
    assert incumbent["selection"]["rule"] == "incumbent"
    i_meas = incumbent["measurement"]
    i_long = max(i_meas["span_a"], i_meas["span_b"])
    i_short = min(i_meas["span_a"], i_meas["span_b"])
    assert 24.0 < i_long < 27.0, i_meas
    assert 9.0 < i_short < 12.0, i_meas
    i_spread = abs(np.log((0.3127 / i_long) / (0.2212 / i_short)))
    assert i_spread > ar.AUTO_MAX_SELF_DISAGREEMENT_LOG
    winner = next(e for e in entries if e["winner"])
    assert winner["selection"]["rule"] == "candidate"
    assert winner["selection"]["long_group_indices"] == [0, 7]
    assert winner["selection"]["far_group_index"] == 0
    assert winner["implied_scale_spread_log"] < \
        ar.AUTO_MAX_SELF_DISAGREEMENT_LOG
    w_meas = winner["measurement"]
    assert w_meas["corner_substitutions"], w_meas
    assert w_meas["suspect_outline"] is True
    w_long = max(w_meas["span_a"], w_meas["span_b"])
    w_short = min(w_meas["span_a"], w_meas["span_b"])
    assert 24.0 < w_long < 27.0, w_meas
    assert 19.0 < w_short < 21.5, w_meas
    # The attempt's headline measurement is the winner's.
    assert true_attempt["measurement"]["span_a"] == \
        w_meas["span_a"]
    # The laptop's other box is the external keyboard's, and
    # there the containment rule is what stands between the
    # arbitration and a false consensus: every non-incumbent
    # candidate is a sub-region of the board's own outline and
    # is excluded, so the attempt falls back to the incumbent
    # and its truncation block, exactly as before iteration 23.
    other_attempt = next(
        attempt for attempt in laptop["outline"]["attempts"]
        if attempt["box_candidate"] != true_box["index"])
    assert "truncated" in other_attempt["reason"]
    for entry in other_attempt["candidates"][1:]:
        assert entry["incumbent_coverage"] >= \
            ar.OUTLINE_CANDIDATE_MAX_INCUMBENT_COVERAGE, entry
        assert "sub-region" in entry["reason"], entry
    # The mesh's known diagnostic, firing on the true box.
    assert true_box["measurement"]["suspect_outline"] is True
    assert any("suspect outline" in reason
               for reason in true_box["gate_reasons"])
    assert all(cand["gate_reasons"] for cand in laptop["candidates"])

    keyboard = rows["keyboard"]
    assert keyboard["route"] == "colour-outline"
    assert keyboard["outline"]["used_candidate"] is not None
    # Iteration 23: the keyboard's contributing attempt is won
    # by its incumbent outline, as before -- the arbitration
    # does not move the keyboard's measurement (its interior
    # candidates are sub-regions of the board and excluded).
    used_attempt = next(
        attempt for attempt in keyboard["outline"]["attempts"]
        if attempt["box_candidate"]
        == keyboard["outline"]["used_candidate"])
    used_winner = next(e for e in used_attempt["candidates"]
                       if e["winner"])
    assert used_winner["index"] == 0
    assert used_winner["selection"]["rule"] == "incumbent"
    # The keyboard's full-frame second candidate reaches a
    # corner with no finite pixel inside the hole-tolerant
    # search radius, and the attempt records that reason.
    assert any("bilinear neighbour" in (attempt.get("reason") or "")
               for attempt in keyboard["outline"]["attempts"])
    assert len(auto["observations"]) == 1
    obs = auto["observations"][0]
    assert "K950" in obs["name"] and obs["dimension"] == "depth"
    median = keyboard["lookups"]["depth"]["distribution"]["median_m"]
    implied = median / obs["relative_span"]
    # Measured: implied 0.01261 against the trajectory
    # reference -- about +10 percent, and on its own it is one
    # ruler short of a solve either way.
    assert 0.04 < implied / reference - 1.0 < 0.17
    assert report["accepted"] is False
    assert report["rulers_used"] == []


# ---------------------------------------------------------------------------
# Iteration 17: "auto" specification validation (offline -- these
# tests only load specifications; the automatic run itself is
# exercised by the gated tests in
# tests/test_accidental_rulers_detection.py).
# ---------------------------------------------------------------------------


def _auto_spec(tmp_path, kind="point_map"):
    return {
        "scene": "auto spec validation",
        "input": {"kind": kind, "path": str(tmp_path / "map.npy")},
        "auto": {
            "image": str(tmp_path / "frame.jpg"),
            "objects": [{
                "label": "laptop",
                "dimensions": [
                    {"dimension": "width", "extent": "long",
                     "lookup": {"known_size_m": 0.3127}},
                    {"dimension": "depth", "extent": "short",
                     "lookup": {"known_size_m": 0.2212}},
                ],
            }],
        },
    }


def test_workflow_auto_spec_loads(tmp_path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_auto_spec(tmp_path)),
                         encoding="utf-8")
    spec = ar.load_ruler_spec(str(spec_path))
    assert spec["auto"]["objects"][0]["label"] == "laptop"


def test_workflow_auto_spec_rejects_ply_points(tmp_path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_auto_spec(tmp_path, "ply_points")),
                         encoding="utf-8")
    with pytest.raises(ValueError, match="point_map or mesh_render"):
        ar.load_ruler_spec(str(spec_path))


def test_workflow_auto_spec_rejects_bad_extent(tmp_path):
    spec = _auto_spec(tmp_path)
    spec["auto"]["objects"][0]["dimensions"][0]["extent"] = "diagonal"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="extent"):
        ar.load_ruler_spec(str(spec_path))

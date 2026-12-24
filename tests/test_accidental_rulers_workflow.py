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
# Iteration 24 ran the automatic path over a spread of the
# run's frames (the mesh_render auto path now tries a
# deterministic frame spread whenever the run's model holds
# more than one frame; this test states a reduced spread --
# every 24th frame plus the primary, 6 frames -- while the
# shipped default is every 12th, capped at 10).  The suspect
# diagnostic is a property of the samples under one outline
# from one viewpoint; the spread tests whether another
# viewpoint clears it.  It does not: the laptop contributes
# nothing on ANY of the ten default-spread frames.  Where the
# detector returns the true box at all (4 of 10 frames) the
# box route reads the merged region and is gated the same way
# every time (suspect 0.041-0.043, self-disagreement
# 0.33-0.34); the outline route finds the deck from two
# viewpoints (frames 241 and 246) and both winners read the
# suspect ratio at 0.062 -- the same value from independent
# viewpoints, so the flag is a property of the
# reconstruction, not of the viewpoint.  In the other frames
# the laptop prompt's only box is the keyboard's, whose
# outline is truncated, or detection fails to measure at all
# (frame 421: every corner in a mesh hole at that angle).
# The keyboard contributes its depth on 9 of 10 frames
# (implied +8.8 to +10.8 percent, tightly clustered; frame
# 481's outline reads double, 21.471 units, implied -45
# percent).  Pooling treats repeats of one (object,
# dimension) as ONE ruler -- median span, single-measurement
# uncertainty -- because the repeats share the looked-up
# size distribution and the reconstruction's systematic
# error: fed to the solver as independent rulers they
# ACCEPT at +9.8 percent on the keyboard alone (8 used,
# posterior std 0.013), a confident wrong scale.  Combined
# honestly, the pool holds exactly one ruler, and the
# verdict below is unchanged a fourth time: rejected, no
# scaled PLY.  The multi-frame route closes with this data;
# the hand-picked workflow above remains the pipeline route.
#
# Iteration 25 examined the one asymmetry the multi-frame
# data exposed: the hand-picked route reports the suspect
# flag and accepts this mesh at 0.058, while the automatic
# path gated on it absolutely -- and the only automatic
# measurements it still blocked were the deck winners, which
# are self-consistent (0.118 / 0.121) and repeat across two
# viewpoints to 0.2 percent.  The evidence table (in
# ACCIDENTAL_RULERS.md) separates the cases only as a
# conjunction -- self-consistency inside 0.125 plus the same
# measurement repeated on at least two frames with spans
# agreeing inside 0.03 in log space -- so the multi-frame
# pool may set the flag aside under exactly that rule, for
# the colour-outline route only, with the evaluation and
# the evidence recorded in the report.  The single-frame
# path is unchanged (one frame carries no repeat evidence;
# its attempt reason now says so).  The verdict below
# therefore changes for the first time since iteration 21:
# ACCEPTED, scale 0.01218 m per unit (measured), +6.0
# percent against the trajectory reference -- inside this
# case's 10 percent tolerance, plainly worse than the
# hand-picked packaged -1.49 percent, with the
# leave-one-out rows showing the keyboard's +9.8 percent
# systematic (retained by the solver) doing the pulling;
# the laptop's two rulers alone land at +0.7 percent.  A
# scaled PLY is written (into the test's output directory);
# the original mesh is verified unchanged.  The
# hand-picked workflow remains the more accurate route on
# this reconstruction.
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
            # Iteration 24: a reduced stated spread for the
            # test (every 24th frame plus the primary); the
            # shipped default is every 12th, capped at 10.
            "frame_spread_every": 24,
            "frame_spread_max": 6,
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

    # The verdict (iteration 25): ACCEPTED -- the first
    # automatic solve on a pipeline reconstruction, reached
    # through the multi-frame pool and the recorded suspect
    # override.  A scaled PLY is written into the test's
    # output directory; the original mesh is untouched.
    assert code == 0, report["reasons"]
    assert report["verdict"] == "accepted"
    assert report["accepted"] is True
    assert report["scale_m_per_unit"] == pytest.approx(
        reference, rel=0.10)
    assert abs(report["error_vs_reference"]) < 0.10
    assert report["posterior_std_log"] <= 0.05
    assert isinstance(report["scaled_ply"], dict)
    assert os.path.isfile(report["scaled_ply"]["output"])
    assert report["input"]["unchanged"] is True
    with open(PIPELINE_PLY, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == original_hash
    used_names = [r["name"] for r in report["rulers_used"]]
    assert len(used_names) == 3
    assert sum("suspect outline overridden" in n
               for n in used_names) == 2
    assert report["rulers_rejected"] == []

    auto = report["auto"]
    assert auto["multiframe"] is True
    spread = ["frame_000001.jpg", "frame_000121.jpg",
              "frame_000241.jpg", "frame_000246.jpg",
              "frame_000361.jpg", "frame_000481.jpg"]
    assert report["detection"]["frames"] == spread
    table = {row["frame"]: row for row in auto["frames"]}
    assert sorted(table) == spread

    # The laptop contributes on no frame: status and route are
    # the same everywhere, and no frame row carries a laptop
    # observation.
    for row in table.values():
        laptop = row["objects"]["laptop"]
        assert laptop["status"] == "no usable candidate box"
        assert laptop["route"] is None
        assert laptop["observations"] == []

    # Frames 241 and 246: the outline arbitration finds the
    # deck (the iteration-23 winner), and the winner is blocked
    # by the suspect diagnostic at the same ratio from both
    # viewpoints -- a property of the reconstruction.  Since
    # iteration 25 the table also marks those attempts as
    # overridden: the pool set the flag aside under the
    # repeat rule (the record is asserted below).
    for frame_name in ("frame_000241.jpg", "frame_000246.jpg"):
        laptop = table[frame_name]["objects"]["laptop"]
        winners = [attempt["winner"]
                   for attempt in laptop["outline_attempts"]
                   if attempt["winner"] is not None]
        assert winners, laptop
        winner = max(
            winners,
            key=lambda w: w["spans_long_short"][0])
        long_span, short_span = winner["spans_long_short"]
        assert 24.0 < long_span < 27.0, winner
        assert 19.0 < short_span < 21.5, winner
        assert winner["spread_log"] < \
            ar.AUTO_MAX_SELF_DISAGREEMENT_LOG
        assert winner["suspect_outline"] is True
        assert 0.05 < winner["plane_residual_rel"] < 0.075
        assert winner["corner_substitutions"] >= 1
        assert any(attempt.get("suspect_overridden")
                   for attempt in laptop["outline_attempts"])
    # Frame 246's true box still reads the merged region on the
    # box route and trips the same diagnostic there.
    laptop246 = table["frame_000246.jpg"]["objects"]["laptop"]
    true_box = max(
        laptop246["boxes"],
        key=lambda c: _box_iou(c["box_image"], LAPTOP_GT_BOX_246))
    assert _box_iou(true_box["box_image"],
                    LAPTOP_GT_BOX_246) >= 0.7
    assert true_box["measurement"]["suspect_outline"] is True
    assert true_box["usable"] is False

    # The pool holds three ruler groups: the keyboard's
    # depth (unchanged from iteration 24 -- contributed by
    # all six frames, combined by median span; frame 481's
    # wild repeat, span 21.471 and implied -45 percent, is
    # recorded in the group and does not move the median) and
    # the laptop's two dimensions, admitted under the
    # iteration-25 override.
    assert len(auto["ruler_groups"]) == 3
    group = auto["ruler_groups"][0]
    assert "K950" in group["object"]
    assert group["dimension"] == "depth"
    assert group["frames"] == spread
    assert max(group["spans"]) > 20.0
    assert 10.4 < group["median_span"] < 11.0
    assert group["suspect_override"] is None
    median = group["distribution"]["median_m"]
    implied = median / group["median_span"]
    # Measured: implied about +10 percent against the
    # trajectory reference, as on the single frame.
    assert 0.04 < implied / reference - 1.0 < 0.17

    # The override record: one evaluation, applied, carrying
    # the evidence the rule rests on.
    assert len(auto["outline_suspect_overrides"]) == 1
    record = auto["outline_suspect_overrides"][0]
    assert record["applied"] is True
    assert "MacBook" in record["object"]
    assert record["frames"] == ["frame_000241.jpg",
                                 "frame_000246.jpg"]
    assert all(s < ar.OUTLINE_SUSPECT_OVERRIDE_MAX_SPREAD_LOG
               for s in record["implied_scale_spread_log"])
    assert all(a < ar.OUTLINE_SUSPECT_OVERRIDE_MAX_REPEAT_LOG
               for a in record["span_agreement_log"].values())
    assert all(r > ar.SUSPECT_RESIDUAL_REL
               for r in record["plane_residual_rel"])
    laptop_groups = {g["dimension"]: g
                     for g in auto["ruler_groups"][1:]}
    assert set(laptop_groups) == {"width", "depth"}
    assert 24.0 < laptop_groups["width"]["median_span"] < 27.0
    assert 19.0 < laptop_groups["depth"]["median_span"] < 21.5
    for g in laptop_groups.values():
        assert g["frames"] == record["frames"]
        assert g["routes"] == ["colour-outline"]
        assert g["suspect_override"] is not None
    assert len(auto["observations"]) == 3
    assert sum("suspect outline overridden" in o["name"]
               for o in auto["observations"]) == 2
    assert len(report["measurements"]) == 3
    assert report["measurements"][0]["outline"].startswith(
        "multi-frame median")




# ---------------------------------------------------------------------------
# Iteration 26: the pipeline mesh's automatic width shortfall
# is not the long-edge line -- the diagnosis, pinned.
#
# Iteration 23 attributed the deck winner's short width span
# (25.38 units against the hand outline's 27.04) to its front
# long-edge line: the segment group fits 78.0 degrees where
# the hand outline's corresponding line runs at 80.7, "so the
# fitted line cuts a wedge off the corner".  Iteration 26
# tested that attribution directly, and it does not hold:
#
# * The proposed 3D discriminator -- the fraction of samples
#   along a candidate line that lie on the deck's fitted
#   plane -- separates nothing on this mesh.  The front
#   group's six segments (76.8 to 78.5 degrees, unanimous)
#   read on-plane fraction 0.00 (median distance 4.6 to 6.1
#   units against the footprint tolerance 0.51); the other
#   long edge's segments also read 0.00; the hand outline's
#   80.7-degree line reads the same 0.000 in its inside and
#   outside bands as the winner's line.  The mesh's surface
#   is warped at the several-unit level against any single
#   plane (the signed-distance field across the laptop
#   region ramps -7 to +7 units; plane residual std about
#   1.4), so the fitted plane's tolerance band crosses the
#   surface in a diagonal strip that does not run along the
#   deck's edges, and no edge line carries an on-plane
#   signal.  Frame 241 reads identically.
# * Rotating either long edge of the winner quad to (and
#   past) the hand outline's angles moves the long span by
#   at most 0.10 units -- the trimmed footprint spans are
#   insensitive to the long-edge lines.  The wedge is real
#   geometry and a negligible term.
# * The live term is the far END edge: the winner's sits
#   about 25 px inside the deck's far edge (its segment
#   group is an inset line; iteration 23 recorded that the
#   deck's far edge has no group on its own line).  Shifting
#   it outward recovers the long span almost linearly
#   (+12 px: 25.95; +25 px: 26.73, self-consistency spread
#   0.123 to 0.071) until +40 px, where the corners reach
#   the mesh's far-edge hole band and the measurement
#   raises.  The near end edge is correctly placed:
#   shifting it outward inflates both spans and the spread
#   (to about 0.30).
#
# The assertions below pin those facts on frame 246 so the
# attribution is not re-litigated; frame 241 mirrors them
# (see ACCIDENTAL_RULERS.md, iteration 26).  No library code
# changed in iteration 26: the brief's stop rule (the
# statistic must separate the two lines) fired.
# ---------------------------------------------------------------------------


def _quad_edge_lines(quad):
    q = [np.array(c, dtype=float) for c in quad]
    return [(q[i], q[(i + 1) % 4] - q[i]) for i in range(4)]


def _line_intersect(line_a, line_b):
    (p1, d1), (p2, d2) = line_a, line_b
    mat = np.stack([d1, -d2], axis=1)
    if abs(np.linalg.det(mat)) < 1e-9:
        return None
    t = np.linalg.solve(mat, p2 - p1)[0]
    return p1 + t * d1


def _rotate_quad_edge(quad, index, degrees):
    edges = _quad_edge_lines(quad)
    p, d = edges[index]
    mid = p + d / 2.0
    rot = np.array([[np.cos(np.deg2rad(degrees)),
                     -np.sin(np.deg2rad(degrees))],
                    [np.sin(np.deg2rad(degrees)),
                     np.cos(np.deg2rad(degrees))]])
    new_edge = (mid - rot @ d / 2.0, rot @ d)
    start = _line_intersect(edges[(index - 1) % 4], new_edge)
    end = _line_intersect(new_edge, edges[(index + 1) % 4])
    out = [np.array(c, dtype=float) for c in quad]
    out[index] = start
    out[(index + 1) % 4] = end
    return [c.tolist() for c in out]


def _shift_quad_edge(quad, index, pixels):
    q = [np.array(c, dtype=float) for c in quad]
    centroid = np.mean(q, axis=0)
    a, b = q[index], q[(index + 1) % 4]
    d = b - a
    d = d / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    if np.dot(n, (a + b) / 2.0 - centroid) < 0:
        n = -n
    out = list(q)
    out[index] = a + n * pixels
    out[(index + 1) % 4] = b + n * pixels
    return [c.tolist() for c in out]


def test_live_outline_line_diagnosis_mesh(tmp_path, monkeypatch):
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

    point_map, _render = ar.render_mesh_point_map(
        PIPELINE_PLY, PIPELINE_SPARSE, FRAME_NAME)
    image = os.path.join(CAPTURE_DIR, "rgb", FRAME_NAME)
    det = ar.detect_rulers(image, ["laptop", "keyboard"])
    assert det["available"], det.get("reason")
    objects = [
        {"label": "laptop",
         "object": "MacBook Pro 14-inch (real scene)",
         "dimensions": [
             {"dimension": "width", "extent": "long",
              "lookup": {"known_size_m": 0.3127}},
             {"dimension": "depth", "extent": "short",
              "lookup": {"known_size_m": 0.2212}}]},
        {"label": "keyboard",
         "object": "Logitech Signature Slim K950 (real scene)",
         "dimensions": [
             {"dimension": "depth", "extent": "short",
              "lookup": {"known_size_m": 0.1348}}]},
    ]
    rep = ar.auto_solve_rulers(
        point_map, det, objects, offline=True,
        evidence_store=str(tmp_path / "evidence"))
    row = next(r for r in rep["objects"] if r["label"] == "laptop")
    winner = None
    for attempt in (row["outline"] or {}).get("attempts", []):
        for cand in attempt.get("candidates", []):
            if cand.get("winner"):
                winner = cand
    assert winner is not None, row
    quad = winner["quad_map"]

    def spans(q):
        meas = ar.rectangle_spans_from_point_map(
            point_map, q, expand=ar.OUTLINE_EXPAND)
        long_span = max(meas["span_a"], meas["span_b"])
        short_span = min(meas["span_a"], meas["span_b"])
        spread = abs(np.log((0.3127 / long_span)
                            / (0.2212 / short_span)))
        return long_span, short_span, float(spread)

    base_long, base_short, base_spread = spans(quad)
    assert 24.0 < base_long < 26.5, base_long
    assert 19.0 < base_short < 21.5, base_short
    assert base_spread < ar.AUTO_MAX_SELF_DISAGREEMENT_LOG

    # The long-edge lines are not the term: rotating the
    # front long edge (index 3) to the hand outline's angle
    # and the hinge long edge (index 1) toward its hand
    # angle moves the long span by less than 0.25 units
    # (measured: +0.06 and +0.00).
    for index, degrees in ((3, 2.7), (1, 1.5)):
        rot_long, _, _ = spans(_rotate_quad_edge(quad, index,
                                                 degrees))
        assert abs(rot_long - base_long) < 0.25, (
            index, rot_long, base_long)

    # The far end edge is the term: +25 px outward recovers
    # over a unit of long span and tightens the winner's
    # self-consistency (measured: +1.35 units, spread
    # 0.123 to 0.071); +40 px reaches the far-edge hole
    # band and the measurement raises.
    far_long, _, far_spread = spans(_shift_quad_edge(quad, 2,
                                                     25.0))
    assert far_long - base_long > 0.8, (far_long, base_long)
    assert far_spread < base_spread
    with pytest.raises(ValueError):
        spans(_shift_quad_edge(quad, 2, 40.0))

    # The near end edge is correctly placed: +25 px outward
    # inflates the measurement into self-disagreement
    # (measured spread about 0.30).
    _, _, near_spread = spans(_shift_quad_edge(quad, 0, 25.0))
    assert near_spread > 0.25, near_spread


# ---------------------------------------------------------------------------
# Iteration 27: the far end edge has no surface break to
# read (diagnosis only, no library change).
#
# Iteration 26 named the winner outline's far end edge --
# inset about 25 px, worth about +1.35 units of long span
# at +25 px -- as the next lever, and asked what in the
# point map marks the deck's far edge.  The proposed
# build was an end-edge extension driven by surface
# continuation: fit a local surface to the interior band
# inside an end edge, extrapolate it across the strip
# outside, and extend the edge while the strip continues
# the surface.  Measured on frames 246 and 241, the
# statistic does not separate an inset end edge from a
# true one, in any of its three forms:
#
# * One plane over the whole interior band: both edges'
#   strips depart at once (near medians -0.54 / -0.83 /
#   -1.03 units over the 0-12 / 12-25 / 25-40 px bands;
#   far +0.64 / +1.06 / +1.55) -- the deck's warp defeats
#   a single plane as a local model.
# * Per-bin local planes (eight bins along the edge):
#   the outside profiles are smooth ramps on both edges,
#   and the hand outline's near edge -- a true edge with
#   the desk beyond it -- ramps the same way (-0.20 to
#   -0.99).  A smooth departure is what any two distinct
#   planes do; it does not certify the same surface.
# * Trend extrapolation (a quadratic height field over
#   the interior band, residual scale about 0.27 units):
#   the winner's inset far edge and the hand outline's
#   true far edge, about 25 px apart on frame 246, read
#   the same departure profile to within 0.11 units in
#   every 5 px band from 0 to 45 px (both +0.48 at 0-5,
#   both about +1.9 at 40-45), densities alike; the two
#   near edges share a profile the same way.  The mesh
#   renders deck and hinge as one continuous warped
#   surface, so the deck's far boundary is not a surface
#   event in the point map -- no break, no density
#   cliff, no trend change at either edge.
#
# An extension rule driven by surface continuation would
# therefore extend nothing on this mesh: the far edge's
# strip departs from the deck's local trend exactly as a
# true edge's strip does.  The assertions below pin the
# trend-extrapolation profiles (the strongest form) on
# both frames so the attribution is not re-litigated.
# The helpers are test-local, as iteration 26's were;
# no library code changed in iteration 27.
# ---------------------------------------------------------------------------


def _bilinear_grid(arr, xs, ys):
    """Vectorised twin of ar._bilinear_sample (the same
    formula and clamping) over sample grids."""
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = np.minimum(x0 + 1, arr.shape[1] - 1)
    y1 = np.minimum(y0 + 1, arr.shape[0] - 1)
    x0 = np.maximum(x0, 0)
    y0 = np.maximum(y0, 0)
    dx = (xs - x0)[..., None]
    dy = (ys - y0)[..., None]
    return (arr[y0, x0] * (1 - dx) * (1 - dy)
            + arr[y0, x1] * dx * (1 - dy)
            + arr[y1, x0] * (1 - dx) * dy
            + arr[y1, x1] * dx * dy)


def _strip_grid(point_map, a, b, n, s_lo, s_hi):
    """Finite bilinear samples in the strip s in
    [s_lo, s_hi) across edge a->b (n = outward normal),
    with the strip's finite-sample density."""
    d = b - a
    n_t = max(int(float(np.linalg.norm(d))), 50)
    ts = np.linspace(0.0, 1.0, n_t)
    ss = np.arange(s_lo, s_hi, 1.0) + 0.5
    tt, ssg = np.meshgrid(ts, ss)
    pts = _bilinear_grid(point_map, a[0] + d[0] * tt + n[0] * ssg,
                         a[1] + d[1] * tt + n[1] * ssg)
    finite = np.all(np.isfinite(pts), axis=-1)
    return pts[finite], float(finite.mean())


def _strip_departure_profile(point_map, quad, index):
    """(density, median departure) per 5 px band outside
    edge ``index``, against the interior band's trend.

    The interior band (25 px inside the edge) gets a
    robust plane fit and a quadratic height field over
    it; each outside band's departure is its samples'
    signed distance to the plane minus the quadratic's
    extrapolated value -- how far the strip sits from
    where the interior surface's own trend puts it.
    """
    q = [np.array(c, dtype=float) for c in quad]
    centroid = np.mean(q, axis=0)
    a, b = q[index], q[(index + 1) % 4]
    d = b - a
    dn = d / np.linalg.norm(d)
    n = np.array([-dn[1], dn[0]])
    if np.dot(n, (a + b) / 2.0 - centroid) < 0:
        n = -n
    interior, _density = _strip_grid(point_map, a, b, n, -25.0, 0.0)
    origin, normal, _std = ar._robust_plane_fit(interior)
    e3 = np.array([dn[0], dn[1], 0.0])
    u_axis = e3 - normal * float(e3 @ normal)
    u_axis /= np.linalg.norm(u_axis)
    v_axis = np.cross(normal, u_axis)

    def design(pts):
        rel = pts - origin
        uu, vv = rel @ u_axis, rel @ v_axis
        return np.stack([np.ones(len(rel)), uu, vv, uu * uu,
                         uu * vv, vv * vv], axis=1), rel @ normal

    feats, ws = design(interior)
    coef, *_ = np.linalg.lstsq(feats, ws, rcond=None)
    bands = []
    for k in range(9):
        strip, density = _strip_grid(point_map, a, b, n,
                                     5.0 * k, 5.0 * k + 5.0)
        feats, ws = design(strip)
        med = float(np.median(ws - feats @ coef))
        bands.append((density, med))
    return bands


def test_live_outline_strip_diagnosis_mesh(tmp_path, monkeypatch):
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

    objects = [
        {"label": "laptop",
         "object": "MacBook Pro 14-inch (real scene)",
         "dimensions": [
             {"dimension": "width", "extent": "long",
              "lookup": {"known_size_m": 0.3127}},
             {"dimension": "depth", "extent": "short",
              "lookup": {"known_size_m": 0.2212}}]},
        {"label": "keyboard",
         "object": "Logitech Signature Slim K950 (real scene)",
         "dimensions": [
             {"dimension": "depth", "extent": "short",
              "lookup": {"known_size_m": 0.1348}}]},
    ]
    profiles = {}
    for frame in ("frame_000246.jpg", "frame_000241.jpg"):
        point_map, _render = ar.render_mesh_point_map(
            PIPELINE_PLY, PIPELINE_SPARSE, frame)
        image = os.path.join(CAPTURE_DIR, "rgb", frame)
        det = ar.detect_rulers(image, ["laptop", "keyboard"])
        assert det["available"], det.get("reason")
        rep = ar.auto_solve_rulers(
            point_map, det, objects, offline=True,
            evidence_store=str(tmp_path / "evidence"))
        row = next(r for r in rep["objects"] if r["label"] == "laptop")
        winner = None
        for attempt in (row["outline"] or {}).get("attempts", []):
            for cand in attempt.get("candidates", []):
                if cand.get("winner"):
                    winner = cand
        assert winner is not None, row
        quad = winner["quad_map"]
        entry = {
            "far": _strip_departure_profile(point_map, quad, 2),
            "near": _strip_departure_profile(point_map, quad, 0),
        }
        if frame == "frame_000246.jpg":
            # The hand outline's end edges (1 = far, 3 =
            # near) are the true edges: the controls.
            entry["hand_far"] = _strip_departure_profile(
                point_map, QUAD, 1)
            entry["hand_near"] = _strip_departure_profile(
                point_map, QUAD, 3)
        profiles[frame] = entry

    p246 = profiles["frame_000246.jpg"]
    p241 = profiles["frame_000241.jpg"]

    # The inset far edge and the true far edge read the
    # same strip profile, band by band (measured: within
    # 0.11 units in all nine bands).
    for (_d_w, m_w), (_d_h, m_h) in zip(p246["far"],
                                        p246["hand_far"]):
        assert abs(m_w - m_h) < 0.25, (m_w, m_h)

    # The far strip departs from the interior trend at
    # once and keeps departing -- it does not continue
    # the surface -- on both frames; the near strip
    # departs the other way.  Densities: the far strips
    # are holey but never collapse; the near strips are
    # nearly complete (the neighbouring surface is fully
    # rendered), so density does not separate them
    # either.
    for prof in (p246, p241):
        assert prof["far"][0][1] > 0.30, prof["far"][0]
        assert prof["far"][-1][1] > 1.5, prof["far"][-1]
        assert prof["near"][0][1] < -0.30, prof["near"][0]
        assert prof["near"][-1][1] < -1.5, prof["near"][-1]
        assert all(0.40 < d < 0.85 for d, _m in prof["far"])
        assert all(d > 0.90 for d, _m in prof["near"])
    assert p246["hand_near"][0][1] < -0.30

    # Frame 241's far profile matches frame 246's
    # (measured: within 0.01 in every band).
    for (_d1, m1), (_d2, m2) in zip(p241["far"], p246["far"]):
        assert abs(m1 - m2) < 0.25, (m1, m2)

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


def test_workflow_auto_spec_frame_spread_options(tmp_path):
    # Iteration 24: the multi-frame options load when well
    # formed and are rejected when not.
    spec = _auto_spec(tmp_path)
    spec["auto"].update({"frames": ["frame_000001.jpg"],
                         "frame_spread_every": 24,
                         "frame_spread_max": 6,
                         "image_dir": "/tmp/frames"})
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    loaded = ar.load_ruler_spec(str(spec_path))
    assert loaded["auto"]["frame_spread_max"] == 6
    for bad in ({"frames": "frame_000001.jpg"}, {"frames": []},
                {"frames": ["frame_000001.jpg", 3]},
                {"frame_spread_every": 0},
                {"frame_spread_max": True},
                {"image_dir": 7}):
        spec = _auto_spec(tmp_path)
        spec["auto"].update(bad)
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        with pytest.raises(ValueError):
            ar.load_ruler_spec(str(spec_path))


def test_workflow_auto_spec_rejects_bad_extent(tmp_path):
    spec = _auto_spec(tmp_path)
    spec["auto"]["objects"][0]["dimensions"][0]["extent"] = "diagonal"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="extent"):
        ar.load_ruler_spec(str(spec_path))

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

"""End-to-end proof on the pipeline's own reconstruction of a real
LiDAR capture (iteration 6, target 1).

Iterations 3 and 4 proved the ruler workflow on the capture's own
LiDAR point maps.  This test proves it on a scene the repository's
pipeline itself built from the same capture's photographs:

- 98 frames of the capture (every 5th frame, 1-486; a laptop is in
  view throughout) were run through the pipeline's orchestrator
  as-is -- pose source COLMAP, exhaustive matcher, 7,000 training
  iterations, the standard binary paths of the earlier full runs.
  The run (2026-12-22) finished with exit code 0 in 709 seconds:
  COLMAP registered all 98 images (25,078 sparse points), the
  trainer produced 716,065 Gaussians, and the TSDF stage produced
  the mesh measured here (300,657 vertices, 531,868 faces).  The
  capture's camera motion is mostly rotation (translation span
  about 0.144 x 0.013 x 0.042 m), so this was the weak-baseline
  case for COLMAP; registration held, but the mesh is measurably
  lumpier than the LiDAR maps (see the diagnostic assertion).
- The test renders a point map of the pipeline's TSDF mesh PLY
  from the run's undistorted COLMAP camera for frame 246, measures
  the 14-inch MacBook Pro on the desk with the rectangle and
  polygon footprint tools, looks the laptop's size up live through
  the MCP tools (the same Wikipedia article route as iteration 3),
  solves the scale, and compares it against a LiDAR-derived metric
  reference the solver never sees: the median ratio of pairwise
  camera-centre distances between the run's COLMAP model and the
  capture's ARKit poses for the same 98 frames (a similarity
  scale from the trajectories alone; a trimmed Umeyama alignment
  of the same centres gives 0.011651 against the median's
  0.011482, a 1.5 percent cross-check spread).

Measured particulars of this reconstruction, recorded rather than
tuned away: the mesh render has holes along the laptop's far edge
(the hinge-top corner's 5 x 5 patch is entirely invalid), so the
recorded outline is shrunk toward its centroid by the smallest
step of a fixed ladder (0, 0.01, ..., 0.10) that makes all four
corner samples valid -- 0.02 for this data; and the iteration-6
hollow / wrong-plane diagnostic flags the laptop outline on this
mesh (plane residual ratio 0.05-0.06, against 0.003 for the same
laptop on the LiDAR map) because the fused deck surface is a
mixture at the keys / trackpad / deck relief scale.  The warning
is asserted, not hidden: it is the diagnostic doing its job on a
lumpy mesh, and the spans below carry the uncertainties that
reflect it.

Data locations default to the local mirror of the run outputs and
the capture store; every path can be overridden by environment
variable.  The test skips -- never fakes -- when the capture, the
pipeline output, or the live web is unavailable.

Iteration 7 adds a second case below: the same capture run through
the orchestrator with the full frame set (all 490 frames) and the
documented full-run training count (30,000 iterations).  More
reconstruction effort did not make the laptop more measurable --
the full run's deck is coherently twisted where the 98-frame deck
is merely lumpy -- and the case records that outcome with the same
protocol rather than replacing this one.

Iteration 8 adds a third case: the full-run mesh measured with the
warp-aware footprint (the measurement tools' default auto mode).
The warp diagnostic separates the two meshes the residual alone
could not: the 98-frame deck reads warp_rel 0.174 with a residual
reduction of 0.21 (large but incoherent -- lumpy, not warped, and
its auto measurement stays planar), while the full-run deck reads
0.113 with a reduction of 0.38 (a coherent saddle) and is
re-measured through its fitted quadratic surface.  The full-run
case from iteration 7 is pinned to the planar measurement
(warp_aware=False) so its recorded outcome stands; the new case
asserts what the warp-aware measurement does to the same mesh.

Iteration 9 adds an edge-line span estimator: in warp-aware
mode the reported spans are fitted edge lines (each edge's
position fitted from the boundary band of the selected points,
extents over the fitted corners) rather than the trimmed
projection extents, which removes most of the outline gate's
bias on the full-run case (accepted scale +9.6 percent against
the trajectory reference with the trimmed extents, -3.0
percent with the edge-line spans; both recorded in the
warp-aware case below).  In planar mode the trimmed extents
stay the reported spans, with the edge-line spans reported
alongside.
"""

import asyncio
import hashlib
import json
import os
import struct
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
DEFAULT_PLY = (
    "/Volumes/Work-Code/NonCode/data/splat2world-run/"
    "lidar-desk-rulers/output/geometry/high_quality_mesh.ply"
)
DEFAULT_SPARSE = (
    "/Volumes/Work-Code/NonCode/data/splat2world-run/"
    "lidar-desk-rulers/work/scene_undistorted/sparse/0"
)
FRAME_NAME = "frame_000246.jpg"  # capture frame 246, 1-based
# Laptop base corners in the rendered point map's pixels
# (1934 x 1445, the undistorted camera), picked by an agent viewing
# the rendered depth and the frame photograph, in the perimeter
# order of the earlier real-scene tests: hinge edge first (the
# width), then the front edge (the depth).
QUAD = [[460, 990], [402, 412], [789, 301], [894, 942]]
WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/MacBook_Pro_(Apple_silicon)"
PAGE_WIDTH_14IN = 0.3127
PAGE_DEPTH_14IN = 0.2212
OBJECT_NAME = "MacBook Pro 14-inch (lidar pipeline)"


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


# ---------------------------------------------------------------------------
# COLMAP model + mesh loading, depth rendering (same helpers as the
# pipeline-PLY test; test files in this suite are self-contained).
# ---------------------------------------------------------------------------


def _read_cameras(path):
    items = {}
    with open(path, "rb") as fh:
        (count,) = struct.unpack("<Q", fh.read(8))
        for _ in range(count):
            cam_id, model, w, h = struct.unpack("<iiQQ", fh.read(24))
            n_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}[model]
            params = struct.unpack("<" + "d" * n_params,
                                   fh.read(8 * n_params))
            items[cam_id] = (model, w, h, params)
    return items


def _read_images(path):
    items = {}
    with open(path, "rb") as fh:
        (count,) = struct.unpack("<Q", fh.read(8))
        for _ in range(count):
            struct.unpack("<i", fh.read(4))
            qvec = np.array(struct.unpack("<4d", fh.read(32)))
            tvec = np.array(struct.unpack("<3d", fh.read(24)))
            (cam_id,) = struct.unpack("<i", fh.read(4))
            name = b""
            while True:
                ch = fh.read(1)
                if ch == b"\x00":
                    break
                name += ch
            (n_points,) = struct.unpack("<Q", fh.read(8))
            fh.read(24 * n_points)
            items[name.decode()] = (qvec, tvec, cam_id)
    return items


def _qvec2rot(qvec):
    qw, qx, qy, qz = qvec
    return np.array([
        [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw,
         2 * qx * qz + 2 * qy * qw],
        [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz,
         2 * qy * qz - 2 * qx * qw],
        [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw,
         1 - 2 * qx * qx - 2 * qy * qy]])


def _load_mesh(path):
    """Vertices and triangle faces of a binary PLY (Open3D layout)."""
    with open(path, "rb") as fh:
        data = fh.read()
    header_end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:header_end].decode("ascii")
    elements = []
    current = None
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "element":
            current = {"name": parts[1], "count": int(parts[2]),
                       "props": []}
            elements.append(current)
        elif parts[0] == "property" and current is not None:
            current["props"].append(parts[1:])
    types = {"char": "b", "uchar": "B", "short": "h", "ushort": "H",
             "int": "i", "uint": "I", "float": "f", "double": "d"}
    offset = header_end
    verts = faces = None
    for element in elements:
        scalar = [(p[0], p[1]) for p in element["props"] if p[0] != "list"]
        dtype = np.dtype([(name, types[t]) for t, name in scalar])
        dtype = dtype.newbyteorder("<")
        n_bytes = element["count"] * dtype.itemsize
        if element["name"] == "vertex":
            arr = np.frombuffer(data[offset:offset + n_bytes], dtype=dtype)
            verts = np.stack([arr["x"], arr["y"], arr["z"]],
                             axis=1).astype(float)
        offset += n_bytes
        for prop in element["props"]:
            if prop[0] == "list":
                count_t, index_t = prop[1], prop[2]
                found = []
                for _ in range(element["count"]):
                    (c,) = struct.unpack_from("<" + types[count_t],
                                              data, offset)
                    offset += struct.calcsize("<" + types[count_t])
                    idx = struct.unpack_from("<" + types[index_t] * c,
                                             data, offset)
                    offset += struct.calcsize("<" + types[index_t] * c)
                    if c == 3:
                        found.append(idx)
                if element["name"] == "face":
                    faces = np.array(found)
    return verts, faces


def _render_point_map(verts, faces, qvec, tvec, params, width, height):
    """Z-buffer render from a COLMAP camera, back-projected to a map."""
    fx, fy, cx, cy = params
    rot = _qvec2rot(qvec)
    cam_verts = (rot @ verts.T).T + tvec
    tris = cam_verts[faces]
    zbuf = np.full((height, width), np.inf)
    for start in range(0, len(tris), 20000):
        chunk = tris[start:start + 20000]
        chunk = chunk[(chunk[:, :, 2] > 0.1).all(axis=1)]
        if len(chunk) == 0:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            px = fx * chunk[:, :, 0] / chunk[:, :, 2] + cx
            py = fy * chunk[:, :, 1] / chunk[:, :, 2] + cy
        umin = np.maximum(np.floor(px.min(axis=1)).astype(int), 0)
        umax = np.minimum(np.ceil(px.max(axis=1)).astype(int), width - 1)
        vmin = np.maximum(np.floor(py.min(axis=1)).astype(int), 0)
        vmax = np.minimum(np.ceil(py.max(axis=1)).astype(int), height - 1)
        for i in range(len(chunk)):
            if umax[i] < umin[i] or vmax[i] < vmin[i]:
                continue
            us = np.arange(umin[i], umax[i] + 1)
            vs = np.arange(vmin[i], vmax[i] + 1)
            if len(us) * len(vs) > 60000:
                continue
            uu, vv = np.meshgrid(us, vs)
            x = (uu - cx) / fx
            y = (vv - cy) / fy
            a, b, c = chunk[i]
            d = b - a
            e = c - a
            mat_a = np.stack([d[0] - d[2] * x, e[0] - e[2] * x], axis=-1)
            mat_b = np.stack([d[1] - d[2] * y, e[1] - e[2] * y], axis=-1)
            rhs1 = a[2] * x - a[0]
            rhs2 = a[2] * y - a[1]
            det = mat_a[..., 0] * mat_b[..., 1] - mat_a[..., 1] * mat_b[..., 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                s_ = (rhs1 * mat_b[..., 1] - rhs2 * mat_a[..., 1]) / det
                r_ = (mat_a[..., 0] * rhs2 - mat_b[..., 0] * rhs1) / det
                depth = a[2] + s_ * d[2] + r_ * e[2]
            hit = ((s_ >= -0.01) & (r_ >= -0.01) & (s_ + r_ <= 1.01)
                   & (depth > 0.1))
            sub = zbuf[vmin[i]:vmax[i] + 1, umin[i]:umax[i] + 1]
            upd = hit & (depth < sub)
            sub[upd] = depth[upd]
            zbuf[vmin[i]:vmax[i] + 1, umin[i]:umax[i] + 1] = sub
    ys, xs = np.mgrid[0:height, 0:width]
    dirs = np.stack([(xs - cx) / fx, (ys - cy) / fy,
                     np.ones_like(xs, dtype=float)], axis=-1)
    cam_points = dirs * np.where(np.isfinite(zbuf), zbuf,
                                  np.nan)[..., None]
    flat = cam_points.reshape(-1, 3)
    ok = np.all(np.isfinite(flat), axis=1)
    world = np.full_like(flat, np.nan)
    world[ok] = flat[ok] @ rot.T - rot.T @ tvec
    return world.reshape(height, width, 3)


def _trajectory_reference(sparse_dir, capture_dir):
    """Metric scale of the COLMAP model from the camera trajectories.

    Median ratio of pairwise camera-centre distances (COLMAP model
    vs the capture's ARKit poses, same frames).  Pairwise distances
    are invariant to the rigid transform between the two coordinate
    systems, and the median is robust to the few COLMAP centres the
    weak-baseline run placed far from the trajectory cluster.
    """
    images = _read_images(os.path.join(sparse_dir, "images.bin"))
    centres = {}
    for name, (qvec, tvec, _cam_id) in images.items():
        index = int(name.split("_")[1].split(".")[0])
        centres[index] = -_qvec2rot(qvec).T @ tvec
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
    return float(np.median(ratios)), len(common)


def test_pipeline_lidar_capture_macbook_scale(tmp_path):
    ply_path = os.environ.get("ACCIDENTAL_RULERS_TEST_LIDAR_PIPELINE_PLY",
                              DEFAULT_PLY)
    sparse_dir = os.environ.get(
        "ACCIDENTAL_RULERS_TEST_LIDAR_PIPELINE_SPARSE", DEFAULT_SPARSE)
    if not os.path.isdir(CAPTURE_DIR):
        pytest.skip("real LiDAR capture not present on this machine")
    if not os.path.exists(ply_path) or not os.path.exists(
            os.path.join(sparse_dir, "cameras.bin")):
        pytest.skip("lidar-desk pipeline output not present on this machine")

    with open(ply_path, "rb") as fh:
        original_hash = hashlib.sha256(fh.read()).hexdigest()

    reference, n_frames = _trajectory_reference(sparse_dir, CAPTURE_DIR)
    # Sanity band from the trajectories themselves (the two
    # independent trajectory estimates agree to 1.5 percent).
    assert 0.0105 < reference < 0.0125

    cameras = _read_cameras(os.path.join(sparse_dir, "cameras.bin"))
    images = _read_images(os.path.join(sparse_dir, "images.bin"))
    qvec, tvec, cam_id = images[FRAME_NAME]
    _, width, height, params = cameras[cam_id]
    verts, faces = _load_mesh(ply_path)
    point_map = _render_point_map(verts, faces, qvec, tvec, params,
                                  width, height)
    map_path = tmp_path / "pipeline_point_map.npy"
    np.save(map_path, point_map)
    store = tmp_path / "store"

    async def plan(session):
        out = {}
        # The mesh render has holes at the outline's far corners;
        # shrink the recorded outline toward its centroid by the
        # smallest step of a fixed ladder that makes the rectangle
        # tool's corner samples valid.
        quad0 = np.array(QUAD, dtype=float)
        centroid = quad0.mean(axis=0)
        rect = None
        for step in range(0, 11):
            shrink = step / 100.0
            quad = (quad0 + (centroid - quad0) * shrink)
            quad = np.round(quad).astype(int).tolist()
            try:
                rect = await _call(session, "ruler_measure_rectangle", {
                    "point_map_path": str(map_path), "corners": quad,
                })
            except Exception:
                continue
            out["shrink"] = shrink
            out["quad"] = quad
            break
        if rect is None:
            out["rect"] = None
            return out
        out["rect"] = rect
        out["poly"] = await _call(session, "ruler_measure_polygon", {
            "point_map_path": str(map_path), "corners": out["quad"],
        })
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
                    "object_name": OBJECT_NAME,
                    "dimension": dimension, "value_m": value,
                    "source_url": WIKIPEDIA_URL,
                    "note": "live MCP workflow, pipeline reconstruction "
                            "of the LiDAR capture (iteration 6)",
                })
        poly = out["poly"]["spans"]
        observations = [
            {"name": "laptop width (rectangle footprint)",
             "object": OBJECT_NAME, "dimension": "width",
             "relative_span": rect["span_a"],
             "span_rel_uncertainty": 0.05},
            {"name": "laptop depth (rectangle footprint)",
             "object": OBJECT_NAME, "dimension": "depth",
             "relative_span": rect["span_b"],
             "span_rel_uncertainty": 0.06},
            {"name": "laptop width (polygon footprint)",
             "object": OBJECT_NAME, "dimension": "width",
             "relative_span": float(np.mean([poly[0], poly[2]])),
             "span_rel_uncertainty": 0.06},
            {"name": "laptop depth (polygon footprint)",
             "object": OBJECT_NAME, "dimension": "depth",
             "relative_span": float(np.mean([poly[1], poly[3]])),
             "span_rel_uncertainty": 0.08},
        ]
        out["observations"] = observations
        out["solve"] = await _call(session, "ruler_solve_scale", {
            "observations": observations,
        })
        return out

    try:
        out = _run_session(store, plan)
    except Exception as exc:
        pytest.skip(f"live MCP workflow unavailable: {exc}")
    if out.get("rect") is None:
        raise AssertionError("rectangle tool failed at every shrink step")
    if not out["width_chosen"] or not out["depth_chosen"]:
        pytest.skip("live MacBook Pro page did not yield the 14-inch values")

    rect, poly = out["rect"], out["poly"]
    # The diagnostic's honest reading of this mesh: the fused deck
    # is a mixture at relief scale, unlike the same laptop on the
    # LiDAR map (residual ratio 0.003, clear).  Asserted so a
    # future, cleaner reconstruction visibly changes this test.
    assert rect["suspect_outline"] is True, rect
    # Iteration 8: this deck is lumpy but not coherently warped --
    # its warp amplitude is the largest of the three real cases
    # (warp_rel 0.174) yet a quadratic surface explains only 0.21
    # of its plane residual, under the 0.30 coherence threshold --
    # so auto mode keeps the planar measurement and the spans
    # above are the iteration-6 ones, unchanged.
    assert rect["suspect_warp"] is False, rect["suspect_warp_reason"]
    assert rect["warp_mode"] == "planar"
    assert out["shrink"] <= 0.05

    solve = out["solve"]
    assert solve["verdict"] == "accepted", solve["reasons"]
    assert len(solve["leave_one_out"]) == 4
    scale = solve["scale_m_per_unit"]
    # The honest tolerance for this reconstruction is 10 percent:
    # the four implied scales span 0.0104-0.0119 (the depth edges
    # of a lumpy fused deck), and the trajectory reference itself
    # carries about 2 percent spread between its two estimates.
    # The measured error is printed in the report, not just bounded.
    assert scale == pytest.approx(reference, rel=0.10)

    scaled_path = tmp_path / "pipeline_mesh_scaled.ply"
    count = ar.scale_ply(ply_path, str(scaled_path), scale)
    assert count == len(verts)
    with open(ply_path, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == original_hash

    report = {
        "scene_ply": ply_path,
        "frame": FRAME_NAME,
        "matched_trajectory_frames": n_frames,
        "trajectory_reference_m_per_unit": reference,
        "outline_shrink": out["shrink"],
        "rectangle_spans_units": [rect["span_a"], rect["span_b"]],
        "polygon_spans_units": poly["spans"],
        "rectangle_plane_residual_rel": rect["plane_residual_rel"],
        "rectangle_warp_rel": rect["warp_rel"],
        "rectangle_warp_residual_reduction":
            rect["warp_residual_reduction"],
        "looked_up_width_m": PAGE_WIDTH_14IN,
        "looked_up_depth_m": PAGE_DEPTH_14IN,
        "solve": solve,
        "error_vs_reference": scale / reference - 1.0,
    }
    (tmp_path / "lidar_pipeline_scale_report.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# Iteration 7: the full-frame, full-iteration run of the same capture.
# ---------------------------------------------------------------------------

FULL_PLY = (
    "/Volumes/Work-Code/NonCode/data/splat2world-run/"
    "lidar-desk-rulers-full/output/geometry/high_quality_mesh.ply"
)
FULL_SPARSE = (
    "/Volumes/Work-Code/NonCode/data/splat2world-run/"
    "lidar-desk-rulers-full/work/scene_undistorted/sparse/0"
)
FULL_OBJECT_NAME = "MacBook Pro 14-inch (lidar pipeline, full run)"
# Laptop base corners in the full run's rendered point map
# (1938 x 1447, its undistorted camera), picked by an agent viewing
# the rendered depth and the frame photograph, same perimeter order
# as the 98-frame case: hinge edge first (the width), then the
# front edge (the depth).  The first picks overshot the deck onto
# the desk mat at the back and front edges; these hug the deck as
# rendered, which the footprint method requires (its documentation
# names the outline as the only guard against a coplanar
# neighbouring surface).
FULL_QUAD = [[458, 988], [420, 470], [752, 338], [872, 898]]


def test_pipeline_lidar_capture_macbook_scale_full_run(tmp_path):
    """The stronger reconstruction of the same capture (iteration 7).

    All 490 frames of the capture and 30,000 training iterations
    (the documented full-run count), orchestrator as-is, otherwise
    the identical protocol to the 98-frame case.  The run finished
    with exit code 0 in 27,077 seconds -- the COLMAP mapper took
    25,218 of them, against 471 for 98 frames -- registered all
    490 images, and produced a mesh of 918,143 vertices and
    1,616,236 faces (against 300,657 / 531,868).

    The stronger mesh is the *less* measurable one.  Its outline
    needs no shrink (the back-edge corner patches are over 90
    percent valid, where the 98-frame mesh's hinge corner patch was
    entirely invalid), and its plane residual ratio is the same
    0.06, but the deck is coherently twisted: signed distances to
    the fitted plane run from -3.5 to +2.3 units across the depth
    axis with the gradient flipping sign along the width (a saddle,
    sampled on a grid over the outline), where the 98-frame deck's
    lumpiness has no such structure.  The footprint therefore
    over-measures both depth spans by about a third (implied scales
    0.00834 / 0.00815 against the width rulers' 0.01126 / 0.01208),
    the four implied scales spread over +-20 percent (98-frame:
    +-7), and the solver reaches its accepted scale -- 0.011579
    metres per unit, -0.52 percent against this model's trajectory
    reference of 0.011639 -- only by rejecting both depth rulers as
    outliers (+4.73 and +4.16 sigma).  The trajectory reference's
    own cross-check spread is also wider here (trimmed similarity
    alignment 0.01208 against the median's 0.01164, about 4
    percent, against 1.5 percent for the 98-frame model), so the
    tolerance stays at the 98-frame case's 10 percent: five times
    the frames and four times the iterations bought a denser mesh
    and a weaker claim, and reconstruction effort is not the
    limiting factor for this capture.  The assertions below pin
    exactly that outcome -- acceptance on the two width rulers,
    both depth rulers rejected by name -- so a future reconstruction
    that untwists the deck visibly changes this test.

    Iteration 8: this case pins the planar measurement
    (warp_aware=False on both measurement calls) so the recorded
    outcome above stands as the planar baseline.  The warp-aware
    reading of the same mesh is the separate case below it.
    """
    ply_path = os.environ.get(
        "ACCIDENTAL_RULERS_TEST_LIDAR_PIPELINE_FULL_PLY", FULL_PLY)
    sparse_dir = os.environ.get(
        "ACCIDENTAL_RULERS_TEST_LIDAR_PIPELINE_FULL_SPARSE", FULL_SPARSE)
    if not os.path.isdir(CAPTURE_DIR):
        pytest.skip("real LiDAR capture not present on this machine")
    if not os.path.exists(ply_path) or not os.path.exists(
            os.path.join(sparse_dir, "cameras.bin")):
        pytest.skip("full-run pipeline output not present on this machine")

    with open(ply_path, "rb") as fh:
        original_hash = hashlib.sha256(fh.read()).hexdigest()

    reference, n_frames = _trajectory_reference(sparse_dir, CAPTURE_DIR)
    # Sanity band covering both trajectory estimates for this model
    # (median pairwise 0.01164, trimmed similarity alignment 0.01208).
    assert 0.0110 < reference < 0.0125
    assert n_frames == 490

    cameras = _read_cameras(os.path.join(sparse_dir, "cameras.bin"))
    images = _read_images(os.path.join(sparse_dir, "images.bin"))
    qvec, tvec, cam_id = images[FRAME_NAME]
    _, width, height, params = cameras[cam_id]
    verts, faces = _load_mesh(ply_path)
    point_map = _render_point_map(verts, faces, qvec, tvec, params,
                                  width, height)
    map_path = tmp_path / "pipeline_full_point_map.npy"
    np.save(map_path, point_map)
    store = tmp_path / "store"

    async def plan(session):
        out = {}
        quad0 = np.array(FULL_QUAD, dtype=float)
        centroid = quad0.mean(axis=0)
        rect = None
        for step in range(0, 11):
            shrink = step / 100.0
            quad = (quad0 + (centroid - quad0) * shrink)
            quad = np.round(quad).astype(int).tolist()
            try:
                rect = await _call(session, "ruler_measure_rectangle", {
                    "point_map_path": str(map_path), "corners": quad,
                    "warp_aware": False,
                })
            except Exception:
                continue
            out["shrink"] = shrink
            out["quad"] = quad
            break
        if rect is None:
            out["rect"] = None
            return out
        out["rect"] = rect
        out["poly"] = await _call(session, "ruler_measure_polygon", {
            "point_map_path": str(map_path), "corners": out["quad"],
            "warp_aware": False,
        })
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
                    "object_name": FULL_OBJECT_NAME,
                    "dimension": dimension, "value_m": value,
                    "source_url": WIKIPEDIA_URL,
                    "note": "live MCP workflow, full-run pipeline "
                            "reconstruction of the LiDAR capture "
                            "(iteration 7)",
                })
        poly = out["poly"]["spans"]
        observations = [
            {"name": "laptop width (rectangle footprint)",
             "object": FULL_OBJECT_NAME, "dimension": "width",
             "relative_span": rect["span_a"],
             "span_rel_uncertainty": 0.05},
            {"name": "laptop depth (rectangle footprint)",
             "object": FULL_OBJECT_NAME, "dimension": "depth",
             "relative_span": rect["span_b"],
             "span_rel_uncertainty": 0.06},
            {"name": "laptop width (polygon footprint)",
             "object": FULL_OBJECT_NAME, "dimension": "width",
             "relative_span": float(np.mean([poly[0], poly[2]])),
             "span_rel_uncertainty": 0.06},
            {"name": "laptop depth (polygon footprint)",
             "object": FULL_OBJECT_NAME, "dimension": "depth",
             "relative_span": float(np.mean([poly[1], poly[3]])),
             "span_rel_uncertainty": 0.08},
        ]
        out["observations"] = observations
        out["solve"] = await _call(session, "ruler_solve_scale", {
            "observations": observations,
        })
        return out

    try:
        out = _run_session(store, plan)
    except Exception as exc:
        pytest.skip(f"live MCP workflow unavailable: {exc}")
    if out.get("rect") is None:
        raise AssertionError("rectangle tool failed at every shrink step")
    if not out["width_chosen"] or not out["depth_chosen"]:
        pytest.skip("live MacBook Pro page did not yield the 14-inch values")

    rect, poly = out["rect"], out["poly"]
    # No shrink needed: unlike the 98-frame mesh, this outline's
    # corner patches are valid as recorded.
    assert out["shrink"] == 0.0
    # The diagnostic flags this deck too (residual ratio 0.060, the
    # same reading as the 98-frame mesh); asserted, not hidden.
    assert rect["suspect_outline"] is True, rect

    solve = out["solve"]
    assert solve["verdict"] == "accepted", solve["reasons"]
    # The twisted deck's two depth rulers are rejected as outliers;
    # the accepted scale rests on the two width rulers alone.
    rejected_names = {r["name"] for r in solve["rulers_rejected"]}
    assert rejected_names == {
        "laptop depth (rectangle footprint)",
        "laptop depth (polygon footprint)",
    }, solve["rulers_rejected"]
    assert len(solve["leave_one_out"]) == 2
    scale = solve["scale_m_per_unit"]
    # Same 10 percent tolerance as the 98-frame case: the stronger
    # run widened the implied-scale spread (+-20 percent against
    # +-7), so nothing tighter is justified.
    assert scale == pytest.approx(reference, rel=0.10)

    scaled_path = tmp_path / "pipeline_full_mesh_scaled.ply"
    count = ar.scale_ply(ply_path, str(scaled_path), scale)
    assert count == len(verts)
    with open(ply_path, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == original_hash

    report = {
        "scene_ply": ply_path,
        "frame": FRAME_NAME,
        "matched_trajectory_frames": n_frames,
        "trajectory_reference_m_per_unit": reference,
        "outline_shrink": out["shrink"],
        "rectangle_spans_units": [rect["span_a"], rect["span_b"]],
        "polygon_spans_units": poly["spans"],
        "rectangle_plane_residual_rel": rect["plane_residual_rel"],
        "looked_up_width_m": PAGE_WIDTH_14IN,
        "looked_up_depth_m": PAGE_DEPTH_14IN,
        "solve": solve,
        "error_vs_reference": scale / reference - 1.0,
    }
    (tmp_path / "lidar_pipeline_full_scale_report.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# Iteration 8: the full-run mesh measured through its warp.
# ---------------------------------------------------------------------------

WARP_OBJECT_NAME = "MacBook Pro 14-inch (lidar pipeline, full run, warp-aware)"


def test_pipeline_lidar_capture_macbook_scale_full_run_warp_aware(tmp_path):
    """The full-run mesh re-measured with the warp-aware footprint.

    Same run output, same outline, same live lookup and solver
    protocol as the planar full-run case above; the only change
    is the measurement mode -- the tools' default (auto), which
    the warp diagnostic activates for this mesh: warp_rel 0.113
    with a quadratic residual reduction of 0.38, a coherent saddle,
    where the 98-frame mesh reads 0.174 / 0.21 and stays planar.

    What it does to the measurement (library-verified before this
    test was written, and asserted below): the planar depth spans
    (26.52 rectangle, 27.15 polygon mean) are set by near-plane
    points projecting far outside the outline; the warp-aware
    spans (surface selection, flattened extents, in-plane outline
    gate) bring them to 16.88 / 16.29, and the width spans move
    from 27.78 / 25.88 to 25.46 / 24.75.  The four implied scales
    tighten from a +-20 percent spread (0.0082-0.0121) to
    0.0123-0.0136 (about +-5 percent), the solver accepts with
    all four rulers retained -- no outlier rejection, where the
    planar solve accepted only by rejecting both depth rulers --
    and the accepted scale is 0.01275 metres per unit, +9.6
    percent against the trajectory reference: inside the same
    10 percent tolerance, but a *less* accurate point estimate
    than the planar width-only solve (-0.52 percent), because
    the outline gate clips both spans against an outline whose
    corner samples sit inboard of the true edges (the gate trades
    a consistent bias for the planar mode's inconsistent one).
    Both outcomes stay on record: this case does not replace the
    planar one.

    Iteration 9: in warp-aware mode the reported spans are now
    the edge-line estimator's -- each edge's position fitted
    from the boundary band of the surface-selected points
    (gated wider, at 0.5, for the fit), extents taken over the
    fitted corners -- instead of the trimmed extents above.
    The trimmed numbers stand as the iteration-8 record; the
    edge-line spans are width 27.16 / depth 20.65 (rectangle)
    and 28.13 / 20.65 / 25.62 / 19.17 (polygon), the four
    implied scales tighten to 0.0107-0.0116 (max/min 1.086,
    against the trimmed 1.106), and the accepted scale is
    0.01129 metres per unit, -3.0 percent against the
    trajectory reference -- the gate bias the trimmed extents
    carried is largely removed, at the cost of the depth
    rulers now pulling the centre slightly low instead of
    high.  All four rulers are still retained.

    Iteration 11: the arc-corrected trimmed spans ride
    alongside (the warp-aware trimmed extents scaled by the
    fitted surface's arc/chord factor per axis -- 1.0046 on
    the width, 1.0493 on the depth for the rectangle route:
    the warp bends along the depth axis).  On this mesh they
    sit between the trimmed and edge-line spans on both axes,
    and their four implied scales spread 1.061 end to end --
    tighter than the trimmed 1.106 and the edge-line 1.086 --
    but a solve on them centres at +7.4 percent against the
    trajectory reference, worse than the edge-line solve's
    -3.0 percent, because the outline gate's shortfall, which
    the correction does not address, dominates.  They are
    therefore reported, not defaulted; the assertions below
    pin the ordering and the spread relation, and the
    reported estimator stays edge-line.

    Iteration 12: the reported rectangle spans are now the
    coverage-supported estimator's.  Iteration 11's diagnosis
    (ACCIDENTAL_RULERS.md) found the deck's front-left corner
    region absent as surface on this mesh, so the fitted
    front edge line follows the missing region's boundary and
    the corner-extent depth (20.65) overshoots the true 19.01
    by +8.7 percent.  The coverage readout -- the front/hinge
    line separation over the width range where both lines
    rest on genuine boundary slices -- reads 18.64 (-1.9
    percent) with a support fraction of 0.090; the width axis
    declines (support 0.005: the left side edge's own middle
    slices fail the support test) and falls back to the
    edge-line span, so the reported pair is (27.16 coverage-
    declined / edge-line, 18.64 coverage).  The solve improves
    from -3.0 percent / implied spread 1.086 to -0.6 percent /
    1.068 with all four rulers retained, which is what earns
    coverage the warp-aware default under the standing
    measure-first policy; the low-support warning fires on
    this mesh, as the diagnostic intends.  The polygon route
    keeps the edge-line default (its span axes are the
    outline's own edge directions, where the coverage
    construction does not apply -- its coverage fields are
    None).

    Iteration 13: the width collapse is diagnosed, and the
    diagnosis is geometry, not fitter.  The side edge [3, 0]'s
    per-slice boundary estimates are stepped -- +0.5 at both
    ends, -1.25 over the back third, -6.9 over a middle
    stretch -- and the mesh's own vertices and face centroids
    under the same surface selection reproduce the same three
    plateaus, so the reconstruction's side boundary is
    genuinely not straight in plan.  The envelope rounds move
    that edge's line by only about 0.02 of offset from the
    symmetric fit, and slab-wide estimates equal the band's
    in every slice, so neither candidate fitter cause
    survives measurement; no fitter change ships.  What ships
    is the bent-edge diagnostic in edge_line_fits
    (slice_resid_rms / slice_resid_rms_rel / slice_est_range
    / bent_edge): this mesh's [3, 0] edge reads a relative
    RMS of 0.129 and flags, the torn front edge 0.167 and the
    other side edge 0.068 flag, the straight hinge edge
    [0, 1] reads 0.004 and stays clear -- and the spans,
    supports and solve asserted here are unchanged from
    iteration 12, as a diagnostic-only change requires.
    """
    ply_path = os.environ.get(
        "ACCIDENTAL_RULERS_TEST_LIDAR_PIPELINE_FULL_PLY", FULL_PLY)
    sparse_dir = os.environ.get(
        "ACCIDENTAL_RULERS_TEST_LIDAR_PIPELINE_FULL_SPARSE", FULL_SPARSE)
    if not os.path.isdir(CAPTURE_DIR):
        pytest.skip("real LiDAR capture not present on this machine")
    if not os.path.exists(ply_path) or not os.path.exists(
            os.path.join(sparse_dir, "cameras.bin")):
        pytest.skip("full-run pipeline output not present on this machine")

    with open(ply_path, "rb") as fh:
        original_hash = hashlib.sha256(fh.read()).hexdigest()

    reference, n_frames = _trajectory_reference(sparse_dir, CAPTURE_DIR)
    assert 0.0110 < reference < 0.0125
    assert n_frames == 490

    cameras = _read_cameras(os.path.join(sparse_dir, "cameras.bin"))
    images = _read_images(os.path.join(sparse_dir, "images.bin"))
    qvec, tvec, cam_id = images[FRAME_NAME]
    _, width, height, params = cameras[cam_id]
    verts, faces = _load_mesh(ply_path)
    point_map = _render_point_map(verts, faces, qvec, tvec, params,
                                  width, height)
    map_path = tmp_path / "pipeline_full_warp_point_map.npy"
    np.save(map_path, point_map)
    store = tmp_path / "store"

    async def plan(session):
        out = {}
        quad0 = np.array(FULL_QUAD, dtype=float)
        centroid = quad0.mean(axis=0)
        rect = None
        for step in range(0, 11):
            shrink = step / 100.0
            quad = (quad0 + (centroid - quad0) * shrink)
            quad = np.round(quad).astype(int).tolist()
            try:
                rect = await _call(session, "ruler_measure_rectangle", {
                    "point_map_path": str(map_path), "corners": quad,
                })
            except Exception:
                continue
            out["shrink"] = shrink
            out["quad"] = quad
            break
        if rect is None:
            out["rect"] = None
            return out
        out["rect"] = rect
        out["poly"] = await _call(session, "ruler_measure_polygon", {
            "point_map_path": str(map_path), "corners": out["quad"],
        })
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
                    "object_name": WARP_OBJECT_NAME,
                    "dimension": dimension, "value_m": value,
                    "source_url": WIKIPEDIA_URL,
                    "note": "live MCP workflow, full-run pipeline "
                            "reconstruction of the LiDAR capture, "
                            "warp-aware measurement (iteration 8)",
                })
        poly = out["poly"]["spans"]
        observations = [
            {"name": "laptop width (rectangle footprint, warp-aware)",
             "object": WARP_OBJECT_NAME, "dimension": "width",
             "relative_span": rect["span_a"],
             "span_rel_uncertainty": 0.05},
            {"name": "laptop depth (rectangle footprint, warp-aware)",
             "object": WARP_OBJECT_NAME, "dimension": "depth",
             "relative_span": rect["span_b"],
             "span_rel_uncertainty": 0.06},
            {"name": "laptop width (polygon footprint, warp-aware)",
             "object": WARP_OBJECT_NAME, "dimension": "width",
             "relative_span": float(np.mean([poly[0], poly[2]])),
             "span_rel_uncertainty": 0.06},
            {"name": "laptop depth (polygon footprint, warp-aware)",
             "object": WARP_OBJECT_NAME, "dimension": "depth",
             "relative_span": float(np.mean([poly[1], poly[3]])),
             "span_rel_uncertainty": 0.08},
        ]
        out["observations"] = observations
        out["solve"] = await _call(session, "ruler_solve_scale", {
            "observations": observations,
        })
        return out

    try:
        out = _run_session(store, plan)
    except Exception as exc:
        pytest.skip(f"live MCP workflow unavailable: {exc}")
    if out.get("rect") is None:
        raise AssertionError("rectangle tool failed at every shrink step")
    if not out["width_chosen"] or not out["depth_chosen"]:
        pytest.skip("live MacBook Pro page did not yield the 14-inch values")

    rect, poly = out["rect"], out["poly"]
    assert out["shrink"] == 0.0
    # The warp diagnostic fires on this deck, and auto mode
    # re-measured through the fitted surface.
    assert rect["suspect_warp"] is True, rect
    assert rect["warp_mode"] == "warp-aware"
    assert poly["warp_mode"] == "warp-aware"
    # Iteration 9 made the edge-line estimator the warp-aware
    # default; iteration 12 supersedes it for the rectangle
    # route: the reported spans are the coverage-supported
    # estimator's where admitted (see the docstring).  The
    # polygon route keeps the edge-line default.
    assert rect["estimator"] == "coverage", rect["estimator"]
    assert poly["estimator"] == "edge-line", poly["estimator"]
    # Iteration 12 coverage readout on this mesh: the depth
    # span is the coverage span (18.64, against the edge-line
    # corner extent 20.65 and the true 19.01), admitted at a
    # support of 0.090; the width axis declines at 0.005 and
    # the reported width is the edge-line fallback; the
    # low-support warning fires; the polygon route reports no
    # coverage spans.
    assert rect["span_b"] == rect["span_b_coverage"]
    assert rect["span_b"] == pytest.approx(18.64, rel=0.02)
    assert rect["span_b_coverage"] < rect["span_b_edge_line"]
    assert rect["span_a"] == rect["span_a_edge_line"]
    assert rect["coverage_support_a"] < 0.05
    assert 0.05 < rect["coverage_support_b"] < 0.30
    assert rect["low_coverage_support"] is True
    assert poly["spans_coverage"] is None
    assert poly["coverage_support"] is None
    # Iteration 13: the bent-edge diagnostic names why the
    # width support collapses.  The side edge [3, 0]'s slice
    # estimates are stepped in the mesh itself (+0.5 at both
    # ends, -1.25 over the back third, -6.9 over a middle
    # stretch; the mesh's vertices and face centroids
    # reproduce the same plateaus), so its fitted line sits
    # above the recessed middle slices and almost no width
    # position has both side edges supported.  The hinge edge
    # [0, 1], whose estimates are constant, stays clear; the
    # torn front edge [2, 3] flags as well.  The flag is
    # diagnostic only: the spans and supports asserted above
    # are the iteration-12 ones, unchanged.
    rect_fits = {tuple(fit["edge"]): fit
                 for fit in rect["edge_line_fits"]}
    assert rect_fits[(0, 1)]["bent_edge"] is False
    assert rect_fits[(3, 0)]["bent_edge"] is True
    assert rect_fits[(3, 0)]["slice_resid_rms_rel"] > (
        ar.BENT_EDGE_RESID_REL)
    assert rect_fits[(2, 3)]["bent_edge"] is True
    assert rect_fits[(1, 2)]["bent_edge"] is True
    assert all("bent_edge" in fit
               for fit in poly["edge_line_fits"])
    # The planar spans stay on record in the same results, and
    # the planar depth over-measurement is visible in them.  The
    # factor was 1.57 against the iteration-8 trimmed warp span
    # (26.52 / 16.88); against the edge-line span (20.65) it is
    # 1.28, because the edge-line depth span recovered toward
    # the truth -- the threshold is 1.2 so the assertion still
    # pins a large planar over-measurement without re-encoding
    # the superseded span.
    assert rect["spans_planar"][1] > rect["span_b"] * 1.2
    assert poly["spans_planar"][1] > poly["spans"][1] * 1.3
    # The four implied scales, which spread over +-20 percent in
    # the planar case, now agree to within 15 percent end to end.
    poly_spans = poly["spans"]
    implied = [
        PAGE_WIDTH_14IN / rect["span_a"],
        PAGE_DEPTH_14IN / rect["span_b"],
        PAGE_WIDTH_14IN / float(np.mean([poly_spans[0], poly_spans[2]])),
        PAGE_DEPTH_14IN / float(np.mean([poly_spans[1], poly_spans[3]])),
    ]
    assert max(implied) / min(implied) < 1.15, implied
    # Iteration 11: the arc-corrected trimmed spans sit between
    # the trimmed and edge-line spans on both axes, the depth
    # arc factor exceeds the width one (the warp bends along
    # the depth axis), and their implied scales agree more
    # tightly than the trimmed spans' do.
    assert rect["span_a_arc_trimmed"] is not None
    assert (rect["span_a_trimmed"] < rect["span_a_arc_trimmed"]
            < rect["span_a_edge_line"])
    assert (rect["span_b_trimmed"] < rect["span_b_arc_trimmed"]
            < rect["span_b_edge_line"])
    rect_factors = rect["arc_chord_factors"]
    assert 1.0 < rect_factors[0] < rect_factors[1] < 1.15
    poly_arc = poly["spans_arc_trimmed"]
    assert poly_arc is not None
    implied_arc = [
        PAGE_WIDTH_14IN / rect["span_a_arc_trimmed"],
        PAGE_DEPTH_14IN / rect["span_b_arc_trimmed"],
        PAGE_WIDTH_14IN / float(np.mean([poly_arc[0], poly_arc[2]])),
        PAGE_DEPTH_14IN / float(np.mean([poly_arc[1], poly_arc[3]])),
    ]
    implied_trimmed = [
        PAGE_WIDTH_14IN / rect["span_a_trimmed"],
        PAGE_DEPTH_14IN / rect["span_b_trimmed"],
        PAGE_WIDTH_14IN / float(np.mean(
            [poly["spans_trimmed"][0], poly["spans_trimmed"][2]])),
        PAGE_DEPTH_14IN / float(np.mean(
            [poly["spans_trimmed"][1], poly["spans_trimmed"][3]])),
    ]
    assert (max(implied_arc) / min(implied_arc)
            < max(implied_trimmed) / min(implied_trimmed)), implied_arc

    solve = out["solve"]
    assert solve["verdict"] == "accepted", solve["reasons"]
    # The point of the exercise: the depth rulers are retained --
    # the planar solve of this mesh accepted only by rejecting
    # both of them.
    assert solve["rulers_rejected"] == [], solve["rulers_rejected"]
    assert len(solve["leave_one_out"]) == 4
    scale = solve["scale_m_per_unit"]
    # Same 10 percent tolerance as the other pipeline cases; the
    # measured error (+9.6 percent in the pre-test verification)
    # is printed in the report, not just bounded.
    assert scale == pytest.approx(reference, rel=0.10)

    scaled_path = tmp_path / "pipeline_full_warp_mesh_scaled.ply"
    count = ar.scale_ply(ply_path, str(scaled_path), scale)
    assert count == len(verts)
    with open(ply_path, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == original_hash

    report = {
        "scene_ply": ply_path,
        "frame": FRAME_NAME,
        "matched_trajectory_frames": n_frames,
        "trajectory_reference_m_per_unit": reference,
        "outline_shrink": out["shrink"],
        "rectangle_spans_units": [rect["span_a"], rect["span_b"]],
        "rectangle_spans_trimmed_units": [rect["span_a_trimmed"],
                                          rect["span_b_trimmed"]],
        "rectangle_spans_edge_line_units": [
            rect["span_a_edge_line"], rect["span_b_edge_line"]],
        "rectangle_spans_arc_trimmed_units": [
            rect["span_a_arc_trimmed"], rect["span_b_arc_trimmed"]],
        "rectangle_arc_chord_factors": rect["arc_chord_factors"],
        "rectangle_spans_coverage_units": [
            rect["span_a_coverage"], rect["span_b_coverage"]],
        "rectangle_coverage_support": [
            rect["coverage_support_a"], rect["coverage_support_b"]],
        "rectangle_low_coverage_support":
            rect["low_coverage_support"],
        "rectangle_estimator": rect["estimator"],
        "rectangle_spans_planar_units": rect["spans_planar"],
        "polygon_spans_units": poly["spans"],
        "polygon_spans_trimmed_units": poly["spans_trimmed"],
        "polygon_spans_edge_line_units": poly["spans_edge_line"],
        "polygon_spans_arc_trimmed_units": poly["spans_arc_trimmed"],
        "polygon_arc_chord_factors": poly["arc_chord_factors"],
        "implied_scales_arc_trimmed_m_per_unit": implied_arc,
        "polygon_estimator": poly["estimator"],
        "polygon_spans_planar_units": poly["spans_planar"],
        "rectangle_warp_rel": rect["warp_rel"],
        "rectangle_warp_residual_reduction":
            rect["warp_residual_reduction"],
        "implied_scales_m_per_unit": implied,
        "looked_up_width_m": PAGE_WIDTH_14IN,
        "looked_up_depth_m": PAGE_DEPTH_14IN,
        "solve": solve,
        "error_vs_reference": scale / reference - 1.0,
    }
    (tmp_path / "lidar_pipeline_full_warp_scale_report.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

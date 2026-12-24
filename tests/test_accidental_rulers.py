"""Tests for accidental_rulers (MAGE-style metric scale from web lookups).

Solver, parser, cache and measurement tests are self-contained.  The
live web tests at the bottom talk to the real web -- that is the point
of the module -- and skip (never silently pass) when the network or a
source is unreachable from the test machine.
"""

import json
import math
import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import accidental_rulers as ar


# ---------------------------------------------------------------------------
# Extraction parser
# ---------------------------------------------------------------------------


def _values(text, kind=None):
    out = []
    for m in ar.extract_dimensions(text, "fixture://local"):
        if kind is None or m.kind == kind:
            out.append(m.value_m)
    return out


def test_parser_units_normalise_to_metres():
    assert _values("The panel is 122 mm tall", "height") == [pytest.approx(0.122)]
    assert _values("Height: 12.2 cm", "height") == [pytest.approx(0.122)]
    assert _values("height of 4.83 inches", "height") == [
        pytest.approx(4.83 * 0.0254)
    ]
    assert _values("The door is 2.032 m high", "height") == [pytest.approx(2.032)]


def test_parser_feet_and_inches_and_fractions():
    assert _values("a standard door, 6 ft 8 in high", "height") == [
        pytest.approx(6 * 0.3048 + 8 * 0.0254)
    ]
    assert _values("width 31 1/2 in", "width") == [pytest.approx(31.5 * 0.0254)]
    assert _values("1,985 mm in height", "height") == [pytest.approx(1.985)]


def test_parser_pairs_and_triples():
    pair = ar.extract_dimensions("South Africa 813 x 2032 mm", "fixture://x")
    kinds = {m.kind: m.value_m for m in pair}
    assert kinds["width"] == pytest.approx(0.813)
    assert kinds["height"] == pytest.approx(2.032)
    triple = ar.extract_dimensions(
        "Dimensions 159.9 x 76.7 x 8.3 mm", "fixture://y"
    )
    kinds = {m.kind: m.value_m for m in triple}
    assert kinds["height"] == pytest.approx(0.1599)
    assert kinds["width"] == pytest.approx(0.0767)
    assert kinds["depth"] == pytest.approx(0.0083)


def test_parser_label_after_value_wins_when_nearer():
    # Real sentence shape from the English drink-can article: the lid
    # diameter's label FOLLOWS its value, and a "high" for the height
    # precedes it further back.  Nearest label wins, on either side.
    text = ("The standard can is 4.83 in or 12.3 cm high, 2.13 in or "
            "5.41 cm in diameter at the lid")
    heights = _values(text, "height")
    diameters = _values(text, "diameter")
    assert pytest.approx(0.0541) in diameters
    assert pytest.approx(0.0541) not in heights
    assert pytest.approx(0.123) in heights


def test_cluster_mentions_anchored_not_chained():
    # Chain grouping would drift 1.981 -> 2.10 into one group (each
    # step under 5 percent); anchored grouping must not: every value
    # in the returned cluster is within 5 percent of its smallest.
    mentions = [
        ar.DimensionMention(v, "height", "fixture://c", f"value {v} m high")
        for v in (1.981, 2.000, 2.032, 2.045, 2.100, 2.156)
    ]
    cluster = ar._cluster_mentions(mentions, "door height")
    values = [m.value_m for m in cluster]
    assert max(values) / min(values) <= 1.05
    assert 2.156 not in values


# ---------------------------------------------------------------------------
# Solver arithmetic (known sizes supplied directly; ground truth is exact)
# ---------------------------------------------------------------------------

TRUE_SCALE = 2.5  # metres per relative unit


def _obs(name, size_m, sigma=0.005, span_noise=0.0, outlier_factor=1.0):
    span = size_m / TRUE_SCALE * (1.0 + span_noise) * outlier_factor
    return ar.RulerObservation(
        name=name,
        dimension="height",
        relative_span=span,
        known_size_m=size_m,
        known_sigma_log=sigma,
        known_source="fixture://synthetic",
    )


def _three_clean():
    return [
        _obs("door", 2.032),
        _obs("can", 0.115),
        _obs("switch", 0.114),
    ]


def test_solver_recovers_known_scale_clean():
    result = ar.solve_scale(_three_clean())
    assert result.accepted
    assert result.scale_m_per_unit == pytest.approx(TRUE_SCALE, rel=0.01)


def test_solver_recovers_known_scale_noisy():
    obs = [
        _obs("door", 2.032, sigma=0.03, span_noise=0.02),
        _obs("can", 0.115, sigma=0.03, span_noise=-0.015),
        _obs("desk", 0.75, sigma=0.03, span_noise=0.01),
    ]
    result = ar.solve_scale(obs)
    assert result.accepted
    assert result.scale_m_per_unit == pytest.approx(TRUE_SCALE, rel=0.05)


def test_solver_rejects_gross_outlier_and_recovers():
    obs = _three_clean()
    obs.append(_obs("bogus", 0.50, sigma=0.005, outlier_factor=1.4))
    result = ar.solve_scale(obs)
    assert result.accepted
    assert result.scale_m_per_unit == pytest.approx(TRUE_SCALE, rel=0.01)
    rejected_names = [r["name"] for r in result.rejected_rulers]
    assert "bogus" in rejected_names


def test_solver_refuses_with_too_few_rulers():
    result = ar.solve_scale([_obs("door", 2.032)])
    assert not result.accepted
    assert result.scale_m_per_unit is None


def test_solver_leave_one_out_report():
    # Iteration 3, following the MAGE demo's audit surface: the solve
    # report carries, per ruler, the scale that would result if that
    # ruler were removed, so a ruler whose span disagrees with the
    # consensus can be spotted by the direction its removal moves
    # the scale.
    obs = [
        _obs("door", 2.032, sigma=0.02),
        _obs("can", 0.115, sigma=0.02),
        _obs("desk", 0.75, sigma=0.02, span_noise=0.05),
    ]
    result = ar.solve_scale(obs)
    assert result.accepted
    report = result.to_dict()
    assert len(report["leave_one_out"]) == 3
    by_name = {row["removed_ruler"]: row for row in report["leave_one_out"]}
    assert set(by_name) == {"door", "can", "desk"}
    for row in by_name.values():
        assert row["scale_without_m_per_unit"] > 0
        assert row["posterior_std_log_without"] > 0
    # The desk span is 5 percent too long, so the desk ruler votes
    # low and drags the combined scale below the truth.  Removing it
    # restores the true scale exactly (the other two rulers agree);
    # removing either agreeing ruler leaves the drag in place and
    # moves the scale further from the truth.  That asymmetry is
    # what the leave-one-out report exists to expose.
    assert by_name["desk"]["scale_without_m_per_unit"] == \
        pytest.approx(TRUE_SCALE, rel=0.001)
    assert by_name["desk"]["change_percent"] > 0
    assert by_name["door"]["change_percent"] < 0
    assert abs(by_name["door"]["scale_without_m_per_unit"] - TRUE_SCALE) \
        > abs(result.scale_m_per_unit - TRUE_SCALE)


def test_solver_refuses_when_rulers_disagree():
    obs = [
        _obs("a", 1.00, sigma=0.004),
        _obs("b", 1.50, sigma=0.004),  # same relative span basis, 50% off
    ]
    # Give both rulers the same relative span so their implied scales
    # differ by 50 percent: no single scale can satisfy both.
    obs[1].relative_span = obs[0].relative_span
    result = ar.solve_scale(obs)
    assert not result.accepted
    assert result.scale_m_per_unit is None


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------


def test_span_from_point_map():
    point_map = np.zeros((10, 20, 3))
    point_map[:, :, 0] = np.arange(20)[None, :] * 0.1
    point_map[:, :, 1] = np.arange(10)[:, None] * 0.1
    span = ar.span_from_point_map(point_map, (2, 3), (12, 3))
    assert span == pytest.approx(1.0)


def test_span_from_depth():
    depth = np.full((10, 20), 2.0)
    intrinsics = {"fx": 100.0, "fy": 100.0, "cx": 10.0, "cy": 5.0}
    span = ar.span_from_depth(depth, intrinsics, (10, 5), (10, 9))
    # 4 pixels * 2.0 depth / 100 focal = 0.08 relative units vertically.
    assert span == pytest.approx(0.08)


# ---------------------------------------------------------------------------
# PLY scaling
# ---------------------------------------------------------------------------


def test_scale_ply_binary(tmp_path):
    src = tmp_path / "in.ply"
    dst = tmp_path / "out.ply"
    verts = [(1.0, 2.0, 3.0), (0.5, -1.0, 0.25)]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(verts)}\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    )
    body = b"".join(struct.pack("<fff", *v) for v in verts)
    src.write_bytes(header.encode() + body)
    count = ar.scale_ply(str(src), str(dst), 2.0)
    assert count == 2
    raw = dst.read_bytes()
    body_out = raw[raw.find(b"end_header\n") + len(b"end_header\n"):]
    got = [struct.unpack_from("<fff", body_out, i * 12) for i in range(2)]
    assert got[0] == pytest.approx((2.0, 4.0, 6.0))
    assert got[1] == pytest.approx((1.0, -2.0, 0.5))
    # Original untouched.
    assert src.read_bytes() == header.encode() + body


# ---------------------------------------------------------------------------
# Lookup: distribution building and cache (fake backend, canned page)
# ---------------------------------------------------------------------------

_FAKE_PAGE = ar._EvidencePage(
    url="https://example.test/widget-specs",
    title="Widget specs",
    text="The widget has a height of 250 mm. Height: 25.0 cm. "
         "It is 9.84 inches tall. Weight 400 g. Width 100 mm.",
    backend="fake",
)


def _fake_backend(query):
    return [_FAKE_PAGE]


def test_distribution_from_pages_clusters_units():
    dist = ar.distribution_from_pages("widget height", "height", [_FAKE_PAGE])
    assert dist.median_m == pytest.approx(0.250, rel=0.01)
    assert dist.sources[0]["url"] == "https://example.test/widget-specs"


def test_lookup_cache_roundtrip_and_offline(tmp_path):
    cache_dir = str(tmp_path / "cache")
    first = ar.lookup_size(
        "widget", "height", cache_dir=cache_dir, backends=[_fake_backend]
    )
    assert first.median_m == pytest.approx(0.250, rel=0.01)
    # Second run must come from cache: offline mode forbids the web and
    # no backend is consulted, so success proves the cache served it.
    second = ar.lookup_size(
        "widget", "height", cache_dir=cache_dir, offline=True,
        backends=[lambda q: (_ for _ in ()).throw(AssertionError("web used"))],
    )
    assert second.median_m == first.median_m
    with pytest.raises(ar.LookupFailure):
        ar.lookup_size(
            "never cached object", "height", cache_dir=cache_dir, offline=True
        )


def test_lookup_failure_is_clear_on_no_evidence():
    with pytest.raises(ar.LookupFailure):
        ar.distribution_from_pages("nothing", "height", [])


# ---------------------------------------------------------------------------
# Pooled-lookup relevance (iteration 2 regression): an agreeing but
# irrelevant page must not contaminate a pooled distribution.
# Iteration 1 observed a vehicle page merging into the door evidence
# and shifting the pooled door median from 2.032 m to 1.982 m.
# ---------------------------------------------------------------------------

_DOOR_PAGE = ar._EvidencePage(
    url="https://example.test/guides/standard-interior-door-sizes",
    title="Standard interior door sizes and rough openings",
    text=(
        "A standard interior door is 80 inches tall. Door height: "
        "2,032 mm. The standard door height of 80 in (2.032 m) pairs "
        "with an 8-foot ceiling. Interior door height 2032 mm is the "
        "usual default for bedrooms and bathrooms."
    ),
    backend="fake",
)

_VEHICLE_PAGE = ar._EvidencePage(
    url="https://example.test/camper-van-specs",
    title="Camper van specifications and standing room",
    text=(
        "The camper van has a standing height of 1.98 m inside. "
        "Interior standing height: 1982 mm. Headroom height is "
        "1,982 mm under the roof, and the cargo height is 1.98 m. "
        "Van height overall is 2.60 m."
    ),
    backend="fake",
)


def test_pooled_lookup_excludes_agreeing_but_irrelevant_page():
    dist = ar.distribution_from_pages(
        "standard interior door height", "height",
        [_DOOR_PAGE, _VEHICLE_PAGE],
    )
    # The vehicle cluster (1.982 m) agrees with the door cluster
    # within 2.5 percent, so numeric agreement alone would merge it
    # and drag the median down -- the iteration 1 defect.  Relevance
    # filtering must exclude it and keep the median at the door size.
    assert dist.median_m == pytest.approx(2.032, rel=0.01)
    excluded_urls = [e["url"] for e in dist.excluded]
    assert _VEHICLE_PAGE.url in excluded_urls


def test_propose_ruler_queries_manual_path():
    proposals = ar.propose_ruler_queries(["door", "soda can", "mystery object"])
    by_object = {}
    for p in proposals:
        by_object.setdefault(p["object"], []).append(p)
    assert by_object["door"][0]["query"] == "door height"
    assert {p["dimension"] for p in by_object["soda can"]} == {
        "height", "diameter",
    }
    # Unknown labels still get the generic height/width proposals.
    assert {p["dimension"] for p in by_object["mystery object"]} == {
        "height", "width",
    }
    status = ar.automatic_detection_status()
    assert "available" in status and status["reason"]


def test_detection_unconfigured_is_honest(monkeypatch):
    # Without ACCIDENTAL_RULERS_DETECT_DIR the optional local
    # detector is not configured: status and detect_rulers must say
    # so plainly and return no detections (never a fabricated box).
    monkeypatch.delenv("ACCIDENTAL_RULERS_DETECT_DIR", raising=False)
    assert ar.detection_environment() is None
    out = ar.detect_rulers("frame.jpg", ["laptop"])
    assert out["available"] is False
    assert out["detections"] == []
    assert "not configured" in out["reason"]
    status = ar.automatic_detection_status()
    assert status["available"] is False
    assert status["local_detection"]["configured"] is False


# ---------------------------------------------------------------------------
# Live web lookup (the point of the module).  Skips -- never fakes -- when
# the real web is unreachable from this machine.
# ---------------------------------------------------------------------------


def _live_lookup(query, dimension):
    try:
        return ar.lookup_size(query, dimension, refresh=True)
    except ar.LookupFailure as exc:
        pytest.skip(f"live web lookup unavailable: {exc}")


def test_live_lookup_beverage_can_height():
    # European standard 330 ml can: height 115 mm (documented in the
    # German-language Wikipedia beverage can article, among other
    # places).  The query is in German because that is where the
    # fetchable evidence lives; an agent adapts the query language to
    # the source the same way.
    dist = _live_lookup("Getränkedose 330 ml", "height")
    assert dist.median_m == pytest.approx(0.115, rel=0.08)
    assert dist.sources, "live lookup must record at least one source URL"


def test_live_lookup_standard_door_height():
    dist = _live_lookup("standard interior door height", "height")
    assert dist.median_m == pytest.approx(2.032, rel=0.03)
    # Iteration 3 target: the specification-page tier must lift the
    # pooled door distribution off its single iteration-2 source
    # (Wikipedia) onto at least two independent supported sources,
    # which raises the confidence floor from low to medium.
    assert len(dist.sources) >= 2, [s["url"] for s in dist.sources]
    assert dist.confidence in ("medium", "high")


def test_live_lookup_can_355_height():
    # Standard 12 oz / 355 ml can, finished height 4.83 in = 122.7 mm
    # (Can Manufacturers Institute 211x413 format).  Iteration 1 could
    # not verify this live: general search engines are bot-walled from
    # this environment and the fetchable encyclopaedia route was not
    # being reached.  Iteration 2 routes that work: Wikipedia search
    # in more languages finds the drink-can article (which states the
    # United States standard can height), and the extraction parser's
    # nearest-label fix stops the lid diameter (54.1 mm) being read as
    # a height on that page.
    dist = _live_lookup("aluminum can dimensions", "height")
    assert dist.median_m == pytest.approx(0.1227, rel=0.05)
    assert dist.sources
    # Iteration 3 source-diversity note: the same specification tier
    # that lifts the door lookup to two sources was run for the can,
    # and a route survey (documented in ACCIDENTAL_RULERS.md) found
    # no working general discovery route from this network to a
    # second independent can-dimension page: the can reference sites
    # are not indexed by any search route reachable from here, and
    # the one industry page linked from the Wikipedia article is
    # gone (its archived copy states sizes without units the parser
    # may not guess).  The pooled can therefore still rests on the
    # Wikipedia article alone; this test asserts the median, and
    # records the shortfall instead of asserting a count the
    # environment cannot currently support.


def test_live_lookup_named_product_iphone_height():
    # iPhone 15 Pro Max height: 159.9 mm (manufacturer specification).
    dist = _live_lookup("iPhone 15 Pro Max", "height")
    assert dist.median_m == pytest.approx(0.1599, rel=0.02)
    assert dist.sources


# ---------------------------------------------------------------------------
# Rectangle footprint measurement (iteration 4)
# ---------------------------------------------------------------------------


def _synthetic_rectangle_map(contaminate, seed=0):
    """A tilted 0.30 x 0.20 m rectangle on a plane, raycast per pixel.

    Background is a parallel plane 0.30 m behind the object.  With
    ``contaminate`` the pixels within 1.2 px of the rectangle's
    silhouette have their points blended halfway toward the
    background point on the same ray -- the mixed-pixel behaviour
    that biases corner-to-corner chords on real depth maps.
    Returns (point_map, corners, width, depth) with the corners in
    perimeter order (width edge first, then the depth edge).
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


def test_rectangle_spans_clean_map():
    point_map, corners, width, depth = _synthetic_rectangle_map(False)
    result = ar.rectangle_spans_from_point_map(point_map, corners)
    assert result["span_a"] == pytest.approx(width, rel=0.015)
    assert result["span_b"] == pytest.approx(depth, rel=0.015)
    assert result["on_plane_points"] > 1000
    # A solid face: the hollow / wrong-plane diagnostic stays clear.
    assert result["suspect_outline"] is False
    assert result["suspect_reason"] is None
    assert result["plane_residual_rel"] < ar.SUSPECT_RESIDUAL_REL
    assert result["fit_on_plane_fraction"] > 0.9


def test_rectangle_spans_recover_from_boundary_contamination():
    point_map, corners, width, depth = _synthetic_rectangle_map(True)
    result = ar.rectangle_spans_from_point_map(point_map, corners)
    raw_a = ar.span_from_point_map(point_map, corners[0], corners[1])
    raw_b = ar.span_from_point_map(point_map, corners[1], corners[2])
    # The footprint spans stay within 4 percent of the truth while
    # the corner chords -- the only measurement available before
    # iteration 4 -- are off by more than twice as much.
    assert result["span_a"] == pytest.approx(width, rel=0.04)
    assert result["span_b"] == pytest.approx(depth, rel=0.04)
    assert abs(raw_a / width - 1) > 2 * abs(result["span_a"] / width - 1)
    assert abs(raw_b / depth - 1) > 2 * abs(result["span_b"] / depth - 1)


# ---------------------------------------------------------------------------
# Polygon footprint spans (iteration 5)
# ---------------------------------------------------------------------------

OCTAGON = [(-0.13, -0.13), (0.13, -0.13), (0.20, -0.06), (0.20, 0.06),
           (0.13, 0.13), (-0.13, 0.13), (-0.20, 0.06), (-0.20, -0.06)]
L_SHAPE = [(-0.15, -0.15), (0.15, -0.15), (0.15, -0.03), (-0.03, -0.03),
           (-0.03, 0.15), (-0.15, 0.15)]


def test_points_in_polygon_concave():
    poly = np.array(L_SHAPE)
    # Interior points of both arms of the L.
    assert ar._points_in_polygon(np.array([0.10]), np.array([-0.10]), poly)[0]
    assert ar._points_in_polygon(np.array([-0.10]), np.array([0.10]), poly)[0]
    # The notch (upper right) is outside -- the case a convex
    # half-plane test gets wrong.
    assert not ar._points_in_polygon(np.array([0.10]), np.array([0.10]),
                                     poly)[0]
    # Exterior point.
    assert not ar._points_in_polygon(np.array([0.40]), np.array([0.0]),
                                     poly)[0]


def _synthetic_polygon_map(vertices, contaminate, seed=0):
    """A planar polygon (plane coordinates, metres) raycast per pixel.

    Same construction as _synthetic_rectangle_map -- tilted plane,
    parallel background plane 0.30 m behind, optional silhouette
    blending -- with the rectangle replaced by an arbitrary polygon
    given in (u, v) plane coordinates.  Returns (point_map, corners)
    with the corners as the nearest interior pixels to the projected
    polygon vertices, in perimeter order.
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
    verts = np.array(vertices, dtype=float)
    inside = ar._points_in_polygon(pu.ravel(), pv.ravel(),
                                   verts).reshape(pu.shape)
    point_map = np.where(inside[..., None], obj, back)
    if contaminate:
        # Distance from each interior pixel's plane coordinates to
        # the polygon boundary; pixels within 1.2 px of it blend
        # halfway toward the background point on the same ray.
        dist = np.full(pu.shape, np.inf)
        for i in range(len(verts)):
            a = verts[i]
            b = verts[(i + 1) % len(verts)]
            ab = b - a
            tt = np.clip(((pu - a[0]) * ab[0] + (pv - a[1]) * ab[1])
                         / float(ab @ ab), 0.0, 1.0)
            dist = np.minimum(
                dist, np.hypot(pu - (a[0] + tt * ab[0]),
                               pv - (a[1] + tt * ab[1])))
        scale = fx / obj[..., 2]
        blend = np.where((dist * scale < 1.2) & inside, 0.5, 0.0)[..., None]
        point_map = point_map * (1 - blend) + back * blend
    point_map = point_map + rng.normal(0, 0.0008, point_map.shape)
    corners = []
    for vx, vy in vertices:
        corner3 = centre + axis_u * vx + axis_v * vy
        proj = (corner3[0] / corner3[2] * fx + cx,
                corner3[1] / corner3[2] * fy + cy)
        best = None
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                px, py = int(round(proj[0])) + dx, int(round(proj[1])) + dy
                if 0 <= px < img_w and 0 <= py < img_h and inside[py, px]:
                    d2 = (px - proj[0]) ** 2 + (py - proj[1]) ** 2
                    if best is None or d2 < best[0]:
                        best = (d2, (px, py))
        corners.append(best[1])
    return point_map, corners


def test_polygon_spans_octagon_clean_map():
    point_map, corners = _synthetic_polygon_map(OCTAGON, False)
    result = ar.polygon_spans_from_point_map(point_map, corners)
    # Edge 0 runs along u: the span is the full width extent (0.40).
    # Edge 2 runs along v: the span is the full height extent (0.26).
    assert result["spans"][0] == pytest.approx(0.40, rel=0.015)
    assert result["spans"][2] == pytest.approx(0.26, rel=0.015)
    assert result["on_plane_points"] > 1000
    assert result["suspect_outline"] is False
    assert result["plane_residual_rel"] < ar.SUSPECT_RESIDUAL_REL


def _synthetic_hollow_map(seed=3):
    """A hollow-front object: frame band on the front plane, interior
    recessed on a parallel plane 0.18 behind it, inside one outline.

    Same raycast construction as _synthetic_polygon_map.  The outline
    is the 0.40 x 0.26 rectangle; points within 0.045 (plane units)
    of its boundary sit on the front plane, the rest of the interior
    on the recessed plane.  Returns (point_map, corners).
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
    ys, xs = np.mgrid[0:img_h, 0:img_w]
    dirs = np.stack([(xs - cx) / fx, (ys - cy) / fy,
                     np.ones_like(xs, dtype=float)], axis=-1)

    def intersect(plane_centre):
        t = float(plane_centre @ normal) / (dirs @ normal)
        return dirs * t[..., None]

    front = intersect(centre)
    recessed = intersect(centre + np.array([0, 0, 0.18]))
    back = intersect(centre + np.array([0, 0, 0.30]))
    rel = front - centre
    pu, pv = rel @ axis_u, rel @ axis_v
    verts = np.array([(-0.20, -0.13), (0.20, -0.13), (0.20, 0.13),
                      (-0.20, 0.13)])
    inside = ar._points_in_polygon(pu.ravel(), pv.ravel(),
                                   verts).reshape(pu.shape)
    dist = np.full(pu.shape, np.inf)
    for i in range(len(verts)):
        a = verts[i]
        b = verts[(i + 1) % len(verts)]
        ab = b - a
        tt = np.clip(((pu - a[0]) * ab[0] + (pv - a[1]) * ab[1])
                     / float(ab @ ab), 0.0, 1.0)
        dist = np.minimum(dist, np.hypot(pu - (a[0] + tt * ab[0]),
                                         pv - (a[1] + tt * ab[1])))
    point_map = np.where(inside[..., None], recessed, back)
    band = inside & (dist < 0.045)
    point_map = np.where(band[..., None], front, point_map)
    point_map = point_map + rng.normal(0, 0.0008, point_map.shape)
    corners = []
    for vx, vy in verts:
        corner3 = centre + axis_u * vx + axis_v * vy
        proj = (corner3[0] / corner3[2] * fx + cx,
                corner3[1] / corner3[2] * fy + cy)
        corners.append((int(round(proj[0])), int(round(proj[1]))))
    return point_map, corners


def test_polygon_spans_hollow_outline_is_flagged_suspect():
    # The diagnostic's reason to exist: an outline around a hollow
    # front fits a mixture of the frame band and the recessed
    # interior, and the module must say so instead of presenting
    # the spans as a solid-face measurement.
    point_map, corners = _synthetic_hollow_map()
    result = ar.polygon_spans_from_point_map(point_map, corners)
    assert result["suspect_outline"] is True
    assert result["suspect_reason"]
    assert result["plane_residual_rel"] > ar.SUSPECT_RESIDUAL_REL
    assert result["fit_on_plane_fraction"] < 0.5


def test_polygon_spans_octagon_contaminated_map():
    point_map, corners = _synthetic_polygon_map(OCTAGON, True)
    result = ar.polygon_spans_from_point_map(point_map, corners)
    # The width chord between the two mid-height corners (indices 7
    # and 3) samples exactly the blended silhouette pixels; the
    # footprint span along the same axis stays within 4 percent.
    chord = ar.span_from_point_map(point_map, corners[7], corners[3])
    assert result["spans"][0] == pytest.approx(0.40, rel=0.04)
    assert result["spans"][2] == pytest.approx(0.26, rel=0.04)
    assert abs(chord / 0.40 - 1) > 2 * abs(result["spans"][0] / 0.40 - 1)


def test_polygon_spans_l_shape_map():
    point_map, corners = _synthetic_polygon_map(L_SHAPE, True)
    result = ar.polygon_spans_from_point_map(point_map, corners)
    # Bottom edge axis (u): full 0.30 extent.  Left edge axis (v):
    # full 0.30 extent.  Both are recovered even though the outline
    # is concave and a quarter of the bounding box is notch.
    assert result["spans"][0] == pytest.approx(0.30, rel=0.04)
    assert result["spans"][5] == pytest.approx(0.30, rel=0.04)


def test_polygon_spans_from_points_cloud():
    rng = np.random.default_rng(7)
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
    verts = np.array(OCTAGON)
    # Uniform samples inside the octagon, on its plane.
    cand = rng.uniform([-0.20, -0.13], [0.20, 0.13], size=(30000, 2))
    keep = ar._points_in_polygon(cand[:, 0], cand[:, 1], verts)
    uv = cand[keep][:6000]
    points = centre + uv[:, [0]] * axis_u + uv[:, [1]] * axis_v
    points = points + rng.normal(0, 0.0008, points.shape)
    # Background points on a parallel plane 0.25 behind, plus a
    # boundary-blended subset pulled 40 percent toward it.
    back_uv = rng.uniform([-0.20, -0.13], [0.20, 0.13], size=(900, 2))
    back = (centre + np.array([0, 0, 0.25])
            + back_uv[:, [0]] * axis_u + back_uv[:, [1]] * axis_v)
    edge_uv = uv[np.abs(np.abs(uv[:, 0]) - 0.20) < 0.012]
    blended = edge_uv[:400]
    blended3 = (centre + blended[:, [0]] * axis_u
                + blended[:, [1]] * axis_v
                + np.array([0, 0, 0.25]) * 0.4)
    cloud = np.concatenate([points, back, blended3])
    # Supplied corners are the true corners perturbed by ~8 mm, the
    # realistic accuracy of picking a corner in a reconstruction.
    corners = []
    for vx, vy in OCTAGON:
        c3 = centre + axis_u * vx + axis_v * vy
        corners.append(tuple(c3 + rng.normal(0, 0.008, 3)))
    result = ar.polygon_spans_from_points(cloud, corners)
    assert result["spans"][0] == pytest.approx(0.40, rel=0.03)
    assert result["spans"][2] == pytest.approx(0.26, rel=0.03)
    assert result["suspect_outline"] is False
    # The corner-extent estimate from the perturbed corners alone is
    # worse than the footprint span on the width axis.
    corner_uv = np.array([(np.array(c) - centre) @ axis_u
                          for c in corners])
    corner_extent = corner_uv.max() - corner_uv.min()
    assert abs(corner_extent / 0.40 - 1) > abs(result["spans"][0] / 0.40 - 1)



# ---------------------------------------------------------------------------
# Coherent-warp diagnostic and warp-aware spans (iteration 8)
# ---------------------------------------------------------------------------


def _synthetic_warped_rectangle_map(seed=0, amp=0.03, hole=True):
    """A saddle-warped rectangle in an axis-aligned point map.

    Fronto-parallel construction (the style of the MCP roundtrip
    maps) so the true spans are exact in the fitted plane's
    coordinates: the rectangle occupies pixels x in [85, 235],
    y in [70, 170] of a 320 x 240 map at focal 300 -- 0.50 m wide,
    1/3 m deep, on the plane z = 1, background on z = 1.3.  With
    ``amp`` > 0 the surface carries a saddle displacement along
    the plane normal, q = amp * x_hat * y_hat in rectangle
    coordinates (peak-to-peak 2 * amp; at the default amp = 0.03
    that is warp_rel about 0.14 over the 0.4167 m mean span, the
    full-run pipeline mesh's measured range).  Silhouette pixels
    are blended halfway toward the background point, as in the
    other builders.  With ``hole`` a small disc of interior pixels
    instead shows points near the fitted plane whose in-plane
    coordinates sit 0.12 m beyond the front edge -- the
    through-hole / neighbouring-surface points that, on the real
    full-run mesh, set the planar footprint's depth extent (over
    half of its planar-selected points project outside the
    outline there).  Returns (point_map, corners, width, depth).
    """
    rng = np.random.default_rng(seed)
    img_w, img_h = 320, 240
    fx = fy = 300.0
    cx, cy = 160.0, 120.0
    x0, x1, y0, y1 = 85, 235, 70, 170
    width = (x1 - x0) / fx
    depth = (y1 - y0) / fy
    ys, xs = np.mgrid[0:img_h, 0:img_w]
    point_map = np.stack([(xs - cx) / fx, (ys - cy) / fy,
                          np.full(xs.shape, 1.3)], axis=-1)
    inside = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    x_hat = (xs - (x0 + x1) / 2) / ((x1 - x0) / 2)
    y_hat = (ys - (y0 + y1) / 2) / ((y1 - y0) / 2)
    q = amp * x_hat * y_hat
    surf = np.stack([(xs - cx) / fx, (ys - cy) / fy, 1.0 + q],
                    axis=-1)
    point_map = np.where(inside[..., None], surf, point_map)
    margin = np.minimum(np.minimum(xs - x0, x1 - xs),
                        np.minimum(ys - y0, y1 - ys))
    blend = np.where(inside & (margin < 1.2), 0.5, 0.0)[..., None]
    back = np.stack([(xs - cx) / fx, (ys - cy) / fy,
                     np.full(xs.shape, 1.3)], axis=-1)
    point_map = point_map * (1 - blend) + back * blend
    if hole:
        disc = inside & ((xs - 205) ** 2 + (ys - 150) ** 2 < 9 ** 2)
        hole_points = np.stack(
            [(xs - cx) / fx, (ys + 36 - cy) / fy,
             np.full(xs.shape, 1.0)], axis=-1)
        point_map = np.where(disc[..., None], hole_points, point_map)
    point_map = point_map + rng.normal(0, 0.0008, point_map.shape)
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return point_map, corners, width, depth


def test_warp_diagnostic_fires_on_saddle_warp():
    point_map, corners, width, depth = _synthetic_warped_rectangle_map()
    result = ar.rectangle_spans_from_point_map(
        point_map, corners, warp_aware=False)
    assert result["suspect_warp"] is True
    assert result["suspect_warp_reason"]
    assert result["warp_rel"] > ar.WARP_REL_THRESHOLD
    assert (result["warp_residual_reduction"]
            > ar.WARP_REDUCTION_THRESHOLD)
    assert result["warp_mode"] == "planar"


def test_warp_diagnostic_clear_on_clean_and_noisy_rectangles():
    point_map, corners, width, depth = _synthetic_rectangle_map(False)
    clean = ar.rectangle_spans_from_point_map(point_map, corners)
    assert clean["suspect_warp"] is False
    assert clean["warp_mode"] == "planar"
    rng = np.random.default_rng(5)
    noisy = point_map + rng.normal(0, 0.004, point_map.shape)
    result = ar.rectangle_spans_from_point_map(noisy, corners)
    # Random noise has amplitude but no coherent structure: a
    # quadratic surface explains almost none of it, so the warp
    # flag must stay clear (the lumpy-vs-coherent distinction).
    assert result["suspect_warp"] is False
    assert (result["warp_residual_reduction"]
            < ar.WARP_REDUCTION_THRESHOLD)


def test_warp_aware_spans_recover_warped_rectangle():
    point_map, corners, width, depth = _synthetic_warped_rectangle_map()
    planar = ar.rectangle_spans_from_point_map(
        point_map, corners, warp_aware=False)
    auto = ar.rectangle_spans_from_point_map(point_map, corners)
    # The planar footprint's depth span is set by the through-hole
    # points beyond the front edge: over-measured by >8 percent,
    # the real full-run failure in miniature.
    assert planar["span_b"] > depth * 1.08
    # Auto mode detects the coherent warp and re-measures through
    # the fitted surface; the planar spans stay on record.
    assert auto["warp_mode"] == "warp-aware"
    assert auto["spans_planar"] == [planar["span_a"], planar["span_b"]]
    assert auto["span_a"] == pytest.approx(width, rel=0.05)
    assert auto["span_b"] == pytest.approx(depth, rel=0.05)
    assert (abs(auto["span_b"] / depth - 1)
            < abs(planar["span_b"] / depth - 1) / 2)


def test_warp_aware_forced_on_clean_map_matches_planar():
    # Regression guard: forcing the warp-aware mode where there is
    # no warp to remove must not move the spans materially.  Uses
    # the axis-aligned builder (exact outline), with silhouette
    # contamination and no saddle and no hole patch.
    point_map, corners, width, depth = _synthetic_warped_rectangle_map(
        amp=0.0, hole=False)
    planar = ar.rectangle_spans_from_point_map(
        point_map, corners, warp_aware=False)
    forced = ar.rectangle_spans_from_point_map(
        point_map, corners, warp_aware=True)
    assert forced["warp_mode"] == "warp-aware"
    assert forced["span_a"] == pytest.approx(planar["span_a"], rel=0.02)
    assert forced["span_b"] == pytest.approx(planar["span_b"], rel=0.02)


# ---------------------------------------------------------------------------
# Edge-line extent estimation (iteration 9)
#
# A second span estimator alongside the trimmed projection
# extents: each outline edge's position is fitted from the
# boundary band of the selected footprint points (per-bin
# midpoint estimates along the edge, a MAD-trimmed fit, then
# envelope rounds that refit on the least-truncated bins), the
# corners become intersections of the fitted lines, and a span
# is the fitted corners' extent along the span axis.  It exists
# because the warp-aware trimmed extents are set by points that
# survive the in-plane outline gate, and on the full-run
# pipeline mesh that gate truncates both spans (iteration 8's
# +9.6 percent bias).  Policy, from the iteration-9 comparison
# (ACCIDENTAL_RULERS.md): edge-line is the reported estimator
# in warp-aware mode only; in planar mode the trimmed extents
# stay reported and the edge-line spans ride alongside.
# ---------------------------------------------------------------------------


def test_edge_line_spans_reported_alongside_planar():
    # Planar mode: the trimmed extents stay the reported spans
    # and the edge-line spans are reported alongside.  On the
    # clean and contaminated maps both estimators land within
    # their measured tolerances of the truth (the edge-line
    # envelope rounds carry a small positive bias, ~1-2 percent,
    # on untruncated data).
    for contaminate, tol in ((False, 0.025), (True, 0.04)):
        point_map, corners, width, depth = _synthetic_rectangle_map(
            contaminate)
        result = ar.rectangle_spans_from_point_map(point_map, corners)
        assert result["estimator"] == "trimmed"
        assert result["span_a"] == result["span_a_trimmed"]
        assert result["span_b"] == result["span_b_trimmed"]
        assert result["span_a_edge_line"] == pytest.approx(width, rel=tol)
        assert result["span_b_edge_line"] == pytest.approx(depth, rel=tol)
        assert result["edge_line_corners"] is not None
        assert len(result["edge_line_fits"]) == 4
        # Iteration 12: the coverage spans ride alongside in
        # planar mode too, within ~1 percent of the edge-line
        # spans on these complete fixtures (nothing is
        # missing), with high support and no warning; an
        # explicit request selects them in either mode.
        assert result["span_a_coverage"] == pytest.approx(
            result["span_a_edge_line"], rel=0.015)
        assert result["span_b_coverage"] == pytest.approx(
            result["span_b_edge_line"], rel=0.015)
        assert result["coverage_support_a"] > 0.6
        assert result["coverage_support_b"] > 0.6
        assert result["low_coverage_support"] is False
        forced = ar.rectangle_spans_from_point_map(
            point_map, corners, estimator="coverage")
        assert forced["estimator"] == "coverage"
        assert forced["span_a"] == forced["span_a_coverage"]
        assert forced["span_b"] == forced["span_b_coverage"]


def test_edge_line_estimator_override():
    point_map, corners, width, depth = _synthetic_rectangle_map(False)
    forced = ar.rectangle_spans_from_point_map(
        point_map, corners, estimator="edge-line")
    assert forced["estimator"] == "edge-line"
    assert forced["span_a"] == forced["span_a_edge_line"]
    assert forced["span_b"] == forced["span_b_edge_line"]
    with pytest.raises(ValueError):
        ar.rectangle_spans_from_point_map(
            point_map, corners, estimator="bogus")


def test_coverage_is_default_in_warp_aware_mode():
    # Iteration 12 policy: in warp-aware mode the reported
    # spans are the coverage-supported ones where admitted
    # (the saddle's support is high, so both axes take them),
    # with the edge-line spans reported alongside and still
    # selectable.  Iterations 8-11 had the edge-line spans as
    # the warp-aware default; the coverage default is pinned
    # by the full-run pipeline mesh solve in
    # tests/test_accidental_rulers_lidar_pipeline.py.
    point_map, corners, width, depth = _synthetic_warped_rectangle_map()
    auto = ar.rectangle_spans_from_point_map(point_map, corners)
    assert auto["warp_mode"] == "warp-aware"
    assert auto["estimator"] == "coverage"
    assert auto["span_a"] == auto["span_a_coverage"]
    assert auto["span_b"] == auto["span_b_coverage"]
    assert auto["span_a"] == pytest.approx(width, rel=0.05)
    assert auto["span_b"] == pytest.approx(depth, rel=0.05)
    assert auto["coverage_support_a"] > 0.6
    assert auto["coverage_support_b"] > 0.6
    assert auto["low_coverage_support"] is False
    assert auto["span_a_edge_line"] == pytest.approx(width, rel=0.05)
    assert auto["span_b_edge_line"] == pytest.approx(depth, rel=0.05)
    pinned_el = ar.rectangle_spans_from_point_map(
        point_map, corners, estimator="edge-line")
    assert pinned_el["estimator"] == "edge-line"
    assert pinned_el["span_a"] == pinned_el["span_a_edge_line"]
    # The trimmed warp-aware spans stay available, and pinning
    # the estimator reports them instead.
    pinned = ar.rectangle_spans_from_point_map(
        point_map, corners, estimator="trimmed")
    assert pinned["estimator"] == "trimmed"
    assert pinned["warp_mode"] == "warp-aware"
    assert pinned["span_b"] == pinned["span_b_trimmed"]
    assert pinned["spans_planar"] == auto["spans_planar"]


def test_edge_line_polygon_fields_octagon_and_l_shape():
    point_map, corners = _synthetic_polygon_map(OCTAGON, False)
    result = ar.polygon_spans_from_point_map(point_map, corners)
    assert result["estimator"] == "trimmed"
    assert result["spans"] == result["spans_trimmed"]
    assert result["spans_edge_line"][0] == pytest.approx(0.40, rel=0.025)
    assert result["spans_edge_line"][2] == pytest.approx(0.26, rel=0.025)
    point_map, corners = _synthetic_polygon_map(L_SHAPE, True)
    result = ar.polygon_spans_from_point_map(point_map, corners)
    # The bottom edge's axis extent is recovered well; the left
    # edge's axis extent is the estimator's weak span on this
    # shape (measured +7 percent, against the trimmed -2.4) --
    # pinned loose so a further regression shows, not hidden.
    assert result["spans_edge_line"][0] == pytest.approx(0.30, rel=0.04)
    assert result["spans_edge_line"][5] == pytest.approx(0.30, rel=0.09)


def test_edge_line_declines_cleanly_on_contaminated_octagon():
    # The contaminated octagon's short diagonal edges fit lines
    # whose slope against the outline direction exceeds the
    # sanity guard, so the estimator declines (spans_edge_line
    # is None) and the reported spans fall back to the trimmed
    # extents instead of shipping a tracked-wrong-surface line.
    point_map, corners = _synthetic_polygon_map(OCTAGON, True)
    result = ar.polygon_spans_from_point_map(point_map, corners)
    assert result["spans_edge_line"] is None
    assert result["edge_line_corners"] is None
    assert result["estimator"] == "trimmed"
    assert result["spans"] == result["spans_trimmed"]


def test_edge_line_spans_do_not_depend_on_corners():
    # The estimator's reason to exist, directly: on a dense grid
    # over a known rectangle, with two outline corners displaced
    # well inboard (a bad pick), the fitted edge lines still
    # recover the true extents, where the outline corners' own
    # extent is off by percent.
    gx, gy = np.meshgrid(np.linspace(-0.20, 0.20, 161),
                         np.linspace(-0.13, 0.13, 105))
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    outline = np.array([[-0.20, -0.13], [0.20, -0.13],
                        [0.20, 0.13], [-0.20, 0.13]])
    outline[1] = outline[1] * 0.94
    outline[2] = outline[2] * 0.78
    result = ar._edge_line_spans(pts, outline, [(1.0, 0.0), (0.0, 1.0)])
    assert result is not None
    assert result["spans"][0] == pytest.approx(0.40, rel=0.015)
    assert result["spans"][1] == pytest.approx(0.26, rel=0.015)
    corner_extent = outline[:, 0].max() - outline[:, 0].min()
    assert abs(corner_extent / 0.40 - 1) > 2 * abs(
        result["spans"][0] / 0.40 - 1)


def test_load_ply_points_roundtrip(tmp_path):
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0],
                      [-0.5, 0.25, 100.0], [7.0, -8.0, 9.0]])
    # ASCII.
    ascii_path = tmp_path / "a.ply"
    lines = ["ply", "format ascii 1.0", "element vertex 4",
             "property float x", "property float y", "property float z",
             "end_header"]
    lines += [" ".join(repr(float(v)) for v in row) for row in verts]
    ascii_path.write_text("\n".join(lines) + "\n")
    np.testing.assert_allclose(ar.load_ply_points(str(ascii_path)), verts)
    # Binary little-endian with a face element after the vertices
    # (the Open3D mesh layout): faces must be ignored.
    bin_path = tmp_path / "b.ply"
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property float nx\nproperty float ny\nproperty float nz\n"
              "element face 1\nproperty list uchar int vertex_indices\n"
              "end_header\n")
    body = b""
    for row in verts:
        body += struct.pack("<6f", row[0], row[1], row[2], 0.0, 0.0, 1.0)
    body += struct.pack("<B3i", 3, 0, 1, 2)
    bin_path.write_bytes(header.encode("ascii") + body)
    np.testing.assert_allclose(ar.load_ply_points(str(bin_path)), verts)


# ---------------------------------------------------------------------------
# Arc-corrected trimmed spans (iteration 11)
#
# A third span estimator, warp-aware mode only: the trimmed
# extents scaled by the fitted surface's arc/chord factor per
# axis (the flattened extents are chord lengths; where the
# warp is a bend, the true extent is the surface's arc length
# over that chord).  Measured policy (ACCIDENTAL_RULERS.md,
# iteration 11): on the full-run pipeline mesh the
# arc-corrected rulers agree most tightly of the three
# estimators (implied-scale spread 1.063, against the trimmed
# 1.106 and the edge-line 1.086) but solve less accurately
# than the edge-line spans (+7.4 against -3.0 percent),
# because the outline gate's shortfall dominates there and
# the correction does not address it.  So the estimator is
# always reported in warp-aware mode and selectable through
# the estimator parameter, but never the default.  On the
# synthetic saddle -- a pure bend by construction, with an
# exact outline -- it must beat the plain trimmed extents it
# corrects, which is what the tests below pin.
# ---------------------------------------------------------------------------


def test_arc_chord_factor_analytic():
    # w = a * v^2 over a symmetric outline: no u-gradient, so
    # the width factor is exactly 1; the depth factor is the
    # outline mean of sqrt(1 + (2 a v)^2), checked against a
    # fine numerical integration of the same integrand.
    a = 0.03
    coeffs = np.array([0.0, 0.0, 0.0, 0.0, 0.0, a])
    outline = np.array([[-0.25, -0.20], [0.25, -0.20],
                        [0.25, 0.20], [-0.25, 0.20]])
    f_u = ar._arc_chord_factor(coeffs, outline, (1.0, 0.0))
    f_v = ar._arc_chord_factor(coeffs, outline, (0.0, 1.0))
    assert f_u == pytest.approx(1.0, abs=1e-12)
    vs = np.linspace(-0.20, 0.20, 20001)
    expect = float(np.mean(np.sqrt(1.0 + (2.0 * a * vs) ** 2)))
    assert f_v == pytest.approx(expect, rel=0.002)
    assert f_v > 1.0
    with pytest.raises(ValueError):
        ar._arc_chord_factor(coeffs, outline, (0.0, 0.0))


def test_arc_trimmed_beats_trimmed_on_saddle():
    point_map, corners, width, depth = _synthetic_warped_rectangle_map()
    result = ar.rectangle_spans_from_point_map(point_map, corners)
    assert result["warp_mode"] == "warp-aware"
    # The saddle's gradient is larger along the depth axis, so
    # its factor is the larger of the two; both exceed 1.
    f_a, f_b = result["arc_chord_factors"]
    assert f_b > f_a > 1.0
    for trimmed_key, arc_key, true in (
            ("span_a_trimmed", "span_a_arc_trimmed", width),
            ("span_b_trimmed", "span_b_arc_trimmed", depth)):
        assert result[arc_key] is not None
        assert (abs(result[arc_key] / true - 1)
                < abs(result[trimmed_key] / true - 1))
    # The arc-corrected spans are still never the default:
    # since iteration 12 the warp-aware default is the
    # coverage estimator (see
    # test_coverage_is_default_in_warp_aware_mode).
    assert result["estimator"] == "coverage"
    assert result["span_a"] == result["span_a_coverage"]


def test_arc_trimmed_polygon_route_on_saddle():
    point_map, corners, width, depth = _synthetic_warped_rectangle_map()
    result = ar.polygon_spans_from_point_map(point_map, corners)
    assert result["warp_mode"] == "warp-aware"
    assert result["spans_arc_trimmed"] is not None
    assert len(result["arc_chord_factors"]) == 4
    trues = [width, depth, width, depth]
    for trimmed, arc, true in zip(result["spans_trimmed"],
                                  result["spans_arc_trimmed"],
                                  trues):
        assert abs(arc / true - 1) < abs(trimmed / true - 1)


def test_arc_trimmed_estimator_override_and_planar_fallback():
    point_map, corners, width, depth = _synthetic_warped_rectangle_map()
    forced = ar.rectangle_spans_from_point_map(
        point_map, corners, estimator="arc-trimmed")
    assert forced["estimator"] == "arc-trimmed"
    assert forced["span_a"] == forced["span_a_arc_trimmed"]
    assert forced["span_b"] == forced["span_b_arc_trimmed"]
    # Planar mode: there is no warp-aware measurement to
    # correct, the arc fields are None, and an explicit
    # request falls back to the trimmed extents -- the same
    # behaviour as a declined edge-line fit.
    clean_map, clean_corners, _, _ = _synthetic_rectangle_map(False)
    planar = ar.rectangle_spans_from_point_map(
        clean_map, clean_corners, estimator="arc-trimmed")
    assert planar["warp_mode"] == "planar"
    assert planar["span_a_arc_trimmed"] is None
    assert planar["span_b_arc_trimmed"] is None
    assert planar["arc_chord_factors"] is None
    assert planar["estimator"] == "trimmed"
    assert planar["span_a"] == planar["span_a_trimmed"]
    poly_map, poly_corners = _synthetic_polygon_map(OCTAGON, False)
    poly = ar.polygon_spans_from_point_map(poly_map, poly_corners)
    assert poly["warp_mode"] == "planar"
    assert poly["spans_arc_trimmed"] is None
    assert poly["arc_chord_factors"] is None


# ---------------------------------------------------------------------------
# Coverage-supported spans (iteration 12)
#
# A fourth span estimator, rectangle route only: for each axis,
# the separation between the two opposite fitted edge lines,
# read over the positions where BOTH lines rest on genuine
# boundary slices (the combined residual-band and envelope-level
# support test in the library), instead of at the fitted
# corners.  Built for the full-run pipeline mesh's failure
# shape (iteration 11's diagnosis): the laptop deck's
# front-left corner region is absent as surface, so the fitted
# front edge line follows the missing region's boundary over
# most of its length and the corner-extent depth overshoots by
# +8.7 percent, while the coverage readout over the supported
# right-hand band lands at -1.9 percent.  Measured policy
# (ACCIDENTAL_RULERS.md, iteration 12): with per-axis fallback
# to the edge-line span where coverage declines, the full-run
# solve improves from -3.0 percent / spread 1.086 to -0.6
# percent / spread 1.068, so coverage is the warp-aware
# default; planar reporting stays trimmed.  The fixture below
# reproduces the failure shape synthetically: the saddle
# rectangle with its front-left corner region removed.
# ---------------------------------------------------------------------------


def _synthetic_trapezoid_map():
    point_map, corners, width, depth = _synthetic_warped_rectangle_map()
    pm = point_map.copy()
    ys, xs = np.mgrid[0:pm.shape[0], 0:pm.shape[1]]
    pm[(xs < 175) & (ys > 138)] = np.nan
    # A small remnant of deck at the missing corner itself, so
    # the outline's raw chord endpoints stay valid (the real
    # mesh keeps isolated geometry near its missing corner
    # too); the front edge survives only over the right ~40
    # percent of its length.
    disc = (xs - 85) ** 2 + (ys - 170) ** 2 <= 3 ** 2
    pm[disc] = point_map[disc]
    return pm, corners, width, depth


def test_coverage_recovers_depth_with_missing_corner():
    point_map, corners, width, depth = _synthetic_trapezoid_map()
    result = ar.rectangle_spans_from_point_map(point_map, corners)
    assert result["warp_mode"] == "warp-aware"
    assert result["estimator"] == "coverage"
    assert result["span_b"] == result["span_b_coverage"]
    # The corner-extent edge-line depth is pulled well off by
    # the missing corner; the coverage depth, read over the
    # supported band, recovers most of the error.
    err_cov = abs(result["span_b_coverage"] / depth - 1)
    err_el = abs(result["span_b_edge_line"] / depth - 1)
    assert err_cov < 0.065
    assert err_cov < 0.75 * err_el
    # The support diagnostic flags the affected span: the
    # depth support is low in absolute terms and visibly below
    # the width support, and the warning fires.
    assert result["coverage_support_b"] < 0.30
    assert result["coverage_support_b"] < result["coverage_support_a"]
    assert result["low_coverage_support"] is True
    assert "coverage support is low" in (
        result["low_coverage_support_reason"])
    # The width span is barely affected (its edges are
    # complete); its coverage span stays close to the truth.
    assert result["span_a_coverage"] == pytest.approx(width, rel=0.03)


# ---------------------------------------------------------------------------
# Iteration 13: the bent-edge diagnostic.  The full-run mesh's
# side edge [3, 0] is genuinely stepped in the reconstruction
# (see ACCIDENTAL_RULERS.md), so the honest output is a
# per-edge straightness figure in edge_line_fits, not a fitter
# change.  The fixtures pin the flag's two sides: straight
# edges stay clear, a torn edge flags.
# ---------------------------------------------------------------------------


def test_bent_edge_diagnostic_clear_on_straight_fixtures():
    for builder, args in ((_synthetic_rectangle_map, (False,)),
                          (_synthetic_rectangle_map, (True,)),
                          (_synthetic_warped_rectangle_map, ())):
        point_map, corners, _width, _depth = builder(*args)
        result = ar.rectangle_spans_from_point_map(point_map, corners)
        fits = result["edge_line_fits"]
        assert fits is not None and len(fits) == 4
        for fit in fits:
            assert fit["slice_resid_rms"] >= 0.0
            assert fit["slice_resid_rms_rel"] < ar.BENT_EDGE_RESID_REL
            assert fit["slice_est_range"] >= 0.0
            assert fit["bent_edge"] is False


def test_bent_edge_diagnostic_flags_the_trapezoid_torn_edge():
    point_map, corners, _width, _depth = _synthetic_trapezoid_map()
    result = ar.rectangle_spans_from_point_map(point_map, corners)
    fits = {tuple(fit["edge"]): fit
            for fit in result["edge_line_fits"]}
    # The torn front edge (the one whose corner region is
    # removed in the fixture) is the only bent edge; the
    # complete edges stay clear, and the flag is diagnostic
    # only -- the coverage readout is unchanged by it.
    assert fits[(2, 3)]["bent_edge"] is True
    assert fits[(2, 3)]["slice_resid_rms_rel"] > ar.BENT_EDGE_RESID_REL
    for edge in ((0, 1), (1, 2), (3, 0)):
        assert fits[edge]["bent_edge"] is False
    assert result["estimator"] == "coverage"
    assert result["low_coverage_support"] is True


# ---------------------------------------------------------------------------
# Iteration 17: box footprint spans, the automatic detection-to-solve
# path, and the detection-check negative cache.
# ---------------------------------------------------------------------------


def _loose_box(corners, margin=12):
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return [min(xs) - margin, min(ys) - margin,
            max(xs) + margin, max(ys) + margin]


def test_box_spans_clean_and_contaminated_maps():
    # A detector-style axis-aligned box (the corners' bounding box
    # plus margin -- the object sits rotated inside it) measures
    # the rectangle's true extents in its own principal-axis
    # frame, on the clean map and on the boundary-contaminated
    # one alike.
    for contaminate in (False, True):
        point_map, corners, width, depth = _synthetic_rectangle_map(
            contaminate)
        res = ar.box_spans_from_point_map(point_map, _loose_box(corners))
        assert res["suspect_outline"] is False
        assert res["estimator"] == "edge-line"
        assert res["span_long"] == pytest.approx(width, rel=0.03)
        assert res["span_short"] == pytest.approx(depth, rel=0.035)
        assert res["coverage_support_long"] > 0.35
        assert res["coverage_support_short"] > 0.35


def test_box_spans_background_box_measures_the_patch():
    # A box over plain background measures the background patch it
    # frames (a plausible-looking decoy with self-consistent
    # spans): the quality gate alone does not reject it -- the
    # auto path's implied-scale arbitration does (next test).
    point_map, corners, width, depth = _synthetic_rectangle_map(True)
    res = ar.box_spans_from_point_map(point_map, [0, 0, 60, 45])
    assert res["span_long_edge_line"] is not None
    assert res["span_long"] > 0.2  # the patch, not the rectangle


def test_auto_solve_selects_agreeing_candidate_and_solves():
    point_map, corners, width, depth = _synthetic_rectangle_map(True)
    detections = {
        "available": True,
        "image_size": [320, 240],
        "detections": [{
            "label": "panel",
            # The decoy background box carries the HIGHER detector
            # score; the true box must win on implied-scale
            # agreement between the object's own two dimensions.
            "boxes_xyxy": [[0, 0, 60, 45], _loose_box(corners)],
            "scores": [0.40, 0.30],
        }],
    }
    objects = [{
        "label": "panel", "object": "synthetic panel",
        "dimensions": [
            {"dimension": "width", "extent": "long",
             "lookup": {"known_size_m": width, "known_sigma_log": 0.01}},
            {"dimension": "depth", "extent": "short",
             "lookup": {"known_size_m": depth, "known_sigma_log": 0.01}},
        ],
    }]
    rep = ar.auto_solve_rulers(point_map, detections, objects)
    row = rep["objects"][0]
    assert row["selected_candidate"] == 1
    assert row["selection_basis"].startswith("implied-scale agreement")
    assert rep["verdict"] == "accepted"
    # The contaminated synthetic's box spans err by up to about
    # 2.5 percent (measured), so the honest tolerance is 3.5.
    assert rep["solve"]["scale_m_per_unit"] == pytest.approx(1.0, rel=0.035)
    assert len(rep["solve"]["leave_one_out"]) == 2


def test_auto_solve_self_disagreement_gate_rejects_cross_paired_box():
    # Iteration 21: one box, two dimensions whose looked-up
    # sizes imply scales that disagree with each other (here
    # the depth size is stated at half the panel's true depth,
    # so the two implied scales spread about 0.69 in log space).
    # The candidate measures the panel cleanly -- every
    # measurement-quality gate passes -- but it cannot be a
    # measurement of an object with those two sizes, so the
    # self-consistency gate makes it unusable and the object
    # contributes nothing.  Without the gate this is the
    # frame-420 failure shape: spans from one region cross-paired
    # with two objects' sizes reaching a false consensus.
    point_map, corners, width, depth = _synthetic_rectangle_map(True)
    detections = {
        "available": True,
        "image_size": [320, 240],
        "detections": [{
            "label": "panel",
            "boxes_xyxy": [_loose_box(corners)],
            "scores": [0.40],
        }],
    }
    objects = [{
        "label": "panel", "object": "synthetic panel",
        "dimensions": [
            {"dimension": "width", "extent": "long",
             "lookup": {"known_size_m": width, "known_sigma_log": 0.01}},
            {"dimension": "depth", "extent": "short",
             "lookup": {"known_size_m": depth / 2.0,
                        "known_sigma_log": 0.01}},
        ],
    }]
    rep = ar.auto_solve_rulers(point_map, detections, objects)
    row = rep["objects"][0]
    cand = row["candidates"][0]
    assert cand["implied_scale_spread_log"] > (
        ar.AUTO_MAX_SELF_DISAGREEMENT_LOG)
    assert cand["usable"] is False
    assert any("own dimensions disagree" in reason
               for reason in cand["gate_reasons"])
    assert row["status"] == "no usable candidate box"
    assert rep["observations"] == []
    assert rep["solve"] is None
    assert rep["verdict"] == "rejected"


def test_auto_solve_detector_unavailable_is_honest():
    point_map, _corners, _w, _d = _synthetic_rectangle_map(False)
    rep = ar.auto_solve_rulers(
        point_map,
        {"available": False, "reason": "detector unavailable",
         "detections": []},
        [{"label": "panel", "object": "synthetic panel",
          "dimensions": [{"dimension": "width", "extent": "long",
                          "lookup": {"known_size_m": 0.3}}]}],
    )
    assert rep["available"] is False
    assert rep["verdict"] == "rejected"
    assert rep["solve"] is None


# ---------------------------------------------------------------------------
# Iteration 24: multi-frame automatic solving.  The spread choice
# is a pure function of the frame list; the pooling combines
# repeated measurements of one (object, dimension) into ONE
# ruler (median span) before the solver counts rulers.
# ---------------------------------------------------------------------------

def _panel_objects(dimensions=("width", "depth")):
    point_map, corners, width, depth = _synthetic_rectangle_map(True)
    sizes = {"width": width, "depth": depth}
    extents = {"width": "long", "depth": "short"}
    return [{
        "label": "panel", "object": "synthetic panel",
        "dimensions": [
            {"dimension": dim, "extent": extents[dim],
             "lookup": {"known_size_m": sizes[dim],
                        "known_sigma_log": 0.01}}
            for dim in dimensions],
    }]


def _panel_frame(name, scale=1.0, seed=0):
    point_map, corners, _w, _d = _synthetic_rectangle_map(True,
                                                          seed=seed)
    detections = {
        "available": True,
        "image_size": [320, 240],
        "detections": [{
            "label": "panel",
            "boxes_xyxy": [_loose_box(corners)],
            "scores": [0.40],
        }],
    }
    return {"frame": name,
            "point_map": point_map * scale,
            "detections": detections}


def test_frame_spread_selection_is_deterministic():
    names = [f"frame_{i:06d}.jpg" for i in range(1, 487, 5)]
    assert len(names) == 98
    picked = ar.select_frame_spread(names, "frame_000246.jpg")
    # Every 12th of the model order, plus the primary, at the cap.
    assert picked == ["frame_000001.jpg", "frame_000061.jpg",
                      "frame_000121.jpg", "frame_000181.jpg",
                      "frame_000241.jpg", "frame_000246.jpg",
                      "frame_000301.jpg", "frame_000361.jpg",
                      "frame_000421.jpg", "frame_000481.jpg"]
    # No primary: the plain stride, capped by doubling.
    picked = ar.select_frame_spread(names, None, every=1,
                                    max_frames=10)
    # The stride doubles (1, 2, 4, 8, 16) until the spread
    # fits the cap; 16 is the first stride that fits, at
    # 7 frames -- under the cap, never over it.
    assert picked == names[::16]
    # A tighter cap drops the stride, never the primary: with
    # every=24 and cap 6 the primary takes the nearest slot.
    picked = ar.select_frame_spread(names, "frame_000246.jpg",
                                    every=24, max_frames=6)
    assert picked == ["frame_000001.jpg", "frame_000121.jpg",
                      "frame_000241.jpg", "frame_000246.jpg",
                      "frame_000361.jpg", "frame_000481.jpg"]
    # Degenerate inputs stay honest.
    assert ar.select_frame_spread([], "frame_000246.jpg") == []
    assert ar.select_frame_spread(["a.jpg"], "a.jpg") == ["a.jpg"]
    # An unknown primary is ignored; the default stride over
    # a two-frame list picks the first frame alone (the
    # workflow then keeps the single-frame path).
    assert ar.select_frame_spread(["a.jpg", "b.jpg"], "zz.jpg") == \
        ["a.jpg"]
    assert ar.select_frame_spread(["a.jpg", "b.jpg"], "b.jpg",
                                  every=1) == ["a.jpg", "b.jpg"]


def test_multiframe_repeats_of_one_ruler_count_once():
    # One object, ONE dimension, measured identically on three
    # frames: three repeats of a single ruler.  The combined
    # solve must still refuse -- repetition is not a second
    # ruler (the naive pool would accept on the repeats alone).
    frames = [_panel_frame(f"frame_{i:06d}.jpg", seed=i)
              for i in (1, 2, 3)]
    rep = ar.auto_solve_rulers_multiframe(
        frames, _panel_objects(("width",)))
    assert rep["multiframe"] is True
    assert len(rep["frames"]) == 3
    assert len(rep["ruler_groups"]) == 1
    group = rep["ruler_groups"][0]
    assert group["frames"] == [f["frame"] for f in frames]
    assert len(rep["observations"]) == 1
    assert rep["verdict"] == "rejected"
    assert "only 1 usable ruler" in rep["solve"]["reasons"][0]


def test_multiframe_median_kills_a_wild_repeat():
    # The third frame's map is scaled by 2, so its spans double;
    # the group's median span stays at the honest frames' span.
    good = _panel_frame("frame_000001.jpg")
    frames = [good, _panel_frame("frame_000002.jpg", seed=1),
              _panel_frame("frame_000003.jpg", scale=2.0, seed=2)]
    rep = ar.auto_solve_rulers_multiframe(
        frames, _panel_objects(("width",)))
    group = rep["ruler_groups"][0]
    single = ar.auto_solve_rulers(
        good["point_map"], good["detections"],
        _panel_objects(("width",)))
    honest_span = single["observations"][0]["relative_span"]
    assert group["median_span"] == pytest.approx(honest_span,
                                                  rel=0.02)
    assert max(group["spans"]) > 1.9 * honest_span
    assert group["representative_frame"] != "frame_000003.jpg"


def test_multiframe_solve_accepts_distinct_rulers():
    # Two dimensions of one object on two frames: two ruler
    # groups, each with two repeats, and the combined solve
    # accepts at the synthetic maps' true scale of 1.0.
    frames = [_panel_frame("frame_000001.jpg"),
              _panel_frame("frame_000002.jpg", seed=1)]
    rep = ar.auto_solve_rulers_multiframe(frames, _panel_objects())
    assert len(rep["ruler_groups"]) == 2
    assert all(len(g["frames"]) == 2 for g in rep["ruler_groups"])
    assert rep["verdict"] == "accepted"
    assert rep["solve"]["scale_m_per_unit"] == pytest.approx(
        1.0, rel=0.035)


def test_multiframe_unavailable_frame_is_recorded_not_fatal():
    frames = [_panel_frame("frame_000001.jpg"),
              {"frame": "frame_000002.jpg", "point_map": None,
               "detections": {"available": False,
                              "reason": "frame image not found",
                              "detections": []}}]
    rep = ar.auto_solve_rulers_multiframe(frames, _panel_objects())
    row = rep["frames"][1]
    assert row["detection_available"] is False
    assert row["detection_reason"] == "frame image not found"
    assert row["objects"] == {}
    # The good frame still contributes both groups.
    assert len(rep["ruler_groups"]) == 2



# ---------------------------------------------------------------------------
# Iteration 25: the suspect override on the colour-outline
# route.  The fixture is a panel whose surface carries a
# smooth bump (the pipeline mesh's lumpiness, in miniature):
# both footprint routes trip the suspect diagnostic at a
# residual ratio of about 0.057 while their spans stay
# accurate and self-consistent, so the ONLY gate between the
# panel and a solve is the suspect flag.  detect_outline is
# stubbed to the panel's true corners -- the stub stands in
# for the detector environment so the pooling rule can be
# unit-tested offline; the live gated tests exercise the real
# outline path unmocked.
# ---------------------------------------------------------------------------

def _lumpy_panel_map(seed=0, amp=0.045):
    """_synthetic_rectangle_map with a smooth surface bump.

    The bump follows the fixture's own plane coordinates (zero
    at the edges, ``amp`` at the centre, displaced along the
    plane normal, object points only), so the footprint spans
    survive while the plane residual ratio rises to about
    0.057 -- the pipeline mesh's reading.
    """
    point_map, corners, width, depth = _synthetic_rectangle_map(
        True, seed=seed)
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
    rel = point_map - centre
    pu, pv = rel @ axis_u, rel @ axis_v
    on_obj = np.abs(rel @ normal) < 0.15
    bump = amp * np.sin(np.pi * np.clip(pu / width + 0.5, 0, 1)) \
        * np.sin(np.pi * np.clip(pv / depth + 0.5, 0, 1))
    return (point_map + np.where(on_obj[..., None],
                                 normal * bump[..., None], 0.0),
            corners, width, depth)


def _stub_outline(corners):
    def fake_detect_outline(image_path, box=None, prompt=None):
        return {"available": True, "found": True,
                "quad": corners, "truncated": False,
                "candidates": [{"quad": corners,
                                "truncated": False,
                                "selection": {"rule": "incumbent"}}]}
    return fake_detect_outline


def _lumpy_frame(name, seed=0, scale=1.0):
    point_map, corners, _w, _d = _lumpy_panel_map(seed=seed)
    detections = {
        "available": True,
        "image": "lumpy-frame.jpg",
        "image_size": [320, 240],
        "detections": [{
            "label": "panel",
            "boxes_xyxy": [_loose_box(corners)],
            "scores": [0.40],
        }],
    }
    return {"frame": name, "point_map": point_map * scale,
            "detections": detections}, corners


def test_suspect_override_single_frame_still_rejected(monkeypatch):
    frame, corners = _lumpy_frame("frame_000001.jpg")
    monkeypatch.setattr(ar, "detect_outline",
                        _stub_outline(corners))
    rep = ar.auto_solve_rulers(frame["point_map"],
                               frame["detections"],
                               _panel_objects())
    # Both routes measure the panel; both trip the suspect
    # flag; the single-frame path has no repeat evidence and
    # the outcome is the honest rejection it has always been,
    # with the blocked winner recorded and the reason naming
    # the missing repeat.
    assert rep["verdict"] == "rejected"
    assert rep["observations"] == []
    row = rep["objects"][0]
    attempt = row["outline"]["attempts"][0]
    blocked = attempt["suspect_blocked"]
    assert blocked["spans"]["width"] == pytest.approx(0.30,
                                                     rel=0.03)
    assert blocked["spans"]["depth"] == pytest.approx(0.20,
                                                     rel=0.04)
    assert blocked["implied_scale_spread_log"] < 0.05
    assert blocked["plane_residual_rel"] > ar.SUSPECT_RESIDUAL_REL
    assert "repeat rule" in attempt["reason"]
    assert "no repeat evidence" in attempt["reason"]
    # And through the multi-frame entry point with one frame,
    # the override evaluation records the refusal.
    multi = ar.auto_solve_rulers_multiframe([frame],
                                            _panel_objects())
    assert multi["verdict"] == "rejected"
    assert multi["ruler_groups"] == []
    record = multi["outline_suspect_overrides"][0]
    assert record["applied"] is False
    assert "repeats on 1 frame" in record["reason"]


def test_suspect_override_repeated_frames_solve(monkeypatch):
    frames = []
    corners = None
    for i, seed in enumerate((0, 1)):
        frame, corners = _lumpy_frame(f"frame_00000{i + 1}.jpg",
                                      seed=seed)
        frames.append(frame)
    monkeypatch.setattr(ar, "detect_outline",
                        _stub_outline(corners))
    rep = ar.auto_solve_rulers_multiframe(frames,
                                          _panel_objects())
    record = rep["outline_suspect_overrides"][0]
    assert record["applied"] is True, record
    assert record["frames"] == [f["frame"] for f in frames]
    assert all(v < ar.OUTLINE_SUSPECT_OVERRIDE_MAX_REPEAT_LOG
               for v in record["span_agreement_log"].values())
    groups = {(g["object"], g["dimension"]): g
              for g in rep["ruler_groups"]}
    assert set(groups) == {("synthetic panel", "width"),
                           ("synthetic panel", "depth")}
    for group in groups.values():
        override = group["suspect_override"]
        assert override is not None
        assert override["frames"] == record["frames"]
        assert group["routes"] == ["colour-outline"]
    assert rep["verdict"] == "accepted", rep["solve"]
    assert rep["solve"]["scale_m_per_unit"] == pytest.approx(
        1.0, rel=0.04)
    assert all("suspect outline overridden"
               in obs["name"] for obs in rep["observations"])
    # The per-frame table marks the attempts the override used.
    for row in rep["frames"]:
        attempts = row["objects"]["panel"]["outline_attempts"]
        assert any(att.get("suspect_overridden")
                   for att in attempts)


def test_suspect_override_disagreeing_repeats_refused(monkeypatch):
    frames = []
    corners = None
    for name, scale in (("frame_000001.jpg", 1.0),
                        ("frame_000002.jpg", 1.1)):
        frame, corners = _lumpy_frame(name, seed=0, scale=scale)
        frames.append(frame)
    monkeypatch.setattr(ar, "detect_outline",
                        _stub_outline(corners))
    rep = ar.auto_solve_rulers_multiframe(frames,
                                          _panel_objects())
    record = rep["outline_suspect_overrides"][0]
    assert record["applied"] is False
    assert "repeats disagree" in record["reason"]
    assert rep["ruler_groups"] == []
    assert rep["verdict"] == "rejected"


def test_suspect_override_inconsistent_winner_refused(monkeypatch):
    # The depth size is stated at 0.85 of the panel's true
    # depth, so each frame's winner implies scales spread
    # about 0.15 in log space: under the iteration-21 ceiling
    # (the suspect flag is what blocks it in the single-frame
    # path) but above the override's tighter bound.  Repetition
    # cannot rescue a winner that does not agree with itself.
    frames = []
    corners = None
    for i, seed in enumerate((0, 1)):
        frame, corners = _lumpy_frame(f"frame_00000{i + 1}.jpg",
                                      seed=seed)
        frames.append(frame)
    monkeypatch.setattr(ar, "detect_outline",
                        _stub_outline(corners))
    objects = _panel_objects()
    objects[0]["dimensions"][1]["lookup"] = {
        "known_size_m": 0.20 * 0.85, "known_sigma_log": 0.01}
    rep = ar.auto_solve_rulers_multiframe(frames, objects)
    record = rep["outline_suspect_overrides"][0]
    assert record["applied"] is False
    assert "above the override bound" in record["reason"]
    assert rep["ruler_groups"] == []
    assert rep["verdict"] == "rejected"


def test_detection_check_failure_expires(monkeypatch, tmp_path):
    # Iteration 17: a failed detector check is cached only for
    # the negative TTL -- a server started before the detector
    # environment existed recovers once it appears -- while a
    # verified check is cached for the life of the process.
    env_dir = tmp_path / "detect-env"
    (env_dir / "bin").mkdir(parents=True)
    (env_dir / "bin" / "python").write_text("", encoding="ascii")
    monkeypatch.setenv("ACCIDENTAL_RULERS_DETECT_DIR", str(env_dir))
    ar._detection_check_cache.clear()
    ar._detection_check_failures.clear()
    calls = []

    def failing(args, timeout):
        calls.append(1)
        raise ar.DetectionFailure("boom")

    monkeypatch.setattr(ar, "_run_detection_runner", failing)
    out = ar.detection_check()
    assert out["verified"] is False and len(calls) == 1
    out = ar.detection_check()
    assert out["verified"] is False and len(calls) == 1  # cached failure

    stamp, cached = ar._detection_check_failures[str(env_dir)]
    ar._detection_check_failures[str(env_dir)] = (
        stamp - ar.DETECTION_CHECK_NEGATIVE_TTL_S - 1.0, cached)

    def ok(args, timeout):
        calls.append(1)
        return {"ok": True, "model": "stub"}

    monkeypatch.setattr(ar, "_run_detection_runner", ok)
    out = ar.detection_check()
    assert out["verified"] is True and len(calls) == 2  # retried, recovered
    out = ar.detection_check()
    assert out["verified"] is True and len(calls) == 2  # success cached
    ar._detection_check_cache.clear()
    ar._detection_check_failures.clear()


# ---------------------------------------------------------------------------
# Iteration 19: the bounded-rectangle fit.  The fixtures mirror
# the measured keyboard failure (iterations 17 and 18): a
# long, thin planar object whose top is warped at the
# several-millimetre level, sitting on a desk whose depth
# readings are a broad smear -- the desk plane tilted a few
# degrees against the object's, reading 5 mm behind it (the smeared offset iteration 18
# measured on the real frames), with
# per-pixel noise several times the object's -- so the box
# route's on-plane selection merges object and desk and the
# merged short extent reads about half again the object's true
# depth.  The object fills about a third of its loose detector
# box.  On these fixtures the rectangle fit recovers the known
# extents from the same selected set the merged extents are
# read from; on the real capture frames it does not (it reads
# a dense core of the board instead -- see ACCIDENTAL_RULERS.md,
# iteration 19), and the box route therefore keeps it advisory
# wherever the edge-line estimator works.
# ---------------------------------------------------------------------------


def _synthetic_keyboard_map(seed=0, truncate=False):
    """A keyboard-like 0.42 x 0.13 m warped rectangle on a smeared
    tilted desk, raycast per pixel.  With ``truncate`` the object
    is shifted so its +u end leaves the frame.  Returns
    (point_map, corners, width, depth)."""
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
    centre = np.array([0.25 if truncate else 0.0, 0.02, 0.85])
    width, depth = 0.42, 0.13
    ys, xs = np.mgrid[0:img_h, 0:img_w]
    dirs = np.stack([(xs - cx) / fx, (ys - cy) / fy,
                     np.ones_like(xs, dtype=float)], axis=-1)

    def intersect(plane_centre, plane_normal):
        t = (plane_centre @ plane_normal) / (dirs @ plane_normal)
        return dirs * t[..., None]

    obj = intersect(centre, normal)
    rel = obj - centre
    pu, pv = rel @ axis_u, rel @ axis_v
    inside = (np.abs(pu) <= width / 2) & (np.abs(pv) <= depth / 2)
    # Desk: a plane reading 5 mm behind the object's top at the
    # centre (the smeared offset iteration 18 measured),
    # tilted 3 degrees against it around the object's long axis,
    # read with a broad per-pixel smear.
    tilt = np.radians(3.0)
    desk_normal = rot @ np.array(
        [0, np.sin(tilt), np.cos(tilt)])
    desk_centre = centre - normal * 0.005
    desk = intersect(desk_centre, desk_normal)
    desk = desk + rng.normal(0, 0.004, desk.shape)
    # Object top: coherent warp at the 3 mm level plus fine noise.
    warp = 0.003 * np.sin(np.pi * (pv / depth + 0.5) * 1.3)
    obj = obj + normal * warp[..., None]
    obj = obj + rng.normal(0, 0.0008, obj.shape)
    point_map = np.where(inside[..., None], obj, desk)
    # Mixed pixels within 1.2 px of the silhouette blend halfway
    # toward the desk point on the same ray.
    scale = fx / obj[..., 2]
    margin = np.minimum((width / 2 - np.abs(pu)) * scale,
                        (depth / 2 - np.abs(pv)) * scale)
    blend = np.where(np.abs(margin) < 1.2, 0.5, 0.0)[..., None]
    point_map = point_map * (1 - blend) + desk * blend
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        corner3 = centre + axis_u * sx * width / 2 \
            + axis_v * sy * depth / 2
        proj = (corner3[0] / corner3[2] * fx + cx,
                corner3[1] / corner3[2] * fy + cy)
        best = None
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                px, py = int(round(proj[0])) + dx, \
                    int(round(proj[1])) + dy
                if 0 <= px < img_w and 0 <= py < img_h \
                        and inside[py, px]:
                    d2 = (px - proj[0]) ** 2 + (py - proj[1]) ** 2
                    if best is None or d2 < best[0]:
                        best = (d2, (px, py))
        corners.append(best[1] if best else
                       (int(round(proj[0])), int(round(proj[1]))))
    return point_map, corners, width, depth


def test_rectangle_fit_recovers_keyboard_fixture():
    point_map, corners, width, depth = _synthetic_keyboard_map()
    res = ar.box_spans_from_point_map(
        point_map, _loose_box(corners, margin=10))
    # The merged-cluster measurement reproduces the measured
    # failure: its short extent is the merged band's, well over
    # the object's true depth.
    assert res["span_short_trimmed"] > 1.25 * depth
    fit = res["rectangle_fit"]
    assert fit is not None
    spans = sorted((fit["span_axis0"], fit["span_axis1"]),
                   reverse=True)
    assert spans[0] == pytest.approx(width, rel=0.10)
    assert spans[1] == pytest.approx(depth, rel=0.10)
    # Materially better than the merged extents on the short axis.
    assert abs(spans[1] / depth - 1) < 0.5 * (
        res["span_short_trimmed"] / depth - 1)


def test_rectangle_fit_flags_truncated_axis():
    point_map, corners, width, depth = _synthetic_keyboard_map(
        truncate=True)
    res = ar.box_spans_from_point_map(
        point_map, _loose_box(corners, margin=10))
    fit = res["rectangle_fit"]
    assert fit is not None
    spans = {"span_axis0": fit["span_axis0"],
             "span_axis1": fit["span_axis1"]}
    long_axis = max(spans, key=spans.get)
    short_axis = min(spans, key=spans.get)
    # The end that leaves the frame is flagged, not invented;
    # the short axis is fully observed and still recovered.
    assert fit["truncated_" + long_axis.replace("span_", "")] \
        is True
    assert fit["truncated_" + short_axis.replace("span_", "")] \
        is False
    assert spans[short_axis] == pytest.approx(depth, rel=0.10)


def test_fit_bounded_rectangle_direct_point_set():
    rng = np.random.default_rng(7)
    theta = np.radians(25.0)
    rot_m = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]])
    obj = np.stack([rng.uniform(-0.21, 0.21, 2600),
                    rng.uniform(-0.065, 0.065, 2600)], axis=1)
    back = np.stack([rng.uniform(-0.30, 0.30, 1400),
                     rng.uniform(-0.22, 0.22, 1400)], axis=1)
    pts = np.vstack([obj, back]) @ rot_m.T
    w = np.concatenate([np.ones(len(obj)),
                        np.full(len(back), 0.5)])
    fit = ar._fit_bounded_rectangle(pts, w)
    assert fit is not None
    spans = sorted((fit["span_axis0"], fit["span_axis1"]),
                   reverse=True)
    assert spans[0] == pytest.approx(0.42, rel=0.06)
    assert spans[1] == pytest.approx(0.13, rel=0.06)
    assert fit["truncated_axis0"] is False
    assert fit["truncated_axis1"] is False


# ---------------------------------------------------------------------------
# Iteration 20: the colour-outline segment selection.  The
# selection lives in detection_runner.py (the detector-side
# runner) and uses only the standard library, so these tests
# import it directly and feed it synthetic segment lists
# generated from known quadrilaterals -- a perspective-skewed
# rectangle, interior texture lines parallel to its edges (the
# keyboard's keycap rows and columns), jitter, and distractor
# segments.  The image-to-segments step (OpenCV LSD) is covered
# in the detector-environment tests.
# ---------------------------------------------------------------------------

import detection_runner as dr  # noqa: E402


def _edge_segments(p, q, rng, pieces=4, jitter=0.5):
    """Split edge p->q into sub-segments, modelling a line
    detector's output: the edge's line is perturbed once (its
    endpoints shift by up to 2 px), then the pieces are
    near-collinear along the perturbed line."""
    p = (p[0] + rng.normal(0, 2.0), p[1] + rng.normal(0, 2.0))
    q = (q[0] + rng.normal(0, 2.0), q[1] + rng.normal(0, 2.0))
    out = []
    ts = np.linspace(0.0, 1.0, pieces + 1)
    pts = []
    for t in ts:
        x = p[0] + (q[0] - p[0]) * t + rng.normal(0, jitter)
        y = p[1] + (q[1] - p[1]) * t + rng.normal(0, jitter)
        pts.append((x, y))
    for a, b in zip(pts, pts[1:]):
        out.append([a[0], a[1], b[0], b[1]])
    return out


def _synthetic_outline_segments(corners, rng, truncated=False):
    """Segments for a skewed quad: its edges, interior lines
    parallel to both axes, and random distractors."""
    segs = []
    edges = [(0, 1), (1, 2), (3, 0)] if truncated else \
        [(0, 1), (1, 2), (2, 3), (3, 0)]
    for i, j in edges:
        ln = math.hypot(corners[j][0] - corners[i][0],
                        corners[j][1] - corners[i][1])
        segs += _edge_segments(corners[i], corners[j], rng,
                               pieces=max(2, int(ln / 55)))
    c = np.array(corners, dtype=float)
    # Interior lines parallel to the long edges (fractions of
    # the way across the short axis).
    for f in (0.3, 0.55, 0.8):
        a = c[0] + (c[1] - c[0]) * f
        b = c[3] + (c[2] - c[3]) * f
        segs += _edge_segments(a, b, rng, pieces=4)
    # Interior lines parallel to the short edges.
    for f in (0.35, 0.7):
        a = c[0] + (c[3] - c[0]) * f
        b = c[1] + (c[2] - c[1]) * f
        segs += _edge_segments(a, b, rng, pieces=3)
    # Distractors: short segments at unrelated angles, spread
    # over the box region.
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    for _ in range(14):
        x = rng.uniform(min(xs), max(xs))
        y = rng.uniform(min(ys), max(ys))
        ang = rng.uniform(0, math.pi)
        ln = rng.uniform(35, 80)
        segs.append([x, y, x + ln * math.cos(ang),
                     y + ln * math.sin(ang)])
    rng.shuffle(segs)
    return segs


def _corner_errors(quad, corners):
    return [math.hypot(q[0] - c[0], q[1] - c[1])
            for q, c in zip(quad, corners)]


def test_outline_selection_full_quad():
    rng = np.random.default_rng(20)
    # A perspective-skewed rectangle, about 2.6 : 1.
    corners = [(640, 110), (450, 150), (520, 650), (710, 610)]
    box = [420, 80, 740, 680]
    segs = _synthetic_outline_segments(corners, rng)
    res, reason = dr.select_outline_quad(segs, box, (1000, 700))
    assert res is not None, reason
    assert res["truncated"] is False
    # The selection may start at either end edge (both are
    # visible and comparable in strength); what the footprint
    # relies on is the corner set and that the first edge is
    # one of the short end edges.
    for q in res["quad"]:
        assert min(math.hypot(q[0] - c[0], q[1] - c[1])
                   for c in corners) < 8.0, q
    for c in corners:
        assert min(math.hypot(q[0] - c[0], q[1] - c[1])
                   for q in res["quad"]) < 8.0, c
    first = math.hypot(res["quad"][1][0] - res["quad"][0][0],
                       res["quad"][1][1] - res["quad"][0][1])
    assert first == pytest.approx(194.0, abs=12.0)


def test_outline_selection_truncated_quad():
    rng = np.random.default_rng(21)
    # The far end leaves the frame: no segments for edge 2->3,
    # and corners 2/3 sit below the image.  The selected quad
    # must run the long edges to the box boundary instead.
    corners = [(640, 110), (450, 150), (530, 830), (720, 790)]
    box = [420, 80, 750, 700]
    segs = _synthetic_outline_segments(corners, rng, truncated=True)
    res, reason = dr.select_outline_quad(segs, box, (1000, 700))
    assert res is not None, reason
    assert res["truncated"] is True
    errs = _corner_errors(res["quad"][:2], corners[:2])
    assert max(errs) < 8.0, errs
    # The far corners lie on the box's bottom boundary, on the
    # drawn long edges' lines (checked by their distance to the
    # edge lines through corners 1->2 and 3->0).
    for q, a, b in ((res["quad"][2], corners[1], corners[2]),
                    (res["quad"][3], corners[3], corners[0])):
        assert q[1] == pytest.approx(box[3], abs=1.0)
        d = np.array(b, dtype=float) - np.array(a, dtype=float)
        rel = np.array(q, dtype=float) - np.array(a, dtype=float)
        dist = abs(d[0] * rel[1] - d[1] * rel[0]) / np.linalg.norm(d)
        assert dist < 6.0, (q, dist)


def test_outline_selection_rejects_unstructured_segments():
    rng = np.random.default_rng(22)
    segs = []
    for _ in range(30):
        x, y = rng.uniform(450, 710), rng.uniform(110, 650)
        ln = rng.uniform(35, 80)
        segs.append([x, y, x + ln, y])  # all one direction, one line family
    res, reason = dr.select_outline_quad(segs, [420, 80, 740, 680],
                                         (1000, 700))
    assert res is None
    assert reason


def test_detect_outline_without_environment_is_honest(monkeypatch):
    monkeypatch.delenv("ACCIDENTAL_RULERS_DETECT_DIR", raising=False)
    out = ar.detect_outline("frame.jpg", box=[0, 0, 10, 10])
    assert out["available"] is False
    assert out["found"] is False
    assert "not configured" in out["reason"]


# ---------------------------------------------------------------------------
# Iteration 23: outline candidate generation and the containment
# rule.  The fixture below mirrors the segment field measured
# on the pipeline photograph (see ACCIDENTAL_RULERS.md,
# iteration 23): one long edge of the object is merged with a
# collinear neighbour edge into a group so strong that the
# incumbent's 30-percent qualifying floor discards the object's
# other long edge (drawn partially, as a weak group between the
# candidate floor and the qualifying floor), and an interior
# line parallel to the long edges -- stronger than the weak
# edge -- becomes the incumbent's second long edge.  The
# candidate generation must still propose the true pairing.
# ---------------------------------------------------------------------------


def _mesh_pattern_segments(rng):
    """Segments mirroring the pipeline photograph's field.

    The quad is the full-quad fixture's.  Its long edges are
    (1, 2) and (3, 0).  Edge (1, 2) is drawn twice at a small
    offset (the merged neighbour), edge (3, 0) only over its
    middle stretch (the weak true edge), and an interior line
    parallel to the long edges at 55 percent of the way across
    is drawn in full (the interior line the incumbent picks
    instead).
    """
    corners = [(640, 110), (450, 150), (520, 650), (710, 610)]
    c = [np.array(p, dtype=float) for p in corners]
    segs = []
    # The short (end) edges, in full.
    segs += _edge_segments(corners[0], corners[1], rng, pieces=4)
    segs += _edge_segments(corners[2], corners[3], rng, pieces=4)
    # Long edge (1, 2), drawn in four passes, two of them
    # offset by 4 px along the short direction (the merged
    # neighbour edge, inside the grouping gap): one group of
    # about four times the edge's length, and -- as in a real
    # line detector's output -- many segment endpoints tiling
    # to the corners.
    off = (c[0] - c[1]) / np.linalg.norm(c[0] - c[1]) * 4.0
    for pieces, shift in ((9, 0.0), (7, 0.0), (9, 4.0), (7, 4.0)):
        o = off * (shift / 4.0)
        segs += _edge_segments(tuple(c[1] + o), tuple(c[2] + o),
                               rng, pieces=pieces)
    # Long edge (3, 0), middle stretch only, two passes: about
    # 45 percent of the edge's length twice over -- between
    # the candidate floor and the qualifying floor.
    a = c[3] + (c[0] - c[3]) * 0.28
    b = c[3] + (c[0] - c[3]) * 0.73
    segs += _edge_segments(tuple(a), tuple(b), rng, pieces=4)
    segs += _edge_segments(tuple(a + off * 0.5), tuple(b + off * 0.5),
                           rng, pieces=4)
    # The interior line at 55 percent across, two passes: about
    # half the merged group's length, comfortably over the
    # qualifying floor.
    a = c[1] + (c[0] - c[1]) * 0.55
    b = c[2] + (c[3] - c[2]) * 0.55
    segs += _edge_segments(tuple(a), tuple(b), rng, pieces=9)
    segs += _edge_segments(tuple(a), tuple(b), rng, pieces=7)
    rng.shuffle(segs)
    return segs, corners


def _quad_set_error(quad, corners):
    """Worst corner distance between two quads, as sets."""
    return max(
        max(min(math.hypot(q[0] - c[0], q[1] - c[1])
                for c in corners) for q in quad),
        max(min(math.hypot(q[0] - c[0], q[1] - c[1])
                for q in quad) for c in corners))


def test_outline_candidates_recover_the_true_pairing():
    rng = np.random.default_rng(23)
    segs, corners = _mesh_pattern_segments(rng)
    box = [420, 80, 740, 680]
    incumbent, reason = dr.select_outline_quad(segs, box, (1000, 700))
    assert incumbent is not None, reason
    # The incumbent picks the interior line: its quad is far
    # from the true corners on that side.
    assert _quad_set_error(incumbent["quad"], corners) > 30.0
    candidates, reason = dr.select_outline_quads(
        segs, box, (1000, 700))
    assert candidates, reason
    # The incumbent is always the first candidate, unchanged.
    assert candidates[0]["quad"] == incumbent["quad"]
    assert candidates[0]["selection"]["rule"] == "incumbent"
    # And the true pairing is among the candidates.
    best = min(_quad_set_error(c["quad"], corners)
               for c in candidates[1:])
    assert best < 10.0, [(c["selection"], c["quad"])
                         for c in candidates]


def test_outline_candidates_first_is_incumbent_on_clean_field():
    rng = np.random.default_rng(20)
    corners = [(640, 110), (450, 150), (520, 650), (710, 610)]
    box = [420, 80, 740, 680]
    segs = _synthetic_outline_segments(corners, rng)
    incumbent, reason = dr.select_outline_quad(segs, box, (1000, 700))
    assert incumbent is not None, reason
    candidates, reason = dr.select_outline_quads(
        segs, box, (1000, 700))
    assert candidates, reason
    assert candidates[0]["quad"] == incumbent["quad"]
    # No duplicate quadrilaterals.
    keys = [tuple(tuple(q) for q in c["quad"]) for c in candidates]
    assert len(keys) == len(set(keys))
    assert len(candidates) <= dr.MAX_OUTLINE_CANDIDATES


def test_quad_coverage_containment():
    outer = [[0, 0], [100, 0], [100, 100], [0, 100]]
    inner = [[10, 10], [60, 10], [60, 60], [10, 60]]
    assert ar._quad_coverage(inner, outer) == pytest.approx(1.0)
    # Reversed winding on both quads: the same answer.
    assert ar._quad_coverage(inner[::-1], outer[::-1]) == \
        pytest.approx(1.0)
    disjoint = [[200, 200], [260, 200], [260, 260], [200, 260]]
    assert ar._quad_coverage(disjoint, outer) == pytest.approx(0.0)
    half = [[50, 10], [150, 10], [150, 60], [50, 60]]
    assert ar._quad_coverage(half, outer) == pytest.approx(0.5,
                                                          abs=0.02)


# ---------------------------------------------------------------------------
# Hole-tolerant corner sampling (iteration 22)
#
# A footprint corner whose bilinear sample touches a point-map
# hole used to poison the fitted axes with NaN and fail the whole
# measurement downstream ("SVD did not converge" from the warp
# analysis), even when the corner's own pixel is valid -- the
# pipeline mesh's automatic outline failure in iteration 21.
# _corner_point repairs the sample from the nearest finite
# pixel of its own bilinear cell and the measurement records
# the substitution; a corner whose whole cell is holes still
# raises, and with no hole in a corner's cell the sample is the
# bilinear one, exactly as before.
# ---------------------------------------------------------------------------


def _flat_map(size=30):
    ys, xs = np.mgrid[0:size, 0:size]
    return np.stack([xs * 0.01, ys * 0.01,
                     np.full_like(xs, 1.0, dtype=float)],
                    axis=-1).astype(float)


def test_corner_point_bilinear_when_finite():
    point_map = _flat_map()
    point, sub_px = ar._corner_point(point_map, (10.3, 12.6))
    assert sub_px is None
    assert point == pytest.approx(
        ar._bilinear_sample(point_map, (10.3, 12.6)))


def test_corner_point_substitutes_nearest_finite_pixel():
    point_map = _flat_map()
    # Two of the four bilinear neighbours of (10.3, 12.6) are
    # holes; the corner pixel itself and the other neighbours are
    # valid -- the rendered-mesh failure shape.
    point_map[12, 11] = np.nan
    point_map[13, 11] = np.nan
    assert not np.all(np.isfinite(
        ar._bilinear_sample(point_map, (10.3, 12.6))))
    point, sub_px = ar._corner_point(point_map, (10.3, 12.6))
    # The nearest finite pixel to (10.3, 12.6) is (10, 13).
    assert sub_px == pytest.approx(0.5)
    assert point == pytest.approx(point_map[13, 10])


def test_corner_point_raises_when_bilinear_cell_is_all_holes():
    point_map = _flat_map(size=60)
    point_map[5:55, 5:55] = np.nan
    with pytest.raises(ValueError, match="bilinear neighbour"):
        ar._corner_point(point_map, (30.0, 30.0))


def test_rectangle_holed_corner_measures_with_substitution():
    point_map, corners, width, depth = _synthetic_rectangle_map(False)
    clean = ar.rectangle_spans_from_point_map(point_map, corners)
    assert clean["corner_substitutions"] == []

    # Move corner 0 to a fractional position and knock out the one
    # bilinear neighbour its sample leans on diagonally, leaving
    # the corner pixel itself valid.
    cx, cy = corners[0]
    frac_corners = [(cx + 0.4, cy + 0.3)] + list(corners[1:])
    holed = point_map.copy()
    holed[cy + 1, cx + 1] = np.nan
    assert not np.all(np.isfinite(
        ar._bilinear_sample(holed, frac_corners[0])))
    result = ar.rectangle_spans_from_point_map(holed, frac_corners)
    assert result["corner_substitutions"] == [
        {"corner": 0, "distance_px": pytest.approx(0.5)}]
    assert result["span_a"] == pytest.approx(width, rel=0.03)
    assert result["span_b"] == pytest.approx(depth, rel=0.03)
    # The same fractional outline on the unholed map needs no
    # substitution and reads the same spans.
    twin = ar.rectangle_spans_from_point_map(point_map, frac_corners)
    assert twin["corner_substitutions"] == []
    assert result["span_a"] == pytest.approx(twin["span_a"], rel=0.01)
    assert result["span_b"] == pytest.approx(twin["span_b"], rel=0.01)


def test_polygon_holed_corner_records_substitution():
    point_map, corners, width, depth = _synthetic_rectangle_map(False)
    cx, cy = corners[0]
    frac_corners = [(cx + 0.4, cy + 0.3)] + list(corners[1:])
    holed = point_map.copy()
    holed[cy + 1, cx + 1] = np.nan
    result = ar.polygon_spans_from_point_map(holed, frac_corners)
    assert result["corner_substitutions"] == [
        {"corner": 0, "distance_px": pytest.approx(0.5)}]
    assert result["spans"][0] == pytest.approx(width, rel=0.04)
    assert result["spans"][1] == pytest.approx(depth, rel=0.04)


# ---------------------------------------------------------------------------
# Iteration 29: the cloud projection renderer
# (render_point_map_from_points) -- a synthetic point grid
# through a pinhole camera, offline.  The renderer is a
# point-map builder only: every filled pixel carries a cloud
# point itself, the nearest along the pixel wins, and the
# ordinary footprint machinery reads the result.
# ---------------------------------------------------------------------------


def _synthetic_cloud_plane():
    """A 0.60 x 0.40 point grid on the plane z = 2 (camera units)."""
    xs = np.arange(-0.30, 0.3001, 0.005)
    ys = np.arange(-0.20, 0.2001, 0.005)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([xx.ravel(), yy.ravel(),
                     np.full(xx.size, 2.0)], axis=1)


_CLOUD_CAM = dict(qvec=np.array([1.0, 0.0, 0.0, 0.0]),
                  tvec=np.zeros(3), model=1,
                  params=np.array([500.0, 500.0, 320.0, 240.0]),
                  width=640, height=480)


def test_cloud_projection_zbuffer_and_coverage():
    points = np.vstack([_synthetic_cloud_plane(),
                        [[0.0, 0.0, 1.0]]])
    pmap = ar.render_point_map_from_points(
        points, splat_radius=0, **_CLOUD_CAM)
    assert pmap.shape == (480, 640, 3)
    # The nearer point on the centre ray wins the centre
    # pixel over the plane behind it.
    assert list(pmap[240, 320]) == [0.0, 0.0, 1.0]
    finite = np.all(np.isfinite(pmap), axis=2)
    # The plane projects to about 150 x 100 px of the
    # 640 x 480 grid; at radius 0 the filled pixels are the
    # projected points themselves (about 5 percent).
    assert 0.03 < finite.mean() < 0.07
    # Every filled pixel carries a cloud point exactly: the
    # depths present are the two the fixture contains.
    assert set(np.unique(pmap[finite][:, 2])) <= {1.0, 2.0}


def test_cloud_projection_spans_and_splat():
    points = _synthetic_cloud_plane()
    raw = ar.render_point_map_from_points(
        points, splat_radius=0, **_CLOUD_CAM)
    splatted = ar.render_point_map_from_points(
        points, splat_radius=2, **_CLOUD_CAM)

    def cov(m):
        return float(np.all(np.isfinite(m), axis=2).mean())

    assert cov(splatted) > cov(raw)
    # The plane's projected corners: u = 500 x / 2 + 320,
    # v = 500 y / 2 + 240 for x in +-0.30, y in +-0.20.
    corners = [(245, 190), (395, 190), (395, 290), (245, 290)]
    result = ar.rectangle_spans_from_point_map(splatted, corners)
    spans = sorted([result["span_a"], result["span_b"]])
    assert spans[0] == pytest.approx(0.40, rel=0.04)
    assert spans[1] == pytest.approx(0.60, rel=0.04)
    with pytest.raises(ValueError):
        ar.render_point_map_from_points(
            points, splat_radius=-1, **_CLOUD_CAM)

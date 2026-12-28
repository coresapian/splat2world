"""MCP server for accidental rulers: the agentic half of the MAGE method.

This is a Model Context Protocol server (stdio transport) that lives in
the splat2world repository and exposes the accidental-ruler workflow as
tools an agent calls.  The agent is the intelligence in the loop: it
formulates ruler queries, runs ``ruler_web_search``, reads the evidence
itself with ``ruler_fetch_page`` and ``ruler_extract_dimensions``,
decides which candidate values are the object's real size, and records
only confirmed values with ``ruler_record_evidence``.  The deterministic
library code in :mod:`accidental_rulers` (extraction parser,
distribution builder, log-space scale solver, span helper) does the
arithmetic; it never decides what is true.

Tools
-----
- ``ruler_web_search(query)`` -- free web search (no API key, no paid
  service): Wikipedia (English and German), GSMArena, Bing RSS and
  DuckDuckGo HTML backends; returns titles, URLs and snippets.
- ``ruler_fetch_page(url)`` -- fetch a page and return its plain text
  so the agent can read the evidence itself.
- ``ruler_extract_dimensions(text, dimension)`` -- deterministic
  candidate extraction from text the agent supplies (or a URL to fetch
  first).  Candidates are labelled by dimension kind where determinable
  and are NOT asserted to be true; the agent confirms them.
- ``ruler_record_evidence(object_name, dimension, value_m, source_url)``
  -- record one agent-confirmed size into the evidence store.
- ``ruler_size_distribution(object_name, dimension)`` -- build the
  log-space size distribution (Student's t / mixture / log-normal)
  from all recorded evidence for that object.
- ``ruler_solve_scale(observations)`` -- the log-space MAP scale
  solver with posterior-variance acceptance gate and outlier rejection.
- ``ruler_measure_span(point_map_path, p1, p2)`` -- relative 3D span
  between two image endpoints on a saved NumPy point map (.npy).
- ``ruler_measure_rectangle(point_map_path, corners)`` -- both spans
  of a rectangular planar ruler (four corners in perimeter order),
  measured as the footprint of its on-plane points on its fitted
  surface plane; far more accurate than corner chords when the
  corner pixels' depth is contaminated, which is the usual case
  on low-resolution depth maps.  The footprint tools also report
  a coherent-warp diagnostic and accept ``warp_aware`` (default
  auto): a coherently warped face -- a reconstruction bent into a
  saddle, which the planar footprint mis-measures -- is then
  re-measured through its fitted quadratic surface.  They also
  compute an edge-line estimator alongside the trimmed extents
  (each edge's position fitted from the boundary band of the
  selected points, extents taken over the fitted corners) and,
  in warp-aware mode, the arc-corrected trimmed spans (the
  trimmed extents scaled by the fitted surface's arc/chord
  factors).  The rectangle tool also computes coverage-supported
  spans (each span read as the separation between the opposite
  fitted edge lines over the range where both lines rest on
  genuine boundary slices, with a per-span support fraction),
  and accept ``estimator``: by default the coverage spans are
  the reported ones in warp-aware mode (edge-line span as the
  per-axis fallback), the edge-line spans next, and the trimmed
  extents in planar mode, with all of them always present in
  the result.
- ``ruler_propose_queries(labels)`` -- the manual-prompt candidate
  path: turn object labels seen in a scene into lookup queries.
- ``ruler_auto_solve(image_path, point_map_path, objects)`` --
  the closed loop: detect rulers in an image, measure every
  candidate box on a point map in its own principal-axis frame,
  arbitrate between candidates by implied-scale agreement, and
  solve -- no hand-picked corners anywhere.
- ``ruler_detect(image_path, prompts)`` -- the optional local
  detector (GroundingDINO in a separate environment, configured by
  the ACCIDENTAL_RULERS_DETECT_DIR environment variable): returns a
  bounding box per candidate label plus the propose-queries output
  per detected label.  Boxes are approximate starting outlines
  only; when the environment is not configured the tool reports
  that honestly instead of fabricating detections.
- ``ruler_detect_outline(image_path, box=None, prompt=None)`` --
  one object's outline from its colour-image edge lines (LSD
  segments inside the detector box, selected into a
  quadrilateral in the detector environment): the outline
  source ruler_auto_solve falls back to when an object's box
  measurement contributes nothing to the solve.

The evidence store and lookup cache live in the directory named by
the ACCIDENTAL_RULERS_DIR environment variable, or in
``~/.cache/splat2world/accidental_rulers`` by default.

Run with:  python3 accidental_rulers_mcp.py   (stdio MCP transport)
Requires the ``mcp`` package (official MCP Python SDK, v1 API).
"""

from __future__ import annotations

import os

import numpy as np
from mcp.server.fastmcp import FastMCP

import accidental_rulers as ar

STORE_DIR = os.environ.get("ACCIDENTAL_RULERS_DIR") or ar.default_cache_dir()

server = FastMCP("accidental-rulers")


def _store() -> str:
    os.makedirs(STORE_DIR, exist_ok=True)
    return STORE_DIR


@server.tool()
def ruler_web_search(query: str) -> dict:
    """Search the free web for a ruler object (no API key required).

    Returns result titles, URLs, snippets and which backend produced
    them, plus per-backend errors.  Use this to find specification
    pages, standards summaries or encyclopaedia articles that state the
    object's real physical size, then read the promising pages with
    ruler_fetch_page.
    """
    return ar.web_search(query)


@server.tool()
def ruler_fetch_page(url: str, max_chars: int = 30000) -> dict:
    """Fetch a web page and return its plain text for you to read.

    The text is the evidence: look for the object's stated dimensions,
    note which dimension kind each value belongs to, and beware sibling
    sizes (other variants, package dimensions) listed on the same page.
    """
    return ar.fetch_page(url, max_chars=max_chars)


@server.tool()
def ruler_extract_dimensions(
    text: str = "", url: str = "", dimension: str = ""
) -> dict:
    """Extract candidate physical dimensions from text, in metres.

    Supply either raw ``text`` (for example from ruler_fetch_page) or a
    ``url`` to fetch first.  Each candidate carries its value in
    metres, a dimension kind (height / width / diameter / depth /
    length) where the surrounding text determines it, and a context
    snippet.  Candidates are unverified: confirm the object's real size
    yourself before recording it with ruler_record_evidence.
    """
    source = url
    if not text and url:
        text = ar.fetch_page(url)["text"]
    if not text:
        return {"error": "supply text or a url", "mentions": []}
    mentions = [
        {
            "value_m": m.value_m,
            "kind": m.kind,
            "context": m.context,
            "source_url": m.source_url,
        }
        for m in ar.extract_dimensions(text, source)
        if not dimension or m.kind == dimension
    ]
    return {"source_url": source, "mentions": mentions}


@server.tool()
def ruler_record_evidence(
    object_name: str,
    dimension: str,
    value_m: float,
    source_url: str,
    note: str = "",
) -> dict:
    """Record one confirmed real-world size for an object, with its source.

    Only record values you have confirmed by reading the source page:
    the value must be the object's own size for the stated dimension
    kind, not a sibling variant or a package dimension (note variants
    in ``note`` when you record them under the same object name).
    Returns the stored record and the evidence count for the object.
    """
    record = ar.record_evidence(
        _store(), object_name, dimension, value_m, source_url, note
    )
    count = len(ar.list_evidence(_store(), object_name, dimension))
    return {"recorded": record, "evidence_count": count}


@server.tool()
def ruler_size_distribution(object_name: str, dimension: str) -> dict:
    """Build the log-space size distribution from recorded evidence.

    Agreeing values give a narrow Student's t; spread values give a
    log-normal; well-separated discrete size variants give a mixture
    whose components are listed, with the most-evidenced component as
    the reported median.  The result carries every source URL so the
    size can be audited.
    """
    try:
        dist = ar.distribution_from_evidence(_store(), object_name, dimension)
    except ar.LookupFailure as exc:
        return {"error": str(exc)}
    return dist.to_dict()


@server.tool()
def ruler_solve_scale(observations: list[dict]) -> dict:
    """Solve a scene's metric scale from ruler observations (MAP, gated).

    Each observation is an object with:
      name, relative_span (in the reconstruction's units),
      span_rel_uncertainty (optional, relative, e.g. 0.01),
    plus one size source:
      size_median_m (+ size_sigma_log, size_family) -- an explicit
        distribution, e.g. copied from ruler_size_distribution, or
      object (+ dimension) -- resolved from recorded evidence, or
      known_size_m (+ known_sigma_log, known_source).

    The solver combines rulers in log space, rejects outliers,
    re-solves, and only accepts the scale when the posterior standard
    deviation in log space is at most 0.05 (about 5 percent).  A
    rejected verdict withholds the scale: report it, do not use it.
    """
    built: list[ar.RulerObservation] = []
    failures: list[dict] = []
    for item in observations:
        obs = ar.RulerObservation(
            name=item["name"],
            query=item.get("object", item.get("query", "")),
            dimension=item.get("dimension", "height"),
            relative_span=float(item["relative_span"]),
            span_rel_uncertainty=float(item.get("span_rel_uncertainty", 0.0)),
            known_size_m=item.get("known_size_m"),
            known_sigma_log=float(item.get("known_sigma_log", 0.01)),
            known_source=item.get("known_source", ""),
        )
        if item.get("size_median_m"):
            obs.size = ar.SizeDistribution(
                query=obs.query or obs.name,
                dimension=obs.dimension,
                median_m=float(item["size_median_m"]),
                sigma_log=float(item.get("size_sigma_log", 0.02)),
                family=item.get("size_family", "student_t"),
                sources=item.get("sources", []),
                source_type="supplied",
            )
        elif item.get("object"):
            try:
                obs.size = ar.distribution_from_evidence(
                    _store(), item["object"], obs.dimension
                )
            except ar.LookupFailure as exc:
                failures.append({"name": obs.name, "reason": str(exc)})
                continue
        built.append(obs)
    result = ar.solve_scale(built)
    report = result.to_dict()
    report["rulers_rejected"] = failures + report["rulers_rejected"]
    return {
        "verdict": "accepted" if result.accepted else "rejected",
        **report,
    }


@server.tool()
def ruler_measure_span(
    point_map_path: str, p1: list[float], p2: list[float]
) -> dict:
    """Measure a relative 3D span between two image endpoints.

    ``point_map_path`` is a .npy file holding an H x W x 3 relative
    point map (the output format of monocular geometry models such as
    MoGe).  ``p1`` and ``p2`` are [x, y] pixel coordinates of the
    ruler's endpoints.  Returns the span in the map's relative units;
    combine it with a looked-up real size in ruler_solve_scale.
    """
    point_map = np.load(point_map_path, allow_pickle=False)
    span = ar.span_from_point_map(
        point_map, (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))
    )
    return {"point_map": point_map_path, "p1": p1, "p2": p2, "span": span}


@server.tool()
def ruler_measure_rectangle(
    point_map_path: str,
    corners: list[list[float]],
    warp_aware: bool | None = None,
    estimator: str | None = None,
) -> dict:
    """Measure both spans of a rectangular planar ruler on a point map.

    ``corners`` are the ruler's four [x, y] pixel corners in perimeter
    order; the first edge (corner 0 to corner 1) defines span A and
    the adjacent edge (corner 1 to corner 2) defines span B.  Unlike
    ruler_measure_span's corner-to-corner chords -- whose endpoints
    are the most depth-contaminated pixels of the whole object --
    this fits the object's surface plane and measures the footprint
    of its on-plane points along the two edge axes, which on a real
    low-resolution LiDAR map recovered a laptop's width and depth to
    within about 2 percent where the chords erred by up to 10
    percent.  Returns the refined spans, the raw chord means for
    comparison, the plane fit quality and the point counts; combine
    the refined spans with looked-up real sizes in ruler_solve_scale.
    The result also carries the hollow / wrong-plane diagnostic
    (suspect_outline, plane_residual_rel, fit_on_plane_fraction):
    a suspect verdict means the fitted plane looks like a mixture
    of surfaces -- the outline probably bounds a hollow object --
    and a solid part outline should be measured instead.  It also
    carries the coherent-warp diagnostic (warp_rel,
    warp_residual_reduction, suspect_warp): ``warp_aware`` left as
    None (auto) re-measures through the fitted quadratic surface
    when a coherent warp is detected, reporting those spans with
    ``warp_mode`` "warp-aware" and the planar spans under
    ``spans_planar``; pass True to force that mode or False to pin
    the planar measurement.  Two span estimators are computed from
    the selected points: the trimmed projection extents
    (``span_a_trimmed`` / ``span_b_trimmed``) and the edge-line
    estimator (``span_a_edge_line`` / ``span_b_edge_line``), which
    fits each edge's position from the boundary band of the
    selected points and takes extents over the fitted corners, so
    the extents do not depend on the picked corners or on the
    outline gate's extremes.  In warp-aware mode a third set,
    the arc-corrected trimmed spans (``span_a_arc_trimmed`` /
    ``span_b_arc_trimmed``, with ``arc_chord_factors``), scales
    the trimmed extents by the fitted surface's arc/chord ratio
    per axis -- the bend correction; they are reported but never
    the default.  A fourth set, the coverage-supported spans
    (``span_a_coverage`` / ``span_b_coverage``), reads each span
    as the separation between the two opposite fitted edge lines
    over the positions where both lines rest on genuine boundary
    slices, instead of at the fitted corners -- the readout that
    stays correct when part of an edge is missing from the
    surface.  Their ``coverage_support_a`` / ``coverage_support_b``
    fractions say over how much of each span's range that
    support holds, and ``low_coverage_support`` (with its reason)
    warns when a fraction is low.  ``estimator`` in the result
    names the one ``span_a`` / ``span_b`` came from: by default
    the coverage spans are reported in warp-aware mode (with
    the edge-line span as the per-axis fallback where coverage
    declines) and the trimmed spans in planar mode; pass
    ``estimator`` as "edge-line", "trimmed", "arc-trimmed" or
    "coverage" to override.
    """
    point_map = np.load(point_map_path, allow_pickle=False)
    result = ar.rectangle_spans_from_point_map(
        point_map, [(float(c[0]), float(c[1])) for c in corners],
        warp_aware=warp_aware, estimator=estimator,
    )
    return {"point_map": point_map_path, "corners": corners, **result}


@server.tool()
def ruler_measure_polygon(
    point_map_path: str,
    corners: list[list[float]],
    edges: list[list[int]] | None = None,
    warp_aware: bool | None = None,
    estimator: str | None = None,
) -> dict:
    """Measure per-edge spans of a planar polygonal ruler on a point map.

    ``corners`` are the ruler's [x, y] pixel corners in perimeter
    order (at least three); ``edges`` optionally names the outline
    edges to report as [i, j] corner-index pairs (default: every
    adjacent pair).  This is the polygon generalisation of
    ruler_measure_rectangle, for flat rulers that are not rectangles
    -- books, paper sheets, signs, tiles with cut corners, L-shaped
    panels.  It fits the ruler's surface plane from the eroded
    interior of the outline and measures, per edge, the footprint
    extent of the on-plane points along that edge's axis; the inside
    test is a ray-casting point-in-polygon test, so concave outlines
    (an L-shape's notch) are handled correctly.  The result carries the same hollow / wrong-plane diagnostic as ruler_measure_rectangle (suspect_outline and its supporting numbers).  Each span is the
    object's extent in its edge's direction -- the quantity a
    looked-up width, height or depth is compared with in
    ruler_solve_scale.  Returns the spans, the raw corner-chord
    lengths for comparison, the plane fit quality and point counts.
    The result carries the same diagnostics as
    ruler_measure_rectangle, including the coherent-warp fields;
    ``warp_aware`` behaves as there (None = auto on detection,
    True = forced, False = planar pinned).  The span estimators
    are reported (``spans_trimmed``, ``spans_edge_line`` and, in
    warp-aware mode, ``spans_arc_trimmed`` with
    ``arc_chord_factors``) with ``estimator`` naming the one
    ``spans`` came from, under the same policy as
    ruler_measure_rectangle; ``estimator`` set to "edge-line",
    "trimmed" or "arc-trimmed" overrides it.  (The policy
    differs in one respect: coverage-supported spans are a
    rectangle-route readout only -- this route's span axes
    are the outline's own edge directions, where the
    construction does not apply -- so ``spans_coverage`` and
    ``coverage_support`` are None here and the warp-aware
    default stays the edge-line spans.)
    """
    point_map = np.load(point_map_path, allow_pickle=False)
    result = ar.polygon_spans_from_point_map(
        point_map,
        [(float(c[0]), float(c[1])) for c in corners],
        edges=[(int(e[0]), int(e[1])) for e in edges] if edges else None,
        warp_aware=warp_aware, estimator=estimator,
    )
    return {"point_map": point_map_path, "corners": corners, **result}


@server.tool()
def ruler_measure_polygon_ply(
    ply_path: str,
    corners: list[list[float]],
    edges: list[list[int]] | None = None,
    warp_aware: bool | None = None,
    estimator: str | None = None,
) -> dict:
    """Measure per-edge spans of a planar polygonal ruler in a PLY scene.

    The point-cloud variant of ruler_measure_polygon, for measuring a
    ruler directly in a reconstructed PLY (for example a scene
    produced by this repository's reconstruction pipeline).
    ``corners`` are [x, y, z] points near the ruler's outline corners
    in perimeter order (at least three); ``edges`` optionally names
    the outline edges to report as [i, j] corner-index pairs
    (default: every adjacent pair).  The ruler's plane is fitted from
    the PLY's points near the outline, and each span is the footprint
    extent of the on-plane points inside the outline along that
    edge's axis.  Returns the spans, the raw corner-chord lengths for
    comparison, the plane fit quality and point counts.  The
    result carries the same diagnostics as ruler_measure_polygon,
    and ``warp_aware`` and ``estimator`` behave as there.
    """
    points = ar.load_ply_points(ply_path)
    result = ar.polygon_spans_from_points(
        points,
        [(float(c[0]), float(c[1]), float(c[2])) for c in corners],
        edges=[(int(e[0]), int(e[1])) for e in edges] if edges else None,
        warp_aware=warp_aware, estimator=estimator,
    )
    return {"ply": ply_path, "corners": corners, **result}


@server.tool()
def ruler_propose_queries(labels: list[str]) -> dict:
    """Propose ruler lookup queries from scene object labels.

    The manual-prompt candidate path: you (or the user) supply the
    object labels visible in a scene, and this returns, per label, the
    dimensions worth measuring and a ready-made query for
    ruler_web_search.  Labels can also come from ruler_detect, the
    optional local detector; the response's ``automatic_detection``
    field reports that route's status honestly.  Proposals assert
    no sizes; every size still goes through search, fetch,
    confirmation and ruler_record_evidence.
    """
    return {
        "proposals": ar.propose_ruler_queries(labels),
        "automatic_detection": ar.automatic_detection_status(),
    }


@server.tool()
def ruler_detect(image_path: str, prompts: list[str]) -> dict:
    """Detect candidate rulers in an image with the local detector.

    The optional detection step (iteration 16): a text-prompted
    open-vocabulary detector (GroundingDINO, run locally on CPU from
    a separate Python environment named by the
    ACCIDENTAL_RULERS_DETECT_DIR environment variable) returns, per
    prompt label, the bounding boxes it finds in the image, their
    scores, and -- for labels with at least one box -- the
    ruler_propose_queries output, so a detection flows straight
    into the lookup workflow.

    A box is an approximate outline ONLY: its corners are not the
    object's corners in perspective.  Either pick corners on the
    object itself before the footprint tools measure, or feed the
    boxes to ruler_auto_solve, which measures in each box's own
    principal-axis frame and arbitrates between candidates.
    Measured accuracy on real capture frames (IoU 0.81 to
    0.94 against hand-picked outlines for the scene laptop and
    keyboard) is recorded in ACCIDENTAL_RULERS.md.  When the
    detector environment is not configured or fails its load check,
    returns ``available: False`` with the reason -- detections are
    never fabricated.
    """
    return ar.detect_rulers(image_path, prompts)


@server.tool()
def ruler_detect_outline(
    image_path: str,
    box: list[float] | None = None,
    prompt: str | None = None,
) -> dict:
    """Find one object's outline from its colour-image edge lines.

    The outline step (iteration 20): inside the detector box
    (``box``, image pixels xyxy -- or, without one, the top box
    the local detector finds for ``prompt``), LSD line segments
    are detected in the colour image in the detector
    environment (OpenCV) and selected into the object's
    quadrilateral: the two dominant near-parallel long edges,
    the end edge at one extreme, and either a second end edge
    or the box boundary where the object leaves the frame
    (``truncated``).  Returns the quad in image pixels in
    perimeter order (first edge = the object's near end / short
    edge), ready for ruler_measure_rectangle, plus the
    selection diagnostics and, since iteration 23, the
    ``candidates`` list: the alternative quadrilaterals the
    selection's candidate generation proposes (the incumbent
    first, each with its ``selection`` record), which
    ruler_auto_solve measures and arbitrates between.  This is
    the route ruler_auto_solve
    falls back to for an object whose box measurement
    contributes nothing to its solve -- measured on the real
    capture, the scene keyboard's depth through its found
    outline reads within a few tenths of a percent of the
    manufacturer's stated size, where the box routes read a
    merged band or a dense core instead.  When the detector
    environment is not configured, returns ``available: False``
    with the reason; when no quadrilateral can be selected,
    ``found: False`` with the selection's reason -- outlines
    are never fabricated.
    """
    return ar.detect_outline(image_path, box=box, prompt=prompt)


@server.tool()
def ruler_auto_solve(
    image_path: str,
    point_map_path: str,
    objects: list[dict],
) -> dict:
    """Detect rulers in an image and solve the scale automatically.

    The closed loop (iteration 17): ruler_detect's boxes for
    ``image_path`` are measured on the point map at
    ``point_map_path`` and arbitrated between, with no hand-picked
    corners anywhere.  ``objects`` names, per prompt label, the
    dimensions to solve from and the lookup route for each::

        {"label": "laptop", "object": "MacBook Pro 14-inch",
         "dimensions": [
             {"dimension": "width", "extent": "long",
              "lookup": {"query": "MacBook Pro 14-inch width"}},
             {"dimension": "depth", "extent": "short",
              "lookup": {"source_url": "https://...",
                         "target_m": 0.2212}}]}

    ``extent`` is "long" or "short": which of the box
    measurement's two principal-axis extents the dimension is
    (a laptop's width is its long extent, its depth the short
    one).  Lookups take the workflow's three routes (query,
    source_url with optional target_m, known_size_m).  Each
    candidate box is measured in its own principal-axis frame
    (box footprint: plane fit from the box centre, on-plane
    cluster, edge-line extents) and must pass a quality gate
    (no suspect outline, edge-line spans present, coverage
    support at least 0.35 where computed); candidates are then
    arbitrated by implied-scale agreement -- between an object's
    own dimensions first, then against the scale the
    already-selected objects imply.  The report carries every
    candidate's measurement, gate reasons and selection outcome,
    plus the gated solver's verdict; an object the box route
    cannot serve is retried once through its colour-image edge
    lines (ruler_detect_outline plus the rectangle footprint),
    and each object in the report records which route produced
    its spans.  When the detector environment is not
    configured, returns ``available: False`` with the reason.
    """
    point_map = np.load(point_map_path, allow_pickle=False)
    detections = ar.detect_rulers(
        image_path, [obj["label"] for obj in objects])
    report = ar.auto_solve_rulers(
        point_map, detections, objects,
        cache_dir=STORE_DIR, evidence_store=_store())
    return ar._jsonable(report)


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()

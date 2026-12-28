"""Local text-prompted detection runner for accidental rulers.

This script is NOT run by the repository's own Python environment.
It is executed by the interpreter of the separate, optional detector
environment (see ACCIDENTAL_RULERS.md, "Ruler candidates"), which
has PyTorch and Transformers installed; the library in
accidental_rulers.py launches it as a subprocess and exchanges JSON
on stdout.  Keeping the heavyweight stack behind this process
boundary is what lets the module's core import and test cleanly
without it.

Model: IDEA-Research/grounding-dino-base (GroundingDINO, Apache
License 2.0), weights downloaded once from the Hugging Face hub into
the detector environment's local cache and run entirely on this
machine's CPU.  No image leaves the machine.

Usage:
    python detection_runner.py --check
    python detection_runner.py --image FRAME.jpg \
        --prompts laptop,keyboard [--threshold 0.25]
    python detection_runner.py --outline --image FRAME.jpg \
        --box x0,y0,x1,y1
    python detection_runner.py --outline --image FRAME.jpg \
        --prompt keyboard [--threshold 0.25]

The outline mode (iteration 20) finds a detected object's outline
as line segments in the colour image: LSD segments inside the
detector box (OpenCV, opencv-python-headless in the detector
environment), then a pure-math selection of the quadrilateral --
the two dominant near-parallel long edges, the end edge at one
extreme of the long direction, and either a second end edge or
the box boundary where the object leaves the frame.  The
selection functions use only the standard library, so the
repository's own tests can exercise them on synthetic segments
without this environment.  Iteration 23 adds candidate
generation (select_outline_quads): the same analysis also
proposes the quadrilaterals the fixed rules discard -- long-edge
pairings below the qualifying floor and far-end groups outside
the extreme tolerance -- and the library lets the footprint
measurement arbitrate between the candidates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

MODEL_ID = "IDEA-Research/grounding-dino-base"
# Pinned revision of the model repository, so a download never
# silently picks up different weights. Recorded from the model
# repository head on 2026-12-27; update it deliberately.

MODEL_REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"


def _load():
    import torch  # noqa: F401  (import is part of the check)
    from transformers import (AutoModelForZeroShotObjectDetection,
                              AutoProcessor)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION).eval()
    return processor, model, time.time() - t0


# ---------------------------------------------------------------------------
# Outline selection from line segments (iteration 20; standard
# library only, so the repository's tests import these directly).
#
# The input is a list of image-space segments [x1, y1, x2, y2]
# detected inside (a slight expansion of) a detector box around
# one roughly rectangular object.  The selection:
#
# 1. The dominant segment direction (length-weighted angle
#    histogram) is the object's long axis; segments within 12
#    degrees of it are the long cluster.
# 2. Grouping the long cluster by its offset along the axis
#    normal gives candidate long-edge lines; the outermost
#    groups carrying at least 30 percent of the strongest
#    group's length are the two long edges (interior texture
#    lines -- keycap rows on a keyboard -- lie strictly between
#    them).  Each edge line is a length-weighted total least
#    squares fit over its group's segment endpoints.
# 3. The near-perpendicular cluster, grouped by offset along
#    the long axis, holds the end edges and interior column
#    lines.  An end edge is a group at either extreme of the
#    long segments' offset range (within a tolerance of 10
#    percent of that range) carrying at least a quarter of the
#    strongest short group's length; the strongest such group
#    is the near end edge, and a comparably strong group at the
#    opposite extreme becomes the far end edge when present.
# 4. The quadrilateral is [end edge x long edge A, end edge x
#    long edge B, far side x long edge B, far side x long edge
#    A], so its first edge is always the near end (short) edge.
#    When no far end edge qualifies, the object is taken to
#    leave the frame on that side (``truncated``) and the far
#    corners are where the long-edge lines exit the detector
#    box -- the same shape the hand-picked outlines have on the
#    capture's proof frames, where the keyboard runs off the
#    bottom of the frame.
# ---------------------------------------------------------------------------


def _ang_dist(a: float, b: float) -> float:
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def _fit_line(weighted_points):
    """Total least squares line through (x, y, weight) points.

    Returns ((cx, cy), (dx, dy)) with the direction normalised
    to unit length.
    """
    sw = sum(w for _, _, w in weighted_points)
    cx = sum(x * w for x, _, w in weighted_points) / sw
    cy = sum(y * w for _, y, w in weighted_points) / sw
    sxx = sum(w * (x - cx) ** 2 for x, _, w in weighted_points) / sw
    syy = sum(w * (y - cy) ** 2 for _, y, w in weighted_points) / sw
    sxy = sum(w * (x - cx) * (y - cy)
              for x, y, w in weighted_points) / sw
    theta = 0.5 * math.atan2(2 * sxy, sxx - syy)
    d = (math.cos(theta), math.sin(theta))
    vd = sxx * d[0] ** 2 + 2 * sxy * d[0] * d[1] + syy * d[1] ** 2
    vp = sxx * d[1] ** 2 - 2 * sxy * d[0] * d[1] + syy * d[0] ** 2
    if vp > vd:
        d = (-d[1], d[0])
    norm = math.hypot(d[0], d[1]) or 1.0
    return (cx, cy), (d[0] / norm, d[1] / norm)


def _line_intersect(p1, d1, p2, d2):
    det = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(det) < 1e-9:
        return None
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    t = (dx * d2[1] - dy * d2[0]) / det
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


def _box_boundary_points(p, d, box):
    """Points where the line through p with direction d crosses
    the box rectangle's boundary."""
    x0, y0, x1, y1 = box
    ts = []
    if abs(d[0]) > 1e-12:
        ts += [(x0 - p[0]) / d[0], (x1 - p[0]) / d[0]]
    if abs(d[1]) > 1e-12:
        ts += [(y0 - p[1]) / d[1], (y1 - p[1]) / d[1]]
    pts = []
    for t in ts:
        q = (p[0] + t * d[0], p[1] + t * d[1])
        if x0 - 1e-6 <= q[0] <= x1 + 1e-6 \
                and y0 - 1e-6 <= q[1] <= y1 + 1e-6:
            pts.append(q)
    return pts


def _group_offsets(items, gap):
    """Group (offset, payload) items by offset proximity.

    Returns [(mean_offset, [payloads])] sorted by offset; a new
    group starts when consecutive offsets differ by more than
    ``gap``.
    """
    groups = []
    for off, payload in sorted(items, key=lambda t: t[0]):
        if groups and off - groups[-1][-1][0] <= gap:
            groups[-1].append((off, payload))
        else:
            groups.append([(off, payload)])
    return [(sum(o for o, _ in g) / len(g), [p for _, p in g])
            for g in groups]


def _analyse_segments(segments, box, image_size):
    """The outline selection's shared front half.

    Filters the segments to the box region, finds the dominant
    direction and its long cluster, groups the long segments by
    their offset along the cluster normal (candidate long-edge
    lines) and the near-perpendicular segments by their offset
    along the long axis (candidate end-edge lines).  Returns
    (analysis, None), or (None, reason) when the segment field
    cannot support any quadrilateral at all (too few segments,
    no dominant direction, no near-perpendicular segments, or
    no end-edge group at either extreme).  Pair-level failures
    (too few qualifying long-edge groups, an implausible
    incumbent separation) are recorded on the analysis as
    ``failure`` instead: the incumbent selection reports them,
    while the candidate generation may still find a usable pair
    below the incumbent's qualifying floor.
    """
    x0, y0, x1, y1 = (float(v) for v in box)
    bw, bh = x1 - x0, y1 - y0
    diag = math.hypot(bw, bh)
    min_len = max(35.0, 0.05 * diag)
    mx, my = 0.03 * bw, 0.03 * bh
    segs = []
    for s in segments:
        ax, ay, bx, by = (float(v) for v in s)
        length = math.hypot(bx - ax, by - ay)
        if length < min_len:
            continue
        cx, cy = (ax + bx) / 2, (ay + by) / 2
        if not (x0 - mx <= cx <= x1 + mx
                and y0 - my <= cy <= y1 + my):
            continue
        ang = math.degrees(math.atan2(by - ay, bx - ax)) % 180.0
        segs.append({"a": (ax, ay), "b": (bx, by), "len": length,
                     "ang": ang, "mid": (cx, cy)})
    if len(segs) < 4:
        return None, "too few segments inside the box"
    hist = {}
    for s in segs:
        k = int(s["ang"] // 5) * 5
        hist[k] = hist.get(k, 0.0) + s["len"]
    peak = max(hist, key=hist.get) + 2.5
    long_segs = [s for s in segs if _ang_dist(s["ang"], peak) <= 12.0]
    if not long_segs:
        return None, "no dominant direction among the segments"
    sx = sum(s["len"] * math.cos(math.radians(2 * s["ang"]))
             for s in long_segs)
    sy = sum(s["len"] * math.sin(math.radians(2 * s["ang"]))
             for s in long_segs)
    theta = 0.5 * math.degrees(math.atan2(sy, sx)) % 180.0
    u = (math.cos(math.radians(theta)), math.sin(math.radians(theta)))
    n = (-u[1], u[0])
    gap = max(12.0, 0.02 * diag)
    # Grouping offsets are midpoint projections onto the
    # cluster axes.  Segments on one physical edge are
    # near-collinear (a line detector's fits share the edge's
    # line to within a few pixels), so their projections stay
    # within the grouping gap of each other; the tolerance
    # below absorbs the residual drift of a perspective end
    # edge, which is never exactly perpendicular to the long
    # axis.
    items = [(s["mid"][0] * n[0] + s["mid"][1] * n[1], s)
             for s in long_segs]
    groups = _group_offsets(items, gap)
    glen = [sum(s["len"] for s in ss) for _, ss in groups]
    gmax = max(glen)
    qual = [i for i, v in enumerate(glen) if v >= 0.30 * gmax]
    box_n = [cx * n[0] + cy * n[1]
             for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    box_extent_n = max(box_n) - min(box_n)
    short_segs = [s for s in segs
                  if _ang_dist(s["ang"], (theta + 90.0) % 180.0)
                  <= 15.0]
    sgroups, sglen, smax = [], [], 0.0
    umin = umax = tol_edge = 0.0
    end_cands = []
    if short_segs:
        sitems = [(s["mid"][0] * u[0] + s["mid"][1] * u[1], s)
                  for s in short_segs]
        sgroups = _group_offsets(sitems, gap)
        sglen = [sum(s["len"] for s in ss) for _, ss in sgroups]
        smax = max(sglen)
        # The long segments' extent along u, from their ENDPOINTS
        # (5th/95th percentiles for robustness): midpoints never
        # reach the corners -- a long edge's first segment midpoint
        # sits an eighth of the edge length inside -- while the
        # endpoints tile to the corners themselves.
        u_ends = sorted(
            p[0] * u[0] + p[1] * u[1]
            for s in long_segs for p in (s["a"], s["b"]))
        umin = u_ends[max(0, int(0.05 * len(u_ends)))]
        umax = u_ends[min(len(u_ends) - 1,
                          int(0.95 * len(u_ends)))]
        tol_edge = max(40.0, 0.10 * (umax - umin))
        for idx, ((off, ss), v) in enumerate(zip(sgroups, sglen)):
            if v < 0.25 * smax:
                continue
            side = 0 if abs(off - umin) <= abs(off - umax) else 1
            if min(abs(off - umin), abs(off - umax)) <= tol_edge:
                end_cands.append((idx, off, ss, v, side))
    # Failure precedence matches the incumbent selection's
    # check order: the pair-level failures are recorded, the
    # short-segment failures return directly (no quadrilateral
    # of any kind can be built without end groups).
    failure = None
    if len(qual) < 2:
        failure = "fewer than two long-edge groups"
    else:
        sep = abs(groups[qual[-1]][0] - groups[qual[0]][0])
        if not (0.12 * box_extent_n <= sep <= 1.05 * box_extent_n):
            failure = (f"long-edge separation {sep:.0f} px is "
                       f"implausible for the box")
    if failure is None:
        if not short_segs:
            return None, "no near-perpendicular segments"
        if not end_cands:
            return None, "no end-edge group at either extreme"
    elif not short_segs or not end_cands:
        # A pair-level failure is on record, but without end
        # groups no candidate can be built either; the caller
        # gets the pair-level reason, which the incumbent
        # selection would have reported first anyway.
        return {
            "box": [x0, y0, x1, y1], "image_size": image_size,
            "segs": segs, "long_segs": long_segs,
            "short_segs": short_segs, "theta": theta, "u": u,
            "n": n, "groups": groups, "glen": glen, "gmax": gmax,
            "qual": qual, "box_extent_n": box_extent_n,
            "sgroups": sgroups, "sglen": sglen, "smax": smax,
            "umin": umin, "umax": umax, "tol_edge": tol_edge,
            "end_cands": end_cands, "end": None, "second": None,
            "failure": failure,
        }, None
    end_cands.sort(key=lambda t: -t[3])
    end = end_cands[0]
    second = None
    for cand in end_cands[1:]:
        if cand[4] != end[4] and cand[3] >= 0.5 * end[3]:
            second = cand
            break
    return {
        "box": [x0, y0, x1, y1], "image_size": image_size,
        "segs": segs, "long_segs": long_segs,
        "short_segs": short_segs, "theta": theta, "u": u, "n": n,
        "groups": groups, "glen": glen, "gmax": gmax, "qual": qual,
        "box_extent_n": box_extent_n, "sgroups": sgroups,
        "sglen": sglen, "smax": smax, "umin": umin, "umax": umax,
        "tol_edge": tol_edge, "end_cands": end_cands,
        "end": end, "second": second, "failure": failure,
    }, None


def _fit_group(ss):
    pts = []
    for s in ss:
        pts.append((s["a"][0], s["a"][1], s["len"]))
        pts.append((s["b"][0], s["b"][1], s["len"]))
    return _fit_line(pts)


def _build_quad(an, lo_i, hi_i, end, second):
    """Construct one quadrilateral from a choice of parts.

    ``lo_i`` / ``hi_i`` are long-group indices (offset order),
    ``end`` an end-group tuple (index, offset, segments, total
    length, side), ``second`` the opposite end group or None
    (the object leaves the frame on that side: the far corners
    are where the long-edge lines exit the detector box).
    Returns (result, None) or (None, reason); the result
    carries the quad in perimeter order (first edge = the near
    end / short edge) and the choice's geometry.
    """
    box = an["box"]
    u = an["u"]
    lines = []
    for gi in (lo_i, hi_i):
        c, d = _fit_group(an["groups"][gi][1])
        if d[0] * u[0] + d[1] * u[1] < 0:
            d = (-d[0], -d[1])
        lines.append((c, d))
    sc, sd = _fit_group(end[2])
    c0 = _line_intersect(sc, sd, *lines[0])
    c1 = _line_intersect(sc, sd, *lines[1])
    if c0 is None or c1 is None:
        return None, "end edge parallel to a long edge"
    truncated = second is None
    if second is not None:
        s2 = _fit_group(second[2])
        c2 = _line_intersect(s2[0], s2[1], *lines[1])
        c3 = _line_intersect(s2[0], s2[1], *lines[0])
        if c2 is None or c3 is None:
            return None, "second end edge parallel to a long edge"
    else:
        exits_b = _box_boundary_points(lines[1][0], lines[1][1], box)
        exits_a = _box_boundary_points(lines[0][0], lines[0][1], box)
        if not exits_a or not exits_b:
            return None, "a long edge does not exit the box"
        c2 = max(exits_b,
                 key=lambda q: math.hypot(q[0] - c1[0], q[1] - c1[1]))
        c3 = max(exits_a,
                 key=lambda q: math.hypot(q[0] - c0[0], q[1] - c0[1]))
    quad = [[round(float(q[0]), 1), round(float(q[1]), 1)]
            for q in (c0, c1, c2, c3)]
    w_img, h_img = (float(v) for v in an["image_size"])
    for qx, qy in quad:
        if not (-0.05 * w_img <= qx <= 1.05 * w_img
                and -0.05 * h_img <= qy <= 1.05 * h_img):
            return None, "a quadrilateral corner falls outside the image"
    return {
        "quad": quad,
        "truncated": truncated,
        "long_direction_deg": round(an["theta"], 2),
        "long_edge_separation_px": round(
            abs(an["groups"][hi_i][0] - an["groups"][lo_i][0]), 1),
    }, None


def select_outline_quad(segments, box, image_size):
    """Select an object's quadrilateral outline from segments.

    ``segments`` is a list of [x1, y1, x2, y2] image-space line
    segments; ``box`` is the detector box [x0, y0, x1, y1] around
    the object; ``image_size`` is (width, height).  Returns
    (result, None) with the quad in perimeter order (first edge
    = the near end / short edge) plus diagnostics, or
    (None, reason) when no defensible quadrilateral exists.

    The selection is the fixed rule set of iteration 20 (see
    the section header): the outermost long-edge groups
    carrying at least 30 percent of the strongest group's
    length, the strongest end-edge group at either extreme of
    the long direction, and a comparably strong group at the
    opposite extreme as the far end edge when one qualifies.
    Iteration 23 keeps this as the incumbent candidate of
    select_outline_quads; the two share the analysis and the
    construction, so the incumbent's quad is unchanged.
    """
    an, reason = _analyse_segments(segments, box, image_size)
    if an is None:
        return None, reason
    if an["failure"] is not None:
        return None, an["failure"]
    result, reason = _build_quad(
        an, an["qual"][0], an["qual"][-1], an["end"], an["second"])
    if result is None:
        return None, reason
    result.update({
        "segments_used": len(an["segs"]),
        "long_segments": len(an["long_segs"]),
        "short_segments": len(an["short_segs"]),
        "long_edge_group_lengths": [round(v, 1) for v in an["glen"]],
        "end_edge_length": round(an["end"][3], 1),
    })
    return result, None


# ---------------------------------------------------------------------------
# Candidate generation (iteration 23).
#
# The fixed rules above pick ONE quadrilateral, and on the
# pipeline photograph (frame_000246.jpg) they pick wrong: the
# deck's hinge-side long edge is merged with the screen's
# bezel edge into one group of 3138 px, which inflates the
# 30-percent qualifying floor to 941 px and discards the
# deck's true far long edge (748 px), so an interior line
# (the keyboard well's boundary, 1025 px) becomes the second
# long edge and the quad is a sliver across the keyboard.
# The segment field DOES contain the deck: the true far edge
# is the strongest group below the floor, and the deck's far
# end edge is split between a group on its line at one end
# (outside the extreme tolerance) and a parallel group just
# inside it.  So generation proposes a small set of
# quadrilaterals the fixed rules discard, and the caller lets
# the footprint MEASUREMENT arbitrate between them (see
# accidental_rulers.auto_solve_rulers):
#
# * long-edge pairs from every group carrying at least
#   CANDIDATE_GROUP_FLOOR (0.20) of the strongest group's
#   length, pairs ordered by combined length, each pair's
#   separation required to pass the incumbent's plausibility
#   window;
# * for each pair, the near end stays the incumbent's end
#   group, and the far end varies: the incumbent's second end
#   when one qualified, then the two groups nearest the far
#   extreme carrying at least CANDIDATE_END_FLOOR (0.10) of
#   the strongest short group (nearest first -- a split end
#   edge's on-line fragment can sit outside the tolerance the
#   incumbent applies), then the truncated construction.
#
# The incumbent is always the first candidate, deduplicated
# by its rounded corners, and the list is capped at
# MAX_OUTLINE_CANDIDATES.  Each candidate records its
# ``selection`` (the group indices and lengths it was built
# from) so a report can name what was tried.
# ---------------------------------------------------------------------------

CANDIDATE_GROUP_FLOOR = 0.20
CANDIDATE_END_FLOOR = 0.10
MAX_OUTLINE_CANDIDATES = 9


def select_outline_quads(segments, box, image_size,
                         max_candidates=MAX_OUTLINE_CANDIDATES):
    """Generate candidate quadrilateral outlines from segments.

    Returns (candidates, None) -- the incumbent selection
    first, then alternatives the fixed rules discard (see the
    section header) -- or ([], reason) when no candidate can
    be constructed at all.  Each candidate is a result dict
    like select_outline_quad's (without the incumbent-only
    group diagnostics) plus a ``selection`` record.
    """
    an, reason = _analyse_segments(segments, box, image_size)
    if an is None:
        return [], reason
    if an["end"] is None:
        # A pair-level failure with no end groups at all:
        # nothing can be constructed.
        return [], an["failure"] or "no candidate quadrilateral"
    groups, glen = an["groups"], an["glen"]
    out: list[dict] = []
    seen: set = set()

    def _add(lo_i, hi_i, end, second, rule):
        if len(out) >= max_candidates:
            return None
        result, build_reason = _build_quad(an, lo_i, hi_i, end,
                                           second)
        if result is None:
            return build_reason
        key = tuple(tuple(q) for q in result["quad"])
        if key in seen:
            return None
        seen.add(key)
        result["selection"] = {
            "rule": rule,
            "long_group_indices": [lo_i, hi_i],
            "long_group_lengths": [round(glen[lo_i], 1),
                                   round(glen[hi_i], 1)],
            "end_group_index": end[0],
            "far_group_index": (second[0] if second is not None
                                else None),
        }
        out.append(result)
        return None

    incumbent_reason = an["failure"]
    if incumbent_reason is None:
        incumbent_reason = _add(an["qual"][0], an["qual"][-1],
                                an["end"], an["second"],
                                "incumbent")
    end = an["end"]
    extreme = an["umin"] if end[4] == 1 else an["umax"]
    far_side = []
    for idx, ((off, ss), v) in enumerate(
            zip(an["sgroups"], an["sglen"])):
        side = 0 if abs(off - an["umin"]) <= abs(off - an["umax"]) \
            else 1
        if side == end[4] or v < CANDIDATE_END_FLOOR * an["smax"]:
            continue
        far_side.append((abs(off - extreme), idx, off, ss, v, side))
    far_side.sort(key=lambda t: t[0])
    far_options: list = []
    if an["second"] is not None:
        far_options.append(an["second"])
    for _dist, idx, off, ss, v, side in far_side[:2]:
        cand = (idx, off, ss, v, side)
        if all(cand[0] != o[0] for o in far_options):
            far_options.append(cand)
    far_options.append(None)
    cand_groups = [i for i, v in enumerate(glen)
                   if v >= CANDIDATE_GROUP_FLOOR * an["gmax"]]
    pairs = []
    for a in range(len(cand_groups)):
        for b in range(a + 1, len(cand_groups)):
            i, j = cand_groups[a], cand_groups[b]
            sep = abs(groups[j][0] - groups[i][0])
            if 0.12 * an["box_extent_n"] <= sep \
                    <= 1.05 * an["box_extent_n"]:
                pairs.append((i, j))
    pairs.sort(key=lambda p: -(glen[p[0]] + glen[p[1]]))
    incumbent_pair = (an["qual"][0], an["qual"][-1]) \
        if len(an["qual"]) >= 2 else None
    for pair in pairs:
        if pair == incumbent_pair:
            continue
        for far in far_options:
            _add(pair[0], pair[1], end, far, "candidate")
        if len(out) >= max_candidates:
            break
    if not out:
        return [], incumbent_reason or "no candidate quadrilateral"
    return out, None


def _detect_box_for_prompt(image, prompt, threshold):
    """Top-scoring GroundingDINO box for one prompt, or None."""
    import torch

    processor, model, _load_s = _load()
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    result = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=threshold,
        text_threshold=threshold,
        target_sizes=[image.size[::-1]])[0]
    best = None
    for box, score in zip(result["boxes"], result["scores"]):
        if best is None or float(score) > best[1]:
            best = ([round(float(v), 1) for v in box], float(score))
    return best


def _outline(image_path, box, prompt, threshold) -> dict:
    """LSD segments inside the box, then quadrilateral selection."""
    import cv2
    import numpy as np

    img = cv2.imread(str(image_path))
    if img is None:
        return {"ok": False, "reason": f"cannot read image {image_path}"}
    h_img, w_img = img.shape[:2]
    score = None
    if box is None:
        from PIL import Image

        found = _detect_box_for_prompt(
            Image.open(image_path).convert("RGB"), prompt, threshold)
        if found is None:
            return {"ok": False,
                    "reason": f"no box detected for prompt {prompt!r}"}
        box, score = found
    x0, y0, x1, y1 = (float(v) for v in box)
    expand = 0.06
    dx, dy = (x1 - x0) * expand, (y1 - y0) * expand
    rx0, ry0 = max(0, int(x0 - dx)), max(0, int(y0 - dy))
    rx1, ry1 = min(w_img, int(x1 + dx)), min(h_img, int(y1 + dy))
    crop = img[ry0:ry1, rx0:rx1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, *_ = lsd.detect(gray)
    segments = []
    if lines is not None:
        for ln in np.asarray(lines).reshape(-1, 4):
            segments.append([round(float(ln[0]) + rx0, 1),
                             round(float(ln[1]) + ry0, 1),
                             round(float(ln[2]) + rx0, 1),
                             round(float(ln[3]) + ry0, 1)])
    result, reason = select_outline_quad(segments, box, (w_img, h_img))
    out = {"ok": result is not None, "box": [x0, y0, x1, y1],
           "detector_score": score, "opencv": cv2.__version__,
           "segments_detected": len(segments),
           "image_size": [w_img, h_img]}
    if result is None:
        out["reason"] = reason
    else:
        out.update(result)
        # Iteration 23: the candidate quadrilaterals the
        # incumbent's fixed rules discard, for the caller's
        # measurement arbitration.  The top-level fields above
        # remain the incumbent's, unchanged.
        candidates, _cand_reason = select_outline_quads(
            segments, box, (w_img, h_img))
        out["candidates"] = candidates
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="load the model and report versions only")
    parser.add_argument("--image")
    parser.add_argument("--prompts", default="laptop,keyboard")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--outline", action="store_true",
                        help="find one object's outline from its "
                             "colour-image edge lines")
    parser.add_argument("--box",
                        help="outline mode: box as x0,y0,x1,y1 "
                             "(image pixels); skips detection")
    parser.add_argument("--prompt",
                        help="outline mode without --box: detect "
                             "this prompt's top box first")
    args = parser.parse_args()

    if args.outline:
        box = None
        if args.box:
            box = [float(v) for v in args.box.split(",")]
        print(json.dumps(_outline(args.image, box, args.prompt,
                                  args.threshold)))
        return 0

    import torch
    import transformers

    processor, model, load_s = _load()
    if args.check:
        print(json.dumps({
            "ok": True, "model": MODEL_ID, "device": "cpu",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "load_s": round(load_s, 2),
        }))
        return 0

    from PIL import Image

    image = Image.open(args.image).convert("RGB")
    detections = {}
    for prompt in [p.strip() for p in args.prompts.split(",") if p.strip()]:
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        t0 = time.time()
        with torch.no_grad():
            outputs = model(**inputs)
        infer_s = time.time() - t0
        result = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=args.threshold,
            text_threshold=args.threshold,
            target_sizes=[image.size[::-1]])[0]
        detections[prompt] = {
            "boxes": [[round(float(v), 1) for v in box]
                      for box in result["boxes"]],
            "scores": [round(float(s), 3) for s in result["scores"]],
            "infer_s": round(infer_s, 2),
        }
    print(json.dumps({
        "model": MODEL_ID, "device": "cpu",
        "load_s": round(load_s, 2),
        "image_size": list(image.size),
        "detections": detections,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())

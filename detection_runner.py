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
without this environment.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

MODEL_ID = "IDEA-Research/grounding-dino-base"


def _load():
    import torch  # noqa: F401  (import is part of the check)
    from transformers import (AutoModelForZeroShotObjectDetection,
                              AutoProcessor)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_ID).eval()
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


def select_outline_quad(segments, box, image_size):
    """Select an object's quadrilateral outline from segments.

    ``segments`` is a list of [x1, y1, x2, y2] image-space line
    segments; ``box`` is the detector box [x0, y0, x1, y1] around
    the object; ``image_size`` is (width, height).  Returns
    (result, None) with the quad in perimeter order (first edge
    = the near end / short edge) plus diagnostics, or
    (None, reason) when no defensible quadrilateral exists.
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
    qual = [(off, ss) for (off, ss), v in zip(groups, glen)
            if v >= 0.30 * gmax]
    if len(qual) < 2:
        return None, "fewer than two long-edge groups"
    lo_g, hi_g = qual[0], qual[-1]
    sep = abs(hi_g[0] - lo_g[0])
    box_n = [cx * n[0] + cy * n[1]
             for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    box_extent_n = max(box_n) - min(box_n)
    if not (0.12 * box_extent_n <= sep <= 1.05 * box_extent_n):
        return None, (f"long-edge separation {sep:.0f} px is "
                      f"implausible for the box")
    lines = []
    for _off, ss in (lo_g, hi_g):
        pts = []
        for s in ss:
            pts.append((s["a"][0], s["a"][1], s["len"]))
            pts.append((s["b"][0], s["b"][1], s["len"]))
        c, d = _fit_line(pts)
        if d[0] * u[0] + d[1] * u[1] < 0:
            d = (-d[0], -d[1])
        lines.append((c, d))
    short_segs = [s for s in segs
                  if _ang_dist(s["ang"], (theta + 90.0) % 180.0)
                  <= 15.0]
    if not short_segs:
        return None, "no near-perpendicular segments"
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
    cands = []
    for (off, ss), v in zip(sgroups, sglen):
        if v < 0.25 * smax:
            continue
        side = 0 if abs(off - umin) <= abs(off - umax) else 1
        if min(abs(off - umin), abs(off - umax)) <= tol_edge:
            cands.append((off, ss, v, side))
    if not cands:
        return None, "no end-edge group at either extreme"
    cands.sort(key=lambda t: -t[2])
    end = cands[0]

    def fit_group(ss):
        pts = []
        for s in ss:
            pts.append((s["a"][0], s["a"][1], s["len"]))
            pts.append((s["b"][0], s["b"][1], s["len"]))
        return _fit_line(pts)

    sc, sd = fit_group(end[1])
    second = None
    for off, ss, v, side in cands[1:]:
        if side != end[3] and v >= 0.5 * end[2]:
            second = fit_group(ss)
            break
    c0 = _line_intersect(sc, sd, *lines[0])
    c1 = _line_intersect(sc, sd, *lines[1])
    if c0 is None or c1 is None:
        return None, "end edge parallel to a long edge"
    truncated = second is None
    if second is not None:
        c2 = _line_intersect(second[0], second[1], *lines[1])
        c3 = _line_intersect(second[0], second[1], *lines[0])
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
    w_img, h_img = (float(v) for v in image_size)
    for qx, qy in quad:
        if not (-0.05 * w_img <= qx <= 1.05 * w_img
                and -0.05 * h_img <= qy <= 1.05 * h_img):
            return None, "a quadrilateral corner falls outside the image"
    return {
        "quad": quad,
        "truncated": truncated,
        "segments_used": len(segs),
        "long_segments": len(long_segs),
        "short_segments": len(short_segs),
        "long_direction_deg": round(theta, 2),
        "long_edge_separation_px": round(sep, 1),
        "long_edge_group_lengths": [round(v, 1) for v in glen],
        "end_edge_length": round(end[2], 1),
    }, None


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

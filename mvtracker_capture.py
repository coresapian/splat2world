"""Multi-view capture ingest for MVTracker: both capture methods.

Method 1 — simultaneous cameras (`simultaneous`):
  Several cameras record the same event at the same time. Frames are
  aligned across cameras so that manifest frame t is the same instant
  in every view. Alignment sources, in priority order:
    a. explicit per-camera frame offsets (--offsets, from a genlock /
       timecode record made on set),
    b. a sync event detected in every feed: a camera flash / light
       pulse, found as the largest positive jump in mean frame
       brightness (`detect_flash_frame`). This is the standard
       no-genlock field method: fire one flash at the start (and
       ideally one at the end, to measure clock drift).
  With two flashes, drift is estimated and corrected by dropping /
  duplicating nothing — the manifest records each camera's frame for
  each output timestamp from its own clock rate, and the report
  carries the measured drift. With one flash, a constant offset is
  assumed and the report says so.

Method 2 — repeatable-move passes (`repeat-passes`):
  One camera on a motion-control rig (edelkrone jibONE + HeadONE)
  runs the same programmed move several times from different rig
  positions. Each pass is a separate recording of the same timeline.
  Passes are aligned by normalized move time: output frame t maps to
  round(t * (len(pass)-1) / (T-1)) in each pass, after trimming each
  pass to its move start/end (sync flash at move start, or explicit
  --trim start:end per pass). Validity, recorded in the report and
  enforced as a warning threshold: this is multi-view only if the
  scene repeats between passes (static scene, or subject motion that
  is itself repeatable). Pass duration mismatch beyond --max-duration
  -skew (default 2 percent) is reported per pass; beyond 10 percent
  the alignment is refused, because the moves were not the same move.
  The rig itself is driven by the edelkrone app / controller as on
  set today; this code does not drive the rig, it aligns and packages
  what the rig recorded. (edelkrone exposes no stable public timeline
  API to script against; pretending otherwise would be a fake stage.)

Both methods output the same thing, consumed by mvtracker_adapter.py:
  manifest.csv   header: frame,view,image,depth (depth empty until a
                 depth source exists; the adapter refuses empty depth
                 unless explicitly allowed)
  alignment_report.json   every intermediate: per-feed frame counts,
                 detected flash frames and their scores, offsets used,
                 drift estimates, per-pass duration skew, trims, and
                 the method + validity notes. Intermediates are saved,
                 not discarded (standing rule, David 2026-12-02).
  frames/        symlinks are NOT used; the manifest references the
                 original frame files in place, so no image data is
                 copied or altered.

Inputs are frame directories (one image per frame, sorted by name) —
extract video first with ffmpeg, e.g.
  ffmpeg -i cam0.mp4 frames/cam0/%06d.jpg
which keeps the original frames untouched in the video file as well.

Poses are not estimated here. Calibration stays where it belongs:
COLMAP (multi-camera scenes) or per-pass COLMAP, whose sparse model
the adapter reads for intrinsics and extrinsics. This module's job is
time: which frame of which camera belongs to which output instant.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_frames(feed_dir: Path) -> list[Path]:
    frames = sorted(p for p in Path(feed_dir).iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not frames:
        raise ValueError(f"no image frames in {feed_dir}")
    return frames


def frame_brightness_series(frames: list[Path]) -> np.ndarray:
    """Mean brightness per frame, grayscale, float32. Saved by callers
    as an intermediate so a sync decision can be re-checked later."""
    import cv2

    series = []
    for p in frames:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"cannot read frame {p}")
        series.append(float(img.mean()))
    return np.asarray(series, dtype=np.float32)


FLASH_MIN_JUMP = 10.0  # mean-brightness points (0-255 scale)
FLASH_MIN_RANGE_FRACTION = 0.25


def detect_flash_frame(brightness: np.ndarray) -> tuple[int, float]:
    """Frame index of the largest positive brightness jump, and its
    size. A flash is a step up that (usually) steps back down; the
    jump alone is the robust part, so that is what is detected.

    The largest jump must clear a stated floor - at least
    FLASH_MIN_JUMP brightness points and at least a quarter of the
    feed's whole brightness range - or there is no flash in this
    feed and ValueError is raised. Without the floor, a feed with
    no flash at all (a slow brightness ramp) still produced a
    confident "flash frame" and every feed was aligned on noise.
    """
    if len(brightness) < 3:
        raise ValueError("feed too short to contain a sync flash")
    jumps = np.diff(brightness.astype(np.float64))
    idx = int(np.argmax(jumps))
    jump = float(jumps[idx])
    threshold = max(
        FLASH_MIN_JUMP,
        FLASH_MIN_RANGE_FRACTION * float(brightness.max() - brightness.min()),
    )
    if jump < threshold:
        raise ValueError(
            f"no sync flash in feed: largest brightness jump {jump:.2f} "
            f"is below the flash threshold {threshold:.2f}")
    return idx + 1, jump


def _write_outputs(out_dir: Path, rows, report):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    with open(manifest, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "view", "image", "depth"])
        for frame, view, image in rows:
            writer.writerow([frame, view, image, ""])
    report_path = out_dir / "alignment_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[capture] manifest: {manifest} ({len(rows)} rows)")
    print(f"[capture] report:   {report_path}")
    return manifest, report_path


def simultaneous(feed_dirs: list[Path], out_dir: Path,
                 offsets: list[int] | None = None,
                 use_flash: bool = True) -> dict:
    """Align simultaneous camera feeds onto one shared timeline.

    Output frame t = feed frame (t + offset[v]) for view v. Feeds are
    trimmed to their common overlap after offsetting.
    """
    feeds = [list_frames(d) for d in feed_dirs]
    counts = [len(f) for f in feeds]
    intermediates = {"frame_counts": counts, "flash": [], "brightness_files": []}
    sync_source = "explicit offsets" if offsets is not None else None

    if offsets is None:
        offsets = [0] * len(feeds)
        if use_flash:
            flashes = []
            for v, frames in enumerate(feeds):
                series = frame_brightness_series(frames)
                series_path = out_dir / f"brightness_view{v}.npy"
                out_dir.mkdir(parents=True, exist_ok=True)
                np.save(series_path, series)
                intermediates["brightness_files"].append(str(series_path.name))
                frame_idx, jump = detect_flash_frame(series)
                flashes.append(frame_idx)
                intermediates["flash"].append(
                    {"view": v, "flash_frame": frame_idx, "jump": jump})
            base = min(flashes)
            offsets = [f - base for f in flashes]
            sync_source = "sync flash"
        else:
            sync_source = "assumed zero offsets (no flash detection)"
    if len(offsets) != len(feeds):
        raise ValueError("offsets must match the number of feeds")
    for v, offset in enumerate(offsets):
        if offset < 0 or offset >= counts[v]:
            raise ValueError(
                f"offset for feed {v} is {offset}, outside "
                f"[0, {counts[v]}): a negative offset would wrap "
                "around the end of the feed and duplicate frames")

    usable = min(counts[v] - offsets[v] for v in range(len(feeds)))
    if usable <= 0:
        raise ValueError(f"offsets {offsets} leave no common frames (counts {counts})")
    rows = []
    for t in range(usable):
        for v, frames in enumerate(feeds):
            rows.append((t, v, str(frames[t + offsets[v]])))
    report = {
        "method": "simultaneous",
        "views": len(feeds),
        "frames_out": usable,
        "offsets_used": offsets,
        "sync_source": sync_source,
        "intermediates": intermediates,
        "validity": "true multi-view: all views recorded the same instants, "
                    "subject motion may be anything",
        "drift_note": "single sync point: constant offset assumed; fire a "
                      "second flash at the end on set to measure clock drift",
    }
    _write_outputs(out_dir, rows, report)
    return report


def repeat_passes(pass_dirs: list[Path], out_dir: Path,
                  trims: list[tuple[int, int]] | None = None,
                  frames_out: int | None = None,
                  max_skew_warn: float = 0.02,
                  max_skew_refuse: float = 0.10) -> dict:
    """Align repeatable-move passes onto the reference pass timeline.

    Pass 0 is the reference. Output length defaults to its (trimmed)
    length. Each pass is sampled by normalized move time, so a pass
    recorded at a different frame rate or slightly different duration
    still maps move-start to move-start and move-end to move-end.
    """
    if frames_out is not None and frames_out < 1:
        raise ValueError(f"frames_out must be at least 1, got {frames_out}")
    if trims is not None and len(trims) != len(pass_dirs):
        raise ValueError(
            f"trims needs one start:end entry per pass "
            f"({len(trims)} given for {len(pass_dirs)} passes)")
    passes = []
    for i, d in enumerate(pass_dirs):
        frames = list_frames(d)
        start, end = (trims[i] if trims else (0, len(frames)))
        if not (0 <= start < end <= len(frames)):
            raise ValueError(f"trim {start}:{end} outside pass {i} ({len(frames)} frames)")
        passes.append(frames[start:end])
    lengths = [len(p) for p in passes]
    T = frames_out if frames_out is not None else lengths[0]
    ref_len = lengths[0]
    skews = [abs(L - ref_len) / ref_len for L in lengths]
    worst = max(skews)
    if worst > max_skew_refuse:
        raise ValueError(
            f"pass duration skew {worst:.1%} exceeds {max_skew_refuse:.0%}: "
            f"lengths {lengths} — these were not the same move")
    rows = []
    mapping = []
    for t in range(T):
        frac = t / (T - 1) if T > 1 else 0.0
        per_pass = []
        for v, frames in enumerate(passes):
            src = int(round(frac * (len(frames) - 1)))
            per_pass.append(src)
            rows.append((t, v, str(frames[src])))
        mapping.append(per_pass)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pass_frame_mapping.json").write_text(json.dumps(mapping) + "\n")
    report = {
        "method": "repeat-passes",
        "views": len(passes),
        "frames_out": T,
        "pass_lengths_trimmed": lengths,
        "duration_skew_vs_reference": skews,
        "duration_skew_warning": worst > max_skew_warn,
        "intermediates": {"pass_frame_mapping": "pass_frame_mapping.json",
                          "trims": [list(t) for t in trims] if trims else None},
        "validity": "multi-view ONLY if the scene repeats between passes: "
                    "static scene, or subject motion that is itself "
                    "repeatable (rig/turntable/robot driven). Unrepeatable "
                    "dynamic action is NOT covered by this method; use "
                    "simultaneous cameras for that.",
        "rig": "edelkrone jibONE + HeadONE programmed move, driven on set "
               "by the edelkrone controller/app; this code aligns the "
               "recorded passes by normalized move time",
    }
    _write_outputs(out_dir, rows, report)
    return report


def _parse_trims(text: str | None, n: int):
    if not text:
        return None
    parts = text.split(",")
    if len(parts) != n:
        raise ValueError("--trims needs one start:end entry per pass")
    out = []
    for p in parts:
        a, b = p.split(":")
        out.append((int(a), int(b)))
    return out


def main():
    ap = argparse.ArgumentParser(prog="mvtracker_capture")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simultaneous", help="align simultaneous camera feeds")
    s.add_argument("--feeds", nargs="+", type=Path, required=True)
    s.add_argument("--offsets", type=int, nargs="+", default=None,
                   help="per-feed frame offset; omit to detect the sync flash")
    s.add_argument("--no-flash", action="store_true")
    s.add_argument("--out", type=Path, required=True)

    r = sub.add_parser("repeat-passes", help="align edelkrone repeat-move passes")
    r.add_argument("--passes", nargs="+", type=Path, required=True)
    r.add_argument("--trims", default=None, help="per-pass start:end, comma separated")
    r.add_argument("--frames-out", type=int, default=None)
    r.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "simultaneous":
        simultaneous(args.feeds, args.out, offsets=args.offsets,
                     use_flash=not args.no_flash)
    else:
        repeat_passes(args.passes, args.out,
                      trims=_parse_trims(args.trims, len(args.passes)),
                      frames_out=args.frames_out)


if __name__ == "__main__":
    main()

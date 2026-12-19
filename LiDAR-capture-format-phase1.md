# LiDAR capture format, phase 1 (iPhone built-in only)

Design note, paper only. No code, no run, no downloads.
Written 2026-12-03, after the maintainer's phased LiDAR decision: start with the iPhone 15 Pro Max's built-in LiDAR only, measure the audit's LiDAR agreement numbers on real captures, and buy a dedicated external scanner only if those numbers show the phone sensor is the limiting factor.

This note is the contract a capture app must meet for phase 1 to work. It exists because the audit design in `ARC3D-audit-loop-InstanceRecon-mapping.md` needs per-frame LiDAR depth, confidence, and poses, and a capture that exports only a finished mesh, or only a video, cannot feed it.

## Why this format, in one paragraph

The audit checks the measured mesh and the generated objects against a sensor measurement that does not come from the images or the splat. That only works if the capture keeps the raw ingredients: one depth map per video frame, a confidence value per depth pixel, and the camera pose and lens parameters for that same frame, all tied together by timestamp. If any of those is missing, the audit falls back to checking the splat against itself, which is the shared-error problem the LiDAR integration was decided to fix.

## What the capture records, per frame

For every video frame kept for the pipeline, the capture records:

- The RGB frame, as captured.
- The ARKit depth map, unsmoothed, 256 by 192 pixels, in metres. This is the primary depth evidence.
- The ARKit smoothed depth map, same size and units, saved as a separate file. Smoothing is a choice the pipeline may use for fusion; it must never silently replace the unsmoothed map, because the audit needs to see the unmodified measurement.
- The depth confidence map, same size, with the ARKit confidence level per pixel (low, medium, high). No depth pixel is used without its confidence.
- The ARKit camera pose for that frame: position and orientation in the ARKit world frame, as a 4 by 4 transform.
- The camera intrinsics for that frame (focal length and principal point), as recorded by ARKit.
- A timestamp that ties the depth frame to its RGB frame, plus the capture's start time in a single clock.

Nothing in this list is optional. A capture missing confidence maps, or missing ARKit poses, is not a phase 1 capture; it is a video capture with a depth video attached, and the audit cannot use it.

## Folder layout

One capture is one folder:

```
<capture-name>/
  manifest.json
  rgb/frame_000001.jpg ...
  depth/frame_000001.depth ...      (unsmoothed, metres)
  depth_smooth/frame_000001.depth ...
  confidence/frame_000001.conf ...
  poses.json                        (per-frame ARKit pose + intrinsics + timestamp)
```

`manifest.json` records, for the whole capture: device model, iOS version, capture app name and version, start time, frame count, depth map size, the held-out frame rule (below), and a checksum per file. Per the maintainer's standing rule to save all intermediary files, the raw depth, smoothed depth, and confidence files are kept, not just the fused result. File formats (binary depth encoding, image compression) are the implementer's choice; the manifest must name them.

## Held-out frames for the audit

A fixed subset of depth frames is reserved for audit only and is never used in fusion, in scale estimation beyond the single global scale, or in training. The rule is deterministic and recorded in the manifest: every fifth depth frame, counting from the first, is held out. The per-object specification records which frames were held out, so the audit's independence is inspectable from the files, not asserted in a log line.

## What the audit does with this data

The four roles from the mapping note, stated against this format:

1. Metric scale anchor. LiDAR depth is in metres. Aligning the LiDAR points to the COLMAP sparse points gives one single global scale, computed with a robust estimator over high-confidence, non-edge pixels. Depth pixels near high depth gradients are excluded, because LiDAR depth smears across object edges.
2. Fusion input. LiDAR depth joins splat-rendered depth in the TSDF fusion, weighted by confidence and range: full weight under 3 metres, tapering to zero at 5 metres. Where LiDAR and splat depth disagree beyond threshold, the pixel is flagged in the run record, not silently averaged.
3. Independent audit reference. Each audited object is rendered into the held-out depth frames and compared against the LiDAR depth there. This is the check whose evidence did not build the thing being checked.
4. Ground contact. LiDAR points classified as floor give a ground surface measured independently of the reconstruction, for the ground-contact check.

## Acceptance checks for a capture

Before a capture is accepted into the pipeline, these checks run and are recorded in the run record:

- Frame counts match across RGB, depth, smoothed depth, and confidence, and every timestamp is present and monotonic.
- Depth maps are finite and in metres over the expected range; the share of missing or invalid depth per frame is reported.
- Confidence distribution is reported (share low / medium / high), and the share of frames with less than, say, half high-confidence pixels is reported, not hidden.
- Range histogram is reported: share of depth under 3 metres, 3 to 5 metres, beyond 5 metres.
- ARKit pose continuity is checked: no unexplained jumps between consecutive frames.
- COLMAP-to-ARKit alignment residual is reported after the single global scale is fitted, so a capture whose two pose sources disagree is caught before it feeds the audit.

A capture that fails the count or timestamp checks is rejected. A capture with poor confidence or range coverage is accepted with the limitation recorded, and the audit report must say which objects had LiDAR evidence and which were checked by splat-based methods only.

## What this format is not

- It is not a fused mesh export. A mesh is a result the audit cannot inspect; this format keeps the per-frame evidence.
- It is not smoothed depth only. The unsmoothed map is the measurement; the smoothed map is a processing choice.
- It is not video plus a depth video with no poses. Without per-frame poses and intrinsics, depth cannot be placed in the scene at all.
- It does not change the measured-mesh rule. LiDAR depth feeds the measured mesh through the same TSDF fusion as splat depth, and the measured mesh is still never overwritten by completion.

## Limits, restated from the mapping note

- The iPhone 15 Pro Max's LiDAR scanner is specified by Apple to measure distance up to 5 metres, and a peer-reviewed comparison measured about 2.06 centimetres root mean square error at up to 3 metres. Beyond 5 metres, recorded depth error grows sharply. The audit weights LiDAR by confidence and range, never as uniform truth.
- At 256 by 192, small or distant objects carry only a handful of real depth samples; for them LiDAR gives a coarse size and position check, not a surface check.
- Dark, shiny, and transparent surfaces return poor or no LiDAR depth, the same surfaces that trouble the splat.
- Existing plain-video captures contain no LiDAR data. This format applies to new captures only.

## Which app records it: decided

the maintainer decided on 2026-12-03: build this capture format into SiteReConstruction directly, without checking scanscape first. SiteReConstruction is our iOS capture app, already on TestFlight. The scanscape question is closed by that decision, not left open: no scanscape verification is part of this work.

## Bottom line

Phase 1 needs exactly one new thing: a capture that records RGB, unsmoothed and smoothed depth, confidence, ARKit pose, and intrinsics per frame, with every fifth depth frame held out for audit. Everything downstream of that, scale, fusion, ground contact, and the audit gate, is already specified in the mapping note. the maintainer approved building the capture feature into SiteReConstruction on 2026-12-03.

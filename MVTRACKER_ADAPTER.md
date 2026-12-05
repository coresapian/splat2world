# MVTracker adapter — notes (2026-12-02; committed 2026-12-04 in the MVTracker merge)

Files added by this work, all committed:
- `mvtracker_adapter.py` — data conversion only, no model code, no inference.
- `mvtracker_capture.py` — multi-view capture ingest (see the capture section below).

## What it does
Converts a calibrated splat2world scene into MVTracker's input formats:
- `.npz` tensor bundle matching the official demo sample exactly
  (rgbs [V,T,3,H,W] uint8, depths [V,T,1,H,W], intrs [V,T,3,3],
  extrs [V,T,3,4] world->camera, query_points [N,4] = t,x,y,z)
- `.pkl` scene in MVTracker GenericSceneDataset format (dicts keyed by view)
- `.json` validation report (shapes, valid-depth fraction, scale used)

Cameras come from the undistorted COLMAP sparse model via pycolmap
(PINHOLE only, same rule as `tsdf_mesh.py`). Grouping of images into
views x frames is explicit in a manifest CSV: `frame,view,image,depth`.

## Depth is a required input
(Superseded by the 2026-12-02 update below: `tsdf_mesh.py` now saves
its per-view depth maps by default, and this adapter consumes them.)
`tsdf_mesh.py` renders expected depth + opacity from the trained splat
with gsplat (`render_mode="ED"`, opacity threshold 0.5); the maps are
saved to the depths directory beside the mesh, with an `index.json`
naming each view's files. The adapter refuses rows with no depth file
unless `--allow-zero-depth` is passed for a structural dry check —
it does not invent depth.

## Monocular limitation, stated plainly
A splat2world iPhone capture is one moving camera, so V=1. MVTracker
accepts that, but a static scene filmed by a moving camera is
camera-motion tracking, not the dynamic multi-view tracking MVTracker
was trained for. The adapter requires `--mode monocular|multiview`
and records the mode in its report. Monocular results validate the
pipeline mechanics only. True multi-view use needs synchronized
cameras (the VisionVend / multi-camera case).

## Normalization
Uniform scale only, following MVTracker's own auto normalization:
camera-centre radius scaled to a target radius (default 6.3), with
depth, extrinsic translations and query points scaled consistently
(the rules in `mvtracker.datasets.utils.transform_scene`). No rotation
or translation alignment is applied: a COLMAP world frame's up axis
is not guaranteed, and MVTracker's ground-plane-parallel-to-XY
assumption must be checked per scene, not assumed.

## Verified
- Adapter validated against the real MVTracker demo sample
  (Hugging Face `ethz-vlg/mvtracker`, `data_sample.npz`: 4 views,
  24 frames, 480x640, 384 queries, 87.96% valid depth):
  bundle validation, normalization (scale 1.1288 brings camera radius
  to exactly 6.3), query sampling from depth, and pickle round-trip
  all pass. Test: `~/mvtracker-smoke/test_adapter_demo.py` on the Mac.
- MVTracker itself ran end to end on the MacBook M4 Pro (MPS) with
  that sample and the released checkpoint: see the smoke report in
  `~/mvtracker-smoke/` on the Mac.

## Not done / still owed
- No run on a real splat2world scene yet: needs saved depth maps first
  (see above) and a manifest for one captured scene.
- No ai-gpu (RTX 4060 Ti 16 GB) measurement yet: Proxmox/ai-gpu were
  unreachable on 2026-12-02 (move). The CUDA-ready rerun script is
  `~/mvtracker-smoke/smoke_aigpu.py` on the Mac; it reports peak CUDA
  memory, which is the number that decides 16 GB fit.

## Update 2026-12-02 09:15 MST — depths and intermediates now saved
tsdf_mesh.py now saves every per-view intermediate by default to
<output directory>/depths (override --depth-dir, opt out only with
--no-save-intermediates): masked depth fused, raw expected depth,
opacity, valid mask (all .npy per view), plus index.json carrying
each view's K and world-to-camera matrix and valid fraction.
David's standing rule: save intermediary files and data as well,
not just final outputs. Verified: py_compile passes, splat2world
test suite 156 passed on the Mac. A real fusion run to produce the
first saved maps still needs ai-gpu (gsplat/CUDA), which was
unreachable at this time.

## Multi-view capture (David 2026-12-02)
David has multiple cameras, plus an edelkrone jibONE / HeadONE
motion-control rig. Two real routes, with different validity:
- Simultaneous cameras: true multi-view for dynamic subjects.
  Needs frame synchronization (same start trigger / sync event in
  every feed to align frame indices) and a calibrated pose per
  camera per timestamp (fixed cameras: one pose per view; moving
  cameras: COLMAP per pass).
- Repeatable-move spoofing: run the same programmed jibONE/HeadONE
  move from different rig positions and align passes by move
  timecode. This is genuine multi-view only while the scene is
  static (rooms, sites — the splat2world/OpenSpace case) or the
  subject motion itself repeats exactly (rig- or robot-driven
  motion, turntable). It does not spoof unrepeatable dynamic action
  such as a person walking freely; different passes are different
  performances. For static scenes the resulting tracks measure
  camera-motion/reconstruction consistency, which is the validation
  use proposed for MVTracker here.

## Capture methods implemented (2026-12-02)
mvtracker_capture.py (same repo, committed):
- simultaneous: aligns N camera frame folders on one timeline via
  explicit offsets or a detected sync flash (largest mean-brightness
  jump per feed, series saved as brightness_view<N>.npy). Outputs
  manifest.csv + alignment_report.json.
- repeat-passes: aligns edelkrone jibONE/HeadONE repeat-move passes
  by normalized move time (pass 0 is the timeline reference), with
  per-pass trims, resampling, a duration-skew warning at 2 percent
  and refusal at 10 percent (not the same move). Outputs manifest,
  report, and pass_frame_mapping.json. The rig is driven on set by
  the edelkrone controller/app; this code aligns recordings, it does
  not drive the rig (no stable public timeline API exists to script).
Both save all intermediates (brightness series, flash scores,
offsets, mappings, skews) in their reports. Poses/calibration stay
in COLMAP, read by mvtracker_adapter.py.
Verified on the real MVTracker demo sample (its 4 views as 4 feeds /
4 passes): simultaneous aligned + offset cases, repeat-pass identity
and 12-frame resample alignment, and refusal of a 20-frame pass
against 24-frame passes all pass (~/mvtracker-smoke/test_capture_demo.py).
Flash detection mechanics run on real frames; the demo clip contains
no flash, so detection accuracy on a real sync flash is first proven
on set, not claimed here.

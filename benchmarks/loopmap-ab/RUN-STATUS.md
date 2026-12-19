# LoopMap vs COLMAP A/B test — RUN STATUS (2026-12-13 evening run)

Run ordered by the user ("run loopmap", the GPU workstation queue chat, 2026-12-13 19:07 MST),
queue position 1, go file hidden_files/loopmap-ab-go.txt. One run as briefed.
Claim loopmap-ab placed 19:15 MST, released 19:37 MST. All work in
<DATA_ROOT>/nvme1/loopmap-ab/ on the GPU workstation. COLMAP reference untouched.

## Checkpoint — DONE, verified
- facebook/loopmap access granted to the user's account 2026-12-13 14:52 MST (403 cleared).
- model.safetensors downloaded on the GPU workstation in 2 min 57 s with
  HF_HOME=<DATA_ROOT>/nvme1/loopmap-ab/hf-home (local fast drive, never the
  default cache, which links into the hanging 24-terabyte share). The account
  token was copied out of the old cache into the local HF_HOME first
  (probe read succeeded in under 15 s).
- Size 4,584,798,212 bytes; SHA-256
  7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57 — matches
  the Hugging Face file metadata exactly.
- Licence, one line: FAIR Noncommercial Research License.

## Inputs staged to the fast drive first (standing rule)
- The 153 frames were copied from coldstore
  (<DATA_ROOT>/coldstore/the GPU workstation-offload/splat2world-run/work-full/scene/images)
  to <DATA_ROOT>/nvme1/loopmap-ab/frames153 and verified: 153 files, 63 MB,
  copy exit code 0. The run read only the staged copies.

## Stage 1 — LoopMap inference — DONE
- Mode: memory-efficient WITH host offload
  (MemoryEfficientInference, host_offload_above_patches=0 — the exact
  schedule loopmap-benchmark-memory --offload uses), adaptive stopping on,
  input long side 512, tensor (153, 3, 288, 512). Torch defaults, no TF32
  override, same as loopmap-infer.
- Wall time: 168 s total (checkpoint load 17 s, loop 129 s).
- K_stop = 5 (adaptive rule fired; signals 1.191, 0.355, 0.224, 0.129).
- Peak GPU memory: 12,046 MiB for the LoopMap process (1-second
  compute-apps polling); card total peak 13,482 MiB including the unclaimed
  DimOS processes (about 1,362 MiB). Torch allocator peak 8,098 MiB
  allocated / 11,852 MiB reserved. Fits the 16 GB card.
- Peak host RAM: 9,503 MiB (process resident set size).
- Outputs: run/scene.npz (383 MB), run/scene.ply (22,560,768 points),
  run/run-metrics.json, run/infer.log, run/peak_gpu.csv, run/peak_apps.csv.
- STANDING BUDGET for LoopMap in the queue file: 12,046 MiB measured peak
  (solo run; provisional full-card claim retired).

## Stage 2 — COLMAP export — DONE
- loopmap-export-colmap run/scene.npz run/colmap.zip (default cap).
- ZIP holds a complete scene: images/ (153 PNG files at 512x288) and
  sparse/0/ with rigs.bin, frames.bin, cameras.bin, images.bin,
  points3D.bin — the modern COLMAP layout, file-for-file the same layout
  as the proven scene138 COLMAP model FasterGS trained on.
- Inventory via pycolmap 4.2.1 (unmodified): 153 cameras (one PINHOLE per
  image, 512x288, focal about 379 px, principal point 256.5 / 144.5),
  153 of 153 images registered, 100,000 points (the export cap), every
  point track length exactly 1 (one observation per point, as the brief
  predicted), 153 rigs / 153 frames.

## Stage 3 — Pose comparison — DONE (excellent agreement)
Method identical to dvlt-test/pose_compare153.py (Umeyama similarity
alignment, scale included). Reference read from the ORIGINAL binary model
at work-full/scene/sparse/0, read-only — the text copy at
~/keystone-vggtmu/colmap-ref-txt is truncated at 8 MiB (23 images), as
the DVLT script records. Matched 153 of 153 frames by file stem.
- Global scale factor (LoopMap to COLMAP): 3.9727
- Position difference after alignment: median 0.143 % of scene extent,
  90th percentile 0.220 %, max 0.268 % (extent = COLMAP centre
  bounding-box diagonal, 11.90)
- Rotation difference: median 0.378 degrees, 90th percentile 0.454,
  max 0.529
- LoopMap focal at full resolution equivalent: 2839 / 2844 px vs COLMAP
  reference 2844.9 px (within 0.2 %)
- Full numbers: run/pose-compare.json

## Stage 4 — FasterGS format gate — NOT COMPLETED (infrastructure block)
The unmodified FasterGS loader (nerficg train.py + fastergs-env, the exact
path the DVLT A/B used) never started. Cause, measured: its only
installation lives under <DATA_ROOT>/nvme1/splat2world-run, a symlink into
coldstore (/dev/sdb, ext4), and that disk is currently serving random
reads at 0.02–4 MB/s (iostat: 99.9 % utilised at 2 reads/s, mean read
wait 463 ms). Three attempts, all starved in Python import page-in with
zero CPU time and empty logs:
1. Direct run, 19:19 MST: killed after 10 min, 1.02 GB read, rate
   collapsing to 0.2 MB/s.
2. Relaunch (page cache was not retained): 12 MB read in 2 min, killed.
3. Staging the environment to the fast drive: rsync reached 212 MB in
   ~100 s; tar reached 5.8 MB in ~4 min. Both abandoned as hopeless
   tonight; partial staged copies deleted.
Sequential single-file reads still manage 18.3 MB/s, so this is a
random-read / seek failure, not a dead disk. This is NOT a LoopMap
format failure: pycolmap parses the export completely and the layout is
identical to a model FasterGS has trained on. The live unmodified-loader
test itself remains UNVERIFIED and is owed in the next daytime window,
after the coldstore disk is dealt with (or the environment is staged
while the disk is healthy).

## Stage 5 — FasterGS training leg + TSDF — HELD (pending, not failed)
Depends on the format gate and on the same fastergs-env, so it cannot
run tonight. Per the queue chat's night-boundary rule it holds for the
next daytime window and is reported as pending. Expected cost when it
runs: about 22 min for 30,000 iterations (phase-5 COLMAP run timing).
Note for that run: FasterGS keeps cameras fixed in these configs (no
pose optimisation flags in the phase-5 yaml), so the honest comparison
column is the paper's fixed-camera one (LoopMap trails COLMAP by
1.5–2.0 dB there, vs 0.3–0.6 dB with pose optimisation).

## MapAnything knock-on (brief step 9, report only)
LoopMap exports poses and intrinsics at inference resolution (512x288)
at an arbitrary global scale (factor 3.9727 to COLMAP units here). The
MapAnything multi-view stereo runner requires known COLMAP intrinsics
and poses at FULL image resolution. The export does not satisfy that as
written; it would after a converter that rescales intrinsics by
3840/512 = 7.5 (focal 379 -> 2844 px, principal point likewise) and
rewrites camera width/height to 3840x2160, keeping the exported poses
and the full-resolution images. That converter belongs in the test
directory only; it was not needed for the gate attempt because the
export ZIP already carries its own 512x288 images matching its
intrinsics.

## Recommendation
Adopt LoopMap as the fallback pose path, pending the live loader test:
poses agree with COLMAP to 0.14 % of scene extent and 0.38 degrees
median, it fits the 16 GB card with room to spare (12,046 MiB peak),
153 frames took 168 s end to end, and the export is structurally a
standard modern COLMAP model. Do not adopt as the main path until the
unmodified FasterGS load and the 30,000-iteration A/B (fixed-camera
column) have actually run.

---

# ADDENDUM — continuation run, 2026-12-13 evening (the user: "continue", via queue chat 20:01 MST)

Claim loopmap-ab placed again 20:22:57 MST, released 20:48:26 MST.
Everything below ran from copies on the fast drive; the COLMAP reference
was not touched; FasterGS and its loader were never patched.

## Staging — DONE (the fix for the coldstore fault)
- nerficg loader code: tar stream, 185 MB, 11 seconds.
- fastergs-env: 77,847 files, about 15 GB, copied largest-first with 8
  parallel workers, 20:04-20:22 MST. 4 files with spaces in their names
  failed in the list pass and were copied individually afterwards;
  landed count verified 77,847 of 77,847. Zero other copy errors.
- Landed at <DATA_ROOT>/nvme1/loopmap-ab/staged/ (nerficg + fastergs-env).
  Byte-for-byte copies; only the location changed. Staged torch imports
  in 2.8 s (2.15.0+cu132, CUDA available) vs 10+ minutes starved on
  coldstore. One relocation note: the env's editable MapAnything install
  still points at the coldstore source tree; the Colmap training path
  never imports it, and nothing in the staged copy was edited.

## Stage 4 — Format gate — PASS, with a test-directory converter
Attempt 1, export as-is (staged unmodified loader, 10-iteration config):
genuine FAIL. The loader read the model with pycolmap, then crashed:
"loading camera views: 0/0" and ZeroDivisionError at
src/Datasets/Colmap.py line 105, idx2timestamp = 1 / last_view_idx.
Cause, read from the loader source: it iterates per camera and divides
by (views for that camera - 1), assuming at least 2 images per camera.
LoopMap exports ONE PINHOLE camera per image (153 x 1), so it divides
by zero on the first camera. The DVLT A/B hit this identical defect
(convert_to_colmap.py carries the phase-2 fix comment) — it is a
loader assumption, not corrupt LoopMap data.
Converter (test directory only, convert_loopmap_shared_camera.py):
merged the 153 per-image cameras into ONE shared PINHOLE camera using
the median intrinsics (fx 378.55, spread 378.10-379.32; fy 379.14;
cx 256.5, cy 144.5), wrote the model as COLMAP text, and copied poses,
image names, points, colours, tracks and 2D observations through
unchanged. Readback verified: 1 camera, 153 images, 153 registered,
100,000 points. Images unchanged (the export's own 512x288 PNG files).
Attempt 2 with the converted model: GATE PASS. Dataset loaded,
100,000 Gaussians initialised, 10 of 10 training iterations completed,
exit code 0 (run/gate4.log).
Per the brief's pass bar, loading "with a converter confined to the
test directory" counts as a pass.

## Stage 5 — FasterGS training leg — DONE
- Same settings as the COLMAP-pose phase-5 baseline (30,000 iterations,
  seed 0, SH degree 3, image scale factor 0.5, densification as in the
  phase-5 yaml); only the dataset path and model name changed. No
  camera pose optimisation anywhere in the config — cameras fixed, so
  the paper's fixed-camera column is the honest comparison.
- Wall time 4 minutes 55 seconds (baseline phase-5 run: about
  21 minutes 40 seconds, on full-resolution-derived images).
- Final Gaussians: 817,379 (baseline phase-5: 3,255,055 — different
  input resolution and point seeding; not a quality score by itself).
- Peak GPU during training: 1,522 MiB for the training process
  (256x144 renders). LoopMap's standing budget stays 12,046 MiB
  (the inference peak) per the queue chat's instruction.
- Splat exported: final.ply, 817,379 Gaussians, 184 MB.

## Splat quality comparison (DVLT render protocol, render_psnr5.py)
Held-out protocol: 15 views (every 10th), gsplat renderer, SH 3,
scale 0.5, each path rendered with its own poses against its own
ground-truth images:
- LoopMap splat: median PSNR 35.96 dB (mean 35.62, min 30.95,
  max 37.05), L1 0.0117 — at 256x144, against its 512x288 images.
- COLMAP phase-5 splat: median PSNR 25.77 dB (mean 25.41, min 23.20,
  max 27.15), L1 0.0359 — at 1920x1080, against full-resolution images.
These two numbers are NOT like-for-like and must not be read as a
10 dB win: (1) the render resolutions differ by 56x in pixels;
(2) the 15 views were held out of the COLMAP phase-5 training
(138-frame subset) but were INSIDE LoopMap's training set (it trained
on all 153), which favours LoopMap; (3) the COLMAP splat was rendered
through the full undistorted model's poses, per the DVLT protocol.
Matched single view (frame_000100, both rendered at about 256x144):
LoopMap 34.65 dB, COLMAP 18.61 dB, and the saved side-by-side renders
(run/spot_loopmap_100.png, run/spot_colmap_100.png) show the LoopMap
render visually faithful to ground truth while the COLMAP render
shows ghosting around the main structure on this view. That is
evidence about this baseline render path, not proof that COLMAP
poses are worse — the pose numbers in Stage 3 say the opposite.
A decisive quality A/B needs a shared held-out split at matched
resolution, which neither the existing baseline run nor this test
produced.

## TSDF mesh comparison — DONE (same band)
LoopMap splat through the existing TSDF stage (tsdf_mesh.py, scene
extent mode, image scale 0.5): 148,997 vertices, 193,127 faces,
voxel 0.0871 on extent 44.57 (LoopMap units).
COLMAP-pose baseline mesh (work-full/model/tsdf/mesh.ply, from the
full COLMAP-pose splat): 144,571 vertices, 187,899 faces, voxel
0.3115 on extent 159.47 (COLMAP units; same voxel-to-extent ratio).
Component analysis (dvlt-test/mesh_stats.py; outliers = components
under 0.1% of the largest):
- LoopMap mesh: 9,607 components, largest 51,263 tris (26.5%),
  18 components at or above 1% of largest, outlier components 9,504
  holding 22.14% of triangles.
- COLMAP mesh: 9,453 components, largest 53,756 tris (28.6%),
  17 components at or above 1%, outliers 9,374 holding 22.85%.
Mesh character is the same on every measure.

## Final recommendation (updated with the gate result)
ADOPT AS FALLBACK — proven end to end tonight: inference fits the
card (12,046 MiB peak), poses match COLMAP to 0.14% of scene extent,
the export loads in unmodified FasterGS with one small, recorded,
test-directory converter (shared camera merge), training completes
in under 5 minutes at these settings, and the TSDF mesh is in the
same band as the COLMAP-pose mesh. Do NOT adopt as the main path
yet: the one comparison that would justify replacing COLMAP — a
like-for-like held-out PSNR at matched resolution with cameras
fixed — has still not been run by anyone, and the paper's
fixed-camera column predicts LoopMap trailing by 1.5-2.0 dB there.
That single experiment is the remaining work.

---

# ADDENDUM 2 — the decisive training A/B, 2026-12-13 20:50-21:02 MST
(the user's direct order in this chat: "can we run the loader test and the
training A/B actually run". Claim loopmap-ab 20:50:26, released 21:02:28.)

## Loader test — status, plainly
It has actually run, three times: (1) on coldstore, starved before the
loader started (infrastructure, no verdict); (2) from the staged copy,
raw export: the unmodified loader crashed, ZeroDivisionError at
Colmap.py line 105 — a real loader verdict on the raw export;
(3) from the staged copy with the test-directory shared-camera
converter: loaded and trained cleanly. That is the complete loader
story; there is no fourth version.

## Matched training A/B — the experiment the first report said was missing
Protocol, identical for both paths unless stated:
- Same trainer (staged nerficg FasterGS), same base config as the
  phase-5 baseline (30,000 iterations, seed 0, SH degree 3,
  densification unchanged), cameras fixed (no pose optimisation).
- Shared held-out split: TEST_STEP 10 in the loader, so every 10th
  view in name order (16 views: frame_000001, 000011, ..., 000151)
  was EXCLUDED from training for both paths and used only for scoring.
- Matched training render size 256x144: LoopMap scene at image scale
  0.5 (512x288 source), COLMAP undistorted scene at image scale
  0.06781 (3775x2123 source, staged locally first, 829 MB tar copy).
- Both trainings exit code 0, about 5 minutes each. Peak GPU memory
  for either training process: 1,382 MiB.
- Final Gaussians: LoopMap 810,205; COLMAP 675,842.
Scoring (DVLT gsplat renderer, each splat through its own poses
against its own ground-truth images, on the 16 held-out views):
- LoopMap: median PSNR 33.45 dB, mean 33.21, min 29.19, max 35.86,
  L1 0.0154.
- COLMAP: median PSNR 33.88 dB, mean 33.59, min 29.40, max 36.25,
  L1 0.0145.
- Gap: COLMAP ahead by 0.43 dB median (0.38 dB mean) — same direction
  as the paper's fixed-camera prediction (LoopMap trails by 1.5-2.0
  dB) but roughly a quarter of the predicted size, on this scene.
Remaining caveats: one scene; scoring at 256x144 (both paths), so
this measures pose quality at LoopMap's working resolution, not
full-resolution delivery; LoopMap poses reach full resolution only
through an intrinsics-rescaling converter (recorded in the first
report's MapAnything note).

## Recommendation, revised with the A/B result
The fallback case is now closed: LoopMap is proven end to end and,
in the honest fixed-camera configuration, it trails COLMAP by only
about 0.4 dB on held-out views of this scene while producing poses
in 168 seconds. Main-path adoption is defensible on these numbers
for work at this resolution; it still rests on one scene, and
COLMAP remains the safer default for full-resolution delivery.
That final call is the user's.

---

# DECISION — the user, 2026-12-14 09:19 MST (this chat)
Keep BOTH pose paths. Pose source becomes a user-selectable option in
the pipeline, framed as quality versus speed:
- "Quality" = COLMAP poses (held-out 33.88 dB median, native
  full-resolution, loads into FasterGS as-is; slow pose step).
- "Speed" = LoopMap poses (held-out 33.45 dB median, 0.43 dB behind;
  poses for 153 frames in 168 s, 12,046 MiB peak; export needs the
  shared-camera converter in the test record, and an intrinsics
  rescale for full-resolution delivery).
Neither path is dropped. Implementation belongs to the splat2world
work stream; this record is the measured basis for the option's
labels.

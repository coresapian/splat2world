# WildTrack3D adapter

`wildtrack3d_adapter.py` connects WildTrack3D (open-vocabulary 3D object
tracking in a single video: per-frame pixel masks, metric 3D centres and
sizes, and metric depth maps) to the splat2world pipeline. It exists to
keep moving people and vehicles out of a reconstruction, and to cut
tracked objects out of a finished splat on their own.

## What the pipeline does with it

With `--wildtrack` passed, the orchestrator adds three stages:

1. `wildtrack_track`, after frame extraction and before poses. The
   adapter's `track` subcommand runs under the WildTrack3D Python
   (`--wildtrack-python-bin`, a Python with the `wilddet3d` package and
   its dependencies) against the checkpoint named by
   `--wildtrack-checkpoint`. It detects the classes named by
   `--wildtrack-prompts` (default `person,construction worker,vehicle`)
   on the first extracted frame, removes duplicate detections, drops
   any detection under `--wildtrack-min-box-score` (default 0.6;
   0 keeps everything), and tracks every remaining object through every frame. Outputs, in the
   run's `wildtrack/` working folder:
   - `masks_colmap/<image>.png`: white = usable pixels, black = tracked
     dynamic object.
   - `masks_sfm/<image>.png`: the dynamic region in the NeRFICG Colmap
     dataset's `sfm_masks` convention (white = region), one file per
     undistorted image name, for mask-aware consumers.
   - `masks_by_object/object_<i>/<image>.png`: one mask per object.
   - `depth/<frame>.npy`: the model's metric depth map per frame.
   - `tracks.json`: per object, per frame: presence score, metric
     centre, metric size, mask pixel count, plus the frame-0 prompt box.
2. COLMAP feature extraction gets `--ImageReader.mask_path` pointing at
   `masks_colmap/`, on both pose paths (the DVLT-refined path builds its
   extractor from the same command builder). COLMAP extracts no features
   on black pixels, so tracked objects never enter the sparse point
   cloud that seeds training.
3. `wildtrack_warp_masks`, after image undistortion. The per-object
   masks are warped from the original frames into the undistorted
   frames with the two models' cameras (standard undistortion map:
   target pixel to normalised coordinates, source distortion applied,
   source projection, nearest sample), so they line up with the
   training images and the undistorted poses.
4. `wildtrack_prune`, after the splat export. A Gaussian belongs to an
   object in one view when its centre projects inside the object's
   warped mask in that view and its camera-space depth is inside the
   object's tracked depth band for that frame (tracked centre depth
   plus/minus half the object's largest size plus
   `--wildtrack-band-margin` metres). The depth band is what stops the
   wall behind a walking person, which also projects into the person's
   mask, from being deleted. The tracked sizes are metric and COLMAP
   units are arbitrary, so the prune step first estimates the scale
   between the two from the sparse points and the depth maps (median
   ratio of COLMAP point depth to model depth at the point's pixel);
   the estimate and its spread are recorded in the report. A Gaussian
   is removed when it belongs to any object in at least
   `--wildtrack-min-views` views and at least
   `--wildtrack-min-fraction` of the views where it projects inside the
   image. Outputs, in the output folder's `wildtrack/` folder:
   - `scene_pruned.ply`: the trained splat with dynamic Gaussians removed.
   - `isolation/object_<i>.ply`: one splat per tracked object.
   - `prune_report.json`: counts, the rule settings, the depth scale.
   The report is also embedded in `metadata.json` under `wildtrack`.

One honest limitation: the FasterGS trainer in the NeRFICG framework
loads `sfm_masks` into its dataset views but its loss does not consume
them, so the masks do not change the training loss itself. The two
routes that do change the result today are the COLMAP feature masking
before training and the pruning after training. The `sfm_masks` files
are written anyway, in the framework's own convention, so a mask-aware
trainer can use them without another adapter change.

## Standalone use

The adapter's subcommands also run on their own:

```
python wildtrack3d_adapter.py track --images frames/ --out wildtrack/ \
    --checkpoint model.ckpt --prompts person,vehicle --fps 2
python wildtrack3d_adapter.py warp-masks --model-original sparse/0 \
    --model-undistorted scene_undistorted/sparse/0 \
    --masks-in wildtrack/masks_by_object --masks-out wildtrack/masks_warped
python wildtrack3d_adapter.py prune --splat scene.ply \
    --model scene_undistorted/sparse/0 --masks-dir wildtrack/masks_warped \
    --tracks wildtrack/tracks.json --pruned-out scene_pruned.ply \
    --isolation-dir isolation/ --report prune_report.json \
    --depth-dir wildtrack/depth
python wildtrack3d_adapter.py depth-check \
    --model scene_undistorted/sparse/0 --depth-dir wildtrack/depth
python wildtrack3d_adapter.py analyse --tracks wildtrack/tracks.json
python wildtrack3d_adapter.py export-boxes --tracks wildtrack/tracks.json \
    --model scene_undistorted/sparse/0 --out wildtrack/boxes.json \
    --ply wildtrack/boxes.ply --depth-dir wildtrack/depth
```

`analyse` grades a finished track run from its own outputs: per object, presence fraction,
score statistics, dimension stability per axis, centre jitter (mean and largest frame-to-frame
step and total path length), and the mask overlap between neighbouring frames. `export-boxes`
writes one oriented box per object in COLMAP world coordinates (`boxes.json`: centre, size,
rotation, the eight corners and the twelve edges per object, through the reference frame's pose
and the depth-estimated scale), plus a corners PLY with one colour per object, so a viewer can
draw the measured boxes over the finished splat.

Options added in the v2 pass (2026-12-16):

- `track --redetect-every N` re-runs detection every N frames (and early when the tracked mask
  area collapses) and takes in objects that enter the scene late; each object records its
  `start_frame`. Off by default. The orchestrator flag is `--wildtrack-redetect-every`.
- `track --intrinsics fx,fy,cx,cy` uses the given camera intrinsics instead of the model
  library's guessed defaults. Either way, `tracks.json` records which source was used, the
  checkpoint path and its SHA-256 hash, and the rotation and dimension conventions
  (`schema_version` 2). Frame records carry the rotation matrix and yaw/pitch/roll per frame;
  missing values are `null` and every JSON file is strict (no NaN tokens).
- `track --smooth-window N` also writes `center_m_smoothed` and `dims_m_smoothed` per frame
  (a centred moving average; raw values are always kept). `prune --use-smoothed` builds its
  depth bands from the smoothed values.
- Prune depth bands now come from the eight corners of the rotated box when a rotation is
  stored (the object's true depth extent), falling back to the largest-dimension rule for
  older files. `prune_report.json` also reports how many Gaussians sat just under the vote
  threshold (`borderline`), and per isolated object the cluster's own centroid and extents
  against the expected ones.
- Every stage appends one strict-JSON record per run to `run_log.jsonl` in the run's
  wildtrack folder (stage, wall seconds, counts; the track stage adds peak graphics card
  memory), when the orchestrator runs it or when `--log-file` is passed.

`depth-check` prints the scale estimate with the depth-consistency
statistics (sample count, ratio quartiles, correlation between COLMAP
point depths and model depths, median relative error after scale
alignment, fraction of points within 25 percent). It is the quickest
way to judge whether the model's depth is behaving on a new scene.

## Measured behaviour

All numbers from the paired proof runs of 2026-12-16 on the Pexels
construction walkthrough clip 5423610 (16 seconds, 1920x1080, camera
walking behind a worker through a cinder-block interior), run on an
RTX 4060 Ti: one baseline pipeline run and one `--wildtrack` run, both
at the pipeline defaults (2 frames per second extraction, sequential
matching, 7,000 training iterations).

Tracking cost and mask quality, one worker:

| Sampling | Frames | Track time | Rate | Peak graphics memory | Presence score, minimum | Mean overlap of neighbouring masks | Tracked box versus fresh detection, overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 frames per second | 32 | 18.4 s | 1.74 per second | 7,738 MiB | 0.9996 | 0.905 | 0.87 to 0.98 |
| 6 frames per second | 96 | 56.5 s | 1.70 per second | 7,738 MiB | 0.9996 | 0.961 | 0.88 to 0.99 |
| 15 frames per second | 240 | 145.6 s | 1.65 per second | 7,738 MiB | 0.9995 | 0.982 | 0.88 to 0.99 |

Memory does not grow with frame count and the rate is flat, so cost
scales linearly: a 10 minute walkthrough costs about 12 minutes of
tracking at the pipeline's 2 frames per second, about 91 minutes at
15. Masks get smoother, not worse, at higher frame counts.

Poses and geometry. Masking removed 35 percent of frame-0 keypoints
(4,253 to 2,963; every remaining keypoint verified inside the usable
mask area, which also confirms the mask polarity COLMAP expects). The
masked reconstruction registered all 32 images with 3,117 points at
0.858 pixels mean reprojection error, against the baseline's 3,404
points at 0.884 pixels. Points sitting on the tracked people: 322 of
the baseline's 3,404 sparse points had a majority of their observations
on a person; the masked model had 0. One mapper setting matters here:
with the people masked out, the remaining features move almost purely
forward, and COLMAP's mapper rejected every initial pair under its
default forward-motion limit (0.95). The run used
`--colmap-init-max-forward-motion 1.0`; with exhaustive matching the
masked model reached 4,048 points.

Pruning and rendering. The prune step removed 35,064 of 189,842
Gaussians (18.5 percent): 22,764 belonging to the worker and 12,300 to
seven spurious "vehicle" tracks (see the score floor below). Running
the same classification on the pruned splat finds 0 Gaussians left
that satisfy the rule. The baseline splat carries 18,046 Gaussians on
the tracked objects (13,300 on the worker alone). The worker's own
splat was cut out as an isolation file of 22,764 Gaussians. Render
quality on the pixels outside every mask, peak signal-to-noise ratio
averaged over the 32 views: baseline splat 33.4 decibels, wildtrack
splat before pruning 32.6, after pruning 29.7 (worker-only pruning
30.0, so about 0.3 of the drop is the spurious tracks and the rest is
the worker's own footprint: Gaussians at the mask boundary and the
floor inside the depth band). On this clip the worker stands in the
same doorway for much of the walk, so the wall behind him is barely
observed in any frame and the pruned render still shows a dark
person-shaped hole there; removal is exact, but no method can invent
background the camera never saw. Scenes where the camera sees the
space empty in other frames fill in from real observations.

Depth as a prior: proven, stronger than expected. Against the masked
run's own sparse model (23,781 point observations), the model's depth
and the COLMAP depth correlate at 0.98; after one median scale
alignment (4.73 COLMAP units per metre here) the median relative error
is 2.3 percent and 98.2 percent of points fall within 25 percent. The
depth is a solid prior and a reliable scale bridge, which is what the
prune step's depth bands rely on.

Metric sizes as a scale reference: usable only with a detection-score
floor. Door openings measured across 37 per-frame detections averaged
2.09 metres high with a standard deviation of 0.35; keeping only
detections scoring 1.0 or more leaves 4 detections at 2.05 metres with
a standard deviation of 0.035, within 1 percent of the standard 2.03
metre door height (the standard size is an assumption, not a survey of
this building). The "traffic cone" prompt was not a usable test on
this footage: the clip contains no standard cones, and the prompt also
fired on a hard hat and a tool handle; its two genuine detections were
delineator posts, measured at 1.04 and 1.19 metres, inside the usual
0.91 to 1.22 metre range for such posts. The tracked worker's height
(median 1.41 metres) is not evidence either way, because his legs
leave the bottom of the frame.

Detection scores separate real objects from spurious ones in every
test: the worker scored 1.25, the door 1.11, the delineator posts 0.74
and 0.90, while every spurious track or detection scored 0.54 or less.
`--wildtrack-min-box-score 0.6` reduces this clip's tracked objects
from 8 to exactly the 1 real worker. 0.6 is the default (decided
2026-12-16) because the measured separation was clean; pass
`--wildtrack-min-box-score 0` to keep everything, for scenes whose
real objects may score lower.

Multi-object cost: tracking 8 objects took the same time as tracking
1 (18.6 versus 18.4 seconds for the same 32 frames); the model
processes the clip once and per-object state is small. The cost of
extra objects is not time, it is the damage spurious tracks do, which
the score floor controls.

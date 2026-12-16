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
   on the first extracted frame, removes duplicate detections, and
   tracks every remaining object through every frame. Outputs, in the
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
```

`depth-check` prints the scale estimate with the depth-consistency
statistics (sample count, ratio quartiles, correlation between COLMAP
point depths and model depths, median relative error after scale
alignment, fraction of points within 25 percent). It is the quickest
way to judge whether the model's depth is behaving on a new scene.

## Measured behaviour

Measured on the construction walkthrough proof runs (see the run report
in the pull request for this branch): tracking at the pipeline's default
2 frames per second on a 16 second 1080p clip took 17.4 seconds for 32
frames at 1.84 frames per second and 9,153 MiB of graphics card memory,
with the tracked worker's presence score never below 0.9995.

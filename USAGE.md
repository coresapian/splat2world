# splat2world: Usage

Phase 1 pipeline plus Phase 2 part 1 (VRAM monitoring during training), Phase 3 (VCAR segmentation), and Phase 4 (quality checks on the outputs).

The orchestrator takes an iPhone video, or a folder of images, and runs
the whole pipeline in order: frame extraction (video only), camera
poses (by default from DVLT, refined by matching, triangulation and
bundle adjustment; with `--pose-source colmap`, the original COLMAP
structure-from-motion path instead), image undistortion, FasterGS
training in the NeRFICG
framework, TSDF depth fusion for the mesh, export of the splat and
mesh into the output layout, VCAR segmentation
(only when `--segment` is passed), mesh cleanup of the
exported mesh, PLY to GLB conversion
of that mesh, splat-transform collision generation, and a final set of quality checks
on everything the run produced. One command, no manual steps between
stages, except starting VCAR's SAM3 service before a segmentation run
(see SETUP.md section 7). If any stage fails, or any required tool is
missing, the run stops and says so. It never substitutes another tool.
While the FasterGS training stage runs, the orchestrator
also polls the graphics card memory in use with `nvidia-smi` (once per
second by default) and records the peak in `metadata.json` under `vram`.
That monitoring is instrumentation only: if `nvidia-smi` is absent or
fails, the run continues and `metadata.json` records that monitoring was
unavailable, with the reason.

## Quick start

### 1. Dry run first

A dry run prints the exact command for every stage, in order, without
running any of them, and writes the output layout and a metadata file so
you can inspect what a real run would do. It does not check that the
tools are installed: tool checks happen at the start of a real run, which
stops immediately and names any tool that is missing. Always do a dry run
first on a new machine or a new scene, to check the paths and settings.

```
python orchestrator.py --input capture.mov --output-dir output --nerficg-dir /path/to/NeRFICG --dry-run
```

Read the printed commands. They show the paths, iteration count, and
settings the real run will use.

### 2. Real run on a video

```
python orchestrator.py --input capture.mov --output-dir output --nerficg-dir /path/to/NeRFICG --dvlt-weights /path/to/dvlt-weights --dvlt-python-bin /path/to/dvlt-env/bin/python
```

This extracts frames from the video at 2 frames per second (the default
`--fps`), takes their poses from DVLT plus the refinement stage (the
default `--pose-source dvlt-refined`; SETUP.md section 3.5 covers the
DVLT install), trains for 30,000 iterations (the default
`--iterations`), fuses the mesh by TSDF depth fusion, converts it to GLB, and builds the
collision mesh. Training
is the long stage. Expect it to take a while on a 4060 Ti; the orchestrator
prints each stage as it starts so progress is visible.

To run the original COLMAP pose path instead (no DVLT install needed),
add `--pose-source colmap` and drop the DVLT options.

### 3. Real run with VCAR segmentation

Segmentation is off unless `--segment` is passed. Before this run, start
VCAR's SAM3 service and leave it running, and prepare the prompt
configuration file and the data root in VCAR's own formats (SETUP.md
section 7 explains both, including the ground-truth masks the runner
requires).

```
python orchestrator.py --input capture.mov --output-dir output --nerficg-dir /path/to/NeRFICG --segment --vcar-dir /path/to/VCAR --vcar-config /path/to/prompts.csv --vcar-data-root /path/to/vcar-data
```

What happens: after the TSDF mesh stage and the export copy, the
orchestrator runs VCAR's own batch runner,
`eval_utils/run_lerf_ovs.py`, from the VCAR clone. For each row of the
configuration file, the runner segments one prompted object and writes
its Gaussian subset as a `segment.ply`. The orchestrator copies each one
into `output/segmentation/` as `object_<object_name>.ply`, copies the
runner's summary in beside them, and records the stage timing and the
per-object file list in `metadata.json` under `segmentation`. If any
configured object's file does not appear, the run stops with an error
naming it, before the collision stage.

Be clear about what this is and is not. VCAR segments one prompted
object at a time; it does not discover every object in a scene
automatically, and the batch runner is VCAR's benchmark reproduction
program, so it expects benchmark-style inputs, including ground-truth
masks to evaluate against. VCAR's point-and-click programs, where a
person picks an object in a browser, are not automated by this
pipeline. This stage has not yet been run against VCAR on a real
machine; a dry run and the unit tests are the proof that exists so far.

### 3b. Real run with InstanceRecon per-object meshes

Instance reconstruction is off unless `--instance-recon` is passed, and
it cannot be combined with `--segment` (both stages write
`output/segmentation/object_*.ply`, so the orchestrator refuses a run
that enables both). It needs a Segment Anything checkpoint file
(SETUP.md section 8).

```
python orchestrator.py --input capture.mov --output-dir output --nerficg-dir /path/to/NeRFICG --instance-recon --sam-checkpoint /path/to/sam_vit_h_4b8939.pth
```

What happens: after the TSDF mesh stage, the orchestrator runs
`instance_recon.py`. It predicts instance masks on the posed
undistorted images with Segment Anything automatic mask generation,
renders depths from the trained splat, lifts the masks to 3D and
associates them across views into global instances, builds the
proximity graph between instances, colors them into 4 volumes with
soft constraints (the largest instance, the terrain or room
structure, is pinned to volume 0), fuses one TSDF volume per volume
from only that volume's instances' depth pixels, and extracts each
volume's connected components as separate per-object meshes in
`output/segmentation/object_<instance>.ply`. The stage's record,
`output/segmentation/instance_recon.json`, holds the graph, the
coloring and its conflicts, and per-object vertex/face counts and
watertight verdicts; `metadata.json` records the stage under
`instance_recon`, and the Phase 4 check `instance_recon_outputs`
verifies the named files.

Be clear about what this is and is not. This implements the
decomposition method of the InstanceRecon paper (Schmid and others,
2026-11-27) with existing libraries. The paper's own model, a trained
generative prior that completes hidden surfaces, has not been
released (no code, no weights, checked 2026-11-30), so it is not part
of this stage: objects are closed by TSDF fusion only, and the
record's per-object watertight flags say which ones actually came
out closed. Mask errors propagate exactly as the paper warns: a
missed or merged mask produces a missed or merged object.

### 3c. Object completion with TRELLIS.2 (second step, generated geometry)

Completion is off unless `--complete-objects` is passed, and it requires `--instance-recon` (it consumes that stage's record and measured meshes). It also needs a TRELLIS.2 checkout (`--trellis2-repo`, SETUP.md section 10) and runs in the TRELLIS.2 environment, whose interpreter is named with `--completion-python-bin`.

```
python orchestrator.py --input capture.mov --output-dir output --nerficg-dir /path/to/NeRFICG --instance-recon --sam-checkpoint /path/to/sam_vit_h_4b8939.pth --complete-objects --trellis2-repo /path/to/TRELLIS.2 --completion-python-bin /path/to/trellis2-env/bin/python
```

What happens: after the InstanceRecon stage, the orchestrator runs `trellis2_completion.py`. For each instance whose largest measured mesh part has at least `--completion-min-measured-vertices` vertices (largest first; `--completion-max-objects` caps the count), it takes the observed view that saw the object largest, crops that image around the object, and has TRELLIS.2-4B generate a complete object from the crop at the `--completion-pipeline-tier` resolution (512 is the tier expected to fit a 16 GB graphics card). The generated mesh leaves TRELLIS.2 in a normalized unit frame, so the stage aligns it into the scene against the measured mesh with a similarity transform (rotation, uniform scale, translation) estimated by iterative closest point alignment, then verifies it: from every camera pose that observed the object, both meshes are depth-rendered and compared on the pixels the cameras actually saw.

Read this part carefully. The generated mesh is invented by the model as a whole. It is not the measured mesh with its holes filled, and no generated surface is a measurement. The measured `object_*.ply` files are never modified: generated meshes are written to `output/segmentation/completed/object_<instance>_completed.ply`, and the record `output/segmentation/instance_recon_completion.json` names, per object, the measured file, the generated file, the conditioning view, the alignment transform and residual, the depth-agreement numbers, a `contradicts_measured` flag for objects whose completed mesh disagrees with the measured geometry beyond the tolerance (twice the TSDF voxel length), and the watertight verdicts of both meshes. Objects that fail generation or alignment are recorded as failed with their error; the batch continues. `metadata.json` records the step under `object_completion`, and the Phase 4 check `completion_outputs` verifies the generated files and that their measured meshes still exist.

### 3d. Identity completion for partially labelled splats (GAIN-GS completion stage)

Segmentation stages label the Gaussians they can see. Gaussians inside an object, or on its far side, often keep identity 0, so extracting the object later leaves them behind as debris. The identity completion stage fills those missing identities and nothing else:

```
python identity_completion.py --input scene.ply --output scene_completed.ply
```

The input is a trained PLY file whose Gaussians carry a partial integer identity in the property `instance_id` (0 means no identity). A stock PLY with no `instance_id` property is accepted: every Gaussian starts at identity 0, the run reports that, and the output gains the property. The output has the same Gaussians in the same order; position, colour, scale, rotation and opacity are unchanged, and an existing non-zero identity is never replaced unless `--allow-overwrite` is passed.

How it works: a small scene-specific classifier (a multilayer perceptron, about half a million parameters) is trained on the Gaussians that already have an identity, the teachers, using only position (normalised, with Fourier positional encoding) and the degree-0 colour. It then predicts the identity of every unlabelled Gaussian. A Gaussian is a teacher if it has a non-zero identity and is foreground; when the optional `--vote-stats` file (an .npz with `vote_total`, `vote_margin` and `vote_entropy` arrays) is supplied, teachers must also pass the vote gates, and vote-confident identities are protected from overwrite. With no vote statistics, every labelled Gaussian is a teacher. The run prints the labelled and unlabelled counts and percentages before and after, the elapsed time, and the peak graphics memory when a graphics processor is used. Every classifier setting is a named command line argument with the audited default (`--steps 3000`, `--batch-size 8192`, `--hidden-dim 256`, `--num-layers 8`, `--posenc-freqs 8`, `--max-train-points 1300000`, `--infer-chunk 32768`, `--seed 42`, and the rest; run with `--help` for the full list). The stage is also installed as the `splat2world-identity-completion` command.

Attribution: the method comes from GAIN-GS, "The Geometry of Identity: Geometry-Anchored Instance Segmentation for Every Gaussian", Lee, Lee and Shim, KAIST AI, arXiv 2612.33904. This is an independent port of the completion stage only; the voting, merging and rasterizer stages of that project are not included. The source project is released under the Gaussian-Splatting License, for non-commercial research and evaluation use only.

One limit to keep in mind: completion assigns identities to Gaussians that already exist. It does not create geometry for a surface no capture ever saw.

### 4. Real run on an image folder

```
python orchestrator.py --input ./photos --output-dir output --nerficg-dir /path/to/NeRFICG --matcher exhaustive
```

When the input is a folder, there is no frame extraction step; COLMAP works
on the images directly. The exhaustive matcher compares every image against
every other image, which suits a set of separate photos. For frames pulled
from a video, the default sequential matcher is the right choice, because
neighbouring frames are the ones that overlap.

## Options

Every option, with its default and what it means in plain English:

| Option | Default | Meaning |
| --- | --- | --- |
| `--input` | (required) | The video file to process, or the folder of images to process. A file is treated as video; a folder is treated as images. |
| `--output-dir` | (required) | The folder the results are written to, in the layout shown below. Created if it does not exist. |
| `--nerficg-dir` | (required) | The path to your clone of the NeRFICG framework, with FasterGS placed at `src/Methods/FasterGS` inside it. The orchestrator runs the framework's `train.py` from there, with a config it generates. |
| `--iterations` | `30000` | How many training steps FasterGS runs. More steps generally mean a cleaner splat and mesh, and a longer run. |
| `--image-scale-factor` | `0.5` | Training image scale for the framework's Colmap dataset: `0.5` trains on images at half size in each dimension. A smaller number means smaller images, less video memory, faster training, and less fine detail. Lower this if the 16 GB card runs out of memory. The TSDF stage renders depths at the same scale. |
| `--depth-opacity-threshold` | `0.5` | TSDF stage: rendered pixels whose accumulated opacity is below this are masked out of the fusion as unreliable. |
| `--tsdf-voxel-length` | `0.0` | TSDF stage voxel length in scene units. `0.0` derives it from the robust scene extent (camera centres plus the 1st-99th percentile range of opacity-filtered splat means, so one floater Gaussian cannot coarsen the grid; robust extent / 512, truncation 4x) and records the values used, raw extent included; a positive value pins it. |
| `--fps` | `2.0` | Frames per second pulled from a video input. More frames give COLMAP more overlap to work with and make training slower. Ignored when the input is an image folder. |
| `--seed-pos` | `0,1.6,0` | A point inside the walkable space, as `x,y,z`, used twice: to keep the part of the scene connected to that point, and as the starting point for carving out walkable space for the collision mesh. `1.6` is eye height, in metres, at the origin. Move it if your scene's walkable area is not near the origin. |
| `--voxel-size` | `0.05` | Edge length of the collision voxels, in world units (metres at normal scene scale). Smaller voxels follow the geometry more closely and produce larger files and slower collision generation. |
| `--collision-mesh` | `smooth` | The style of collision mesh. `smooth` builds a smoothed marching-cubes mesh. `faces` builds a watertight mesh whose faces match the voxel grid exactly. |
| `--matcher` | `sequential` | How COLMAP pairs images on the `colmap` pose path. `sequential` pairs each image with its neighbours, which is right for video frames. `exhaustive` pairs every image with every other image, which is slower and right for a folder of separate photos. The `dvlt-refined` pose path always matches exhaustively, as its refinement recipe specifies. |
| `--pose-source` | `dvlt-refined` | Where the scene's camera poses come from. `dvlt-refined` runs DVLT on the frames, builds one shared SIMPLE_RADIAL camera from its poses (focal length from DVLT, principal point at the image centre, distortion starting at zero), then refines poses and camera together over five rounds of re-triangulation and bundle adjustment; the refined model feeds the same undistortion, training and mesh stages as always. `colmap` is the original COLMAP structure-from-motion path, unchanged. |
| `--dvlt-python-bin` | `python` | The Python that runs the DVLT model itself: a Python with torch, accelerate and the DVLT package's dependencies installed (SETUP.md section 3.5). Only used with `--pose-source dvlt-refined`. |
| `--dvlt-weights` | (required with `--pose-source dvlt-refined`) | The folder holding the DVLT weights (`model.safetensors` and `config.json`), from the `nvidia/dvlt` Hugging Face repository. |
| `--dvlt-src` | (the installed dvlt package) | A DVLT repository checkout. When given, its `src/` folder is put first on the DVLT Python's module path, so the pipeline runs that checkout's DVLT code. The decode chunking the pipeline needs is passed as a model setting, so an unpatched upstream checkout works. |
| `--dvlt-k` | `16` | The number of DVLT loop steps. The released checkpoint is valid for 8 to 16; 16 is its most accurate setting. |
| `--dvlt-decode-chunk-size` | `16` | How many frames the DVLT ray and depth decoders process at once. With no chunking a 153-frame scene runs out of memory in the decode head on a 16 GB card; 16 frames per chunk is the setting the pipeline was validated with. |
| `--work-dir` | `<output-dir name>-work`, beside the output folder | Scratch folder for the COLMAP scene (images, database, sparse model), the undistorted scene, and the trained model. Kept outside the output folder so the results stay clean, and kept after the run so a failure can be inspected. |
| `--dry-run` | off | Print every stage command without running anything, and write the output layout plus a metadata file marked as a dry run. Does not check that tools are installed; a real run checks tools first and stops, naming any that are missing. A dry run does not monitor VRAM (its metadata records VRAM monitoring as unavailable because it was a dry run), records the quality checks as skipped because no outputs were produced, and, with `--segment` and a readable configuration file, lists in its metadata the per-object files a real run would produce. |
| `--nvidia-smi-bin` | `nvidia-smi` | The `nvidia-smi` program to poll for video memory during FasterGS training. Only used for monitoring. If it is not found, training still runs and the metadata records monitoring as unavailable. |
| `--vram-poll-interval` | `1.0` | Seconds between video memory polls during training. Must be greater than zero. Smaller values sample more often and add a little more overhead; larger values can miss a short peak. |
| `--publish` | off | At the end of a successful run, publish the run web copies into the splat library at splat.coresapian.com (see Publish to the splat library below). A publish failure is logged and never fails the run. |
| `--segment` | off | Turn on the VCAR segmentation stage, which runs after mesh extraction and before collision generation. Off by default: without it, no VCAR tool is checked or run and `segmentation/` is created empty. |
| `--vcar-dir` | (required with `--segment`) | The path to your clone of the VCAR repository. The orchestrator runs its `eval_utils/run_lerf_ovs.py` from there and checks its SAM3 service program exists there. |
| `--vcar-config` | (required with `--segment`) | The prompt configuration file in VCAR's own comma-separated format: one row per object, naming the scene and the object and giving one prompt (text, points, or a box) for it. See SETUP.md section 7. |
| `--vcar-data-root` | (required with `--segment`) | The folder holding one scene folder per scene named in the configuration, each with the trained model, source images, camera reconstruction, and ground-truth masks in VCAR's layout. See SETUP.md section 7. |
| `--vcar-api-url` | `http://localhost:8000` | Where VCAR's SAM3 service is listening. Start the service by hand before the run (SETUP.md section 7); the orchestrator does not start it. |
| `--wildtrack` | off | Turn on the WildTrack3D dynamic-object stage: track the prompted classes through the extracted frames, mask them out of COLMAP feature extraction, and prune their Gaussians from the trained splat, writing one isolated splat per tracked object. See WILDTRACK3D_ADAPTER.md. |
| `--wildtrack-python-bin` | `python` | The Python that runs WildTrack3D (it must have the wilddet3d package and its dependencies installed). |
| `--wildtrack-checkpoint` | (required with `--wildtrack`) | The WildTrack3D checkpoint file. |
| `--wildtrack-src` | none | A WildTrack3D repository checkout whose folder is put first on the track stage's module path. |
| `--wildtrack-prompts` | `person,construction worker,vehicle` | Comma-separated object classes to detect on the first frame and track. |
| `--wildtrack-min-views` | `3` | Pruning rule: a Gaussian must belong to a tracked object in at least this many views to be removed. |
| `--wildtrack-min-fraction` | `0.6` | Pruning rule: and in at least this fraction of the views where it projects inside the image. |
| `--wildtrack-band-margin` | `0.3` | Metres added to both sides of each tracked object's depth band in the pruning rule. |
| `--wildtrack-min-box-score` | `0.6` | Frame-0 detections under this score are not tracked (0 keeps all). 0.6 separated real objects from spurious ones in construction-footage measurements. |
| `--wildtrack-redetect-every` | `0` (off) | Run detection again every this many frames during tracking and take in objects that enter the scene late (each records its start frame). Also re-detects early when the tracked mask area collapses. |
| `--wildtrack-intrinsics` | none | Camera intrinsics for tracking as `fx,fy,cx,cy` in pixels. Without it the model library's guessed default intrinsics are used, and tracks.json records which source was used. |
| `--colmap-init-max-forward-motion` | COLMAP's own default | Passed through to COLMAP's mapper as `--Mapper.init_max_forward_motion`. Forward-walking clips whose moving people are masked out can fail with 'no initial pair' under the default of 0.95, because the remaining static features move almost purely forward; 1.0 allows those pairs. |
| `--vcar-api-url` | `http://localhost:8000` | Where VCAR's SAM3 service is listening. Start the service by hand before the run (SETUP.md section 6); the orchestrator does not start it. |
| `--instance-recon` | off | Turn on the InstanceRecon stage, which runs after the TSDF mesh stage and before collision generation, and writes one complete mesh per object into `segmentation/`. Cannot be combined with `--segment`. Off by default: without it, no Segment Anything tool is checked or run. |
| `--sam-checkpoint` | (required with `--instance-recon`) | The Segment Anything checkpoint file (`sam_vit_h_4b8939.pth` for the default model type). See SETUP.md section 8. |
| `--sam-model-type` | `vit_h` | Which Segment Anything model the checkpoint holds. Must match the checkpoint file. |
| `--instance-recon-num-volumes` | `4` | How many volumes the proximity graph coloring distributes instances across. The paper uses 4. More volumes separate more touching objects and cost more TSDF fusion time. |
| `--instance-recon-proximity-distance` | `0.0` | Two instances get a proximity edge when their lifted point sets come within this distance, in scene units. `0.0` derives it in the stage script as 10x the TSDF voxel length. |
| `--instance-recon-min-object-vertices` | `100` | Connected components under this vertex count are dropped by the stage (and recorded in its record file), and the Phase 4 check fails any named object file under this floor. |
| `--complete-objects` | off | Turn on the TRELLIS.2 completion step (requires `--instance-recon`). Generates one complete object per eligible instance into `segmentation/completed/`; never modifies the measured meshes. See section 3c. |
| `--trellis2-repo` | (required with `--complete-objects`) | The TRELLIS.2 checkout (github.com/microsoft/TRELLIS.2). See SETUP.md section 10. |
| `--trellis2-model` | `microsoft/TRELLIS.2-4B` | The Hugging Face model id or local snapshot path the completion pipeline loads. |
| `--completion-python-bin` | the pipeline Python | The interpreter of the TRELLIS.2 environment, which is separate from the pipeline environment. |
| `--completion-pipeline-tier` | `512` | TRELLIS.2 resolution tier: 512, 1024, or 1536. Microsoft requires a 24 GB graphics card; 512 is the tier expected to fit 16 GB. |
| `--completion-seed` | `0` | The generation seed recorded in the completion record. |
| `--completion-min-measured-vertices` | `1000` | Instances whose largest measured part is under this floor are skipped by completion (and recorded as skipped). |
| `--completion-max-objects` | `0` | Complete at most this many instances, largest measured first. `0` means all eligible. |
| `--dry-run` | off | Print every stage command without running anything, and write the output layout plus a metadata file marked as a dry run. Does not check that tools are installed; a real run checks tools first and stops, naming any that are missing. With `--segment` and a readable configuration file, the dry-run metadata lists the per-object files a real run would produce. |
| `--quality-min-registered-fraction` | `0.5` | Phase 4: the smallest fraction of extracted frames COLMAP may register for the run to pass. At least half must register; a healthy run at the default frame rate registers nearly all of them. |
| `--quality-min-mesh-vertices` | `1000` | Phase 4: the smallest vertex count the high-quality mesh may have. A room-scale mesh has many thousands; under 1000 is a degenerate extraction. |
| `--quality-min-mesh-faces` | `1000` | Phase 4: the smallest face count the high-quality mesh may have, for the same reason as the vertex floor. |
| `--quality-min-gaussians` | `10000` | Phase 4: the smallest Gaussian count the trained splat may have. A full training run produces hundreds of thousands; under 10000 means training was truncated or the scene collapsed. |
| `--quality-min-collision-mesh-bytes` | `1024` | Phase 4: the smallest size, in bytes, the collision mesh GLB may have. A GLB holding real geometry is at least several kilobytes; under 1024 bytes it holds no real geometry. |
| `--quality-min-segment-gaussians` | `1` | Phase 4: the smallest Gaussian count a per-object segmentation PLY may have. A segment can legitimately be far smaller than the whole scene, so the whole-scene floor does not apply; the only floor is at least one Gaussian, because a segment with zero is an empty shell. Only used when segmentation was enabled for the run. |
| `--cleanup-outlier-sigma` | `5.0` | How far, in standard deviations, a vertex or a separate component must sit from the main body of the mesh before the cleanup stage removes it as an outlier. See the mesh cleanup section below for the exact rule. Higher is more conservative and removes less. |
| `--cleanup-min-component-vertices` | `10` | The absolute floor for the small component filter: a component (a piece of mesh joined by shared vertices) with fewer vertices than this is dropped, unless it is the largest component. See below. |
| `--cleanup-min-component-fraction` | `0.01` | The size of the largest component, as a fraction, that also sets the small component floor: a component below one percent of the largest component's vertex count is dropped. The floor used is the larger of this fraction and `--cleanup-min-component-vertices`. |
| `--no-cleanup` | off | Turn the mesh cleanup stage off entirely. The exported mesh is delivered exactly as the TSDF stage fused it, and `metadata.json` records the cleanup as skipped. |

## Publish to the splat library

With `--publish`, a successful run registers its web copies in the
hosted splat library: the SPZ default web copy (built from
`visuals/scene.ply` with splat-transform when the run does not already
carry one) and, for scenes over 2,000,000 Gaussians, a RAD copy when
one exists or `--publish-rad-builder` names the gaussian-splat-lite
`gsl-build-rad` command. The PLY master is never published. The scene
is private by default; the one-tap open link
(`https://splat.coresapian.com/view/<scene-id>`) is printed, written to
`visuals/published.json`, and recorded in `metadata.json` under
`splat_library`. Publishing the same run again updates the same scene
entry, never a duplicate. A finished run can also be published on its
own, without retraining:

```
python orchestrator.py publish --output-dir output-phase7 --splat-transform-bin /path/to/splat-transform
```

Files upload over HTTPS to the splat-viewer server's
`POST /api/publish` endpoint, one request per file. The machine
running the publish needs network access to splat.coresapian.com and
the machine publish token: the `SPLAT_PUBLISH_TOKEN` environment
variable when set, otherwise the token file named by
`--publish-token-file` (default `~/.config/splat2world/publish-token`,
mode 600). No ssh access to the Proxmox host is needed.

## Mesh cleanup (Phase 7)
After the mesh is fused and copied to `geometry/high_quality_mesh.ply`,
and before anything downstream reads it, the orchestrator cleans that
mesh in place. This is duty 6 of the plan's Automation Layer: outlier
removal and small component filtering. It is the orchestrator's own
standard library code operating on the PLY file; no new tool is
installed or run.
Placement and what it does not touch, stated plainly:
- It changes only `geometry/high_quality_mesh.ply`. In a merged
  pipeline the order is: fusion, export, cleanup, then the
  mesh-to-GLB conversion, then collision, so the GLB is built from
  the cleaned mesh.
- It does NOT touch `visuals/scene.ply`. That file is the appearance
  layer (the trained splat), not geometry, and cleaning it would
  change what the scene looks like, not what it collides with. It is
  also the collision stage's input, so the collision stage's input
  is unchanged by cleanup; the collision mesh itself is built from
  the splat, exactly as in Phase 1.
The two rules:
1. **Outlier removal.** Pieces of the mesh are grouped into connected
   components: vertices joined by faces that share a vertex, with a
   vertex in no face counting as its own component. The largest
   component, by vertex count, is the main body. The cleanup works
   out the main body's centre point and how far its vertices sit
   from that centre, on average and with what spread (the standard
   deviation). A separate component is removed as an outlier when
   its centre is farther from the main body's centre than both the
   main body's radius (its farthest vertex) and the average distance
   plus `--cleanup-outlier-sigma` (default 5.0) times the spread. A
   single vertex of the main body itself is removed as a spike when
   its distance passes that same average plus five times the spread
   limit, and every face touching a removed vertex is removed with
   it. Five standard deviations is deliberately conservative: the
   corners of a real room sit well inside it, so they are kept,
   while stray geometry far from the room is removed.
2. **Small component filtering.** After outlier removal, the
   components are worked out again. A component other than the
   largest is dropped when its vertex count is below the larger of
   `--cleanup-min-component-vertices` (default 10) and
   `--cleanup-min-component-fraction` (default 0.01, one percent)
   times the largest component's vertex count. Ten vertices is the
   absolute floor because a fragment smaller than that carries no
   usable surface; the one percent fraction makes the floor grow
   with scene size instead of staying fixed. The largest component
   is always kept, even when it is itself small, so a tiny but clean
   mesh passes through with its counts unchanged.
Every run records the cleanup in `metadata.json` under the top-level
key `mesh_cleanup`, with: whether it was enabled, whether it was
skipped and why, the vertex and face counts before and after, how
many vertices and faces each rule removed, how many components
there were before and after and how many each rule dropped, and the
three thresholds under `thresholds`. A dry run records the cleanup
as skipped, because no mesh exists yet. Turning cleanup off with
`--no-cleanup` also records it as skipped.

## Output layout

A completed run writes this layout under the `--output-dir` folder:

```
output/
├── geometry/
│   ├── high_quality_mesh.glb
│   ├── high_quality_mesh.ply
│   ├── collision_mesh.glb
│   ├── scene.voxel.json
│   └── scene.voxel.bin
├── visuals/
│   └── scene.ply
├── segmentation/
│   ├── object_<object_name>.ply   (one per configured object, only with --segment)
│   └── lerf_ovs_summary.csv       (the VCAR runner summary, only with --segment)
└── metadata.json
```

This matches the engineering plan's output layout: the primary faithful
mesh is `geometry/high_quality_mesh.glb`. The `high_quality_mesh.ply`
file beside it is the one deliberate addition to that layout, kept for
two stated reasons: it is the mesh exactly as the TSDF stage fused
it, so it is the lossless source the GLB was converted from
and the file to go back to if a GLB ever needs regenerating; and Blender
edits PLY natively, so the editing workflow Phase 1 already documented
keeps working unchanged. The GLB is converted from that PLY with vertex
and face counts preserved exactly, so the two files describe the same
mesh in two formats, not two different meshes.

What each output is for:

| File | What it is | What it is for |
| --- | --- | --- |
| `geometry/high_quality_mesh.glb` | The mesh fused from the trained FasterGS model by TSDF depth fusion, converted from PLY to the GLB form of glTF 2.0 by the orchestrator's own `mesh_to_glb` stage | The primary faithful mesh in the plan's layout, and the geometry source of truth. Import it into Blender or Unreal Engine. It is the reference the collision and gameplay geometry should match. |
| `geometry/high_quality_mesh.ply` | The same mesh exactly as the TSDF stage fused it, retained beside the GLB (see the note under the layout above) | The lossless conversion source, and the form to edit in Blender if you prefer its native PLY import. Same vertices and faces as the GLB. |
| `geometry/collision_mesh.glb` | The collision mesh built by splat-transform (its `.collision.glb` output, renamed) | Unreal Engine collision. Import it as the static collision for the scene so a player can walk through the space and collide with walls and objects. |
| `geometry/scene.voxel.json` and `geometry/scene.voxel.bin` | The voxel data the collision mesh was built from, kept as a pair | Raycast and broad-phase collision queries, and rebuilding the collision mesh at a different setting without re-running the whole pipeline. The two files belong together; keep both. |
| `visuals/scene.ply` | The trained Gaussian splat, the point cloud file from the trained model | Photoreal visual appearance in Unreal Engine, rendered through NanoGS or StarLightGS. This is what the scene looks like; it is not used for collision or gameplay geometry. |
| `segmentation/object_<object_name>.ply` | One per-object Gaussian subset written by VCAR, renamed from its `segment.ply` | That single object's Gaussians, isolated so it can be edited, hidden, or exported on its own in Blender or Unreal. Only produced on a `--segment` run; without `--segment` the `segmentation/` folder is created empty. |
| `segmentation/lerf_ovs_summary.csv` | The VCAR runner's own summary of the segmentation run, copied in unchanged | VCAR's per-object record, including its evaluation scores against the ground-truth masks in the data root. |
| `metadata.json` | A record of the run | What was run, with which settings, and what it produced: input, parameters, stage timings, a `vram` entry for the training stage (`peak_mib` in mebibytes, `samples`, `available`, and `unavailable_reason` when monitoring could not run), and, under `segmentation`, whether segmentation was on, its configuration and data root, and the per-object output files. Check this first when comparing two runs. |

The split that matters: the mesh is the truth for geometry and collision,
the splat is the truth for appearance. The hybrid output keeps both, rather
than asking one format to do both jobs.

## What segmentation does NOT do (Phase 3 limits)

- **No automatic object discovery.** VCAR segments the objects named and
  prompted in the configuration file, one row per object. It does not
  find every object in a scene on its own, and neither does this stage.
- **No interactive segmentation.** VCAR's browser programs, where a
  person picks objects by clicking, are not driven by the orchestrator.
- **No NVOS runner.** VCAR also ships a second benchmark runner for the
  NVOS dataset. Only the LERF-OVS runner is wired in; the NVOS runner is
  not a fallback and is not used.
- **The SAM3 service is not started for you.** It is a long-running
  service VCAR expects to find already running; start it by hand as
  SETUP.md section 7 describes.
- **Not yet run for real.** No machine with the target graphics card has
  run this stage against VCAR yet, and whether a FasterGS
  model loads in VCAR's runner unchanged is untested. A dry run and the
  unit tests are the current proof.

## What is NOT in Phase 1

- **VRAM monitoring is in; hierarchical chunking is not.** Since Phase 2
  part 1, the orchestrator watches video memory during FasterGS
  training and records the peak in `metadata.json`. It does not
  act on that peak and does not split a large scene into chunks for
  training. If a scene runs out of memory on the 16 GB card, lower
  `--image-scale-factor` and run again. Automatic chunked training is the other
  half of Phase 2 and is not built yet: it needs a design decision first,
  because switching trainers mid-run would conflict with this project's
  no-fallbacks rule for pipeline stages.
## Quality checks (Phase 4)

After the collision mesh is exported, the orchestrator checks the files it
actually produced, prints one PASS or FAIL line per check, and records
everything in `metadata.json` under the single top-level key
`quality_checks`. That key is the only top-level key Phase 4 adds; the
Phase 2 video memory work uses its own separate key.

The five always-on checks are:

| Check | What is measured | Pass rule (default) |
| --- | --- | --- |
| `colmap_registered_fraction` | Images registered in the COLMAP sparse model (`sparse/0/images.bin`, or `images.txt` in a text model) divided by images in the scene images folder | Fraction at least `0.5` |
| `high_quality_mesh_ply` | `geometry/high_quality_mesh.ply` exists, is non-empty, parses as a PLY file, and its header vertex and face counts; plus, when the Phase 7 cleanup stage ran, an exact cross-check of those counts against the cleanup record's after counts | At least `1000` vertices and at least `1000` faces; and, when cleanup ran, the file counts equal the cleanup record's `vertices_after` and `faces_after` exactly |
| `high_quality_mesh_glb` | `geometry/high_quality_mesh.glb` (the primary mesh, from the Phase 6 conversion stage) exists, is non-empty, is a valid GLB container, and its accessor vertex and triangle counts; plus an exact cross-check against the PLY counts | At least `1000` vertices and at least `1000` triangles, and the GLB counts equal the PLY counts exactly |
| `splat_gaussian_count` | `visuals/scene.ply` exists, parses as a PLY file, and its header vertex count (each vertex is one Gaussian) | At least `10000` Gaussians |
| `collision_mesh_glb` | `geometry/collision_mesh.glb` exists, its size in bytes, and its binary glTF header (magic bytes, version 2, declared length matching the file size) | At least `1024` bytes and a valid header |

The GLB cross-check is exact because the Phase 6 converter never adds,
removes, or reorders vertices, and the fused mesh is a triangle mesh:
a GLB whose counts differ from the retained PLY was not converted from
this run's PLY. The check reads the GLB layout the converter
writes (first mesh primitive, POSITION and index accessors).

The cleanup cross-check inside `high_quality_mesh_ply` works the same
way: the Phase 7 cleanup stage rewrites the exported PLY in place and
records the exact counts it left behind. When the merged pipeline hands
that record to the quality checks, a mesh file whose counts disagree
with the record fails the check, because either the cleaned file is not
the file that was exported or something rewrote it after cleanup. When
cleanup was disabled or skipped, or no record is handed over, the
cross-check records itself as skipped or not run and
has no effect on the result. The measured data shows the outcome as
`cleanup_cross_check` (`match`, `mismatch`, `skipped`, or `not_run`),
and the summary carries `mesh_cleanup_counts_match` (true, false, or
null when the cross-check did not run).

Plus one conditional check:

| Check | When it runs | What is measured | Pass rule (default) |
| --- | --- | --- | --- |
| `segmentation_outputs` | Only when segmentation was enabled for the run (the Phase 3 stage's `--segment`) | For every object named in the VCAR prompt configuration, `segmentation/object_<object_name>.ply` exists, is non-empty, and parses as a PLY; plus `segmentation/lerf_ovs_summary.csv` exists and is non-empty | Every configured object present, each with at least `1` Gaussian, and the summary present |

When segmentation was not enabled, `segmentation_outputs` records itself
with `passed: null` and `skipped: true`. An empty `segmentation/` folder
on a run without segmentation is not a failure, and a skipped check counts
toward neither the passes nor the failures in the overall result. The
check reads the same configuration rows and the same
output names the segmentation stage uses.

Every threshold is a named setting (see the options table above), with its
reasoning written in `orchestrator.py` next to the setting. No threshold is
a bare number inside a check.

Inside `quality_checks` you get: `passed` (true, false, or null when
skipped), `skipped` and `reason`, `thresholds` (every threshold in force),
`checks` (one entry per check with `name`, `passed`, `skipped`, `measured`,
`thresholds`, and a plain `detail` sentence), and `summary` (the headline
counts: registered and extracted images and their fraction, mesh vertex
and face counts, the mesh GLB vertex and triangle counts and whether
they match the PLY exactly, Gaussian count, file sizes, and, for segmentation,
whether it was enabled and how many of the configured objects are
present). A run's quality is
readable from this alone, without opening any 3D file.

If any check fails, the run fails. The orchestrator writes `metadata.json`
with the failed checks first, then exits with an error naming every failed
check and its detail. The output files are left in place for inspection;
a failed run is never reported as a success.

In a dry run no check is run: `quality_checks` is recorded with
`skipped: true`, `passed: null`, and the reason, because a dry run produces
no outputs to check.

## What is NOT in this build

- **No visual or geometric quality judgement beyond the checks.**
  The Phase 4 checks count and parse; they do not look at the scene,
  do not compare the mesh against the real space, do not judge whether a
  segmentation is correct (only that the configured files exist and
  parse), and do not prove the
  collision mesh is walkable. That validation is Phase 5.
- **No manual mesh cleanup.** Automated cleanup is in (see the mesh
  cleanup section above); anything beyond those two rules, such as
  retopology or hole filling, still happens in Blender.
- **No Blender or Unreal automation.** The outputs are files ready to
  import. Importing them, and any manual cleanup, happens in Blender and
  Unreal as normal.

## 4K4World feed-forward front end

`fourk4world_adapter.py` is an alternative front end for scenes where a
handful of still photos is enough and per-scene training is not wanted.
It runs a 4K4World checkout's `infer.py` with the Python of 4K4World's
own conda environment, then exports into the splat2world layout:
`visuals/scene.ply` (master), `web/scene.spz` (default web copy, when
`--splat-transform` is given), `interpolation.mp4`, `spiral.mp4`, and
`metadata.json` carrying one extra top-level key, `front_end`.

```
python fourk4world_adapter.py \
  --input /path/to/3-to-9-images \
  --output-dir output \
  --fourk4world-dir /path/to/4K4World \
  --python /path/to/4k4world-env/bin/python \
  --splat-transform /path/to/splat-transform
```

Rules it follows, same as the orchestrator: a missing tool stops the
run before anything executes and names the tool; a non-zero stage or a
missing expected output stops the run; nothing is substituted or
retried in another mode. `--fov-mode` defaults to `none` because the
4K4World default `three-base` mode ran out of graphics memory on the
RTX 4060 Ti 16 GB in the measured 2026-12-12 run (five 5712x3213 phone
images, 1,347,328 Gaussians in single-base mode). Scenes over
2,000,000 Gaussians additionally require a streamed RAD copy for the
viewer; the adapter refuses to ship SPZ alone for such a scene.

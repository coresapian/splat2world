# splat2world: Usage

Phase 1 pipeline plus Phase 2 part 1 (VRAM monitoring during training) and Phase 3 (VCAR segmentation).

The orchestrator takes an iPhone video, or a folder of images, and runs
the whole pipeline in order: frame extraction (video only), COLMAP,
Gaussian Opacity Fields training, Gaussian Opacity Fields mesh
extraction, VCAR segmentation (only when `--segment` is passed), and
splat-transform collision generation. One command, no manual steps
between stages, except starting VCAR's SAM3 service before a
segmentation run (see SETUP.md section 5). If any stage fails, or any
required tool is missing, the run stops and says so. It never substitutes
another tool. While the Gaussian Opacity Fields training stage runs, the
orchestrator also polls the graphics card memory in use with
`nvidia-smi` (once per second by default) and records the peak in
`metadata.json` under `vram`. That monitoring is instrumentation only:
if `nvidia-smi` is absent or fails, the run continues and
`metadata.json` records that monitoring was unavailable, with the reason.

## Quick start

### 1. Dry run first

A dry run prints the exact command for every stage, in order, without
running any of them, and writes the output layout and a metadata file so
you can inspect what a real run would do. It does not check that the
tools are installed: tool checks happen at the start of a real run, which
stops immediately and names any tool that is missing. Always do a dry run
first on a new machine or a new scene, to check the paths and settings.

```
python orchestrator.py --input capture.mov --output-dir output --gof-dir /path/to/gaussian-opacity-fields --dry-run
```

Read the printed commands. They show the paths, iteration count, and
settings the real run will use.

### 2. Real run on a video

```
python orchestrator.py --input capture.mov --output-dir output --gof-dir /path/to/gaussian-opacity-fields
```

This extracts frames from the video at 2 frames per second (the default
`--fps`), runs COLMAP on them, trains for 30,000 iterations (the default
`--iterations`), extracts the mesh, and builds the collision mesh. Training
is the long stage. Expect it to take a while on a 4060 Ti; the orchestrator
prints each stage as it starts so progress is visible.

### 3. Real run with VCAR segmentation

Segmentation is off unless `--segment` is passed. Before this run, start
VCAR's SAM3 service and leave it running, and prepare the prompt
configuration file and the data root in VCAR's own formats (SETUP.md
section 5 explains both, including the ground-truth masks the runner
requires).

```
python orchestrator.py --input capture.mov --output-dir output --gof-dir /path/to/gaussian-opacity-fields --segment --vcar-dir /path/to/VCAR --vcar-config /path/to/prompts.csv --vcar-data-root /path/to/vcar-data
```

What happens: after mesh extraction and the export copy, the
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

### 4. Real run on an image folder

```
python orchestrator.py --input ./photos --output-dir output --gof-dir /path/to/gaussian-opacity-fields --matcher exhaustive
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
| `--gof-dir` | (required) | The path to your clone of the Gaussian Opacity Fields repository. The orchestrator runs its `train.py` and `extract_mesh.py` from there. |
| `--iterations` | `30000` | How many training steps Gaussian Opacity Fields runs. More steps generally mean a cleaner splat and mesh, and a longer run. The mesh is extracted at this same iteration count. |
| `--resolution` | `2` | Image downscale factor for training. `2` trains on images at half size in each dimension. A higher number means smaller images, less video memory, faster training, and less fine detail. Raise this if the 16 GB card runs out of memory. |
| `--fps` | `2.0` | Frames per second pulled from a video input. More frames give COLMAP more overlap to work with and make training slower. Ignored when the input is an image folder. |
| `--seed-pos` | `0,1.6,0` | A point inside the walkable space, as `x,y,z`, used twice: to keep the part of the scene connected to that point, and as the starting point for carving out walkable space for the collision mesh. `1.6` is eye height, in metres, at the origin. Move it if your scene's walkable area is not near the origin. |
| `--voxel-size` | `0.05` | Edge length of the collision voxels, in world units (metres at normal scene scale). Smaller voxels follow the geometry more closely and produce larger files and slower collision generation. |
| `--collision-mesh` | `smooth` | The style of collision mesh. `smooth` builds a smoothed marching-cubes mesh. `faces` builds a watertight mesh whose faces match the voxel grid exactly. |
| `--matcher` | `sequential` | How COLMAP pairs images. `sequential` pairs each image with its neighbours, which is right for video frames. `exhaustive` pairs every image with every other image, which is slower and right for a folder of separate photos. |
| `--work-dir` | `<output-dir name>-work`, beside the output folder | Scratch folder for the COLMAP scene (images, database, sparse model) and the Gaussian Opacity Fields model. Kept outside the output folder so the results stay clean, and kept after the run so a failure can be inspected. |
| `--dry-run` | off | Print every stage command without running anything, and write the output layout plus a metadata file marked as a dry run. Does not check that tools are installed; a real run checks tools first and stops, naming any that are missing. A dry run does not monitor VRAM; its metadata records VRAM monitoring as unavailable because it was a dry run. |
| `--nvidia-smi-bin` | `nvidia-smi` | The `nvidia-smi` program to poll for video memory during Gaussian Opacity Fields training. Only used for monitoring. If it is not found, training still runs and the metadata records monitoring as unavailable. |
| `--vram-poll-interval` | `1.0` | Seconds between video memory polls during training. Must be greater than zero. Smaller values sample more often and add a little more overhead; larger values can miss a short peak. |
| `--segment` | off | Turn on the VCAR segmentation stage, which runs after mesh extraction and before collision generation. Off by default: without it, no VCAR tool is checked or run and `segmentation/` is created empty. |
| `--vcar-dir` | (required with `--segment`) | The path to your clone of the VCAR repository. The orchestrator runs its `eval_utils/run_lerf_ovs.py` from there and checks its SAM3 service program exists there. |
| `--vcar-config` | (required with `--segment`) | The prompt configuration file in VCAR's own comma-separated format: one row per object, naming the scene and the object and giving one prompt (text, points, or a box) for it. See SETUP.md section 5. |
| `--vcar-data-root` | (required with `--segment`) | The folder holding one scene folder per scene named in the configuration, each with the trained model, source images, camera reconstruction, and ground-truth masks in VCAR's layout. See SETUP.md section 5. |
| `--vcar-api-url` | `http://localhost:8000` | Where VCAR's SAM3 service is listening. Start the service by hand before the run (SETUP.md section 5); the orchestrator does not start it. |
| `--dry-run` | off | Print every stage command without running anything, and write the output layout plus a metadata file marked as a dry run. Does not check that tools are installed; a real run checks tools first and stops, naming any that are missing. With `--segment` and a readable configuration file, the dry-run metadata lists the per-object files a real run would produce. |

## Output layout

A completed run writes this layout under the `--output-dir` folder:

```
output/
├── geometry/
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

What each output is for:

| File | What it is | What it is for |
| --- | --- | --- |
| `geometry/high_quality_mesh.ply` | The mesh extracted from the trained Gaussian Opacity Fields model | The geometry source of truth. Edit it in Blender. It is the reference the collision and gameplay geometry should match. |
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
  SETUP.md section 5 describes.
- **Not yet run for real.** No machine with the target graphics card has
  run this stage against VCAR yet, and whether a Gaussian Opacity Fields
  model loads in VCAR's runner unchanged is untested. A dry run and the
  unit tests are the current proof.

## What is NOT in Phase 1

- **VRAM monitoring is in; hierarchical chunking is not.** Since Phase 2
  part 1, the orchestrator watches video memory during Gaussian Opacity
  Fields training and records the peak in `metadata.json`. It does not
  act on that peak and does not split a large scene into chunks for
  training. If a scene runs out of memory on the 16 GB card, raise
  `--resolution` and run again. Automatic chunked training is the other
  half of Phase 2 and is not built yet: it needs a design decision first,
  because switching trainers mid-run would conflict with this project's
  no-fallbacks rule for pipeline stages.
- **No .glb conversion of the high-quality mesh yet.** The high-quality
  mesh is delivered as `high_quality_mesh.ply`, exactly as Gaussian
  Opacity Fields extracts it. Only the collision mesh is a `.glb` in
  Phase 1.
- **No Blender or Unreal automation.** The outputs are files ready to
  import. Importing them, and any manual cleanup, happens in Blender and
  Unreal as normal.
